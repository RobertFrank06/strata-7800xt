/**
 * The model checks its own edits (Pi extension).
 *
 * When the agent would finish, the files that edit and write changed get a cheap syntax check.  A problem that was not there before the edit
 * goes back to the model and it carries on, at most twice per user message.  Nothing of the project is run, with one exception: a `.pi/check`
 * file holding one shell command (for example `npm test`).  Whenever something does not fit (no checker, aborted, error) it does nothing.
 *
 *   pi --extension auto-check.ts          AUTO_CHECK=0: off
 *
 * `.pi/check` runs only in a project whose trust you saved (/trust in Pi).  Pi's own "trusted" is not enough: it also says yes to a folder it
 * never asked about, as long as that folder has nothing but `.pi/check`.
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { getAgentDir, ProjectTrustStore } from "@earendil-works/pi-coding-agent";
import { spawn } from "node:child_process";
import { readFileSync, statSync } from "node:fs";
import { homedir } from "node:os";
import { basename, extname, relative, resolve } from "node:path";

const ROUNDS = 2;
const KEEP = 3000; // characters of output
// python's own compile: finds what py_compile finds, writes no __pycache__.  -I: no module from the project is imported.
const PYTHON = `import sys,traceback
try: compile(open(sys.argv[1],"rb").read(),sys.argv[1],"exec",dont_inherit=True)
except (SyntaxError,ValueError) as e: sys.exit("".join(traceback.format_exception_only(type(e),e)))`;

type Problem = { text: string; key: string }; // key: the same problem before and after an edit, line numbers aside

const running = new Set<number>();
const killGroup = (pid: number) => { try { process.kill(-pid, "SIGKILL"); } catch {} };

/** Exit code and the end of the output; undefined when the program cannot be started. */
function run(program: string, args: string[], cwd: string, seconds: number): Promise<{ code: number; out: string } | undefined> {
	return new Promise((done) => {
		let out = "", late = false;
		const child = spawn(program, args, { cwd, detached: true, stdio: ["ignore", "pipe", "pipe"] });
		const pid = child.pid;
		if (pid) running.add(pid);
		const add = (d: Buffer) => { out = (out + d).slice(-KEEP); };
		child.stdout?.on("data", add);
		child.stderr?.on("data", add);
		const timer = setTimeout(() => { late = true; if (pid) killGroup(pid); }, seconds * 1000);
		const end = (code: number | null) => {
			clearTimeout(timer);
			if (pid) { killGroup(pid); running.delete(pid); } // nothing the command started stays behind
			done({ code: late ? 124 : (code ?? 1), out: late ? `${out}\n(timed out after ${seconds} s)` : out });
		};
		child.on("error", () => { clearTimeout(timer); done(undefined); });
		child.on("exit", (code) => setTimeout(() => end(code), 200)); // do not wait for a background child that holds the pipes
	});
}

const problem = (text: string): Problem => {
	const lines = text.trim().split("\n");
	const main = lines.findLast((l) => /error/i.test(l)) ?? lines.at(-1) ?? "";
	return { text: text.trim().slice(-800), key: main.replace(/^.*?: line \d+: /, "").replace(/"[^]*"|'.*'|`.*'|\d+/g, "") };
};

async function syntax(file: string, cwd: string): Promise<Problem | undefined> {
	try {
		if (!statSync(file).isFile()) return;
		const ext = extname(file).toLowerCase();
		if (ext === ".json") {
			// These may hold comments.
			if (/^([tj]sconfig.*|devcontainer|\.eslintrc)\.json$/.test(basename(file)) || /[\\/]\.(vscode|devcontainer)[\\/]/.test(file)) return;
			try { JSON.parse(readFileSync(file, "utf8").replace(/^\uFEFF/, "")); } catch (e: any) { return problem(`${e.name}: ${e.message}`); }
			return;
		}
		let r: Awaited<ReturnType<typeof run>>;
		if (ext === ".py") r = await run("python3", ["-I", "-c", PYTHON, file], cwd, 20);
		else if (ext === ".sh" || ext === ".bash") {
			if (/^#!.*\b(zsh|fish)\b/.test(readFileSync(file, "utf8"))) return;
			r = await run("bash", ["-n", file], cwd, 20);
		} else if (ext === ".js" || ext === ".mjs" || ext === ".cjs") r = await run("node", ["--check", file], cwd, 20);
		if (!r || r.code === 0) return;
		// JSX, or a module in a .js file that this node takes for a script: not for node to judge.
		if (ext === ".js" && /Unexpected token '(<|export)'|import statement outside a module/.test(r.out)) return;
		return problem(r.out.split("\n").filter((l) => !/^\s+at |^Node\.js v/.test(l)).join("\n"));
	} catch {
		return; // gone or unreadable
	}
}

/** The project's own command, only if the user has said this project is to be trusted. */
function projectCommand(ctx: ExtensionContext): string | undefined {
	try {
		if (!ctx.isProjectTrusted() || new ProjectTrustStore(getAgentDir()).get(ctx.cwd) !== true) return;
		return readFileSync(resolve(ctx.cwd, ".pi/check"), "utf8").trim() || undefined;
	} catch {
		return;
	}
}

async function project(command: string, cwd: string): Promise<Problem | undefined> {
	const r = await run("sh", ["-c", command], cwd, 60);
	if (!r || r.code === 0) return;
	const text = `\`${command}\` failed (exit ${r.code}):\n${r.out.trim()}`;
	return { text, key: `${r.code} ${r.out.replace(/\d+/g, "")}` };
}

export default function (pi: ExtensionAPI) {
	if (process.env.AUTO_CHECK === "0") return;
	const changed = new Set<string>();
	const before = new Map<string, Promise<Problem | undefined>>(); // each file as it was before the first edit
	let check: { command?: string; before: Promise<Problem | undefined> } | undefined;
	let rounds = 0;
	let edited = false; // since the last check: a model that left everything as it is has answered already
	const forget = () => { changed.clear(); before.clear(); check = undefined; rounds = 0; edited = false; };

	// The path as Pi's edit and write tools read it.
	const target = (event: { toolName: string; input: any }, cwd: string): string | undefined => {
		const path = event.input?.path;
		if ((event.toolName !== "edit" && event.toolName !== "write") || typeof path !== "string") return;
		return resolve(cwd, path.replace(/^@/, "").replace(/^~(?=$|\/)/, homedir()));
	};

	pi.on("message_start", (event) => { if ((event.message as any).role === "user") rounds = 0; });
	pi.on("agent_settled", forget);
	pi.on("session_start", forget);
	pi.on("session_shutdown", () => { running.forEach(killGroup); });

	// Before the edit happens: how things are now, so that only new problems count.
	pi.on("tool_call", async (event, ctx) => {
		const file = target(event, ctx.cwd);
		if (!file) return;
		if (!check) {
			// The command is read here, so one that the model writes during this run is not run.
			const command = projectCommand(ctx);
			check = { command, before: command ? project(command, ctx.cwd) : Promise.resolve(undefined) };
		}
		if (!before.has(file)) before.set(file, syntax(file, ctx.cwd));
		await Promise.all([check.before, before.get(file)]);
	});

	pi.on("tool_result", (event, ctx) => {
		const file = target(event, ctx.cwd);
		if (file && !event.isError) { changed.add(file); edited = true; }
	});

	// Not reached when the user aborts; an error has another outcome.
	pi.on("agent_before_settle", async (event, ctx) => {
		if (event.outcome !== "completed" || event.continue || !edited || rounds >= ROUNDS) return;
		edited = false;
		const found: string[] = [];
		for (const file of changed) {
			const now = await syntax(file, ctx.cwd);
			if (now && now.key !== (await before.get(file))?.key) found.push(`${relative(ctx.cwd, file)}:\n${now.text}`);
		}
		let report = found.join("\n\n").slice(0, KEEP);
		if (check?.command) {
			const now = await project(check.command, ctx.cwd);
			if (now && now.key !== (await check.before)?.key) report += `${report ? "\n\n" : ""}${now.text}`;
		}
		if (!report) return;
		rounds++;
		return {
			entries: [...event.entries, {
				type: "custom_message" as const,
				customType: "auto-check",
				content: `Automatic check of your edits (round ${rounds} of ${ROUNDS}) found new problems. Fix them. If the user asked for exactly this, change nothing and say so in one sentence.\n\n${report}`,
				display: true,
			}],
			continue: true,
		};
	});
}
