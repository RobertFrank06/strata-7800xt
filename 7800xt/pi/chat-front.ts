/**
 * Keeps the front of the chat (instructions, tools, thinking level) as it was sent first, so that a local engine never reads a long chat again
 * because of it.
 *
 * 1. MCP servers that connect are listed as "connecting: its tools are not listed yet" first, with their description later, or in another section if
 *    they failed.  This extension remembers how the list looked in the end (chat-front.json in Pi's folder) and shows that from the first message on.
 *    A call to a server that still connects waits for it, as before.
 * 2. Pi records every other change of its instructions and tools where it happened (tools switched on in a chat, a plugin updated between two
 *    sessions, another folder), but moves all of them to the front, and the whole chat behind it is read again: 150,000 tokens, 45 s.
 *    Qwen4's template takes system messages anywhere, so the change stays where it happened, in the words the template uses for it.
 *    When the messages would be longer than the chat before them, or when more than 40,000 characters (about 10,000 tokens), or a sixth of a
 *    longer chat, would be text that no longer holds, everything goes to the front once, as before, and the count starts again.  New tools do not count: they take the same
 *    room at the front.
 * 3. The thinking level is the first line of that template.  It keeps the level the chat began with; a change becomes a system message.
 *    For "off" Pi sends nothing, and the server then thinks as by default; this extension sends "none".
 * 4. pi-web-ui replaces the oldest long results of read, grep and find by an excerpt once a chat is over about 60% of the limit, one more with every new
 *    result, and everything behind it is read again each time.  The model gets the whole results; a full chat is compacted, as in a terminal.
 *
 * fast-compaction.ts reads the shortened chat ahead through the same steps: it asks for them with the event "chat-front".
 *
 * The server's half: `front_effort` and `declared_in_chat` in terminal/serve/qwen4_dialect.py and frontend.py.
 * 1 and 4 are for all models on this machine or the local network, 2 and 3 only for Qwen4.  The file name matters: Pi loads extensions by name, and
 * fast-compaction.ts must see the finished request.
 */
import { readFileSync, renameSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const LOCAL = /^https?:\/\/(localhost|127\.|10\.|192\.168\.|\[::1\])/;
const QWEN = /^qwen4/i;
const FILE = join(process.env.PI_CODING_AGENT_DIR || join(homedir(), ".pi/agent"), "chat-front.json");
const REST = "mcp_servers"; // the section with the servers that are not described; it comes when all are settled.  Remembered for each folder
type State = { late: any[]; front?: string }; // the tools declared in the chat, not at the front; the level in the first line (undefined: chat left alone)
const load = (): Record<string, string | null> => { try { return JSON.parse(readFileSync(FILE, "utf8")); } catch { return {}; } };
const LINE = /^- (\S+?)(?::| \(connecting:|$)/;
const CONNECTING = "(connecting:";
const MOST = 40000;
const MARK = "\u0001system\u0001"; // on a message that becomes a system message in the finished request
/** Pi's levels in the words of the template; not listed: no thinking. */
const LEVEL: Record<string, string> = { low: "low", medium: "high", high: "xhigh", xhigh: "xhigh", max: "xhigh" };
const EXCERPT = /^\[Long tool result: \d+ characters\. Full UTF-8 evidence file: /; // pi-web-ui, request-context.js
const plain = (t: any) => ({ name: t.name, description: t.description, parameters: t.parameters });
const textOf = (content: any): string => (typeof content === "string" ? content : (content ?? []).map((c: any) => c.text ?? "").join("\n"));
/** JSON with the spaces that the template writes. */
const json = (v: any): string => (Array.isArray(v) ? `[${v.map(json).join(", ")}]`
	: v && typeof v === "object" ? `{${Object.entries(v).filter(([, x]) => x !== undefined).map(([k, x]) => `${JSON.stringify(k)}: ${json(x)}`).join(", ")}}`
	: JSON.stringify(v));
/** A changed section: only its new and dropped lines when that is clearly shorter (indented or fenced text goes whole: its lines need their place). */
const update = (name: string, old: string | undefined, text: string): string => {
	const whole = `Updated system prompt section "${name}":\n\n${text}`;
	if (old === undefined || /^([ \t]+\S|```)/m.test(old + "\n" + text)) return whole;
	const minus = (a: string, b: string) => { const have = new Set(b.split("\n")); return a.split("\n").filter((l) => l.trim() && !have.has(l)); };
	const more = minus(text, old), less = minus(old, text);
	const part = [more.length ? `Added to system prompt section "${name}":\n\n${more.join("\n")}` : "", less.length ? `No longer in system prompt section "${name}":\n\n${less.join("\n")}` : ""].filter(Boolean).join("\n\n");
	return part && part.length < whole.length * 0.8 ? part : whole;
};
/** Word for word the template's render_tools. */
const declare = (tools: any[]) => `# Tools\n\nYou may call one or more functions to assist with the user query.\n\nIn addition to the functions above, you are provided with function signatures within <tools></tools> XML tags:\n<tools>\n${
	tools.map((t) => json({ type: "function", function: t })).join("\n")}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>`;

export default function (pi: ExtensionAPI) {
	const known = load(); // null: it did not come up last time
	const waiting = new Set<string>();
	let state: State = { late: [] };
	let asked: string | undefined; // the level of the request under way
	const sent = new Map<number, string | undefined>(); // answers of this run: the level they were asked for.  Going back in the chat keeps the level, and Pi writes no entry

	/** `block`, `rest`: the two sections as they are now. */
	const learn = (block: string, rest: string | undefined, cwd: string) => {
		const before = { ...known };
		const seen = new Set<string>();
		for (const line of block.split("\n")) {
			const name = LINE.exec(line)?.[1];
			if (!name) continue;
			seen.add(name);
			if (line.includes(CONNECTING)) waiting.add(name);
			else { waiting.delete(name); known[name] = line; }
		}
		for (const name of waiting) if (!seen.has(name)) { waiting.delete(name); known[name] = null; }
		if (!waiting.size) known[`${REST} ${cwd}`] = rest ?? null;
		const news = Object.fromEntries(Object.entries(known).filter(([k, v]) => before[k] !== v));
		if (!Object.keys(news).length) return;
		try { writeFileSync(`${FILE}.${process.pid}`, JSON.stringify({ ...load(), ...news }, null, 1)); renameSync(`${FILE}.${process.pid}`, FILE); } catch { /* only slower */ }
	};
	/** The sections as they will be when every server has settled. */
	const steady = (sections: Map<string, string>, cwd: string) => {
		const out = new Map(sections);
		const block = out.get("codemode");
		if (!block?.includes(CONNECTING)) return out;
		out.set("codemode", block.split("\n").flatMap((line) => {
			const name = line.includes(CONNECTING) ? LINE.exec(line)?.[1] : undefined;
			const last = name ? known[name] : undefined;
			return last === undefined ? [line] : last === null ? [] : [last];
		}).join("\n"));
		const rest = known[`${REST} ${cwd}`];
		if (typeof rest === "string") out.set(REST, rest);
		else if (rest === null) out.delete(REST);
		return out;
	};

	const rewrite = (all: any[], ctx: any): { messages: any[]; state: State } | undefined => {
		if (!LOCAL.test((ctx.model as any)?.baseUrl ?? "") || !all.some((m) => m.role === "system")) return; // a "!" command before the first message comes before the system message
		const cut = new Map<string, any>(all.filter((m) => m.role === "toolResult" && EXCERPT.test(textOf(m.content))).map((m) => [m.toolCallId, undefined]));
		if (cut.size) {
			for (const e of ctx.sessionManager.getBranch() as any[]) if (e.message?.role === "toolResult" && cut.has(e.message.toolCallId)) cut.set(e.message.toolCallId, e.message.content);
			all = all.map((m) => (m.role === "toolResult" && cut.get(m.toolCallId) ? { ...m, content: cut.get(m.toolCallId) } : m));
		}
		const qwen = QWEN.test((ctx.model as any)?.id ?? "");

		const raw = new Map<string, string>(); // the sections as Pi has them now
		const patch = (m: any) => { for (const [k, v] of Object.entries(m.sections ?? {})) v === null ? raw.delete(k) : raw.set(k, v as string); };
		for (const m of all) if (m.role === "system") patch(m);
		if (raw.has("codemode")) learn(raw.get("codemode")!, raw.get(REST), ctx.cwd);

		const changes = ctx.sessionManager.getBranch().flatMap((e: any) => (e.type === "thinking_level_change" ? [[Date.parse(e.timestamp), e.thinkingLevel]] : [])) as [number, string][];
		const levelAt = (time: number) => sent.has(time) ? sent.get(time) : LEVEL[changes.findLast(([at]) => at <= time)?.[1] ?? ""];
		const now = LEVEL[pi.getThinkingLevel()];
		const first = all.find((m) => m.role === "assistant");
		let frontLevel: string;
		let level = (first ? levelAt(first.timestamp) : now) ?? "high"; // what the model has been told

		raw.clear();
		let shown = new Map<string, string>(); // the sections the model has been told
		const tools = new Map<string, any>();
		const content: string[] = [];
		let head: any;
		let front = new Set<string>(); // the tools at the front, as JSON
		let out: any[] = [];
		let size = 0; // of the chat so far
		let wasted = 0; // characters the front would not need if it were written anew
		const needed = () => [...shown.values()].reduce((n, v) => n + v.length, 0) + [...tools.values()].reduce((n, t) => n + JSON.stringify(plain(t)).length, 0);
		const note = (text: string, at = out.length) => out.splice(at, 0, { role: "user", content: MARK + text, timestamp: 0, late: true });
		const toFront = (m: any) => {
			head = { role: "system", content: content.join("\n\n"), sections: Object.fromEntries(shown), toolsAdded: [...tools.values()], timestamp: head?.timestamp ?? m.timestamp };
			front = new Set([...tools.values()].map((t) => JSON.stringify(plain(t))));
			out = out.filter((x) => !x.late);
			frontLevel = level;
			wasted = 0;
		};
		/** Before the answer that comes next, and before the question to it. */
		const setLevel = (to: string | undefined) => {
			if (!qwen || !to || to === level) return;
			let at = out.length;
			while (at && out[at - 1].role === "user" && !out[at - 1].late) at--;
			note(`Reasoning effort is set to ${to}.`, at);
			level = to;
		};
		for (const m of all) {
			if (m.role === "assistant") setLevel(levelAt(m.timestamp));
			if (m.role !== "system") { out.push(m); size += JSON.stringify(m.content ?? m.summary ?? "").length; continue; }
			patch(m);
			const before = needed();
			const next = steady(raw, ctx.cwd);
			const parts: string[] = [];
			const text = textOf(m.content);
			if (text) { content.push(text); parts.push(text); }
			for (const [k, v] of next) if (shown.get(k) !== v) parts.push(update(k, shown.get(k), v));
			for (const k of shown.keys()) if (!next.has(k)) parts.push(`Removed system prompt section "${k}".`);
			const fresh: any[] = [];
			const gone = new Set<string>();
			const had = new Map([...tools].map(([k, t]) => [k, JSON.stringify(plain(t))]));
			for (const t of m.toolsRemoved ?? []) { tools.delete(t.name); gone.add(t.name); }
			for (const t of m.toolsAdded ?? []) { tools.set(t.name, t); gone.delete(t.name); if (had.get(t.name) !== JSON.stringify(plain(t))) fresh.push(plain(t)); }
			if (gone.size) parts.push(`These functions are not available any more: ${[...gone].join(", ")}`);
			if (fresh.length) parts.push(declare(fresh));
			shown = next;
			const length = parts.reduce((n, p) => n + p.length, 0);
			const waste = length + before - needed();
			if (!head || !qwen || length > size || wasted + waste > Math.max(MOST, size / 6)) { toFront(m); continue; }
			if (!length) continue;
			note(parts.join("\n\n"));
			size += length;
			wasted += waste;
		}
		setLevel(now);
		const late = [...tools.values()].map(plain).filter((t) => !front.has(JSON.stringify(t)));
		return { messages: [head, ...out.map(({ late: _, ...m }) => m)], state: { late, front: frontLevel! } };
	};
	const finish = (p: any, { late, front }: State) => ({
		...p,
		messages: p.messages.map((m: any) => (m.role === "user" && textOf(m.content).startsWith(MARK) ? { role: "system", content: textOf(m.content).slice(MARK.length) } : m)),
		...(late.length ? { tools: [...(p.tools ?? []), ...late.map((t) => ({ type: "function", function: { ...t, declared_in_chat: true } }))] } : {}),
		...(p.reasoning_effort === undefined && pi.getThinkingLevel() === "off" ? { reasoning_effort: "none" } : {}),
		...(front ? { chat_template_kwargs: { ...p.chat_template_kwargs, front_effort: front } } : {}),
	});

	pi.on("context_with_system", (event, ctx) => {
		const done = rewrite(event.messages as any[], ctx);
		state = done?.state ?? { late: [] };
		asked = LEVEL[pi.getThinkingLevel()];
		if (done) return { messages: done.messages as any };
	});
	pi.on("message_end", (event) => { if (event.message.role === "assistant") sent.set(event.message.timestamp, asked); });
	// For a request that does not go through Pi's events: { messages, ctx } in, `messages` rewritten and `finish` for its payload out.
	pi.events.on("chat-front", (box: any) => {
		const done = rewrite(box.messages, box.ctx);
		if (!done) return;
		box.messages = done.messages;
		box.finish = (p: any) => (QWEN.test(p?.model ?? "") ? finish(p, done.state) : p);
	});

	pi.on("before_provider_request", (event, ctx) => {
		const p = event.payload as any;
		if (!QWEN.test(p?.model ?? "") || !Array.isArray(p.messages) || !LOCAL.test((ctx.model as any)?.baseUrl ?? "")) return;
		return finish(p, state);
	});
}
