/**
 * Fast compaction for a local Strata engine (Pi extension).
 *
 * Pi's own compaction sends the old chat again as one new text, so the engine reads all of it once more.  This one repeats the chat's last
 * request exactly and adds "write the summary" behind it: the engine has read everything but that line.  Thinking is capped for this one
 * request.  Right after it, the engine reads the shortened chat ahead, so the next message does not wait for that.  Whenever something does not fit, it returns nothing and Pi compacts in its own way.
 *
 *   pi --extension fast-compaction.ts          FAST_COMPACTION_THINK=N: thinking tokens (512)     FAST_COMPACTION_DEBUG=1: times on stderr
 *                                             FAST_COMPACTION_AHEAD=0: no reading ahead
 *                                             FAST_COMPACTION_EARLY=N: near the limit (N tokens before it, 24000) the summary is written while the
 *                                             chat rests, the place to cut is chosen, and the engine reads the shortened chat ahead.  0: never
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { getCurrentSystemMessage } from "@earendil-works/pi-ai";
import { buildSessionContext, convertToLlm } from "@earendil-works/pi-coding-agent";

const PROMPT = `Write a structured checkpoint summary of this whole conversation, from which another LLM will continue the work without seeing the conversation. If the conversation starts with an earlier summary, carry its information over and update it.

Use this EXACT format:

## Goal
[What is the user trying to accomplish? Can be multiple items if the session covers different tasks.]

## Constraints & Preferences
- [Any constraints, preferences, or requirements mentioned by the user, or "(none)"]

## Progress
### Done
- [x] [Completed tasks/changes]

### In Progress
- [ ] [Current work]

### Blocked
- [Issues preventing progress, if any]

## Key Decisions
- **[Decision]**: [Brief rationale]

## Next Steps
1. [Ordered list of what should happen next]

## Critical Context
- [Any data, examples, or references needed to continue, or "(none)"]

Keep each section concise. Preserve exact file paths, function names, and error messages. Answer with the summary only.

This request comes from the program, not from the user, and the task goes straight on after it. The summary covers only what came before this request and does not mention it.`;

type Summary = { text: string; usage: any };
type Files = { readFiles: string[]; modifiedFiles: string[] };

const withFiles = (text: string, f: Files) => text + (f.readFiles.length ? `\n\n<read-files>\n${f.readFiles.join("\n")}\n</read-files>` : "")
	+ (f.modifiedFiles.length ? `\n\n<modified-files>\n${f.modifiedFiles.join("\n")}\n</modified-files>` : "");

// Without it the model took what the summary calls open for open, and did it again.
const LATER = "\n\n(This summary was written before the newest messages below it. Where they show later progress, they are right: do not repeat what they show as done.)";

/** The first entry that stays: the newest KEEP tokens (roughly) and what is needed to start at a user or assistant message. */
const KEEP = 20000;
function cutAt(branch: any[]): string | undefined {
	let size = 0;
	for (let i = branch.length - 1; i > 0; i--) {
		const e = branch[i];
		if (e.type === "compaction") return; // too little since the last one
		if (e.type === "message") size += JSON.stringify(e.message.content ?? "").length / 3.5;
		if (size >= KEEP && e.type === "message" && (e.message.role === "user" || e.message.role === "assistant")) return e.id;
	}
}

/** The files the whole chat touched, those of earlier compactions included. */
function filesOf(branch: any[]): Files {
	const read = new Set<string>(), modified = new Set<string>();
	for (const e of branch) {
		if (e.type === "compaction") { e.details?.readFiles?.forEach((f: string) => read.add(f)); e.details?.modifiedFiles?.forEach((f: string) => modified.add(f)); }
		if (e.type !== "message" || e.message.role !== "assistant" || !Array.isArray(e.message.content)) continue;
		for (const c of e.message.content) {
			const path = c.type === "toolCall" ? c.arguments?.path : undefined;
			if (typeof path !== "string") continue;
			if (c.name === "read") read.add(path);
			if (c.name === "edit" || c.name === "write") modified.add(path);
		}
	}
	return { readFiles: [...read].filter((f) => !modified.has(f)).sort(), modifiedFiles: [...modified].sort() };
}

const LOCAL = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(\/|$)/;

/** What decides whether the engine can go on from there: the tools, the level in the first line and the first `n` messages. */
const frontOf = (p: any, n: number) => JSON.stringify([p.tools, p.chat_template_kwargs?.front_effort, p.messages.slice(0, n)]);

const usageOf = (u: any) => {
	const cached = u.prompt_tokens_details?.cached_tokens ?? 0;
	return {
		input: (u.prompt_tokens ?? 0) - cached, output: u.completion_tokens ?? 0, cacheRead: cached, cacheWrite: 0,
		totalTokens: (u.prompt_tokens ?? 0) + (u.completion_tokens ?? 0),
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
	};
};

/** Asks for the summary behind the chat of `seen`; undefined when the answer is no complete summary. */
async function write(model: any, seen: any, signal?: AbortSignal, customInstructions?: string): Promise<Summary | undefined> {
	const ask = customInstructions ? `${PROMPT}\n\nAdditional focus: ${customInstructions}` : PROMPT;
	const { stream_options, max_completion_tokens, ...payload } = seen;
	const res = await fetch(`${model.baseUrl.replace(/\/$/, "")}/chat/completions`, {
		method: "POST",
		headers: { "Content-Type": "application/json" },
		signal,
		body: JSON.stringify({
			...payload,
			messages: [...payload.messages, { role: "user", content: ask }],
			stream: false,
			max_tokens: 6144,
			reasoning_budget_tokens: Number(process.env.FAST_COMPACTION_THINK ?? 512),
		}),
	});
	if (!res.ok) return;
	const out: any = await res.json();
	const choice = out.choices?.[0];
	const text = (choice?.message?.content ?? "").trim();
	if (choice?.finish_reason !== "stop" || choice.message.tool_calls?.length || !text.includes("## Goal") || !text.includes("## Next Steps")) {
		if (process.env.FAST_COMPACTION_DEBUG) console.error(`fast-compaction: not used (${choice?.finish_reason}, ${text.length} characters)`);
		return;
	}
	return { text, usage: out.usage ?? {} };
}

export default function (pi: ExtensionAPI) {
	let last: { payload: any; at: number } | undefined;
	let busy = false;
	let running = false; // the agent works: its next request comes by itself
	let ahead: { stop: AbortController; front?: string; length?: number } | undefined;
	// the summary written ahead, with the first entry that stays; `tokens`: the size of the chat then
	type Early = { stop: AbortController; tokens: number; prev?: Early; out?: Summary & { cut: string; details: Files; chat: any[]; read?: boolean }; timer?: any };
	let early: Early | undefined;
	let prepared = false; // this compaction uses the summary written ahead
	const debug = (t: string) => { if (process.env.FAST_COMPACTION_DEBUG) console.error(`fast-compaction: ${t}`); };
	const forget = () => { tries = 0; tools.clear(); last = undefined; ahead?.stop.abort(); ahead = undefined; dropEarly(); };
	const dropEarly = () => { clearTimeout(early?.timer); early?.stop.abort(); early = undefined; };
	const usable = (model: any) => last && model?.api === "openai-completions" && LOCAL.test(model.baseUrl ?? "") && last.payload.model === model.id;

	// Not awaited: Pi stays usable.  Pi's own code writes the messages, so they are the same as in the next request.
	const readAhead = (model: any, payload: any, ctx: any, chat: any[], done?: () => void) => {
		const mine: { stop: AbortController; front?: string; length?: number } = { stop: new AbortController() };
		ahead = mine;
		const t0 = Date.now();
		void (async () => {
			const box: any = { messages: chat, ctx }; // chat-front.ts, when it is there, rewrites it like the next request
			pi.events.emit("chat-front", box);
			const out = await ctx.modelRegistry.complete(model, { messages: convertToLlm(box.messages) }, {
				signal: mine.stop.signal,
				onPayload: (p: any) => {
					const { max_completion_tokens, tools: _, ...rest } = payload;
					const all = { ...rest, messages: p.messages, ...(p.tools ? { tools: p.tools } : {}) };
					const next = box.finish?.(all) ?? all;
					mine.length = next.messages.length;
					mine.front = frontOf(next, mine.length!);
					return { ...next, max_tokens: 1 };
				},
			} as any);
			debug(`read ahead in ${((Date.now() - t0) / 1000).toFixed(1)} s, ${out.usage?.input} read, ${out.usage?.cacheRead} remembered, ${out.stopReason}`);
			if (out.stopReason !== "aborted" && out.stopReason !== "error") done?.();
		})().catch((e) => debug(`no reading ahead: ${e}`)).finally(() => { if (ahead === mine) ahead = undefined; });
	};

	pi.on("agent_start", () => { running = true; });
	pi.on("agent_end", () => { running = false; });
	pi.on("before_provider_request", (event) => {
		const p = event.payload as any;
		if (busy || !Array.isArray(p?.messages) || p.messages.length < 2) return;
		// Reading ahead goes on if it is the start of this request, and makes way if not.
		if (ahead && frontOf(p, ahead.length ?? 0) !== ahead.front) {
			debug("reading ahead stopped, another request came");
			ahead.stop.abort();
		}
		ahead = undefined;
		clearTimeout(early?.timer);
		if (early && !early.out) { const { prev } = early; dropEarly(); early = prev; } // half written: the user goes first, an older one stays
		last = { payload: structuredClone(p), at: Date.now() };
	});
	for (const e of ["session_start", "session_tree", "session_shutdown", "model_select"] as const) pi.on(e as any, forget);

	// The chat rests near the limit: write the summary now, choose the cut, and read the chat as it will be after the compaction.  What comes
	// until then is behind the cut and stays, so the summary covers everything that is dropped.
	const prepare = (ctx: any, rest: number) => {
		const model = ctx.model as any;
		const seen = last;
		const tokens = ctx.getContextUsage()?.tokens ?? 0;
		const room = Number(process.env.FAST_COMPACTION_EARLY ?? 24000);
		if (!(room > 0) || !seen || !usable(model) || tokens < model.contextWindow - 16384 - room) return;
		if (early?.out && tokens - early.tokens < 8000) { // the one there is new enough; a message may have stopped the reading
			const { out } = early;
			clearTimeout(early.timer);
			if (!out.read) early.timer = setTimeout(() => readAhead(model, seen.payload, ctx, out.chat, () => { out.read = true; }), rest);
			return;
		}
		const prev = early?.out ? { ...early, prev: undefined, timer: undefined } : undefined;
		dropEarly();
		const mine: Early = { stop: new AbortController(), tokens, prev };
		early = mine;
		mine.timer = setTimeout(async () => {
			const t0 = Date.now();
			tries++;
			try {
				const out = await write(model, seen.payload, mine.stop.signal);
				if (early !== mine) return;
				const branch = [...ctx.sessionManager.getBranch()] as any[];
				// a call whose result is still to come is not read ahead: it is written differently without its result
				while (branch.at(-1)?.type === "message" && (branch.at(-1).message.role === "toolResult" || (branch.at(-1).message.role === "assistant" && running))) branch.pop();
				const cut = out && cutAt(branch);
				if (!out || !cut) { early = mine.prev; return; }
				const details = filesOf(branch);
				mine.out = { text: withFiles(out.text + LATER, details), usage: out.usage, cut, details, chat: [] };
				const ready = mine.out;
				tries = 0;
				debug(`summary ahead in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
				const id = "early-compaction";
				const entry = { type: "compaction", id, parentId: branch.at(-1).id, timestamp: new Date().toISOString(), summary: mine.out.text, firstKeptEntryId: cut, tokensBefore: tokens, details, fromHook: true,
					systemMessage: getCurrentSystemMessage(buildSessionContext(branch as any, branch.at(-1).id).messages as any) }; // as Pi does it
				ready.chat = buildSessionContext([...branch, entry] as any, id).messages;
				readAhead(model, seen.payload, ctx, ready.chat, () => { ready.read = true; });
			} catch (e) {
				debug(`no summary ahead: ${e}`);
				if (early === mine) early = mine.prev;
			}
		}, rest);
	};
	pi.on("agent_settled", (_event, ctx) => prepare(ctx, 1500));
	// A slow tool (a build, tests) leaves the engine idle as well.  The next request stops what is not finished, which costs it up to a second
	// or so, hence the longer wait and at most 3 tries that came to nothing.
	const tools = new Set<string>();
	let tries = 0;
	pi.on("tool_execution_start", (event, ctx) => {
		tools.add(event.toolCallId);
		if (tools.size === 1 && tries < 3) prepare(ctx, 4000);
	});
	pi.on("tool_execution_end", (event) => {
		tools.delete(event.toolCallId);
		if (!tools.size) clearTimeout(early?.timer);
	});

	pi.on("session_compact", (event, ctx) => {
		const model = ctx.model as any;
		const seen = last;
		const ok = usable(model) && !running && !event.willRetry && process.env.FAST_COMPACTION_AHEAD !== "0";
		// The shortened chat is being read already: let it go on.  The next request checks that it starts with exactly that.
		if (ok && prepared && ahead) { prepared = false; last = undefined; return; }
		prepared = false;
		forget();
		if (!ok || !seen) return;
		readAhead(model, seen.payload, ctx, ctx.sessionManager.buildSessionContext().messages);
	});

	pi.on("session_before_compact", async (event, ctx) => {
		const { preparation, customInstructions, signal } = event;
		const model = ctx.model as any;
		const seen = last;
		if (!seen || !usable(model)) return;
		const best = early?.out ? early : early?.prev; // a new one may be half written
		const ready = customInstructions ? undefined : best?.out;
		const grown = preparation.tokensBefore - (best?.tokens ?? 0);
		dropEarly();
		prepared = false;
		if (ready && grown < 60000 && ctx.sessionManager.getBranch().some((e: any) => e.id === ready.cut)) {
			debug("the summary was written ahead");
			prepared = true;
			return { compaction: { summary: ready.text, firstKeptEntryId: ready.cut, tokensBefore: preparation.tokensBefore, details: ready.details, usage: usageOf(ready.usage) } };
		}
		// Everything that will be dropped has to be in that request.
		const dropped = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages] as any[];
		if (dropped.some((m) => typeof m.timestamp === "number" && m.timestamp > seen.at)) return;

		busy = true;
		const t0 = Date.now();
		try {
			const got = await write(model, seen.payload, signal, customInstructions);
			if (!got) return;
			const { text, usage: u } = got;
			const ops = preparation.fileOps;
			const modified = [...new Set([...ops.written, ...ops.edited])].sort();
			const read = [...ops.read].filter((f) => !modified.includes(f)).sort();
			const details = { readFiles: read, modifiedFiles: modified };
			const cached = u.prompt_tokens_details?.cached_tokens ?? 0;
			debug(`${((Date.now() - t0) / 1000).toFixed(1)} s, ${u.prompt_tokens} tokens, ${cached} remembered, ${u.completion_tokens} written`);
			return {
				compaction: {
					summary: withFiles(text, details),
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					details,
					usage: usageOf(u),
				},
			};
		} catch {
			return; // stopped by the user, or the engine is gone: Pi handles both
		} finally {
			busy = false;
		}
	});
}
