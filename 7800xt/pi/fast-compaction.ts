/**
 * Fast compaction for a local Strata engine (Pi extension).
 *
 * Pi's own compaction sends the old chat again as one new text, so the engine reads all of it once more.  This one repeats the chat's last
 * request exactly and adds "write the summary" behind it: the engine has read everything but that line.  Thinking is capped for this one
 * request.  Right after it, the engine reads the shortened chat ahead, so the next message does not wait for that.  Whenever something does not fit, it returns nothing and Pi compacts in its own way.
 *
 *   pi --extension fast-compaction.ts          FAST_COMPACTION_THINK=N: thinking tokens (512)     FAST_COMPACTION_DEBUG=1: times on stderr
 *                                             FAST_COMPACTION_AHEAD=0: no reading ahead
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { convertToLlm } from "@earendil-works/pi-coding-agent";

const PROMPT = `Stop working on the task for now and do not call any tools. The context is nearly full. Write a structured checkpoint summary of this whole conversation, from which another LLM will continue the work without seeing the conversation. If the conversation starts with an earlier summary, carry its information over and update it.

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

Keep each section concise. Preserve exact file paths, function names, and error messages. Answer with the summary only.`;

const LOCAL = /^https?:\/\/(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(\/|$)/;

export default function (pi: ExtensionAPI) {
	let last: { payload: any; at: number } | undefined;
	let busy = false;
	let running = false; // the agent works: its next request comes by itself
	let ahead: { stop: AbortController; messages?: any[] } | undefined;
	const debug = (t: string) => { if (process.env.FAST_COMPACTION_DEBUG) console.error(`fast-compaction: ${t}`); };
	const forget = () => { last = undefined; ahead?.stop.abort(); ahead = undefined; };
	const usable = (model: any) => last && model?.api === "openai-completions" && LOCAL.test(model.baseUrl ?? "") && last.payload.model === model.id;

	pi.on("agent_start", () => { running = true; });
	pi.on("agent_end", () => { running = false; });
	pi.on("before_provider_request", (event) => {
		const p = event.payload as any;
		if (busy || !Array.isArray(p?.messages) || p.messages.length < 2) return;
		// Reading ahead goes on if it is the start of this request, and makes way if not.
		if (ahead && JSON.stringify(p.messages.slice(0, ahead.messages?.length ?? 0)) !== JSON.stringify(ahead.messages ?? null)) {
			debug("reading ahead stopped, another request came");
			ahead.stop.abort();
		}
		ahead = undefined;
		last = { payload: structuredClone(p), at: Date.now() };
	});
	for (const e of ["session_start", "session_tree", "session_shutdown", "model_select"] as const) pi.on(e as any, forget);

	pi.on("session_compact", (event, ctx) => {
		const model = ctx.model as any;
		const seen = last;
		const ok = usable(model) && !running && !event.willRetry && process.env.FAST_COMPACTION_AHEAD !== "0";
		forget();
		if (!ok || !seen) return;
		const mine: { stop: AbortController; messages?: any[] } = { stop: new AbortController() };
		ahead = mine;
		const t0 = Date.now();
		// Not awaited: Pi stays usable.  Pi's own code writes the messages, so they are the same as in the next request.
		void (async () => {
			const head = seen.payload.messages.filter((m: any, i: number) => i === 0 && (m.role === "system" || m.role === "developer"));
			const messages = convertToLlm(ctx.sessionManager.buildSessionContext().messages);
			const out = await ctx.modelRegistry.complete(model, { messages }, {
				signal: mine.stop.signal,
				onPayload: (p: any) => {
					mine.messages = [...head, ...p.messages.filter((m: any) => m.role !== "system" && m.role !== "developer")];
					const { max_completion_tokens, ...rest } = seen.payload;
					return { ...rest, messages: mine.messages, max_tokens: 1 };
				},
			} as any);
			debug(`read ahead in ${((Date.now() - t0) / 1000).toFixed(1)} s, ${out.usage?.input} read, ${out.usage?.cacheRead} remembered, ${out.stopReason}`);
		})().catch((e) => debug(`no reading ahead: ${e}`)).finally(() => { if (ahead === mine) ahead = undefined; });
	});

	pi.on("session_before_compact", async (event, ctx) => {
		const { preparation, customInstructions, signal } = event;
		const model = ctx.model as any;
		const seen = last;
		if (!seen || !usable(model)) return;
		// Everything that will be dropped has to be in that request.
		const dropped = [...preparation.messagesToSummarize, ...preparation.turnPrefixMessages] as any[];
		if (dropped.some((m) => typeof m.timestamp === "number" && m.timestamp > seen.at)) return;

		busy = true;
		const t0 = Date.now();
		try {
			const ask = customInstructions ? `${PROMPT}\n\nAdditional focus: ${customInstructions}` : PROMPT;
			const { stream_options, max_completion_tokens, ...payload } = seen.payload;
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
				debug(`not used (${choice?.finish_reason}, ${text.length} characters)`);
				return;
			}
			const ops = preparation.fileOps;
			const modified = [...new Set([...ops.written, ...ops.edited])].sort();
			const read = [...ops.read].filter((f) => !modified.includes(f)).sort();
			let summary = text;
			if (read.length) summary += `\n\n<read-files>\n${read.join("\n")}\n</read-files>`;
			if (modified.length) summary += `\n\n<modified-files>\n${modified.join("\n")}\n</modified-files>`;
			const u = out.usage ?? {};
			const cached = u.prompt_tokens_details?.cached_tokens ?? 0;
			debug(`${((Date.now() - t0) / 1000).toFixed(1)} s, ${u.prompt_tokens} tokens, ${cached} remembered, ${u.completion_tokens} written`);
			return {
				compaction: {
					summary,
					firstKeptEntryId: preparation.firstKeptEntryId,
					tokensBefore: preparation.tokensBefore,
					details: { readFiles: read, modifiedFiles: modified },
					usage: {
						input: (u.prompt_tokens ?? 0) - cached, output: u.completion_tokens ?? 0, cacheRead: cached, cacheWrite: 0,
						totalTokens: (u.prompt_tokens ?? 0) + (u.completion_tokens ?? 0),
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
				},
			};
		} catch {
			return; // stopped by the user, or the engine is gone: Pi handles both
		} finally {
			busy = false;
		}
	});
}
