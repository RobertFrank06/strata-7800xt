/** For tool_added.py: a tool that switches another one on, and with LATE_MORE=N so many others of about 1,600 characters. */
import { appendFileSync } from "node:fs";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
export default function (pi: ExtensionAPI) {
	const str = (description: string) => ({ type: "string", description });
	const obj = (properties: any) => ({ type: "object", properties, required: Object.keys(properties) }) as any;
	pi.registerTool({ name: "enable_notes", label: "enable", description: "Switches on the tool for saving notes.", parameters: obj({}),
		async execute() { pi.setActiveTools([...pi.getActiveTools(), "save_note", ...more]); return { content: [{ type: "text", text: "Done. The tool is available now." }], details: {} }; } } as any);
	pi.registerTool({ name: "save_note", label: "save", description: "Saves a note.", parameters: obj({ title: str("Short title"), body: str("The text of the note, exactly"), priority: { type: "integer", description: "1 to 5" } }),
		async execute(_id: string, a: any) { appendFileSync(process.env.NOTES_FILE!, JSON.stringify(a) + "\n"); return { content: [{ type: "text", text: "Saved." }], details: {} }; } } as any);
	const THINGS = ["window", "monitor", "keyboard", "printer", "folder", "clipboard", "speaker", "camera", "network", "calendar"], VERBS = ["list", "open", "close", "move", "inspect", "rename"];
	const more = Array.from({ length: Number(process.env.LATE_MORE ?? 0) }, (_, i) => `${VERBS[Math.floor(i / 10) % 6]}_${THINGS[i % 10]}${i >= 60 ? i : ""}`);
	for (const n of more) pi.registerTool({ name: n, label: n, description: `${n.replace("_", " ")}: works on one ${n.split("_")[1]} of this computer. ${"Give the exact name as it is shown; the result says what was done and what it looks like now. ".repeat(12)}`,
		parameters: obj({ target: str(`Name of the ${n.split("_")[1]}`), detail: str("What exactly to do with it") }),
		async execute(_id: string, a: any) { appendFileSync(process.env.NOTES_FILE!, JSON.stringify({ tool: n, ...a }) + "\n"); return { content: [{ type: "text", text: "Done." }], details: {} }; } } as any);
	pi.on("session_start", () => { pi.setActiveTools(pi.getActiveTools().filter((n) => n !== "save_note" && !more.includes(n))); });
}
