/**
 * A command that the model starts without a time limit gets one of 300 seconds (COMMAND_LIMIT=N: other number, 0: off).
 *
 * Pi has no limit of its own: a test with an endless loop or a program that waits for input stops an agent until somebody comes back.  The model reads
 * "Command timed out after 300 seconds" and goes on; a limit that it sets itself is never changed.
 */
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
	const limit = Number(process.env.COMMAND_LIMIT ?? 300);
	if (!(limit > 0)) return;
	pi.on("tool_call", (event) => {
		const input = event.input as any;
		if (event.toolName === "bash" && typeof input?.command === "string" && input.timeout === undefined) input.timeout = limit;
	});
}
