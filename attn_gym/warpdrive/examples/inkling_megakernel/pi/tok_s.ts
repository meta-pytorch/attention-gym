// Decode speed in pi's footer for the Inkling demo, as pi observes it: the server sends its
// running output token count with every streamed chunk, and the rate counts the tokens that
// arrive after the reply's first chunk over the time since it (the prompt's prefill excluded).
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

export default function (pi: ExtensionAPI) {
  let first = 0; // when the reply's first chunk arrived
  let base = 0; // its token count
  let shown = 0;

  function show(ctx: { ui: any }, tokens: number, done: boolean) {
    const seconds = (Date.now() - first) / 1000;
    if (tokens <= base || seconds <= 0) return;
    const text = `${Math.round((tokens - base) / seconds)} tok/s` + (done ? ` (${tokens} tokens)` : "");
    ctx.ui.setStatus("tok/s", ctx.ui.theme.fg(done ? "accent" : "dim", text));
  }

  pi.on("message_start", async (event) => {
    if (event.message.role === "assistant") first = 0;
  });

  pi.on("message_update", async (event, ctx) => {
    const tokens = event.assistantMessageEvent.partial?.usage?.output ?? 0;
    const now = Date.now();
    if (!first) {
      first = now;
      base = tokens;
    } else if (now - shown > 250) {
      shown = now;
      show(ctx, tokens, false);
    }
  });

  pi.on("message_end", async (event, ctx) => {
    if (event.message.role === "assistant" && first) show(ctx, event.message.usage?.output ?? 0, true);
  });
}
