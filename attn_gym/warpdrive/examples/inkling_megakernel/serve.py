"""Inkling 2 Mini behind a minimal OpenAI-compatible ``/v1/chat/completions`` endpoint, so a
coding agent such as pi (``pi/run.sh``) can drive the megakernel decode. A demo for one user.

    attn_gym/warpdrive/examples/inkling_megakernel/pi/run.sh  # starts this server, then pi
    python -m attn_gym.warpdrive.examples.inkling_megakernel.serve  # the server alone

One conversation's caches stay on the GPU (``megakernel.chat.Chat``): a request extending the
cached tokens prefills only the new ones, so each turn of an agent's tool loop prefills just the
tool result (``megakernel.serve``). Thinking streams as ``reasoning_content``, text as ``content``,
and each ``<|content_invoke_tool_json|>`` part as one ``tool_calls`` entry, its arguments as they
are written.
"""

import json
import re
import uuid

import typer

from attn_gym.warpdrive.examples.inkling_megakernel import chat as inkling_chat
from attn_gym.warpdrive.examples.inkling_megakernel import ref
from attn_gym.warpdrive.examples.inkling_megakernel.chat import PART
from attn_gym.warpdrive.examples.megakernel import serve
from attn_gym.warpdrive.examples.megakernel.chat import ChatOptions

# The opening of a tool call body in the chat template's form.
CALL_PREFIX = re.compile(r'\{"name":\s*"([^"]*)",\s*"args":\s*')


class ReplyParser(serve.StreamingReply):
    """OpenAI deltas of a growing reply decoded with its special tokens."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.sent: dict[int, int] = {}  # text part index -> characters sent
        self.calls: dict[int, tuple[int, dict]] = {}  # tool part index -> (position, call)
        self.message = {"role": "assistant", "content": None}

    def deltas(self, tokens: list[int]) -> list[dict]:
        decoded = self.tokenizer.decode(tokens, skip_special_tokens=False)
        deltas = []
        for index, match in enumerate(PART.finditer(decoded)):
            name, kind, body, closed = match[1] or "", match[2], match[3], bool(match[4])
            # A multi-byte character split across tokens decodes as U+FFFD until complete.
            body = body if closed else body.rstrip("\ufffd")
            if kind in ("thinking", "text"):
                new = body[self.sent.get(index, 0) :]
                if new:
                    self.sent[index] = len(body)
                    key = "content" if kind == "text" else "reasoning_content"
                    self.message[key] = (self.message.get(key) or "") + new
                    deltas.append({key: new})
            elif kind == "invoke_tool_json" and (
                delta := self.tool_delta(index, name, body, closed)
            ):
                deltas.append({"tool_calls": [delta]})
        return deltas

    def tool_delta(self, index: int, name: str, body: str, closed: bool) -> dict | None:
        """The call's next arguments, streamed as the model writes them: the body is the
        template's ``{"name":NAME,"args":ARGS}``, so ARGS streams minus the last character,
        which may be the closing brace. A closed body in another form is sent whole."""
        prefix = CALL_PREFIX.match(body)
        parsed = {} if prefix else serve.parse_json(body)
        if index not in self.calls:
            if prefix is None and not closed:
                return None  # the name is still being written
            calls = self.message.setdefault("tool_calls", [])
            function = {
                "name": (prefix[1] if prefix else parsed.get("name")) or name.strip(),
                "arguments": "",
            }
            call = {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": function,
            }
            calls.append(call)
            self.calls[index] = (len(calls) - 1, call)
            delta = {"index": len(calls) - 1, **call, "function": dict(function)}
        else:
            position, call = self.calls[index]
            delta = {"index": position, "function": {}}
        if prefix:
            args = body[prefix.end() :].rstrip()[:-1]  # without the call's closing brace
        else:
            args = parsed["args"] if isinstance(parsed.get("args"), dict) else {"_unparsed": body}
            args = json.dumps(args)
        sent = call["function"]["arguments"]
        call["function"]["arguments"] = args
        delta["function"]["arguments"] = args[len(sent) :]
        return delta if delta["function"]["arguments"] or "id" in delta else None


class InklingServer(serve.Server):
    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        # Inkling's template needs no generation prompt: the model writes its own role token.
        effort = body.get("reasoning_effort") or self.chat.model.effort
        return ref.chat_prompt_ids(self.tokenizer, messages, effort, body.get("tools") or None)

    def parser(self, body: dict) -> ReplyParser:
        return ReplyParser(self.tokenizer)


MODEL = "thinkingmachines/Inkling-2-Mini"
# A LoRA of MODEL's attention trained with RL for pi at reasoning effort high.
PI_ADAPTER = "harness-hub/Inkling-2-Mini-pi-adapted"


def main(
    model: str = MODEL,
    backend: str = "megakernel-spec",
    max_len: int = 524288,  # 96 GiB of target caches: 1M (192 GiB) does not fit a GB200
    port: int = 8765,
    # A LoRA merged into the attention weights (inkling_megakernel.chat): PI_ADAPTER for MODEL,
    # none for another model; "" serves the model alone.
    adapter: str | None = None,
):
    if adapter is None:
        adapter = PI_ADAPTER if model == MODEL else ""
    options = ChatOptions(backend=backend, max_len=max_len, adapter=adapter or None)
    serve.serve(inkling_chat, InklingServer, model, options, port)


if __name__ == "__main__":
    typer.run(main)
