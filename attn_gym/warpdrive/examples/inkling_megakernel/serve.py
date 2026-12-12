"""Inkling 2 Mini behind a minimal OpenAI-compatible ``/v1/chat/completions`` endpoint, so a
coding agent such as pi (``pi/run.sh``) can drive the megakernel decode. A demo for one user.

    attn_gym/warpdrive/examples/inkling_megakernel/pi/run.sh  # starts this server, then pi
    python -m attn_gym.warpdrive.examples.inkling_megakernel.serve  # the server alone

On the default ``megakernel-spec`` backend, ``--verify-tokens`` sets the speculative verify
block size (2, 4 or 8; default 4).

One conversation's caches stay on the GPU (``megakernel.chat.Chat``): a request extending the
cached tokens prefills only the new ones, so each turn of an agent's tool loop prefills just the
tool result. The client sends the last reply back as the message this server returned, which the
chat template can render as other tokens than the model generated; the server swaps the generated
tokens back in (``EchoedReply``). Thinking streams as ``reasoning_content``, text as ``content``,
and each ``<|content_invoke_tool_json|>`` part as one ``tool_calls`` entry, its arguments as they
are written.
"""

import json
import re
import sys
import uuid
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer

import typer

from attn_gym.warpdrive.examples.inkling_megakernel import chat as inkling_chat
from attn_gym.warpdrive.examples.inkling_megakernel import ref
from attn_gym.warpdrive.examples.inkling_megakernel.chat import PART
from attn_gym.warpdrive.examples.megakernel.chat import (
    Chat,
    ChatOptions,
    load_chat,
    quiet_libraries,
)

# The opening of a tool call body in the chat template's form.
CALL_PREFIX = re.compile(r'\{"name":\s*"([^"]*)",\s*"args":\s*')


def parse_json(text: str | None) -> dict:
    """A JSON object, or ``{"_unparsed": text}`` for anything else (the model sees it back)."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        value = None
    return value if isinstance(value, dict) else {"_unparsed": text}


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI messages as the chat template reads them: tool call arguments as objects."""
    rendered = []
    for message in messages:
        message = {**message, "role": message["role"].replace("developer", "system")}
        if calls := message.get("tool_calls"):
            message["tool_calls"] = [
                {
                    **c,
                    "function": {
                        **c["function"],
                        "arguments": parse_json(c["function"].get("arguments")),
                    },
                }
                for c in calls
            ]
        rendered.append(message)
    return rendered


@dataclass
class EchoedReply:
    """The conversation through the last reply, as the template renders the message returned
    (``rendered``) and as the cached tokens closed by the template's end of a reply
    (``generated``)."""

    rendered: list[int]
    generated: list[int]

    def restore(self, ids: list[int]) -> list[int]:
        if ids[: len(self.rendered)] != self.rendered:
            return ids  # the client changed the history
        return self.generated + ids[len(self.rendered) :]


class ReplyParser:
    """OpenAI deltas of a growing reply decoded with its special tokens."""

    def __init__(self):
        self.sent: dict[int, int] = {}  # text part index -> characters sent
        self.calls: dict[int, tuple[int, dict]] = {}  # tool part index -> (position, call)
        self.message = {"role": "assistant", "content": None}

    def deltas(self, decoded: str) -> list[dict]:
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
        parsed = {} if prefix else parse_json(body)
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


class Server:
    def __init__(self, chat: Chat):
        self.chat, self.tokenizer = chat, chat.model.tokenizer
        self.echo: EchoedReply | None = None

    def render(self, body: dict, messages: list[dict]) -> list[int]:
        effort = body.get("reasoning_effort") or self.chat.model.effort
        tools = body.get("tools") or None
        return ref.chat_prompt_ids(self.tokenizer, template_messages(messages), effort, tools)

    def prompt_ids(self, body: dict) -> list[int]:
        ids = self.render(body, body["messages"])
        return self.echo.restore(ids) if self.echo else ids

    def remember(self, body: dict, ids: list[int], tokens: list[int], message: dict):
        rendered = self.render(body, [*body["messages"], message])
        self.echo = EchoedReply(rendered, ids + tokens + rendered[-1:])

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def make_handler(server: Server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the stream ends when the connection closes

        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids = server.prompt_ids(body)
            room = server.chat.room(ids)
            cap = min(body.get("max_completion_tokens") or body.get("max_tokens") or room, room)
            parser = ReplyParser()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(choice: dict | None = None, **extra):
                event = {"object": "chat.completion.chunk", "choices": [choice] if choice else []}
                self.wfile.write(f"data: {json.dumps({**event, **extra})}\n\n".encode())
                self.wfile.flush()

            def on_token(out: list[int], _elapsed: float) -> bool:
                try:
                    deltas = parser.deltas(server.decode(out))
                    # The running count lets a client show decode speed (pi/tok_s.ts).
                    usage = {"prompt_tokens": len(ids), "completion_tokens": len(out)}
                    for delta in deltas:
                        send({"index": 0, "delta": delta}, usage=usage)
                    if not deltas:  # a comment, so a closed connection fails mid tool call too
                        self.wfile.write(b": \n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):  # the client cancelled
                    return False
                return True

            reply = server.chat.generate(ids, cap, 0.0, on_token)
            if reply.stopped:
                server.remember(body, ids, reply.tokens, parser.message)
            else:  # a cut reply may end inside a tool call the client will not run
                server.echo = None
            finish = "tool_calls" if "tool_calls" in parser.message else "stop"
            cached = len(ids) - reply.prompt_tokens
            print(
                f"prompt {len(ids)} ({cached} cached, prefill {reply.prefill_s:.2f} s), "
                f"{len(reply.tokens)} tokens in {reply.decode_s:.2f} s",
                file=sys.stderr,
            )
            try:
                send(
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish if reply.stopped else "length",
                    }
                )
                usage = {"prompt_tokens": len(ids), "completion_tokens": len(reply.tokens)}
                send(usage={**usage, "prompt_tokens_details": {"cached_tokens": cached}})
                self.wfile.write(b"data: [DONE]\n\n")
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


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
    verify_tokens: int | None = None,
):
    quiet_libraries()
    if adapter is None:
        adapter = PI_ADAPTER if model == MODEL else ""
    options = ChatOptions(
        backend=backend, max_len=max_len, adapter=adapter or None, verify_tokens=verify_tokens
    )
    server = Server(load_chat(inkling_chat, model, options))
    httpd = HTTPServer(("127.0.0.1", port), make_handler(server))
    width = server.chat.tokens_per_step(0.0)
    print(
        f"{model} on {backend} (step width {width}): http://127.0.0.1:{port}/v1", file=sys.stderr
    )
    httpd.serve_forever()


if __name__ == "__main__":
    typer.run(main)
