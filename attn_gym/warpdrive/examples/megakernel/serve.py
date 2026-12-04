"""Serve one megakernel chat over OpenAI's streaming ``/v1/chat/completions`` API.

A family renders OpenAI messages with its chat template and parses generated tokens into
OpenAI deltas. One ``Chat`` keeps the conversation's caches on the GPU; ``EchoedReply`` restores
the actual generated tokens when the client echoes back the message those deltas described.
"""

import json
import sys
from abc import ABC, abstractmethod
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import ModuleType

from attn_gym.warpdrive.examples.megakernel.chat import (
    Chat,
    ChatOptions,
    load_chat,
    quiet_libraries,
)


def parse_json(text: str | None) -> dict:
    """A JSON object, or ``{"_unparsed": text}`` for anything else (the model sees it back)."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError:
        value = None
    return value if isinstance(value, dict) else {"_unparsed": text}


def template_messages(messages: list[dict]) -> list[dict]:
    """OpenAI messages as the chat templates read them: tool call arguments as objects."""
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
    """The same conversation through its last reply in the template's tokens and the model's."""

    rendered: list[int]
    generated: list[int]

    def restore(self, ids: list[int]) -> list[int]:
        if ids[: len(self.rendered)] != self.rendered:
            return ids  # the client changed the history
        return self.generated + ids[len(self.rendered) :]


class StreamingReply(ABC):
    """A family's reader of one generated reply, from token IDs to OpenAI deltas."""

    message: dict  # the assistant message described by the deltas so far

    @abstractmethod
    def deltas(self, tokens: list[int]) -> list[dict]:
        """New OpenAI deltas since the previous call, given the whole reply so far."""

    def finish(self) -> list[dict]:
        """Flush any text withheld because it could still start a delimiter."""
        return []


class Server(ABC):
    """One conversation's endpoint: a family supplies its template (``render``) and its reply
    reader (``parser``); ``echo`` holds the last reply that ended at a stop token."""

    def __init__(self, chat: Chat):
        self.chat, self.tokenizer = chat, chat.model.tokenizer
        self.echo: EchoedReply | None = None

    @abstractmethod
    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        """Render normalized messages, either ready to generate or ending with the last turn."""

    @abstractmethod
    def parser(self, body: dict) -> StreamingReply:
        """A new reply parser in the state left by this request's generation prompt."""

    def prompt_ids(self, body: dict) -> list[int]:
        ids = self.render(body, template_messages(body["messages"]), generation_prompt=True)
        return self.echo.restore(ids) if self.echo else ids

    def remember(self, body: dict, ids: list[int], tokens: list[int], message: dict) -> None:
        messages = template_messages([*body["messages"], message])
        rendered = self.render(body, messages, generation_prompt=False)
        # Chat excludes the stop from its reply. Preserve the template's entire turn ending:
        # Inkling ends at the stop itself, Qwen follows it with a newline.
        for i in reversed(range(len(rendered))):
            if rendered[i] in self.chat.model.stops:
                self.echo = EchoedReply(rendered, ids + tokens + rendered[i:])
                return
            if self.tokenizer.decode([rendered[i]], skip_special_tokens=False).strip():
                break  # a stop before the reply text is not its turn ending
        # Without a turn ending we cannot restore this reply; render the next prompt as sent.
        print(
            "reply has no turn ending: the next turn prefills from its divergence", file=sys.stderr
        )
        self.echo = None


def make_handler(server: Server) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"  # the stream ends when the connection closes

        def log_message(self, *_):
            pass

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            ids = server.prompt_ids(body)
            room = server.chat.room(ids)
            cap = min(body.get("max_completion_tokens") or body.get("max_tokens") or room, room)
            if cap <= 0:
                self.send_error(
                    400, f"the conversation would pass max_len = {server.chat.model.max_len}"
                )
                return
            parser = server.parser(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()

            def send(choice: dict | None = None, **extra):
                event = {"object": "chat.completion.chunk", "choices": [choice] if choice else []}
                self.wfile.write(f"data: {json.dumps({**event, **extra})}\n\n".encode())
                self.wfile.flush()

            def send_deltas(deltas: list[dict], count: int):
                # The running count lets a client show decode speed (pi/tok_s.ts).
                usage = {"prompt_tokens": len(ids), "completion_tokens": count}
                for delta in deltas:
                    send({"index": 0, "delta": delta}, usage=usage)

            def on_token(out: list[int], _elapsed: float) -> bool:
                try:
                    deltas = parser.deltas(out)
                    send_deltas(deltas, len(out))
                    if not deltas:  # a comment, so a closed connection fails mid tool call too
                        self.wfile.write(b": \n\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError):  # the client cancelled
                    return False
                return True

            reply = server.chat.generate(ids, cap, 0.0, on_token)
            final_deltas = parser.finish()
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
                send_deltas(final_deltas, len(reply.tokens))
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


def serve(
    family: ModuleType, server_type: type[Server], model: str, options: ChatOptions, port: int
) -> None:
    quiet_libraries()
    server = server_type(load_chat(family, model, options))
    with HTTPServer(("127.0.0.1", port), make_handler(server)) as httpd:
        print(f"{model} on {options.backend}: http://127.0.0.1:{port}/v1", file=sys.stderr)
        httpd.serve_forever()
