"""Stream a scripted reply over HTTP and feed the client's message back as a tool-loop turn."""

import json
from contextlib import closing, contextmanager
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread
from types import SimpleNamespace

import pytest

from attn_gym.warpdrive.examples.inkling_megakernel.serve import InklingServer
from attn_gym.warpdrive.examples.megakernel.chat import Chat, Reply
from attn_gym.warpdrive.examples.megakernel.serve import make_handler
from attn_gym.warpdrive.examples.qwen4_megakernel.serve import Qwen4Server


class TinyTokenizer:
    """Prompt bytes (``!\n`` closes a turn); tokens 256+ decode as pieces of a tool call."""

    pieces = (
        "<|message_model|><|content_thinking|>checking<|end_message|>",
        '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":{"city":',
        '"Paris"}}<|end_message|>',
    )

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(t) if t < 256 else self.pieces[t - 256] for t in ids)

    def convert_tokens_to_ids(self, spelling):
        return self.pieces.index(spelling) + 256 if spelling in self.pieces else None

    def apply_chat_template(self, messages, *, tools, reasoning_effort, tokenize, **_):
        text = f"{tools[0]['function']['name']}:{reasoning_effort}\n"
        for message in messages:
            content = message["content"]
            if calls := message.get("tool_calls"):
                fn = calls[0]["function"]
                content = f"{fn['name']}({fn['arguments']['city']})"
            text += f"{message['role']}:{content}!\n"
        return list(text.encode()) if tokenize else text

    def __call__(self, text, *, add_special_tokens):
        return SimpleNamespace(input_ids=list(text.encode()))


class FakeModel:
    max_len, effort, thinking, stops = 1024, "low", False, {ord("!")}

    def __init__(self):
        self.tokenizer = TinyTokenizer()
        self.prefills = []

    def prefill(self, ids, start):
        self.prefills.append((start, ids))


class ScriptedChat(Chat):
    """Real prompt capacity and prefix prefill; scripted tokens instead of GPU steps."""

    def __init__(self, reply=(256, 257, 258)):
        self.model, self.cached = FakeModel(), []
        self.reply = list(reply)

    def generate(self, ids, cap, temperature, on_token):
        _, prefilled = self.prefill(ids)
        tokens = self.reply[:cap]
        for i in range(1, len(tokens) + 1):
            assert on_token(tokens[:i], 0.01 * i)
        self.cached += tokens
        return Reply(tokens, prefilled, 0.1, 0.01 * len(tokens), len(tokens) == len(self.reply))


@contextmanager
def listening(server):
    with HTTPServer(("127.0.0.1", 0), make_handler(server)) as httpd:
        thread = Thread(target=httpd.serve_forever)
        thread.start()
        try:
            yield httpd.server_port
        finally:
            httpd.shutdown()
            thread.join()


@pytest.fixture
def endpoint():
    chat = ScriptedChat()
    with listening(InklingServer(chat)) as port:
        yield port, chat.model


@contextmanager
def request(port, messages, **options):
    body = {
        "model": "fake",
        "stream": True,
        "messages": messages,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
        **options,
    }
    with closing(HTTPConnection("127.0.0.1", port, timeout=5)) as connection:
        connection.request("POST", "/v1/chat/completions", json.dumps(body))
        yield connection.getresponse()


def stream(port, messages, **options):
    with request(port, messages, **options) as response:
        assert response.status == 200 and response.headers["Content-Type"] == "text/event-stream"
        data = [
            line.removeprefix("data: ")
            for line in response.read().decode().splitlines()
            if line.startswith("data: ")
        ]
        assert data.pop() == "[DONE]"
        return [json.loads(chunk) for chunk in data]


@pytest.mark.parametrize("edited", [False, True], ids=["echo", "edited-history"])
def test_streamed_tool_call_and_next_prefill(endpoint, edited):
    port, model = endpoint
    messages = [{"role": "developer", "content": "Guide"}, {"role": "user", "content": "Where?"}]
    chunks = stream(port, messages)
    deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
    assert deltas[0] == {"reasoning_content": "checking"}
    calls = [d["tool_calls"][0] for d in deltas[1:]]
    assert all(call["index"] == 0 for call in calls)
    call = calls[0]
    assert call["type"] == "function" and call["id"] and call["function"]["name"] == "lookup"
    args = "".join(c["function"]["arguments"] for c in calls)
    assert json.loads(args) == {"city": "Paris"}
    assert chunks[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert [c["usage"]["completion_tokens"] for c in chunks[:-2]] == [1, 2, 3]
    prompt = b"lookup:low\nsystem:Guide!\nuser:Where?!\n"
    assert chunks[-1]["usage"] == {
        "prompt_tokens": len(prompt),
        "completion_tokens": 3,
        "prompt_tokens_details": {"cached_tokens": 0},
    }

    messages += [
        {
            "role": "assistant",
            "content": None,
            "reasoning_content": deltas[0]["reasoning_content"],
            "tool_calls": [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"city":"Lyon"}' if edited else args,
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": call["id"], "content": "France"},
    ]
    chunks = stream(port, messages, max_completion_tokens=1)
    assert chunks[-2]["choices"][0]["finish_reason"] == "length"
    start, prefilled = model.prefills[-1]
    if edited:  # Never replace a client's edit by the previous, actually generated reply.
        assert (
            start == 0 and bytes(prefilled) == prompt + b"assistant:lookup(Lyon)!\ntool:France!\n"
        )
    else:  # Keep the generated (not re-rendered) tokens, then prefill the entire turn ending.
        assert start == len(prompt) + 3 and bytes(prefilled) == b"!\ntool:France!\n"
    assert chunks[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": start}


@pytest.mark.parametrize("stop", [999, ord("?")], ids=["no-stop", "stop-in-earlier-turn"])
def test_rendered_reply_without_stop_finishes_and_rerenders_the_next_turn(stop):
    chat = ScriptedChat([256])
    chat.model.tokenizer.pieces = ("<|message_model|><|content_text|>Hi<|end_message|>",)
    chat.model.stops = {stop}  # not the token at the end of the assistant's rendered turn
    messages = [{"role": "user", "content": "Ready?"}]
    with listening(InklingServer(chat)) as port:
        chunks = stream(port, messages)
        assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
        messages += [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Go"}]
        chunks = stream(port, messages)
    assert chunks[-1]["usage"]["prompt_tokens_details"]["cached_tokens"] == 0


def test_full_context_is_rejected_before_streaming(endpoint):
    port, model = endpoint
    with request(port, [{"role": "user", "content": "x" * model.max_len}]) as response:
        assert response.status == 400 and "max_len" in response.reason
        assert not model.prefills


def test_qwen_literal_tag_prefix_at_end_of_stream():
    chat = ScriptedChat()
    tags = ("<think>", "</think>", "<tool_call>", "</tool_call>")  # Qwen4's control tokens
    chat.model.tokenizer.pieces = ("The sign", " is ", "<", *tags)
    with listening(Qwen4Server(chat)) as port:
        chunks = stream(port, [{"role": "user", "content": "Which sign?"}])
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks[:-2]) == "The sign is <"
    assert chunks[-2]["choices"][0]["finish_reason"] == "stop"
