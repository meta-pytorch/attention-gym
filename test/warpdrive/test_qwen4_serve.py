"""Qwen4's served replies on streamed chunk boundaries, and its prompts through the checkpoint's
chat template (skipped without the tokenizer in the Hub cache)."""

import inspect
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_megakernel_serve import ScriptedChat, listening, stream

from attn_gym.warpdrive.examples.megakernel.serve import template_messages
from attn_gym.warpdrive.examples.qwen4_megakernel import ref, serve
from attn_gym.warpdrive.examples.qwen4_megakernel.serve import Qwen4Server, ReplyParser


def tool(name: str, **parameters: str) -> dict:
    properties = {key: {"type": kind} for key, kind in parameters.items()}
    return {
        "type": "function",
        "function": {"name": name, "parameters": {"type": "object", "properties": properties}},
    }


TOOLS = [
    tool("read", path="string", limit="number"),
    tool("write", path="string", content="string"),
    tool("edit", path="string", edits="array", dry_run="boolean"),
]


def call_text(name: str, **parameters: str) -> str:
    """A call as the chat template writes it."""
    written = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in parameters.items())
    return f"<tool_call>\n<function={name}>\n{written}</function>\n</tool_call>"


class CharacterTokenizer:
    """Checkpoint-free stream: a tag is one token, ordinary text arrives character by character."""

    tags = ("<think>", "</think>", "<tool_call>", "</tool_call>")

    def convert_tokens_to_ids(self, tag):
        return -1 - self.tags.index(tag)

    def encode(self, text):
        pieces = re.findall("|".join(self.tags) + "|.", text, flags=re.DOTALL)
        return [ord(p) if len(p) == 1 else self.convert_tokens_to_ids(p) for p in pieces]

    def decode(self, ids, *, skip_special_tokens):
        assert not skip_special_tokens
        return "".join(chr(t) if t >= 0 else self.tags[-1 - t] for t in ids)


def streamed(text: str, size: int, thinking: bool = False) -> dict:
    """The message a client assembles from a reply arriving ``size`` tokens at a time."""
    tokenizer = CharacterTokenizer()
    tokens = tokenizer.encode(text)
    parser = ReplyParser(tokenizer, thinking, TOOLS)
    deltas = [d for end in range(size, len(tokens), size) for d in parser.deltas(tokens[:end])]
    deltas += parser.deltas(tokens) + parser.finish()
    message = {"reasoning_content": "", "content": "", "tool_calls": []}
    for delta in deltas:
        for key, value in delta.items():
            message[key] += value
    for index, call in enumerate(message["tool_calls"]):
        assert call["index"] == index and call["type"] == "function" and call["id"]
    assert len({call["id"] for call in message["tool_calls"]}) == len(message["tool_calls"])
    # The parser's own message, which the server renders into the next prompt, says the same.
    assert (parser.message.get("reasoning_content") or "") == message["reasoning_content"]
    assert (parser.message["content"] or "") == message["content"]
    assert [c["id"] for c in parser.message.get("tool_calls", [])] == [
        c["id"] for c in message["tool_calls"]
    ]
    message["tool_calls"] = [
        (c["function"]["name"], json.loads(c["function"]["arguments"]))
        for c in message["tool_calls"]
    ]
    return message


WHY_ANSWER = {"reasoning_content": "why", "content": "answer"}
QUOTED = "<tool_call>\n<function=x>\n</function>\n</tool_call>\n  </think> a </parameter> <"
REPLIES = {
    "answer": (False, "Hello\n  world", {"content": "Hello\n  world"}),
    "final-decoded-character": (False, "text: \ufffd", {"content": "text: \ufffd"}),
    "thinking": (
        True,
        "\nwhy\n</think>\n\nanswer\n",
        {"reasoning_content": "\nwhy\n", "content": "\n\nanswer\n"},
    ),
    "still-thinking": (True, "so far", {"reasoning_content": "so far"}),
    # The model's own <think>, whether or not the prompt opened one.
    "own-think-tag": (False, "<think>why</think>answer", WHY_ANSWER),
    "repeated-think-tag": (True, "<think>why</think>answer", WHY_ANSWER),
    "literal-tag-starts": (False, "a < b, </t and <tool", {"content": "a < b, </t and <tool"}),
    "one-call": (
        True,
        "check</think>\n\n" + call_text("read", path="a.py", limit="10"),
        {"reasoning_content": "check", "tool_calls": [("read", {"path": "a.py", "limit": 10})]},
    ),
    "calls-after-text": (
        False,
        "Both.\n\n"
        + call_text("read", path="a.py")
        + "\n"
        + call_text("edit", path="10", edits='[{"old": "a", "new": "b"}]', dry_run="true")
        + "\n"
        + call_text("read"),
        {
            "content": "Both.\n\n\n\n",
            "tool_calls": [
                ("read", {"path": "a.py"}),
                # A string stays the text written, other types are read as JSON.
                ("edit", {"path": "10", "edits": [{"old": "a", "new": "b"}], "dry_run": True}),
                ("read", {}),
            ],
        },
    ),
    # A call the reasoning quotes is not one to run.
    "call-quoted-in-thinking": (
        True,
        "maybe " + call_text("write", path="a.py") + "?</think>" + call_text("read", path="a.py"),
        {
            "reasoning_content": "maybe " + call_text("write", path="a.py") + "?",
            "tool_calls": [("read", {"path": "a.py"})],
        },
    ),
    "value-quoting-tags": (
        False,
        call_text("write", path="t.py", content=QUOTED),
        {"tool_calls": [("write", {"path": "t.py", "content": QUOTED})]},
    ),
    "value-lines": (
        False,
        call_text("write", content="  indented\n\nlast\n", path=""),
        {"tool_calls": [("write", {"content": "  indented\n\nlast\n", "path": ""})]},
    ),
    "crlf": (
        False,
        call_text("write", content="a\nb", path="x").replace("\n", "\r\n"),
        {"tool_calls": [("write", {"content": "a\r\nb", "path": "x"})]},
    ),
    "undeclared": (
        False,
        call_text("read", limit="ten", offset="5") + call_text("search", count="5"),
        {
            "tool_calls": [
                ("read", {"limit": "ten", "offset": "5"}),
                ("search", {"count": "5"}),
            ]
        },
    ),
    # Not a whole call when the reply ends: text, so that nothing runs on half a command.
    "cut-call": (
        False,
        "ok<tool_call>\n<function=write>\n<parameter=content>\nrm -rf build",
        {"content": "ok<tool_call>\n<function=write>\n<parameter=content>\nrm -rf build"},
    ),
    "malformed-call": (
        False,
        '<tool_call>{"name": "read"}</tool_call>' + call_text("read"),
        {"content": '<tool_call>{"name": "read"}</tool_call>' + call_text("read")},
    ),
}


@pytest.mark.parametrize("name", REPLIES)
def test_streamed_reply_is_the_same_at_every_chunk_boundary(name):
    thinking, text, expected = REPLIES[name]
    expected = {"reasoning_content": "", "content": "", "tool_calls": [], **expected}
    for size in (1, 2, 3, 7, len(text)):
        assert streamed(text, size, thinking) == expected, f"{size} tokens at a time"


def test_text_streams_immediately_but_an_open_call_waits_for_its_end():
    tokenizer = CharacterTokenizer()
    parser = ReplyParser(tokenizer, True, TOOLS)
    prefix = "why</think>\n\nx <"
    assert parser.deltas(tokenizer.encode("why")) == [{"reasoning_content": "why"}]
    assert parser.deltas(tokenizer.encode("why</think>\n\n")) == []  # no text yet
    assert parser.deltas(tokenizer.encode(prefix)) == [{"content": "\n\nx <"}]
    incomplete = "<tool_call>\n<function=read>\n</function>"
    assert parser.deltas(tokenizer.encode(prefix + incomplete)) == []
    assert parser.finish() == [{"content": incomplete}]
    assert "tool_calls" not in parser.message


def test_call_arrives_once_whole():
    tokenizer = CharacterTokenizer()
    parser = ReplyParser(tokenizer, False, TOOLS)
    tokens = tokenizer.encode(call_text("read", path="a.py", limit="10"))
    assert parser.deltas(tokens[:-1]) == []
    [delta] = parser.deltas(tokens)
    [call] = delta["tool_calls"]
    assert call["function"] == {"name": "read", "arguments": '{"path": "a.py", "limit": 10}'}
    assert parser.deltas(tokens + tokenizer.encode("\n")) == [] and parser.finish() == []
    assert parser.message == {
        "role": "assistant",
        "content": None,
        "tool_calls": [{k: v for k, v in call.items() if k != "index"}],
    }


def test_pi_config_matches_the_server_defaults():
    defaults = {k: p.default for k, p in inspect.signature(serve.main).parameters.items()}
    assert defaults["backend"] == "megakernel"
    config = json.loads((Path(serve.__file__).parent / "pi" / "models.json").read_text())
    provider = config["providers"]["qwen4"]
    assert provider["baseUrl"] == f"http://127.0.0.1:{defaults['port']}/v1"
    [model] = provider["models"]
    assert model["contextWindow"] == defaults["max_len"]
    # Every level pi can send is one the template takes, as sent or through EFFORTS.
    sent = set(model["thinkingLevelMap"].values())
    assert {serve.EFFORTS.get(e, e) for e in sent} <= {"off", "low", "high", "xhigh"}


@pytest.fixture(scope="module")
def tokenizer():
    hub = pytest.importorskip("huggingface_hub")
    transformers = pytest.importorskip("transformers")
    config = hub.try_to_load_from_cache(serve.MODEL, "tokenizer-compat/tokenizer_config.json")
    if not isinstance(config, str):
        pytest.skip(f"needs {serve.MODEL}'s tokenizer in the Hub cache")
    return transformers.AutoTokenizer.from_pretrained(Path(config).parent)


def server(tokenizer, thinking: bool = False) -> Qwen4Server:
    model = SimpleNamespace(
        tokenizer=tokenizer, thinking=thinking, stops=ref.stop_tokens(tokenizer)
    )
    return Qwen4Server(SimpleNamespace(model=model))


def decode(tokenizer, ids: list[int]) -> str:
    return tokenizer.decode(ids, skip_special_tokens=False)


MESSAGES = [
    {"role": "developer", "content": "You are pi."},
    {"role": "user", "content": "What is in a.py?"},
]


@pytest.mark.parametrize(
    ("thinking", "requested", "effort"),
    [
        (False, None, "off"),
        (True, None, "high"),
        (True, "none", "off"),
        (True, "off", "off"),
        (False, "minimal", "low"),
        (False, "low", "low"),
        (False, "medium", "high"),
        (False, "high", "high"),
        (False, "xhigh", "xhigh"),
    ],
)
def test_prompt_states_tools_and_reasoning_effort(tokenizer, thinking, requested, effort):
    qwen4 = server(tokenizer, thinking)
    body = {"messages": MESSAGES, "tools": TOOLS, "reasoning_effort": requested}
    prompt = decode(tokenizer, qwen4.prompt_ids(body))
    system, *turns = prompt.split("<|im_end|>\n")
    assert system.startswith(
        f"<|im_start|>system\nReasoning effort is set to {effort}.\n\n# Tools"
    )
    assert all(json.dumps(t) in system for t in TOOLS)
    opening = "<think></think>" if effort == "off" else "<think>"
    assert turns == [
        "<|im_start|>system\nYou are pi.",
        "<|im_start|>user\nWhat is in a.py?",
        f"<|im_start|>assistant\n{opening}",
    ]
    # The parser starts where the prompt left the reply.
    [delta] = qwen4.parser(body).deltas(tokenizer.encode("so", add_special_tokens=False))
    assert delta == ({"content": "so"} if effort == "off" else {"reasoning_content": "so"})


def test_only_special_token_ids_delimit_a_streamed_reply(tokenizer):
    think = "<think>why</think>"
    call = call_text("read", path="a.py")
    text = think + call

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    def literal(s):
        # A single character cannot encode a multi-character special token.
        return [t for char in s for t in encode(char)]

    special = encode(text)
    # Even a genuine opening token does not make a literal closing tag finish a call.
    mixed = encode(text.removesuffix("</tool_call>")) + literal("</tool_call>")
    expected_call = {"name": "read", "arguments": '{"path": "a.py"}'}
    for tokens, content, reasoning, calls in (
        (special, "", "why", [expected_call]),
        (literal(text), text, "", []),
        (mixed, call, "why", []),
    ):
        assert decode(tokenizer, tokens) == text
        chat = ScriptedChat(tokens)
        chat.model.tokenizer, chat.model.stops = tokenizer, ref.stop_tokens(tokenizer)
        with listening(Qwen4Server(chat)) as port:
            chunks = stream(port, MESSAGES, tools=TOOLS)
        deltas = [c["choices"][0]["delta"] for c in chunks[:-2]]
        assert "".join(d.get("content", "") for d in deltas) == content
        assert "".join(d.get("reasoning_content", "") for d in deltas) == reasoning
        assert [c["function"] for d in deltas for c in d.get("tool_calls", [])] == calls


def test_prompt_without_tools_lists_none(tokenizer):
    prompt = decode(tokenizer, server(tokenizer).prompt_ids({"messages": MESSAGES, "tools": []}))
    assert prompt.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n")


@pytest.mark.parametrize("effort", ["high", "off"])
def test_tool_loop_turn_keeps_generated_tokens_and_round_trips(tokenizer, effort):
    qwen4 = server(tokenizer)
    body = {"messages": MESSAGES, "tools": TOOLS, "reasoning_effort": effort}
    ids = qwen4.prompt_ids(body)
    # As the model writes a reply: not as the template renders it back (trimmed).
    reply = "\n\nI will look.\n\n" + call_text("read", path="a.py", limit="10")
    reply += "\n" + call_text("write", path="b.py", content="x = 1\n\nprint(x)\n")
    if effort != "off":
        reply = "\nRead it first.\n</think>" + reply
    tokens = tokenizer(reply, add_special_tokens=False).input_ids
    parser = qwen4.parser(body)
    deltas = [d for end in range(1, len(tokens) + 1) for d in parser.deltas(tokens[:end])]
    deltas += parser.finish()
    message = parser.message
    assert "".join(d.get("content", "") for d in deltas) == message["content"]
    assert message["content"] == "\n\nI will look.\n\n\n"
    assert message.get("reasoning_content") == (None if effort == "off" else "\nRead it first.\n")
    calls = [(c["function"]["name"], c["function"]["arguments"]) for c in message["tool_calls"]]
    assert calls == [
        ("read", '{"path": "a.py", "limit": 10}'),
        ("write", '{"path": "b.py", "content": "x = 1\\n\\nprint(x)\\n"}'),
    ]

    qwen4.remember(body, ids, tokens, message)
    # The client sends the reply back with its arguments serialized its own way, then the
    # results, here in the other order than the calls.
    echoed = json.loads(json.dumps(message))
    for call in echoed["tool_calls"]:
        arguments = json.loads(call["function"]["arguments"])
        call["function"]["arguments"] = json.dumps(arguments, separators=(",", ":"))
    first, second = (call["id"] for call in echoed["tool_calls"])
    turn = [
        echoed,
        {"role": "tool", "tool_call_id": second, "content": "written"},
        {"role": "tool", "tool_call_id": first, "content": "print(1)"},
    ]
    body = {**body, "messages": [*MESSAGES, *turn]}
    opening = "<think></think>" if effort == "off" else "<think>"
    results = (
        "<|im_end|>\n<|im_start|>tool\nprint(1)\n<|im_end|>\n"
        "<|im_start|>tool\nwritten\n<|im_end|>\n"
        f"<|im_start|>assistant\n{opening}"
    )
    prompt = qwen4.prompt_ids(body)
    assert prompt[: len(ids) + len(tokens)] == ids + tokens  # prefilled and generated: cached
    suffix = prompt[len(ids) + len(tokens) :]
    assert decode(tokenizer, suffix) == results

    # The template writes the reply back in the form the parser reads.
    rendered = qwen4.render(body, template_messages(body["messages"]), generation_prompt=True)
    assert rendered != prompt and rendered[: len(ids)] == ids
    written = rendered[len(ids) : -len(suffix)]
    parser = qwen4.parser(body)
    parser.deltas(written)
    assert parser.finish() == []
    reread = parser.message
    for key in ("content", "reasoning_content"):
        assert (reread.get(key) or "").strip() == (message.get(key) or "").strip()
    assert [c["function"] for c in reread["tool_calls"]] == [
        c["function"] for c in message["tool_calls"]
    ]

    # An edited history is rendered as sent.
    echoed["tool_calls"][0]["function"]["arguments"] = '{"path":"c.py"}'
    assert "c.py" in decode(tokenizer, qwen4.prompt_ids(body))
