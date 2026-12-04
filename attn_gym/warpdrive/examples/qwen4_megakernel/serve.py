"""Qwen4-35B-A3B behind a minimal OpenAI-compatible ``/v1/chat/completions`` endpoint, so a
coding agent such as pi (``pi/run.sh``) can drive the megakernel decode. A demo for one user.

    attn_gym/warpdrive/examples/qwen4_megakernel/pi/run.sh  # starts this server, then pi
    python -m attn_gym.warpdrive.examples.qwen4_megakernel.serve  # the server alone

One conversation's caches stay on the GPU (``megakernel.chat.Chat``): a request extending the
cached tokens prefills only the new ones, so each turn of an agent's tool loop prefills just the
tool result (``megakernel.serve``). Prompts come from the checkpoint's chat template
(``tokenizer-compat/chat_template.jinja``), replies are read as its ``response_template``
(``tokenizer_config.json``) describes them::

    reasoning</think>content<tool_call>
    <function=NAME>
    <parameter=KEY>
    VALUE
    </parameter>
    </function>
    </tool_call>

The prompt opens ``<think>`` (and closes it when thinking is off); calls repeat. Thinking streams
as ``reasoning_content``, text as ``content``, and each call past the thinking as one
``tool_calls`` entry once it is whole.

The template tokenizes message text as it tokenizes its own tags, so a message quoting
``<tool_call>`` or ``<|im_end|>`` reaches the model as those control tokens (the checkpoint's
tiktoken encoder would keep them text).
"""

import json
import re
import uuid
from collections.abc import Iterator

import typer

from attn_gym.warpdrive.examples.megakernel import serve
from attn_gym.warpdrive.examples.megakernel.chat import ChatOptions
from attn_gym.warpdrive.examples.qwen4_megakernel import chat as qwen4_chat

MODEL = "Qwen/Qwen4-35B-A3B"
# OpenAI's reasoning efforts that the template (off, low, high, xhigh) does not name.
EFFORTS = {"none": "off", "minimal": "low", "medium": "high"}

# Only these four tags are control tokens. Inside a call the function and parameter markup
# is ordinary text; a value ends at the first line that is </parameter>.
THINK, END_THINK, CALL, END_CALL = "<think>", "</think>", "<tool_call>", "</tool_call>"
FUNCTION = re.compile(r"\s*<function=([^\n]*?)>")
PARAMETER = re.compile(r"\s*<parameter=([^\n]*?)>\r?\n((?s:.*?))\r?\n</parameter>")
END_FUNCTION = re.compile(r"\s*</function>\s*")


def is_text(schema: dict | None) -> bool:
    """Whether a parameter's value is the text the model wrote: the template writes strings
    bare and other values as JSON, so only the tool's schema tells ``"10"`` from ``10``.
    Parameters the schema gives no type stay text."""
    return schema is None or schema.get("type", "string") == "string"


def typed(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text  # the tool's validation reports it to the model


class ReplyParser(serve.StreamingReply):
    """Only control tokens delimit reasoning and calls. A call waits for its closing token;
    ``finish`` sends an incomplete call as text, so it is never run."""

    def __init__(self, tokenizer, thinking: bool, tools: list[dict]):
        self.tokenizer = tokenizer
        self.tags = {
            tokenizer.convert_tokens_to_ids(t): t for t in (THINK, END_THINK, CALL, END_CALL)
        }
        unknown = getattr(tokenizer, "unk_token_id", None)
        if len(self.tags) != 4 or not all(isinstance(i, int) and i != unknown for i in self.tags):
            raise ValueError("the tokenizer needs one control token for each reply tag")
        self.thinking = thinking  # the prompt left <think> open
        functions = [tool.get("function", tool) for tool in tools]
        self.parameters = {  # function name -> its parameters' schemas
            f["name"]: (f.get("parameters") or {}).get("properties", {}) for f in functions
        }
        self.message = {"role": "assistant", "content": None}
        self.tokens: list[int] = []

    def deltas(self, tokens: list[int]) -> list[dict]:
        self.tokens = tokens
        return self.parse(final=False)

    def finish(self) -> list[dict]:
        return self.parse(final=True)

    def spans(self, final: bool) -> Iterator[tuple[str, str | None]]:
        """Decoded text spans paired with the control token (if any) that follows each."""
        start = 0
        for i, token in enumerate(self.tokens):
            if tag := self.tags.get(token):
                yield self.tokenizer.decode(self.tokens[start:i], skip_special_tokens=False), tag
                start = i + 1
        tail = self.tokenizer.decode(self.tokens[start:], skip_special_tokens=False)
        # A multi-byte character split across tokens decodes as U+FFFD until complete.
        yield tail if final else tail.rstrip("\ufffd"), None

    def parse(self, final: bool) -> list[dict]:
        texts = {"reasoning_content": "", "content": ""}
        calls = []
        part = "reasoning_content" if self.thinking else "content"
        call_body = None
        for text, tag in self.spans(final):
            if call_body is not None:
                call_body += text
                if tag == END_CALL and (call := self.call(call_body)):
                    calls.append(call)
                    call_body = None
                elif tag:  # a tag quoted in a parameter value
                    call_body += tag
                continue
            texts[part] += text
            if tag == THINK:
                part = "reasoning_content"
            elif tag == END_THINK:
                part = "content"
            elif tag == CALL and part == "content":
                call_body = ""
            elif tag:  # e.g. a call quoted in the reasoning
                texts[part] += tag
        if final and call_body is not None:
            texts[part] += CALL + call_body
        deltas = [delta for key, value in texts.items() if (delta := self.text_delta(key, value))]
        sent = self.message.get("tool_calls", [])
        for index in range(len(sent), len(calls)):
            name, arguments = calls[index]
            call = {
                "id": f"call_{uuid.uuid4().hex[:24]}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments)},
            }
            self.message.setdefault("tool_calls", []).append(call)
            deltas.append({"tool_calls": [{"index": index, **call}]})
        return deltas

    def text_delta(self, key: str, text: str) -> dict | None:
        """The new end of a part's text. Whitespace alone (the newlines around a call or after
        ``</think>``) is no part: it waits for text to lead."""
        sent = self.message.get(key) or ""
        if len(text) == len(sent) or not text.strip():
            return None
        self.message[key] = text
        return {key: text[len(sent) :]}

    def call(self, text: str) -> tuple[str, dict] | None:
        """Read the body between call tokens, with arguments in the types the tool declares."""
        function = FUNCTION.match(text)
        if function is None:
            return None
        schemas = self.parameters.get(function[1], {})
        arguments, pos = {}, function.end()
        while parameter := PARAMETER.match(text, pos):
            key, value = parameter.groups()
            arguments[key] = value if is_text(schemas.get(key)) else typed(value)
            pos = parameter.end()
        return (function[1], arguments) if END_FUNCTION.fullmatch(text, pos) else None


class Qwen4Server(serve.Server):
    def effort(self, body: dict) -> str:
        """The template's reasoning effort for a request; one naming none gets the server's
        ``--thinking`` setting."""
        default = "high" if self.chat.model.thinking else "off"
        effort = body.get("reasoning_effort") or default
        return EFFORTS.get(effort, effort)

    def render(self, body: dict, messages: list[dict], *, generation_prompt: bool) -> list[int]:
        return self.tokenizer.apply_chat_template(
            messages,
            tools=body.get("tools") or None,
            tokenize=True,
            return_dict=False,
            add_generation_prompt=generation_prompt,
            reasoning_effort=self.effort(body),
        )

    def parser(self, body: dict) -> ReplyParser:
        return ReplyParser(self.tokenizer, self.effort(body) != "off", body.get("tools") or [])


def main(
    model: str = MODEL,
    backend: str = qwen4_chat.DEFAULT_BACKEND,
    max_len: int = 524288,  # pi/models.json's contextWindow
    port: int = 8766,
    thinking: bool = False,  # for requests that name no reasoning effort
):
    options = ChatOptions(backend=backend, max_len=max_len, thinking=thinking)
    serve.serve(qwen4_chat, Qwen4Server, model, options, port)


if __name__ == "__main__":
    typer.run(main)
