"""Tests for converting between oumi messages and LiteLLM's chat message format.

The fixtures in ``testdata/litellm_replies.json`` are real LiteLLM 1.112.0 reply
messages recorded from live calls, with the provider-bound request parts LiteLLM
sent when that reply was replayed:

- ``anthropic_*``: Opus 5.5 signed thinking with empty text, text and 4 tool calls;
  Opus 5.5 summarized thinking, text and 2 tool calls; Haiku 4.5 redacted thinking
  and 2 tool calls. Key inventory: ``thinking_blocks``, ``reasoning_content``,
  ``provider_specific_fields.{thinking_blocks, citations}``, and ``caller`` and
  ``index`` on each tool call.
- ``openai_responses``: gpt-5.4-mini through LiteLLM's Responses bridge: a
  ``commentary`` message and 2 function calls. ``reasoning_items`` with
  ``encrypted_content``, ``provider_specific_fields.{phase,
  openai_responses_replay}``.
- ``gemini_3`` and ``gemini_4``: 2 parallel calls, then an answer. The first call's
  signature is in its id (``__thought__``) and in its
  ``provider_specific_fields.thought_signature``; the answer's signature is in
  ``provider_specific_fields.thought_signatures``; thought summaries are in
  ``thinking_blocks`` and ``reasoning_content``.
- ``openrouter_claude`` and ``openrouter_openai``: ``provider_specific_fields.
  {reasoning_details, reasoning}`` and ``refusal``.
- ``together_kimi``: ``reasoning_content`` only.
"""

import copy
import json
import os
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from typing import Any, Final

import pytest
from packaging import version

from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    ProviderPayload,
    Role,
    Type,
)
from oumi.core.types.tool_call import FunctionCall, ToolCall
from oumi.utils.conversation_utils import create_list_of_message_json_dicts
from oumi.utils.litellm_message_utils import (
    conversation_to_litellm_messages,
    litellm_reply_to_message,
)
from tests import get_testdata_dir

# Replies and request bodies recorded from real providers.
_FIXTURES: Final[dict[str, Any]] = json.loads(
    (get_testdata_dir() / "litellm_replies.json").read_text()
)
# Names of the recorded replies in _FIXTURES that the tests run over.
_PROVIDER_CASES: Final = [
    "anthropic_empty_thinking",
    "anthropic_redacted_thinking",
    "anthropic_summarized_thinking",
    "openai_responses",
    "gemini_3",
    "gemini_4",
    "openrouter_claude",
    "openrouter_openai",
]


def _replies(case: str) -> list[dict[str, Any]]:
    """Returns the recorded replies of a case."""
    fixture = _FIXTURES[case]
    return fixture.get("replies") or [fixture["reply"]]


def _conversation(case: str) -> Conversation:
    """A user question, then each recorded reply followed by its tool results."""
    model = _FIXTURES[case]["model"]
    messages = [Message(role=Role.USER, content="What is the weather in Paris?")]
    for reply in _replies(case):
        message = litellm_reply_to_message(reply, model=model)
        messages.append(message)
        messages.extend(
            Message(role=Role.TOOL, tool_call_id=tool_call.id, content="14 C")
            for tool_call in message.tool_calls or []
        )
        if not message.tool_calls:
            messages.append(Message(role=Role.USER, content="And in Tokyo?"))
    return Conversation(messages=messages)


def _assistant_dicts(message_dicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the assistant messages of a request."""
    return [m for m in message_dicts if m["role"] == "assistant"]


# Reply to message.


@pytest.mark.parametrize("case", _PROVIDER_CASES)
def test_reply_keeps_chat_fields_exactly(case):
    for reply in _replies(case):
        message = litellm_reply_to_message(reply, model=_FIXTURES[case]["model"])

        assert message.role == Role.ASSISTANT
        assert message.content == (
            ""
            if reply["content"] is None and not reply["tool_calls"]
            else reply["content"]
        )
        assert message.reasoning_content == reply.get("reasoning_content")
        assert [
            (call.id, call.function.name, call.function.arguments)
            for call in message.tool_calls or []
        ] == [
            (call["id"], call["function"]["name"], call["function"]["arguments"])
            for call in reply["tool_calls"] or []
        ]


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_reply_is_kept_as_returned_in_the_payload(case):
    model = _FIXTURES[case]["model"]
    for reply in _replies(case):
        payload = litellm_reply_to_message(reply, model=model).provider_payload

        assert payload == ProviderPayload(model=model, data=reply)


def test_reply_keeps_gemini_signatures_byte_exact():
    call_reply, answer_reply = _replies("gemini_4")
    call_message = litellm_reply_to_message(call_reply, model="gemini/gemini-4-h")
    answer_message = litellm_reply_to_message(answer_reply, model="gemini/gemini-4-h")
    signed_id = call_reply["tool_calls"][0]["id"]

    assert call_message.tool_calls is not None
    assert "__thought__" in signed_id and len(signed_id) > 1000
    assert call_message.tool_calls[0].id == signed_id
    assert answer_message.provider_payload is not None
    assert answer_message.provider_payload.data == answer_reply


def test_reply_payload_does_not_share_the_reply():
    reply = copy.deepcopy(_replies("gemini_4")[0])
    message = litellm_reply_to_message(reply, model="gemini/gemini-4-hydrogen")

    reply["provider_specific_fields"]["thought_signatures"].clear()

    assert message.provider_payload is not None
    assert message.provider_payload.data == _replies("gemini_4")[0]


def test_reply_without_text_or_tool_calls_gets_empty_content():
    reply = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Thinking until the token limit",
        "provider_specific_fields": {"thought_signatures": ["c2ln"]},
    }

    message = litellm_reply_to_message(reply, model="gemini/gemini-4-hydrogen")

    assert message.content == ""
    assert message.provider_payload is not None
    assert message.provider_payload.data == reply


# Message to request.


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_request_is_create_list_of_message_json_dicts_without_extras(case):
    """To another provider, with no reasoning key, the request is oumi's plain
    chat serialization: nothing provider-specific is sent."""
    conversation = _conversation(case)

    assert conversation_to_litellm_messages(
        conversation, model="hosted_vllm/Qwen/Qwen3-8B"
    ) == create_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=False
    )


def test_request_for_messages_without_payload_is_unchanged():
    conversation = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="Be brief."),
            Message(role=Role.USER, content="Weather?"),
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1", function=FunctionCall(name="f", arguments="{}")
                    )
                ],
            ),
            Message(role=Role.TOOL, tool_call_id="call_1", content="14 C"),
            Message(role=Role.ASSISTANT, content="It is 14 C."),
        ]
    )

    assert conversation_to_litellm_messages(
        conversation, model="anthropic/claude-opus-5-5"
    ) == create_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=False
    )


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_request_to_the_same_provider_sends_the_reply_back_whole(case):
    """Every key LiteLLM returned goes back, ``null`` ones and the tool calls'
    ``index`` and ``caller`` included; only an empty ``tool_calls`` or
    ``reasoning_content`` is left out."""
    model = _FIXTURES[case]["model"]

    sent = _assistant_dicts(
        conversation_to_litellm_messages(
            _conversation(case), model=model, reasoning_key="reasoning_content"
        )
    )

    expected = []
    for reply in _replies(case):
        message = {
            key: value
            for key, value in reply.items()
            if key not in ("tool_calls", "reasoning_content") or value
        }
        if not reply["tool_calls"] and reply["content"] is None:
            message["content"] = ""
        expected.append(message)
    assert sent == expected


def test_request_to_the_same_provider_without_reasoning_key_sends_no_reasoning():
    """``reasoning_content`` is a chat field: the reasoning key, not the stored
    reply, decides whether it is sent."""
    sent = _assistant_dicts(
        conversation_to_litellm_messages(
            _conversation("gemini_4"), model="gemini/gemini-4-hydrogen"
        )
    )

    assert all("reasoning_content" not in message for message in sent)
    assert all("thinking_blocks" in message for message in sent)


def test_request_to_the_same_provider_does_not_share_the_stored_payload():
    conversation = _conversation("gemini_4")
    payload = conversation.messages[1].provider_payload
    assert payload is not None
    stored = copy.deepcopy(payload.data)

    sent = conversation_to_litellm_messages(conversation, model="gemini/gemini-4-x")
    sent[1]["provider_specific_fields"]["thought_signatures"].clear()
    sent[1]["tool_calls"][0]["provider_specific_fields"].clear()

    assert payload.data == stored


@pytest.mark.parametrize(
    "target",
    [
        "gemini/gemini-4-hydrogen",
        "openai/gpt-5.5",
        "openrouter/anthropic/claude-haiku-4.5",
        "vertex_ai/claude-opus-5-5",
    ],
)
def test_request_to_another_provider_sends_chat_fields_only(target):
    """The payload stays behind; the reasoning, a chat field, goes along."""
    conversation = _conversation("anthropic_summarized_thinking")

    sent = conversation_to_litellm_messages(
        conversation, model=target, reasoning_key="reasoning_content"
    )

    expected = create_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=False
    )
    for message, message_dict in zip(conversation.messages, expected):
        if message.reasoning_content:
            message_dict["reasoning_content"] = message.reasoning_content
    assert any("reasoning_content" in m for m in expected)
    assert sent == expected


def test_request_to_another_model_of_the_provider_restores_the_extras():
    """Anthropic and Gemini accept another model's blocks and drop what it cannot
    read, so the provider, not the model, decides."""
    sent = conversation_to_litellm_messages(
        _conversation("anthropic_empty_thinking"), model="anthropic/claude-sonnet-5"
    )

    assert (
        sent[1]["thinking_blocks"]
        == _FIXTURES["anthropic_empty_thinking"]["reply"]["thinking_blocks"]
    )


def test_request_to_another_openrouter_model_vendor_sends_chat_fields_only():
    """Kimi read Claude's reasoning details as its own reasoning."""
    conversation = _conversation("openrouter_claude")

    sent = conversation_to_litellm_messages(
        conversation, model="openrouter/moonshotai/kimi-k3"
    )

    assert sent == create_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=False
    )


@pytest.mark.parametrize(
    "edit",
    [
        {"content": "Edited text."},
        # The same text as a content item list is still a change of the message.
        {
            "content": [
                ContentItem(
                    type=Type.TEXT,
                    content=_FIXTURES["anthropic_empty_thinking"]["reply"]["content"],
                )
            ]
        },
        {"tool_calls": None, "content": "Tool call limit reached."},
    ],
)
def test_request_for_an_edited_message_sends_the_edit_with_the_reply(edit):
    """The message's chat fields win; the thinking blocks still go back, as their
    signatures cover only the thinking."""
    conversation = _conversation("anthropic_empty_thinking")
    reply = _FIXTURES["anthropic_empty_thinking"]["reply"]
    edited_message = conversation.messages[1].model_copy(update=edit)
    edited = Conversation(
        messages=[conversation.messages[0], edited_message, *conversation.messages[2:]]
    )

    sent = conversation_to_litellm_messages(edited, model="anthropic/claude-opus-5-5")

    chat_message = create_list_of_message_json_dicts(
        [edited_message], group_adjacent_same_role_turns=False
    )[0]
    expected = dict(chat_message)
    if edited_message.tool_calls:
        # The unchanged tool calls keep LiteLLM's ``index`` and ``caller``.
        expected["tool_calls"] = reply["tool_calls"]
    assert {key: sent[1][key] for key in chat_message} == expected
    assert ("tool_calls" in sent[1]) == bool(edited_message.tool_calls)
    assert sent[1]["thinking_blocks"] == reply["thinking_blocks"]


def test_request_keeps_a_tool_call_s_stored_keys_only_while_its_id_is_unchanged():
    conversation = _conversation("gemini_3")
    reply = _replies("gemini_3")[0]
    message = conversation.messages[1]
    assert message.tool_calls is not None
    renamed = message.tool_calls[0].model_copy(update={"id": "call_renamed"})
    edited = message.model_copy(
        update={"tool_calls": [renamed, *message.tool_calls[1:]]}
    )

    sent = conversation_to_litellm_messages([edited], model="gemini/gemini-3.5-flash")

    chat_tool_calls = create_list_of_message_json_dicts(
        [edited], group_adjacent_same_role_turns=False
    )[0]["tool_calls"]
    assert sent[0]["tool_calls"] == [chat_tool_calls[0], *reply["tool_calls"][1:]]
    assert sent[0]["provider_specific_fields"] == reply["provider_specific_fields"]


def test_request_sends_reasoning_whichever_provider_wrote_it():
    no_payload = litellm_reply_to_message(
        _FIXTURES["together_kimi"]["reply"], model="together_ai/moonshotai/Kimi-K3"
    )
    vllm_reply = {
        "role": "assistant",
        "content": "Paris.",
        "reasoning_content": "vLLM reasoning.",
        "provider_specific_fields": {"reasoning": "vLLM reasoning."},
    }
    same_provider = litellm_reply_to_message(vllm_reply, model="hosted_vllm/qwen3")
    other_provider = litellm_reply_to_message(
        _FIXTURES["anthropic_summarized_thinking"]["reply"],
        model="anthropic/claude-opus-5-5",
    )
    messages = [no_payload, same_provider, other_provider]

    with_key = conversation_to_litellm_messages(
        messages, model="hosted_vllm/qwen3", reasoning_key="reasoning"
    )
    without_key = conversation_to_litellm_messages(messages, model="hosted_vllm/qwen3")

    assert [m.get("reasoning") for m in with_key] == [
        no_payload.reasoning_content,
        "vLLM reasoning.",
        other_provider.reasoning_content,
    ]
    assert other_provider.reasoning_content
    assert all("reasoning" not in m for m in without_key)
    assert all("reasoning_content" not in m for m in [*with_key, *without_key])


def test_request_accepts_a_conversation_or_its_messages():
    conversation = _conversation("gemini_4")

    assert conversation_to_litellm_messages(
        conversation, model="gemini/gemini-4-hydrogen"
    ) == conversation_to_litellm_messages(
        conversation.messages, model="gemini/gemini-4-hydrogen"
    )


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_request_is_the_same_after_a_serialization_round_trip(case):
    conversation = _conversation(case)
    model = _FIXTURES[case]["model"]

    restored = Conversation.from_json(conversation.to_json())

    assert restored == conversation
    assert conversation_to_litellm_messages(
        restored, model=model, reasoning_key="reasoning_content"
    ) == conversation_to_litellm_messages(
        conversation, model=model, reasoning_key="reasoning_content"
    )


# LiteLLM's own request transformation, offline: a local server stands in for each
# provider and records the body LiteLLM sends it.


def _litellm_version() -> version.Version | None:
    """Returns the installed LiteLLM version, or None if it is not installed."""
    try:
        return version.parse(metadata.version("litellm"))
    except metadata.PackageNotFoundError:
        return None


# The recorded replies and request bodies are from LiteLLM 1.105.1 to 1.112.0.
_MIN_LITELLM_VERSION: Final = version.parse("1.105.1")
# Installed LiteLLM version, compared with the recorded one.
_LITELLM_VERSION: Final = _litellm_version()
# Skips a test when the installed LiteLLM is older than the recorded one.
requires_litellm = pytest.mark.skipif(
    _LITELLM_VERSION is None or _LITELLM_VERSION < _MIN_LITELLM_VERSION,
    reason=f"Needs litellm>={_MIN_LITELLM_VERSION}.",
)

# Minimal Anthropic Messages API response served to LiteLLM.
_ANTHROPIC_RESPONSE: Final = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "claude",
    "content": [{"type": "text", "text": "ok"}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 1, "output_tokens": 1},
}
# Minimal Gemini generateContent response served to LiteLLM.
_GEMINI_RESPONSE: Final = {
    "candidates": [
        {
            "content": {"role": "model", "parts": [{"text": "ok"}]},
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {
        "promptTokenCount": 1,
        "candidatesTokenCount": 1,
        "totalTokenCount": 2,
    },
}
# Minimal OpenAI Responses API response served to LiteLLM.
_RESPONSES_RESPONSE: Final = {
    "id": "resp_1",
    "object": "response",
    "created_at": 1,
    "status": "completed",
    "model": "gpt",
    "output": [
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": "ok", "annotations": []}],
        }
    ],
    "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
    "parallel_tool_calls": True,
    "tool_choice": "auto",
    "tools": [],
}
# Minimal OpenAI-style chat completion served to LiteLLM.
_CHAT_COMPLETION_RESPONSE: Final = {
    "id": "chatcmpl-1",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "stop",
            "message": {"role": "assistant", "content": "ok"},
        }
    ],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}
# URL path prefix each provider's API serves under, by LiteLLM provider name.
_API_BASE_PATHS: Final = {
    "anthropic": "",
    "gemini": "/v1beta",
    "openai": "/v1",
    "openrouter": "/api/v1",
    "together_ai": "/v1",
}
# Tool definitions sent with the requests.
_TOOLS: Final = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": "Looks up a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }
    for name in ("get_weather", "get_population", "get_city_photo")
]
# LiteLLM's placeholder for a Gemini 3+ function call without a signature.
_PLACEHOLDER_SIGNATURE: Final = "c2tpcF90aG91Z2h0X3NpZ25hdHVyZV92YWxpZGF0b3I="


class _ProviderStub:
    """Records request bodies and answers each as the provider would."""

    def __init__(self) -> None:
        """Starts with no recorded requests."""
        self.requests: list[tuple[str, dict[str, Any]]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                """Silences the per-request log line."""
                pass

            def do_POST(self) -> None:
                """Records the request body and replies as the provider would."""
                body = json.loads(self.rfile.read(int(self.headers["content-length"])))
                path = self.path.split("?")[0]
                stub.requests.append((path, body))
                if path.endswith("/messages"):
                    response = _ANTHROPIC_RESPONSE
                elif path.endswith(":generateContent"):
                    response = _GEMINI_RESPONSE
                elif path.endswith("/responses"):
                    response = _RESPONSES_RESPONSE
                else:
                    response = _CHAT_COMPLETION_RESPONSE
                data = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def send(
        self, model: str, messages: list[dict[str, Any]]
    ) -> tuple[str, dict[str, Any]]:
        """Sends a chat completion through LiteLLM; returns the recorded request."""
        import litellm  # pyright: ignore[reportMissingImports]

        host, port = self.server.server_address[:2]
        litellm.completion(
            model=model,
            messages=messages,
            tools=_TOOLS,
            api_base=f"http://{host}:{port}{_API_BASE_PATHS[model.split('/')[0]]}",
            api_key="test-key",
            # Routes OpenAI's tool requests to the Responses API, as the probes did.
            reasoning_effort="medium" if model.startswith("openai/") else None,
        )
        return self.requests[-1]


@pytest.fixture
def provider_stub() -> Iterator[_ProviderStub]:
    """Serves a local stub provider for the duration of a test."""
    # Keeps LiteLLM from fetching its model cost map over the network.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    stub = _ProviderStub()
    yield stub
    stub.server.shutdown()


def _send(
    stub: _ProviderStub,
    case: str,
    model: str | None = None,
    reasoning_key: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Sends a case's conversation through LiteLLM to the stub."""
    target = model or _FIXTURES[case]["model"]
    return stub.send(
        target,
        conversation_to_litellm_messages(
            _conversation(case), model=target, reasoning_key=reasoning_key
        ),
    )


@requires_litellm
@pytest.mark.parametrize(
    "case", ["anthropic_empty_thinking", "anthropic_redacted_thinking"]
)
def test_litellm_sends_anthropic_the_recorded_turn(provider_stub, case):
    path, body = _send(provider_stub, case)

    assert path == "/v1/messages"
    assert body["messages"][1]["content"] == _FIXTURES[case]["sent_content"]


@requires_litellm
def test_litellm_sends_anthropic_its_blocks_without_caller(provider_stub):
    """Signed thinking, text and tool_use as Anthropic returned them; LiteLLM
    drops only ``caller``."""
    fixture = _FIXTURES["anthropic_summarized_thinking"]

    _, body = _send(provider_stub, "anthropic_summarized_thinking")

    assert body["messages"][1]["content"] == [
        {key: value for key, value in block.items() if key != "caller"}
        for block in fixture["raw_content"]
    ]


@requires_litellm
def test_litellm_sends_openai_the_recorded_items(provider_stub):
    """Encrypted reasoning, the commentary message with its ``phase``, and the
    function calls, in their original order."""
    path, body = _send(provider_stub, "openai_responses")

    assert path == "/v1/responses"
    assert [
        item
        for item in body["input"]
        if item.get("type") in ("reasoning", "function_call")
        or (item.get("type") == "message" and item.get("role") == "assistant")
    ] == _FIXTURES["openai_responses"]["sent_input"]


@requires_litellm
@pytest.mark.parametrize("case", ["gemini_3", "gemini_4"])
def test_litellm_sends_gemini_the_recorded_parts(provider_stub, case):
    """Thought summaries, both signatures on the parts they came on, and the
    function call ids, as Gemini returned them."""
    _, body = _send(provider_stub, case, reasoning_key="reasoning_content")

    model_parts = [c["parts"] for c in body["contents"] if c["role"] == "model"]
    assert model_parts == _FIXTURES[case]["sent_parts"]


@requires_litellm
def test_litellm_sends_gemini_its_signatures_without_reasoning_key(provider_stub):
    """Without the thought summaries, every signature still goes back."""
    _, body = _send(provider_stub, "gemini_4")

    model_parts = [c["parts"] for c in body["contents"] if c["role"] == "model"]
    assert model_parts == [
        [part for part in parts if not part.get("thought")]
        for parts in _FIXTURES["gemini_4"]["sent_parts"]
    ]


@requires_litellm
@pytest.mark.parametrize("case", ["openrouter_claude", "openrouter_openai"])
def test_litellm_sends_openrouter_the_reasoning_details_nested(provider_stub, case):
    """LiteLLM sends the reply's ``provider_specific_fields`` as they are, so the
    reasoning details are not at the top, where OpenRouter reads them."""
    _, body = _send(provider_stub, case)

    assistant = _assistant_dicts(body["messages"])[0]
    assert "reasoning_details" not in assistant
    assert (
        assistant["provider_specific_fields"]
        == _FIXTURES[case]["reply"]["provider_specific_fields"]
    )
    assert (
        assistant["provider_specific_fields"]["reasoning_details"]
        == _FIXTURES[case]["sent_message"]["reasoning_details"]
    )


@requires_litellm
def test_litellm_sends_an_open_model_its_reasoning(provider_stub):
    _, body = _send(provider_stub, "together_kimi", reasoning_key="reasoning_content")

    assistant = _assistant_dicts(body["messages"])[0]
    assert (
        assistant["reasoning_content"]
        == _FIXTURES["together_kimi"]["raw_message"]["reasoning_content"]
    )


@requires_litellm
@pytest.mark.parametrize(
    "target",
    [
        "anthropic/claude-opus-5-5",
        "openai/gpt-5.4-mini",
        "openrouter/anthropic/claude-haiku-4.5",
    ],
)
def test_litellm_continues_a_gemini_conversation_elsewhere_from_chat_fields(
    provider_stub, target
):
    """No signature, thought or long id reaches another provider, and each tool
    call and its result keep matching ids."""
    calls_reply, answer_reply = _replies("gemini_4")

    _, body = _send(provider_stub, "gemini_4", model=target)

    sent = json.dumps(body)
    assert "__thought__" not in sent
    assert calls_reply["provider_specific_fields"]["thought_signatures"][0] not in sent
    assert answer_reply["provider_specific_fields"]["thought_signatures"][0] not in sent
    assert calls_reply["reasoning_content"] not in sent
    call_ids = [
        call["id"].split("__thought__")[0] for call in calls_reply["tool_calls"]
    ]
    for call_id in call_ids:
        assert sent.count(json.dumps(call_id)) == 2


@requires_litellm
def test_litellm_continues_a_claude_conversation_on_gemini_with_a_placeholder(
    provider_stub,
):
    """Gemini requires a signature on the current turn's first function call;
    LiteLLM gives a call from another provider its placeholder."""
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]

    _, body = _send(
        provider_stub, "anthropic_summarized_thinking", model="gemini/gemini-4-hydrogen"
    )

    sent = json.dumps(body)
    assert reply["thinking_blocks"][0]["signature"] not in sent
    assert reply["reasoning_content"] not in sent
    signatures = [
        part.get("thoughtSignature")
        for content in body["contents"]
        if content["role"] == "model"
        for part in content["parts"]
    ]
    assert signatures == [None, _PLACEHOLDER_SIGNATURE, None]


@requires_litellm
def test_reply_from_a_litellm_message_object_matches_its_dump():
    import litellm  # pyright: ignore[reportMissingImports]

    for case in _PROVIDER_CASES:
        for reply in _replies(case):
            model = _FIXTURES[case]["model"]
            assert litellm_reply_to_message(
                litellm.Message(**reply), model=model
            ) == litellm_reply_to_message(reply, model=model)
