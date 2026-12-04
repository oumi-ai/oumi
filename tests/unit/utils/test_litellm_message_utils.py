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
  signature is in its id (``__thought__``), in its
  ``provider_specific_fields.thought_signature`` and in the message's
  ``provider_specific_fields.thought_signatures``; the answer's signature is in
  ``provider_specific_fields.thought_signatures``; thought summaries are in
  ``thinking_blocks`` and ``reasoning_content``.
- ``openrouter_claude`` and ``openrouter_openai``: ``provider_specific_fields.
  {reasoning_details, reasoning}`` and ``refusal``.
- ``together_kimi``: ``reasoning_content`` only.

The ``_SYNTHETIC_*`` replies have the shapes LiteLLM gives replies with several
reasoning texts, which no recorded live reply had.
"""

import copy
import json
import os
import re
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
# Shape of the message hash: 16 lowercase hex digits.
_HASH_PATTERN: Final = re.compile(r"[0-9a-f]{16}")


def _tool_call(call_id: str, city: str, **extra: Any) -> dict[str, Any]:
    """Returns a get_weather tool call in LiteLLM format."""
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "get_weather", "arguments": json.dumps({"city": city})},
        **extra,
    }


# Anthropic, interleaved thinking: two signed texts, an empty signed one, redacted.
_SYNTHETIC_ANTHROPIC: Final = {
    "role": "assistant",
    "content": "Paris first.",
    "tool_calls": [_tool_call("toolu_01A", "Paris")],
    "reasoning_content": "Plan: look up Paris.Then Tokyo.",
    "thinking_blocks": [
        {
            "type": "thinking",
            "thinking": "Plan: look up Paris.",
            "signature": "c2lnMQ==",
        },
        {"type": "thinking", "thinking": "", "signature": "c2lnMg=="},
        {"type": "thinking", "thinking": "Then Tokyo.", "signature": "c2lnMw=="},
        {"type": "redacted_thinking", "data": "cmVkYWN0ZWQ="},
    ],
}
# Anthropic: one signed text beside an empty signed block and a redacted one.
_SYNTHETIC_ANTHROPIC_ONE_TEXT: Final = {
    **_SYNTHETIC_ANTHROPIC,
    "reasoning_content": "Plan: look up Paris.",
    "thinking_blocks": [
        _SYNTHETIC_ANTHROPIC["thinking_blocks"][0],
        _SYNTHETIC_ANTHROPIC["thinking_blocks"][1],
        _SYNTHETIC_ANTHROPIC["thinking_blocks"][3],
    ],
}
# OpenAI through the Responses bridge, with a requested reasoning summary.
_SYNTHETIC_OPENAI: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [_tool_call("call_A", "Paris")],
    "reasoning_content": "**Planning** Paris first.",
    "reasoning_items": [
        {
            "type": "reasoning",
            "id": "rs_1",
            "encrypted_content": "gAAAAENC1",
            "summary": [{"type": "summary_text", "text": "**Planning** Paris first."}],
        }
    ],
}
# Fake base64 Gemini signature.
_SYNTHETIC_GEMINI_SIGNATURE: Final = "c2lnbmF0dXJl"
# Gemini, text and a call: the text part signed as well as the call.
_SYNTHETIC_GEMINI: Final = {
    "role": "assistant",
    "content": "Checking Paris first.",
    "tool_calls": [
        _tool_call(
            f"call_1__thought__{_SYNTHETIC_GEMINI_SIGNATURE}",
            "Paris",
            provider_specific_fields={"thought_signature": _SYNTHETIC_GEMINI_SIGNATURE},
        )
    ],
    "reasoning_content": "**Plan**",
    "thinking_blocks": [{"type": "thinking", "thinking": "**Plan**"}],
    "provider_specific_fields": {
        "thought_signatures": [_SYNTHETIC_GEMINI_SIGNATURE, "dGV4dA=="]
    },
}


# Gemini, a call whose id does not carry its signature.
_SYNTHETIC_GEMINI_CALL: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [
        _tool_call(
            "call_1",
            "Paris",
            provider_specific_fields={"thought_signature": _SYNTHETIC_GEMINI_SIGNATURE},
        ),
        _tool_call("call_2", "Tokyo"),
    ],
}


def _replies(case: str) -> list[dict[str, Any]]:
    """Returns the recorded replies of a case."""
    fixture = _FIXTURES[case]
    return fixture.get("replies") or [fixture["reply"]]


def _conversation_of(
    replies: list[dict[str, Any]], model: str, slim: bool = True
) -> Conversation:
    """A user question, then each reply followed by its tool results."""
    messages = [Message(role=Role.USER, content="What is the weather in Paris?")]
    for reply in replies:
        message = litellm_reply_to_message(reply, model=model, slim=slim)
        messages.append(message)
        messages.extend(
            Message(role=Role.TOOL, tool_call_id=tool_call.id, content="14 C")
            for tool_call in message.tool_calls or []
        )
        if not message.tool_calls:
            messages.append(Message(role=Role.USER, content="And in Tokyo?"))
    return Conversation(messages=messages)


def _conversation(case: str, slim: bool = True) -> Conversation:
    """Returns the conversation made from a case's replies."""
    return _conversation_of(_replies(case), _FIXTURES[case]["model"], slim)


def _assistant_dicts(message_dicts: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Returns the assistant messages of a request."""
    return [m for m in message_dicts if m["role"] == "assistant"]


def _copy_of(name: str) -> dict[str, str]:
    """Returns the dict a slim payload stores in place of a value it copies."""
    return {"$copy_of": name}


def _strings(value: Any) -> Iterator[str]:
    """Yields every string nested in a JSON value."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def _data_without_hash(message: Message) -> dict[str, Any]:
    """The payload data without its hash; ``{}`` for a message without a payload."""
    if message.provider_payload is None:
        return {}
    data = copy.deepcopy(message.provider_payload.data)
    assert isinstance(data, dict)
    message_hash = data.pop("message_hash", None)
    assert message_hash is None or (
        isinstance(message_hash, str) and _HASH_PATTERN.fullmatch(message_hash)
    )
    return data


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
def test_reply_stores_every_key_but_what_the_message_holds(case):
    model = _FIXTURES[case]["model"]
    for reply in _replies(case):
        message = litellm_reply_to_message(reply, model=model)
        assert message.provider_payload is not None
        assert message.provider_payload.model == model
        data = _data_without_hash(message)

        call_extras = [
            set(call) - {"id", "type", "function"} for call in reply["tool_calls"] or []
        ]
        assert set(data) == set(reply) - {
            "role",
            "content",
            "reasoning_content",
            # Calls with nothing beyond their chat fields are not stored.
            *(() if any(call_extras) else ("tool_calls",)),
        }
        if any(call_extras):
            assert [set(call) for call in data["tool_calls"]] == call_extras
        # Neither the reasoning nor a signature a call id carries is stored twice.
        signatures = {
            call["id"].partition("__thought__")[2] for call in reply["tool_calls"] or []
        } - {""}
        repeated = {reply.get("reasoning_content"), *signatures} - {None, ""}
        assert not repeated & set(_strings(data))


def test_reply_stores_claude_thinking_once():
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]

    message = litellm_reply_to_message(reply, model="anthropic/claude-opus-5-5")

    (block,) = reply["thinking_blocks"]
    assert _data_without_hash(message) == {
        "function_call": None,
        "thinking_blocks": [
            {**block, "thinking": _copy_of("reasoning_content")},
        ],
        "provider_specific_fields": {
            "citations": None,
            "thinking_blocks": _copy_of("thinking_blocks"),
        },
        "tool_calls": [
            {"index": call["index"], "caller": call["caller"]}
            for call in reply["tool_calls"]
        ],
    }


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_reply_slim_payload_is_smaller(case):
    model = _FIXTURES[case]["model"]
    for reply in _replies(case):
        slim = litellm_reply_to_message(reply, model=model).provider_payload
        full = litellm_reply_to_message(reply, model=model, slim=False).provider_payload
        assert slim is not None and full is not None

        assert len(json.dumps(slim.data)) < len(json.dumps(full.data))


def test_reply_keeps_gemini_signatures_byte_exact():
    call_reply, answer_reply = _replies("gemini_4")
    call_message = litellm_reply_to_message(call_reply, model="gemini/gemini-4-h")
    answer_message = litellm_reply_to_message(answer_reply, model="gemini/gemini-4-h")
    signed_id = call_reply["tool_calls"][0]["id"]

    assert call_message.tool_calls is not None
    assert "__thought__" in signed_id and len(signed_id) > 1000
    assert call_message.tool_calls[0].id == signed_id
    assert (
        _data_without_hash(answer_message)["provider_specific_fields"][
            "thought_signatures"
        ]
        == answer_reply["provider_specific_fields"]["thought_signatures"]
    )


def test_reply_with_only_chat_keys_has_no_payload():
    reply = {"role": "assistant", "content": "Paris.", "reasoning_content": "Hmm."}

    message = litellm_reply_to_message(reply, model="together_ai/moonshotai/Kimi-K3")

    assert message.provider_payload is None


@pytest.mark.parametrize(
    "provider_specific_fields",
    [
        # A Claude reply without thinking.
        {"citations": None, "thinking_blocks": None},
        # An OpenAI-compatible server's keys LiteLLM has no field for.
        {"reasoning": None, "refusal": None},
    ],
)
def test_reply_keeps_null_keys_without_a_hash(provider_specific_fields):
    """Nothing in the payload is a copy, so a request needs no rebuild."""
    reply = {
        "role": "assistant",
        "content": "Paris.",
        "function_call": None,
        "provider_specific_fields": provider_specific_fields,
    }

    message = litellm_reply_to_message(reply, model="anthropic/claude-opus-5-5")

    assert message.provider_payload is not None
    assert message.provider_payload.data == {
        "function_call": None,
        "provider_specific_fields": provider_specific_fields,
    }


def test_reply_stores_a_repeated_reasoning_as_a_copy():
    reply = {
        "role": "assistant",
        "content": "Paris.",
        "reasoning_content": "vLLM reasoning.",
        "provider_specific_fields": {"reasoning": "vLLM reasoning."},
    }

    message = litellm_reply_to_message(reply, model="hosted_vllm/qwen3")

    assert message.provider_payload is not None
    assert "message_hash" in message.provider_payload.data  # type: ignore[operator]
    assert _data_without_hash(message) == {
        "provider_specific_fields": {"reasoning": _copy_of("reasoning_content")}
    }


def test_reply_with_tool_call_extras_not_in_the_id_stores_them():
    message = litellm_reply_to_message(
        _SYNTHETIC_GEMINI_CALL, model="gemini/gemini-4-hydrogen"
    )

    assert _data_without_hash(message) == {
        "tool_calls": [
            {
                "provider_specific_fields": {
                    "thought_signature": _SYNTHETIC_GEMINI_SIGNATURE
                }
            },
            {},
        ]
    }


def test_reply_without_text_or_tool_calls_gets_empty_content():
    reply = {
        "role": "assistant",
        "content": None,
        "reasoning_content": "Thinking until the token limit",
        "provider_specific_fields": {"thought_signatures": ["c2ln"]},
    }

    message = litellm_reply_to_message(reply, model="gemini/gemini-4-hydrogen")

    assert message.content == ""
    assert _data_without_hash(message) == {
        "provider_specific_fields": {"thought_signatures": ["c2ln"]}
    }


def test_reply_with_several_reasoning_texts_stores_each():
    """LiteLLM joins the texts into reasoning_content without a separator, so
    the boundaries are not on the message."""
    message = litellm_reply_to_message(
        _SYNTHETIC_ANTHROPIC, model="anthropic/claude-opus-5-5"
    )

    assert _data_without_hash(message) == {
        "thinking_blocks": _SYNTHETIC_ANTHROPIC["thinking_blocks"]
    }


def test_reply_with_one_reasoning_text_beside_other_blocks_copies_only_that_text():
    message = litellm_reply_to_message(
        _SYNTHETIC_ANTHROPIC_ONE_TEXT, model="anthropic/claude-opus-5-5"
    )

    blocks = copy.deepcopy(_SYNTHETIC_ANTHROPIC_ONE_TEXT["thinking_blocks"])
    blocks[0]["thinking"] = _copy_of("reasoning_content")
    assert _data_without_hash(message) == {"thinking_blocks": blocks}


def test_reply_with_reasoning_text_unlike_reasoning_content_keeps_it():
    reply = {**_SYNTHETIC_ANTHROPIC_ONE_TEXT, "reasoning_content": "Other text."}

    message = litellm_reply_to_message(reply, model="anthropic/claude-opus-5-5")

    assert _data_without_hash(message) == {
        "thinking_blocks": _SYNTHETIC_ANTHROPIC_ONE_TEXT["thinking_blocks"]
    }


def test_reply_with_one_openai_summary_part_copies_its_text():
    message = litellm_reply_to_message(_SYNTHETIC_OPENAI, model="openai/gpt-5.5")

    items = copy.deepcopy(_SYNTHETIC_OPENAI["reasoning_items"])
    items[0]["summary"][0]["text"] = _copy_of("reasoning_content")
    assert _data_without_hash(message) == {"reasoning_items": items}


def test_reply_stores_a_signature_its_call_id_carries_as_a_copy():
    """The text part's signature is no call's, so it is stored as returned."""
    message = litellm_reply_to_message(
        _SYNTHETIC_GEMINI, model="gemini/gemini-4-hydrogen"
    )

    call_signature = _copy_of("tool_calls.0.signature")
    assert _data_without_hash(message) == {
        "thinking_blocks": [
            {"type": "thinking", "thinking": _copy_of("reasoning_content")}
        ],
        "provider_specific_fields": {
            "thought_signatures": [call_signature, "dGV4dA=="]
        },
        "tool_calls": [
            {"provider_specific_fields": {"thought_signature": call_signature}}
        ],
    }


def test_reply_hash_changes_with_tool_call_ids_and_reasoning_only():
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]
    model = "anthropic/claude-opus-5-5"
    renamed_calls = [
        {**reply["tool_calls"][0], "id": "toolu_other"},
        *reply["tool_calls"][1:],
    ]
    variants = [
        reply,
        {**reply, "tool_calls": renamed_calls},
        {**reply, "reasoning_content": "Other reasoning."},
    ]

    def message_hash(variant: dict[str, Any]) -> str:
        data = litellm_reply_to_message(variant, model=model).provider_payload.data  # type: ignore[union-attr]
        return data["message_hash"]  # type: ignore[index,call-overload,return-value]

    assert len({message_hash(variant) for variant in variants}) == len(variants)
    # The content is not read back from the payload, so editing it keeps the hash.
    assert message_hash({**reply, "content": "Other text."}) == message_hash(reply)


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


@pytest.mark.parametrize("reasoning_key", [None, "reasoning_content"])
@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_request_for_a_slim_payload_is_the_one_for_a_full_payload(case, reasoning_key):
    """A slim payload is rebuilt into the reply exactly, key order included."""
    model = _FIXTURES[case]["model"]

    slim, full = (
        conversation_to_litellm_messages(
            _conversation(case, slim=slim), model=model, reasoning_key=reasoning_key
        )
        for slim in (True, False)
    )

    assert json.dumps(slim) == json.dumps(full)


@pytest.mark.parametrize(
    "reply",
    [_SYNTHETIC_ANTHROPIC, _SYNTHETIC_ANTHROPIC_ONE_TEXT, _SYNTHETIC_OPENAI],
    ids=["anthropic_several_texts", "anthropic_one_text", "openai_summary"],
)
def test_request_rebuilds_the_reasoning_texts_exactly(reply):
    model = (
        "openai/gpt-5.5" if "reasoning_items" in reply else "anthropic/claude-opus-5-5"
    )
    key = "reasoning_items" if "reasoning_items" in reply else "thinking_blocks"

    (sent,) = _assistant_dicts(
        conversation_to_litellm_messages(_conversation_of([reply], model), model=model)
    )

    assert json.dumps(sent[key]) == json.dumps(reply[key])


def test_request_sends_back_tool_call_extras_on_their_calls():
    model = "gemini/gemini-4-hydrogen"

    (sent,) = _assistant_dicts(
        conversation_to_litellm_messages(
            _conversation_of([_SYNTHETIC_GEMINI_CALL], model), model=model
        )
    )

    assert sent["tool_calls"] == _SYNTHETIC_GEMINI_CALL["tool_calls"]


def test_request_to_the_same_provider_does_not_share_the_stored_payload():
    conversation = _conversation("anthropic_summarized_thinking")
    payload = conversation.messages[1].provider_payload
    assert payload is not None
    stored = copy.deepcopy(payload.data)

    sent = conversation_to_litellm_messages(
        conversation, model="anthropic/claude-opus-5-5"
    )
    sent[1]["thinking_blocks"][0].clear()

    assert payload.data == stored
    assert payload.data["thinking_blocks"][0]["thinking"] == _copy_of(  # type: ignore[index,call-overload]
        "reasoning_content"
    )


def _chat_fields_with_reasoning(conversation: Conversation) -> list[dict[str, Any]]:
    """Returns a conversation's request messages: chat fields and reasoning only."""
    message_dicts = create_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=False
    )
    for message, message_dict in zip(conversation.messages, message_dicts):
        if message.reasoning_content:
            message_dict["reasoning_content"] = message.reasoning_content
    return message_dicts


@pytest.mark.parametrize(
    "target",
    [
        "gemini/gemini-4-hydrogen",
        "openai/gpt-5.5",
        "openrouter/anthropic/claude-haiku-4.5",
        "vertex_ai/claude-opus-5-5",
    ],
)
@pytest.mark.parametrize("slim", [True, False])
def test_request_to_another_provider_sends_chat_fields_only(target, slim):
    """The payload stays behind; the reasoning, a chat field, goes along."""
    conversation = _conversation("anthropic_summarized_thinking", slim)

    sent = conversation_to_litellm_messages(
        conversation, model=target, reasoning_key="reasoning_content"
    )

    expected = _chat_fields_with_reasoning(conversation)
    assert any("reasoning_content" in m for m in expected)
    assert sent == expected


def test_request_to_another_provider_sends_a_gemini_call_turns_reasoning():
    """A Gemini call turn's thought summary is a chat field like any other."""
    conversation = _conversation("gemini_4")
    assert conversation.messages[1].reasoning_content

    sent = conversation_to_litellm_messages(
        conversation,
        model="fireworks_ai/accounts/fireworks/models/kimi-k3",
        reasoning_key="reasoning_content",
    )

    assert sent == _chat_fields_with_reasoning(conversation)


def test_request_to_another_model_of_the_provider_restores_the_extras():
    """Anthropic and Gemini accept another model's blocks and drop what it cannot
    read, so the provider, not the model, decides."""
    sent = conversation_to_litellm_messages(
        _conversation("anthropic_summarized_thinking"),
        model="anthropic/claude-sonnet-5",
    )

    assert (
        sent[1]["thinking_blocks"]
        == _FIXTURES["anthropic_summarized_thinking"]["reply"]["thinking_blocks"]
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


def _edited(case: str, update: dict[str, Any]) -> tuple[Conversation, Message]:
    """Returns a case's conversation with its first reply edited, and that reply."""
    conversation = _conversation(case)
    edited_message = conversation.messages[1].model_copy(update=update)
    return (
        Conversation(
            messages=[
                conversation.messages[0],
                edited_message,
                *conversation.messages[2:],
            ]
        ),
        edited_message,
    )


@pytest.mark.parametrize(
    "edit",
    [
        {"tool_calls": None, "content": "Tool call limit reached."},
        # Anthropic would reject the signed block with this text.
        {"reasoning_content": "Edited reasoning."},
        {"reasoning_content": None},
    ],
)
def test_request_for_an_edited_message_sends_chat_fields_only(edit):
    """The payload is not rebuilt from tool calls or reasoning it was not stored
    with."""
    edited, edited_message = _edited("anthropic_summarized_thinking", edit)

    sent = conversation_to_litellm_messages(edited, model="anthropic/claude-opus-5-5")

    assert (
        sent[1]
        == create_list_of_message_json_dicts(
            [edited_message], group_adjacent_same_role_turns=False
        )[0]
    )


@pytest.mark.parametrize(
    "edit",
    [
        {"content": "Edited text."},
        {
            "content": [
                ContentItem(
                    type=Type.TEXT,
                    content=_FIXTURES["anthropic_summarized_thinking"]["reply"][
                        "content"
                    ],
                )
            ]
        },
    ],
)
def test_request_for_a_message_with_edited_content_sends_it_as_full_would(edit):
    """The content is not part of the rebuild, so the edit goes out with the
    payload, as with a full payload."""
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]
    full = litellm_reply_to_message(
        reply, model="anthropic/claude-opus-5-5", slim=False
    ).model_copy(update=edit)
    slim = litellm_reply_to_message(
        reply, model="anthropic/claude-opus-5-5"
    ).model_copy(update=edit)

    sent_slim, sent_full = (
        conversation_to_litellm_messages([m], model="anthropic/claude-opus-5-5")
        for m in (slim, full)
    )

    assert sent_slim == sent_full
    assert sent_slim[0]["thinking_blocks"] == reply["thinking_blocks"]


@pytest.mark.parametrize("case", ["anthropic_summarized_thinking", "gemini_3"])
def test_request_for_a_message_with_an_edited_tool_call_id_sends_chat_fields_only(
    case,
):
    message = _conversation(case).messages[1]
    assert message.tool_calls is not None
    renamed = message.tool_calls[0].model_copy(update={"id": "call_renamed"})
    edited = message.model_copy(
        update={"tool_calls": [renamed, *message.tool_calls[1:]]}
    )

    sent = conversation_to_litellm_messages([edited], model=_FIXTURES[case]["model"])

    assert sent == create_list_of_message_json_dicts(
        [edited], group_adjacent_same_role_turns=False
    )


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
    # The same provider gets its reply back, with the reasoning put back in place.
    assert (
        with_key[1]["provider_specific_fields"]
        == vllm_reply["provider_specific_fields"]
    )


def test_reply_is_slim_by_default():
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]
    model = _FIXTURES["anthropic_summarized_thinking"]["model"]

    message = litellm_reply_to_message(reply, model=model)

    assert message == litellm_reply_to_message(reply, model=model, slim=True)
    assert message.provider_payload is not None
    assert isinstance(message.provider_payload.data, dict)
    assert "message_hash" in message.provider_payload.data


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_reply_not_slim_is_kept_as_returned(case):
    model = _FIXTURES[case]["model"]
    for reply in _replies(case):
        message = litellm_reply_to_message(reply, model=model, slim=False)

        assert message.provider_payload is not None
        assert message.provider_payload.data == reply


@pytest.mark.parametrize("case", [*_PROVIDER_CASES, "together_kimi"])
def test_request_sends_a_payload_that_is_not_slim_back_whole(case):
    """Every key LiteLLM returned goes back, ``null`` ones and the tool calls'
    ``index`` and ``caller`` included; only an empty ``tool_calls`` or
    ``reasoning_content`` is left out."""
    model = _FIXTURES[case]["model"]

    sent = _assistant_dicts(
        conversation_to_litellm_messages(
            _conversation(case, slim=False),
            model=model,
            reasoning_key="reasoning_content",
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


@pytest.mark.parametrize(
    "edit",
    [
        {"content": "Edited text."},
        {"reasoning_content": None},
        {"tool_calls": None, "content": "Tool call limit reached."},
    ],
)
def test_request_for_an_edited_message_with_a_full_payload_sends_the_edit(edit):
    """The message's chat fields win; the thinking blocks still go back whole,
    with their own text, which their signatures cover."""
    reply = _FIXTURES["anthropic_summarized_thinking"]["reply"]
    conversation = _conversation("anthropic_summarized_thinking", slim=False)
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


def _with_replies_as_returned(
    message_dicts: list[dict[str, Any]], replies: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """The messages with each assistant message replaced by LiteLLM's own reply."""
    remaining = iter(replies)
    return [
        dict(next(remaining)) if message["role"] == "assistant" else message
        for message in message_dicts
    ]


# Hand-made replies, each with the model it is sent back to.
_SYNTHETIC_CASES: Final = {
    "anthropic_several_texts": (_SYNTHETIC_ANTHROPIC, "anthropic/claude-opus-5-5"),
    "anthropic_one_text": (_SYNTHETIC_ANTHROPIC_ONE_TEXT, "anthropic/claude-opus-5-5"),
    "openai_summary": (_SYNTHETIC_OPENAI, "openai/gpt-5.5"),
    "gemini_text_signature": (_SYNTHETIC_GEMINI, "gemini/gemini-4-hydrogen"),
    "gemini_call_signature_not_in_id": (
        _SYNTHETIC_GEMINI_CALL,
        "gemini/gemini-4-hydrogen",
    ),
}


@requires_litellm
@pytest.mark.parametrize("case", [*_PROVIDER_CASES, *_SYNTHETIC_CASES])
def test_litellm_sends_the_same_body_as_for_its_own_reply(provider_stub, case):
    """What the payload leaves out, LiteLLM either rebuilds from the message or
    never sends: the provider gets the body it gets when LiteLLM's reply is
    passed back unchanged (to OpenRouter, with the chat keys first)."""
    if case in _SYNTHETIC_CASES:
        reply, model = _SYNTHETIC_CASES[case]
        replies = [reply]
    else:
        replies, model = _replies(case), _FIXTURES[case]["model"]
    sent = conversation_to_litellm_messages(
        _conversation_of(replies, model), model=model, reasoning_key="reasoning_content"
    )

    _, body = provider_stub.send(model, sent)
    _, body_for_replies = provider_stub.send(
        model, _with_replies_as_returned(sent, replies)
    )

    assert body == body_for_replies


@requires_litellm
@pytest.mark.parametrize("case", [*_PROVIDER_CASES, *_SYNTHETIC_CASES])
def test_litellm_sends_the_same_body_for_a_slim_and_a_full_payload(provider_stub, case):
    if case in _SYNTHETIC_CASES:
        reply, model = _SYNTHETIC_CASES[case]
        replies = [reply]
    else:
        replies, model = _replies(case), _FIXTURES[case]["model"]

    bodies = [
        provider_stub.send(
            model,
            conversation_to_litellm_messages(
                _conversation_of(replies, model, slim),
                model=model,
                reasoning_key="reasoning_content",
            ),
        )
        for slim in (True, False)
    ]

    assert json.dumps(bodies[0]) == json.dumps(bodies[1])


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
