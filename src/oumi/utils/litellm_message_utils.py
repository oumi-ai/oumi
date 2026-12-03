# Copyright 2025 - Oumi
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Converts between oumi messages and LiteLLM's chat message format.

:func:`litellm_reply_to_message` copies a LiteLLM reply's chat fields onto a
``Message`` and keeps the rest of the reply in ``Message.provider_payload``.
:func:`conversation_to_litellm_messages` sends the reply back to the provider it
came from, with the chat fields taken from the ``Message``, and sends only the chat
fields to any other provider. ``data`` has one of two layouts.

With ``slim=False``, ``data`` is the reply itself, every key as LiteLLM returned
it. Nothing in it is interpreted: signed thinking, encrypted reasoning and
signatures ride along, and LiteLLM turns them back into the provider's request.

With ``slim=True``, the default, ``data`` holds only what the message's chat fields
do not already hold, in the shape of a LiteLLM message, plus a hash::

    {"message_hash": "<16 hex digits>",
     "thinking_blocks": [...], "reasoning_items": [...],
     "provider_specific_fields": {...},
     "tool_calls": [{"index": 0, "provider_specific_fields": {...}}, {}]}

Every non-empty key of the reply is stored except the chat fields and these, which
the message holds or LiteLLM never sends back:

- A reasoning text (an Anthropic thinking block's ``thinking``, an OpenAI summary
  part's ``text``) that equals the non-empty ``reasoning_content``. A request puts
  ``reasoning_content`` back in its place. LiteLLM joins a reply's reasoning texts
  into ``reasoning_content``, so when a reply has several non-empty ones, none
  equals it and each is stored.
- Unsigned thinking blocks (Gemini's thought summaries, also in
  ``reasoning_content``): LiteLLM sends a Gemini thought from ``reasoning_content``
  and drops unsigned blocks for Anthropic.
- ``provider_specific_fields`` keys that are empty or repeat a top-level key of the
  reply (Anthropic's ``thinking_blocks``). A key whose value is the reply's
  ``reasoning_content`` (OpenRouter's and vLLM's ``reasoning``) is stored as
  ``null``, and a request puts ``reasoning_content`` back.
- A function call's ``thought_signature`` when its id carries the same signature,
  and Gemini's ``thought_signatures`` when each one is a function call's: LiteLLM
  reads a call's signature from its id.

A reply with nothing left to store, such as a Claude text reply without thinking,
gets no payload. Slim and full payloads make LiteLLM send a provider the same
request.

``message_hash`` hashes the message's ``content``, tool call ids and
``reasoning_content`` as returned. A request rebuilds a slim payload only while
the message still has that hash; an edited message is sent with its chat fields
only, as a rebuilt thinking block with edited text would fail Anthropic's
signature check.

Tool call ids are stored and sent exactly as LiteLLM returned them. Gemini's carry
a signature, as ``<id>__thought__<signature>``; for any other provider, LiteLLM cuts
it from the ids of tool calls and tool results alike. For Gemini 3 and later,
LiteLLM puts Google's placeholder signature on the first function call of a message
that has none, such as one written by another provider.
"""

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import Any

import pydantic

from oumi.core.types.conversation import (
    Conversation,
    Message,
    ProviderPayload,
    Role,
)
from oumi.core.types.tool_call import FunctionCall, ToolCall, ToolType
from oumi.utils.conversation_utils import create_list_of_message_json_dicts

# Keys of a LiteLLM message that the ``Message`` holds; on a request they are taken
# from the ``Message``, never from the stored reply.
_CHAT_KEYS = ("role", "content", "tool_calls", "reasoning_content")
# Keys of a LiteLLM tool call that the ``Message``'s tool call holds.
_TOOL_CALL_CHAT_KEYS = ("id", "type", "function")
# Key of a LiteLLM message holding Anthropic and Gemini thinking blocks.
_THINKING_BLOCKS = "thinking_blocks"
# Key of a LiteLLM message holding OpenAI Responses reasoning items.
_REASONING_ITEMS = "reasoning_items"
# Key of a LiteLLM message holding provider-only extras, such as Gemini signatures.
_PROVIDER_SPECIFIC_FIELDS = "provider_specific_fields"
# Key of a LiteLLM message holding its tool calls.
_TOOL_CALLS = "tool_calls"
# Slim payload key holding the hash of the message the payload was returned with.
_MESSAGE_HASH = "message_hash"
# 64 bits: enough to tell an edited message from the one the payload came with.
_MESSAGE_HASH_LENGTH = 16
# Values LiteLLM returns for a key the provider sent nothing for.
_EMPTY_VALUES = (None, "", [], {})
# LiteLLM's separator between a Gemini tool call id and the call's signature.
_THOUGHT_SEPARATOR = "__thought__"
# Key of a Gemini tool call's signature in its provider_specific_fields.
_THOUGHT_SIGNATURE = "thought_signature"
# Key of a Gemini reply's part signatures in provider_specific_fields.
_THOUGHT_SIGNATURES = "thought_signatures"


def litellm_reply_to_message(
    reply: Mapping[str, Any] | pydantic.BaseModel, *, model: str, slim: bool = True
) -> Message:
    """Converts a LiteLLM reply message to an assistant message.

    The text becomes ``content``, the tool calls become ``tool_calls`` with their ids
    and argument strings exactly as received, and ``reasoning_content`` is copied.
    The rest of the reply becomes ``provider_payload``; see this module's docstring.

    A streamed reply must be passed as the message LiteLLM assembles from all its
    chunks (``litellm.stream_chunk_builder(chunks).choices[0].message``), not one
    built from text deltas, which lack the signatures.

    Args:
        reply: ``choices[0].message`` of a LiteLLM chat completion, or its
            ``model_dump()``.
        model: The LiteLLM model string the request was sent to, with its provider
            prefix, e.g. ``"anthropic/claude-opus-5-5"``.
        slim: Store only what the message's ``content``, ``tool_calls`` and
            ``reasoning_content`` do not hold. False stores the reply as returned.

    Returns:
        The assistant message.
    """
    fields = (
        copy.deepcopy(dict(reply))
        if isinstance(reply, Mapping)
        else reply.model_dump(mode="json")
    )
    tool_calls = [
        ToolCall(
            id=tool_call["id"],
            type=ToolType(tool_call["type"]),
            function=FunctionCall(
                name=tool_call["function"]["name"],
                arguments=tool_call["function"]["arguments"],
            ),
        )
        for tool_call in fields.get("tool_calls") or []
    ]
    content = fields.get("content")
    if content is None and not tool_calls:
        # A reply cut off before any text or tool call.
        content = ""
    reasoning_content = fields.get("reasoning_content")
    data = fields
    if slim:
        data = _extras_not_in_chat_fields(fields, reasoning_content)
        if data:
            message_hash = _message_hash(
                content, [tool_call.id for tool_call in tool_calls], reasoning_content
            )
            data = {_MESSAGE_HASH: message_hash, **data}
    return Message(
        role=Role.ASSISTANT,
        content=content,
        tool_calls=tool_calls or None,
        reasoning_content=reasoning_content,
        provider_payload=ProviderPayload(model=model, data=data) if data else None,
    )


def conversation_to_litellm_messages(
    conversation: Conversation | Sequence[Message],
    *,
    model: str,
    reasoning_key: str | None = None,
) -> list[dict[str, Any]]:
    """Converts messages to the ``messages`` of a LiteLLM chat completion request.

    Each message becomes a chat message, as ``create_list_of_message_json_dicts``
    writes it. An assistant message also gets:

    - the stored reply's other keys, when its payload came from the target's
      provider. The chat fields still come from the message, so an edit to it is
      sent; a tool call keeps the stored call's other keys while its id is
      unchanged. A slim payload is rebuilt into the reply first, and only while
      the message was not edited since; see the module docstring.
    - its ``reasoning_content`` under ``reasoning_key``, whichever provider wrote
      it: like every field outside ``provider_payload``, it may be sent to any
      model.

    A provider is named by the model string without its last ``/`` segment:
    ``anthropic`` for ``anthropic/claude-opus-5-5``, ``openrouter/anthropic`` for
    ``openrouter/anthropic/claude-haiku-4.5``. Nothing from a payload is sent to
    another provider. Tool call ids are sent as stored; see the module docstring.

    Args:
        conversation: The conversation, or its messages, oldest first.
        model: The LiteLLM model string the request is for, with its provider
            prefix.
        reasoning_key: The key under which the target server reads an assistant
            message's earlier reasoning as text, e.g. ``"reasoning_content"``
            (Fireworks, Together) or ``"reasoning"`` (vLLM). None sends none, which
            suits Anthropic and OpenAI: they read reasoning only from the payload.
            Gemini reads it from the payload's signatures too; with
            ``"reasoning_content"``, LiteLLM also sends back its thought summaries.

    Returns:
        One message dict per message.
    """
    messages = (
        conversation.messages
        if isinstance(conversation, Conversation)
        else list(conversation)
    )
    message_dicts = create_list_of_message_json_dicts(
        messages, group_adjacent_same_role_turns=False
    )
    for index, message in enumerate(messages):
        if message.role != Role.ASSISTANT:
            continue
        payload = message.provider_payload
        if (
            payload is not None
            and _provider(payload.model) == _provider(model)
            and isinstance(payload.data, dict)
        ):
            reply = copy.deepcopy(payload.data)
            if _MESSAGE_HASH in reply:
                reply = _rebuilt_reply(reply, message)
            if reply is not None:
                message_dicts[index] = _overlay_chat_fields(reply, message_dicts[index])
        if reasoning_key is not None and message.reasoning_content:
            message_dicts[index][reasoning_key] = message.reasoning_content
    return message_dicts


def _provider(model: str) -> str:
    """Returns the provider part of a LiteLLM model name, such as ``openai``."""
    return model.rsplit("/", 1)[0]


def _overlay_chat_fields(
    reply: dict[str, Any], chat_message: dict[str, Any]
) -> dict[str, Any]:
    """Returns ``chat_message`` followed by the stored reply's other keys.

    Each tool call is the message's, followed by the other keys of the stored call
    with the same id, such as a Gemini ``provider_specific_fields.thought_signature``.
    """
    stored_tool_calls = {
        tool_call["id"]: tool_call for tool_call in reply.get("tool_calls") or []
    }
    message = _followed_by(chat_message, reply, _CHAT_KEYS)
    if "tool_calls" in chat_message:
        message["tool_calls"] = [
            _followed_by(tool_call, stored_tool_calls.get(tool_call["id"], {}))
            for tool_call in chat_message["tool_calls"]
        ]
    return message


def _followed_by(
    first: dict[str, Any], rest: dict[str, Any], skipped: Sequence[str] = ()
) -> dict[str, Any]:
    """Returns ``first``, then the keys of ``rest`` it lacks, except ``skipped``."""
    return {
        **first,
        **{
            key: value
            for key, value in rest.items()
            if key not in first and key not in skipped
        },
    }


def _message_hash(
    content: str | None, tool_call_ids: list[str], reasoning_content: str | None
) -> str:
    """Hashes the parts of a message that its slim payload depends on."""
    encoded = json.dumps([content, tool_call_ids, reasoning_content])
    return hashlib.sha256(encoded.encode()).hexdigest()[:_MESSAGE_HASH_LENGTH]


def _hash_of(message: Message) -> str | None:
    """Returns the message hash, or None if its content was rewritten as items."""
    if not isinstance(message.content, str | None):
        # Content items: the message was rewritten after the reply.
        return None
    return _message_hash(
        message.content,
        [tool_call.id for tool_call in message.tool_calls or []],
        message.reasoning_content,
    )


def _non_empty(fields: Mapping[str, Any]) -> dict[str, Any]:
    """Returns the fields whose value is not empty."""
    return {key: value for key, value in fields.items() if value not in _EMPTY_VALUES}


def _id_signature(tool_call_id: str) -> str | None:
    """Returns the Gemini signature that LiteLLM appended to a tool call id, if any."""
    _, separator, signature = tool_call_id.partition(_THOUGHT_SEPARATOR)
    return signature if separator else None


def _reasoning_texts(extras: Mapping[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """The dicts in the extras that hold a reasoning text, with the text's key."""
    return [
        *(
            (block, "thinking")
            for block in extras.get(_THINKING_BLOCKS) or []
            if block.get("type") == "thinking"
        ),
        *(
            (part, "text")
            for item in extras.get(_REASONING_ITEMS) or []
            for part in item.get("summary") or []
        ),
    ]


def _extras_not_in_chat_fields(
    fields: Mapping[str, Any], reasoning_content: str | None
) -> dict[str, Any]:
    """Returns the keys of a reply that its chat fields do not already carry."""
    extras = _non_empty(
        {
            key: value
            for key, value in copy.deepcopy(dict(fields)).items()
            if key not in _CHAT_KEYS
        }
    )
    extras[_THINKING_BLOCKS] = [
        block
        for block in extras.get(_THINKING_BLOCKS) or []
        if block.get("type") != "thinking" or block.get("signature")
    ]
    for holder, key in _reasoning_texts(extras):
        # Only text right after ``type``, so that a request rebuilds the same dict.
        if (
            reasoning_content
            and holder.get(key) == reasoning_content
            and list(holder)[:2] == ["type", key]
        ):
            del holder[key]

    tool_call_extras = []
    id_signatures = set()
    for tool_call in fields.get(_TOOL_CALLS) or []:
        call_extras = _non_empty(
            {
                key: value
                for key, value in tool_call.items()
                if key not in _TOOL_CALL_CHAT_KEYS
            }
        )
        call_fields = _non_empty(call_extras.get(_PROVIDER_SPECIFIC_FIELDS) or {})
        id_signature = _id_signature(tool_call["id"])
        if id_signature is not None:
            id_signatures.add(id_signature)
            if call_fields.get(_THOUGHT_SIGNATURE) == id_signature:
                del call_fields[_THOUGHT_SIGNATURE]
        call_extras[_PROVIDER_SPECIFIC_FIELDS] = call_fields
        tool_call_extras.append(_non_empty(call_extras))

    provider_fields = {
        key: None if value == reasoning_content else value
        for key, value in _non_empty(
            extras.get(_PROVIDER_SPECIFIC_FIELDS) or {}
        ).items()
        if fields.get(key) in _EMPTY_VALUES
    }
    signatures = provider_fields.get(_THOUGHT_SIGNATURES)
    if isinstance(signatures, list) and set(signatures) <= id_signatures:
        del provider_fields[_THOUGHT_SIGNATURES]
    extras[_PROVIDER_SPECIFIC_FIELDS] = provider_fields
    extras[_TOOL_CALLS] = tool_call_extras if any(tool_call_extras) else None
    return _non_empty(extras)


def _rebuilt_reply(data: dict[str, Any], message: Message) -> dict[str, Any] | None:
    """Rebuilds the reply a slim payload was stored from; None if since edited."""
    if data.pop(_MESSAGE_HASH) != _hash_of(message):
        return None
    for holder, key in _reasoning_texts(data):
        if key not in holder:
            rest = dict(holder)
            holder.clear()
            holder.update(
                {"type": rest.pop("type"), key: message.reasoning_content, **rest}
            )
    provider_fields = data.get(_PROVIDER_SPECIFIC_FIELDS) or {}
    for key, value in provider_fields.items():
        if value is None:
            provider_fields[key] = message.reasoning_content
    if _TOOL_CALLS in data:
        data[_TOOL_CALLS] = [
            {"id": tool_call.id, **extras}
            for tool_call, extras in zip(
                message.tool_calls or [], data[_TOOL_CALLS], strict=True
            )
        ]
    return data
