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

With ``slim=True``, the default, ``data`` is the same reply without the values the
message already holds, so that nothing is stored twice:

- the chat fields: ``role``, ``content``, ``reasoning_content`` and each tool
  call's ``id``, ``type`` and ``function``. A request takes these from the
  ``Message`` in either layout.
- any string equal to the message's ``reasoning_content`` or to a signature that
  a tool call id carries, such as an Anthropic thinking block's text, OpenRouter's
  ``reasoning`` or a Gemini ``thought_signature``. It is stored as
  ``{"$copy_of": "reasoning_content"}`` or ``{"$copy_of": "tool_calls.<i>.signature"}``.
- a ``provider_specific_fields`` value equal to the reply's key of the same name,
  such as Anthropic's ``thinking_blocks``, stored as ``{"$copy_of": "<key>"}``.

Everything else is kept as returned, ``null`` values included::

    {"message_hash": "<16 hex digits>",
     "function_call": None,
     "thinking_blocks": [{"type": "thinking",
                          "thinking": {"$copy_of": "reasoning_content"},
                          "signature": "..."}],
     "provider_specific_fields": {"citations": None,
                                  "thinking_blocks": {"$copy_of": "thinking_blocks"}},
     "tool_calls": [{"index": 0, "caller": {"type": "direct"}}]}

A request rebuilds the reply exactly, so slim and full payloads make LiteLLM send a
provider the same request. ``message_hash`` hashes what the rebuild reads from the
message: its tool call ids and ``reasoning_content``. A slim payload with neither a
copy nor tool calls gets no hash, as it needs no rebuild. When the message no
longer has its hash, it is sent with its chat fields only: a thinking block rebuilt
with edited text would fail Anthropic's signature check.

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
# Key of a LiteLLM message holding provider-only extras, such as Gemini signatures.
_PROVIDER_SPECIFIC_FIELDS = "provider_specific_fields"
# Key of a LiteLLM message holding its tool calls.
_TOOL_CALLS = "tool_calls"
# Slim payload key holding the hash of what a rebuild reads from the message.
_MESSAGE_HASH = "message_hash"
# 64 bits: enough to tell an edited message from the one the payload came with.
_MESSAGE_HASH_LENGTH = 16
# Key of the dict that stands in a slim payload for a value stored elsewhere.
_COPY_OF = "$copy_of"
# Name of the copied value that is the message's reasoning_content.
_REASONING_CONTENT = "reasoning_content"
# LiteLLM's separator between a Gemini tool call id and the call's signature.
_THOUGHT_SEPARATOR = "__thought__"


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
        slim: Store the reply without the values the message already holds.
            False stores the reply as returned.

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
        tool_call_ids = [tool_call.id for tool_call in tool_calls]
        data = _slim_reply(fields, _copy_sources(tool_call_ids, reasoning_content))
        if _TOOL_CALLS in data or _has_copy(data):
            message_hash = _message_hash(tool_call_ids, reasoning_content)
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
      the message's tool call ids and reasoning were not edited since; see the
      module docstring.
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


def _message_hash(tool_call_ids: list[str], reasoning_content: str | None) -> str:
    """Hashes the parts of a message that a slim payload is rebuilt from."""
    encoded = json.dumps([tool_call_ids, reasoning_content])
    return hashlib.sha256(encoded.encode()).hexdigest()[:_MESSAGE_HASH_LENGTH]


def _id_signature(tool_call_id: str) -> str | None:
    """Returns the Gemini signature that LiteLLM appended to a tool call id, if any."""
    _, separator, signature = tool_call_id.partition(_THOUGHT_SEPARATOR)
    return signature if separator else None


def _copy_sources(
    tool_call_ids: Sequence[str], reasoning_content: str | None
) -> dict[str, str]:
    """Returns the message's values that a slim payload stores as copies, by name."""
    sources = {}
    if reasoning_content:
        sources[_REASONING_CONTENT] = reasoning_content
    for index, tool_call_id in enumerate(tool_call_ids):
        signature = _id_signature(tool_call_id)
        if signature:
            sources[f"{_TOOL_CALLS}.{index}.signature"] = signature
    return sources


def _copy_of(name: str) -> dict[str, str]:
    """Returns the dict that stands in a slim payload for the value named ``name``."""
    return {_COPY_OF: name}


def _copied_name(value: Any) -> str | None:
    """Returns the name of the value that ``value`` stands in for, if it is a copy."""
    if isinstance(value, dict) and list(value) == [_COPY_OF]:
        return value[_COPY_OF]
    return None


def _has_copy(value: Any) -> bool:
    """Whether ``value`` or anything nested in it is a copy."""
    if _copied_name(value) is not None:
        return True
    if isinstance(value, dict):
        return any(_has_copy(item) for item in value.values())
    if isinstance(value, list):
        return any(_has_copy(item) for item in value)
    return False


def _with_copies(value: Any, sources: Mapping[str, str]) -> Any:
    """Returns ``value`` with each string equal to a source replaced by its copy."""
    if _copied_name(value) is not None:
        return value
    if isinstance(value, str):
        for name, source in sources.items():
            if value == source:
                return _copy_of(name)
        return value
    if isinstance(value, dict):
        return {key: _with_copies(item, sources) for key, item in value.items()}
    if isinstance(value, list):
        return [_with_copies(item, sources) for item in value]
    return value


def _with_sources(value: Any, sources: Mapping[str, str]) -> Any:
    """Returns ``value`` with each copy of a source replaced by the source."""
    name = _copied_name(value)
    if name is not None and name in sources:
        return sources[name]
    if isinstance(value, dict):
        return {key: _with_sources(item, sources) for key, item in value.items()}
    if isinstance(value, list):
        return [_with_sources(item, sources) for item in value]
    return value


def _slim_reply(
    fields: Mapping[str, Any], sources: Mapping[str, str]
) -> dict[str, Any]:
    """Returns the reply without the values the message holds; see the module."""
    slim = {key: value for key, value in fields.items() if key not in _CHAT_KEYS}
    provider_fields = slim.get(_PROVIDER_SPECIFIC_FIELDS)
    if isinstance(provider_fields, dict):
        slim[_PROVIDER_SPECIFIC_FIELDS] = {
            key: _copy_of(key)
            if key in slim and key != _PROVIDER_SPECIFIC_FIELDS and value == slim[key]
            else value
            for key, value in provider_fields.items()
        }
    tool_call_extras = [
        {
            key: value
            for key, value in tool_call.items()
            if key not in _TOOL_CALL_CHAT_KEYS
        }
        for tool_call in fields.get(_TOOL_CALLS) or []
    ]
    if any(tool_call_extras):
        slim[_TOOL_CALLS] = tool_call_extras
    return _with_copies(slim, sources)


def _rebuilt_reply(data: dict[str, Any], message: Message) -> dict[str, Any] | None:
    """Rebuilds the reply a slim payload was stored from; None if since edited.

    The rebuilt reply lacks the chat fields other than the tool call ids, which a
    request takes from the message.
    """
    tool_call_ids = [tool_call.id for tool_call in message.tool_calls or []]
    if data.pop(_MESSAGE_HASH) != _message_hash(
        tool_call_ids, message.reasoning_content
    ):
        return None
    reply = _with_sources(data, _copy_sources(tool_call_ids, message.reasoning_content))
    provider_fields = reply.get(_PROVIDER_SPECIFIC_FIELDS)
    if isinstance(provider_fields, dict):
        for key, value in provider_fields.items():
            name = _copied_name(value)
            if name is not None:
                provider_fields[key] = copy.deepcopy(reply[name])
    if _TOOL_CALLS in reply:
        reply[_TOOL_CALLS] = [
            {"id": tool_call_id, **extras}
            for tool_call_id, extras in zip(
                tool_call_ids, reply[_TOOL_CALLS], strict=True
            )
        ]
    return reply
