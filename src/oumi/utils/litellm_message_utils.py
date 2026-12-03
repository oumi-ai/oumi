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
``Message`` and keeps the reply itself, every key as LiteLLM returned it, in
``Message.provider_payload``. :func:`conversation_to_litellm_messages` sends that
reply back whole to the provider it came from, with the chat fields taken from the
``Message``, and sends only the chat fields to any other provider. No key of the
reply beyond the chat fields is interpreted here: signed thinking, encrypted
reasoning and signatures ride along as LiteLLM returned them, and LiteLLM turns
them back into the provider's request.

Tool call ids are stored and sent exactly as LiteLLM returned them. Gemini's carry
a signature, as ``<id>__thought__<signature>``; for any other provider, LiteLLM cuts
it from the ids of tool calls and tool results alike. For Gemini 3 and later,
LiteLLM puts Google's placeholder signature on the first function call of a message
that has none, such as one written by another provider.
"""

import copy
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


def litellm_reply_to_message(
    reply: Mapping[str, Any] | pydantic.BaseModel, *, model: str
) -> Message:
    """Converts a LiteLLM reply message to an assistant message.

    The text becomes ``content``, the tool calls become ``tool_calls`` with their ids
    and argument strings exactly as received, and ``reasoning_content`` is copied.
    The reply itself, every key as LiteLLM returned it, becomes ``provider_payload``.

    A streamed reply must be passed as the message LiteLLM assembles from all its
    chunks (``litellm.stream_chunk_builder(chunks).choices[0].message``), not one
    built from text deltas, which lack the signatures.

    Args:
        reply: ``choices[0].message`` of a LiteLLM chat completion, or its
            ``model_dump()``.
        model: The LiteLLM model string the request was sent to, with its provider
            prefix, e.g. ``"anthropic/claude-opus-5-5"``.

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
    return Message(
        role=Role.ASSISTANT,
        content=content,
        tool_calls=tool_calls or None,
        reasoning_content=fields.get("reasoning_content"),
        provider_payload=ProviderPayload(model=model, data=fields),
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
      sent; a tool call keeps the stored call's other keys while its id is unchanged.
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
            message_dicts[index] = _overlay_chat_fields(
                copy.deepcopy(payload.data), message_dicts[index]
            )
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
