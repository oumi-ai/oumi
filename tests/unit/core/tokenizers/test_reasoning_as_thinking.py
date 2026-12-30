# Copyright 2026 - Oumi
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

import copy
from types import SimpleNamespace
from unittest.mock import patch

import jinja2
import pytest

from oumi.core.tokenizers.utils import (
    ChatTemplateToolFormat,
    apply_chat_template_inputs,
    chat_template_reads_thinking,
    with_reasoning_as_thinking,
)
from oumi.core.types import Conversation, Message, Role
from oumi.core.types.tool_call import FunctionCall, ToolCall

# Renders reasoning only from `thinking`, the way gpt-oss's template does.
_THINKING_TEMPLATE = (
    "{% for message in messages %}"
    "{% if 'thinking' in message %}<analysis>{{ message.thinking }}</analysis>"
    "{% endif %}{{ message.content }}|"
    "{% endfor %}"
)
_REASONING_CONTENT_TEMPLATE = (
    "{% for message in messages %}"
    "{% if message.reasoning_content %}<think>{{ message.reasoning_content }}"
    "</think>{% endif %}{{ message.content }}|"
    "{% endfor %}"
)


def _tokenizer(chat_template) -> SimpleNamespace:
    return SimpleNamespace(chat_template=chat_template)


def _render(messages) -> str:
    return jinja2.Template(_THINKING_TEMPLATE).render(messages=messages)


@pytest.mark.parametrize(
    "chat_template,expected",
    [
        (_THINKING_TEMPLATE, True),
        ("{{ message['thinking'] }}", True),
        # Templates that read Oumi's own field are left alone.
        (_REASONING_CONTENT_TEMPLATE, False),
        (_THINKING_TEMPLATE + "{{ message.reasoning_content }}", False),
        ("{% if enable_thinking %}<think>{% endif %}", False),
        ({"default": _THINKING_TEMPLATE, "tool_use": "x"}, True),
        (None, False),
    ],
)
def test_chat_template_reads_thinking(chat_template, expected):
    assert chat_template_reads_thinking(_tokenizer(chat_template)) is expected


def test_with_reasoning_as_thinking_copies_assistant_reasoning():
    messages = [
        {"role": "user", "content": "2+2?", "reasoning_content": "not mine"},
        {"role": "assistant", "content": "4", "reasoning_content": "Add them."},
    ]
    original = copy.deepcopy(messages)

    result = with_reasoning_as_thinking(messages)

    assert messages == original
    assert "thinking" not in result[0]
    assert result[1]["thinking"] == "Add them."


def test_with_reasoning_as_thinking_leaves_tool_steps_with_content_alone():
    # gpt-oss raises on a tool-call message with both content and thinking.
    tool_step = {
        "role": "assistant",
        "content": "Let me add.",
        "tool_calls": [{"function": {"name": "add", "arguments": {}}}],
        "reasoning_content": "Call add.",
    }
    empty_tool_step = {**tool_step, "content": None}

    result = with_reasoning_as_thinking([tool_step, empty_tool_step])

    assert "thinking" not in result[0]
    assert result[1]["thinking"] == "Call add."


def test_with_reasoning_as_thinking_returns_input_when_nothing_changes():
    messages = [
        {"role": "assistant", "content": "4"},
        {
            "role": "assistant",
            "content": "4",
            "thinking": "Own.",
            "reasoning_content": "x",
        },
    ]

    assert with_reasoning_as_thinking(messages) is messages


def test_with_reasoning_as_thinking_fills_a_thinking_key_set_to_none():
    # Hugging Face datasets give every message every key, filling missing ones
    # with None.
    messages = [
        {
            "role": "assistant",
            "content": "4",
            "thinking": None,
            "reasoning_content": "x",
        }
    ]

    assert with_reasoning_as_thinking(messages)[0]["thinking"] == "x"


def test_apply_chat_template_inputs_renders_reasoning_for_thinking_templates():
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="2+2?"),
            Message(role=Role.ASSISTANT, content="4", reasoning_content="Add them."),
        ]
    )

    chat_input, tools = apply_chat_template_inputs(
        _tokenizer(_THINKING_TEMPLATE),  # type: ignore[arg-type]
        conversation,
    )

    assert tools is None
    assert _render(chat_input) == "2+2?|<analysis>Add them.</analysis>4|"


def test_apply_chat_template_inputs_ignores_reasoning_content_templates():
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="2+2?"),
            Message(role=Role.ASSISTANT, content="4", reasoning_content="Add them."),
        ]
    )

    chat_input, _ = apply_chat_template_inputs(
        _tokenizer(_REASONING_CONTENT_TEMPLATE),  # type: ignore[arg-type]
        conversation,
    )

    messages = (
        chat_input.messages if isinstance(chat_input, Conversation) else chat_input
    )
    assert all("thinking" not in dict(m) for m in messages)


def test_apply_chat_template_inputs_copies_reasoning_on_the_tool_path():
    tool_call = ToolCall(id="c1", function=FunctionCall(name="add", arguments="{}"))
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="2+2?"),
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[tool_call],
                reasoning_content="Call add.",
            ),
            Message(role=Role.TOOL, content="4", tool_call_id="c1"),
            Message(role=Role.ASSISTANT, content="4", reasoning_content="Add them."),
        ]
    )

    with patch(
        "oumi.core.tokenizers.utils.detect_chat_template_tool_format",
        return_value=ChatTemplateToolFormat("mapping", "null"),
    ):
        chat_input, _ = apply_chat_template_inputs(
            _tokenizer(_THINKING_TEMPLATE),  # type: ignore[arg-type]
            conversation,
        )

    assert isinstance(chat_input, list)
    assert [m.get("thinking") for m in chat_input] == [
        None,
        "Call add.",
        None,
        "Add them.",
    ]
