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

"""Data quality analyzer implementation."""

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from oumi.analyze.base import ConversationAnalyzer
from oumi.core.registry import register_sample_analyzer
from oumi.core.types.conversation import ContentItem, Conversation, Message, Role, Type

__all__ = ["DataQualityMetrics", "DataQualityAnalyzer"]

# Invalid serialization patterns: (regex, display_name)
_INVALID_VALUE_PATTERNS = [
    (re.compile(r"\bNaN\b"), "NaN"),
    (re.compile(r"\bnan\b"), "nan"),
    (re.compile(r"\bnull\b"), "null"),
    (re.compile(r"\bNone\b"), "None"),
    (re.compile(r"\bundefined\b"), "undefined"),
]
_INVALID_VALUE_PATTERN = re.compile(r"\b(NaN|nan|null|None|undefined)\b")
_NUM_INVALID_PATTERNS = len(_INVALID_VALUE_PATTERNS)


def _append_json_text(value: Any, parts: list[str]) -> None:
    """Append non-null text tokens from a parsed JSON value into ``parts``."""
    if value is None:
        return
    if isinstance(value, dict):
        for k, v in value.items():
            parts.append(str(k))
            _append_json_text(v, parts)
    elif isinstance(value, list):
        for item in value:
            _append_json_text(item, parts)
    else:
        parts.append(str(value))


def _get_json_text(value: Any) -> str:
    """Returns the text of a parsed JSON value, leaving out nulls."""
    if value is None:
        return ""
    parts: list[str] = []
    _append_json_text(value, parts)
    return " ".join(parts)


def _get_text_for_invalid_values(message: Message) -> str:
    """Returns the text of a message to search for invalid serialized values.

    Tool call arguments are JSON, where null is a valid value. It is left out, so that
    only values that were serialized as strings (e.g. "null") are found.
    """
    if not message.tool_calls:
        return ConversationAnalyzer.get_text_content(message)

    parts: list[str] = []
    content = message.content
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        for item in content:
            if (
                isinstance(item, ContentItem)
                and item.type == Type.TEXT
                and isinstance(item.content, str)
            ):
                parts.append(item.content)

    for tool_call in message.tool_calls:
        arguments = tool_call.function.arguments
        try:
            # NaN is not valid JSON, but Python parses it. Keep it as text.
            parsed = json.loads(arguments, parse_constant=str)
            arguments = _get_json_text(parsed)
        except json.JSONDecodeError:
            pass  # Search malformed JSON as is.
        parts.append(arguments)
    return " ".join(parts)


class DataQualityMetrics(BaseModel):
    """Result model for data quality checks on a conversation.

    Example:
        >>> result = DataQualityMetrics(
        ...     has_non_alternating_turns=False,
        ...     has_no_user_message=False,
        ...     has_system_message_not_at_start=False,
        ...     has_empty_turns=False,
        ...     empty_turn_count=0,
        ...     has_invalid_values=False,
        ...     invalid_value_patterns=[],
        ... )
        >>> print(result.has_non_alternating_turns)
        False
    """

    has_non_alternating_turns: bool = Field(
        description=(
            "True if non-system messages contain a consecutive same-role pair "
            "other than tool->tool (consecutive tool results from parallel tool "
            "calls are valid)"
        )
    )
    has_no_user_message: bool = Field(
        description=(
            "True if the conversation contains no user message "
            "(including empty conversations)"
        )
    )
    has_system_message_not_at_start: bool = Field(
        description=(
            "True if any system message appears after position 0 in the conversation"
        )
    )
    has_empty_turns: bool = Field(
        description="True if any message has empty or whitespace-only content"
    )
    empty_turn_count: int = Field(
        description="Number of messages with empty or whitespace-only content"
    )
    has_invalid_values: bool = Field(
        description=(
            "True if any message contains values serialized as strings "
            "(e.g. 'NaN', 'null', 'None', 'undefined')"
        )
    )
    invalid_value_patterns: list[str] = Field(
        description="List of invalid value patterns found across all messages"
    )


@register_sample_analyzer("quality")
class DataQualityAnalyzer(ConversationAnalyzer[DataQualityMetrics]):
    """Analyzer for basic data quality checks on conversations.

    Checks for five common data quality issues without requiring an LLM:
    - Non-alternating user/assistant message patterns
    - Missing user messages
    - System messages not at the start of the conversation
    - Empty or whitespace-only turns
    - Values serialized as strings (NaN, null, None, undefined)

    Example:
        >>> from oumi.analyze.analyzers.quality import DataQualityAnalyzer
        >>> from oumi.core.types.conversation import Conversation, Message, Role
        >>>
        >>> analyzer = DataQualityAnalyzer()
        >>> conversation = Conversation(messages=[
        ...     Message(role=Role.USER, content="Hello"),
        ...     Message(role=Role.ASSISTANT, content="Hi there!"),
        ... ])
        >>> result = analyzer.analyze(conversation)
        >>> print(result.has_non_alternating_turns)
        False
    """

    _result_model = DataQualityMetrics

    @classmethod
    def get_config_schema(cls) -> dict:
        """Get JSON schema for DataQualityAnalyzer configuration."""
        return {"properties": {}}

    def analyze(self, conversation: Conversation) -> DataQualityMetrics:
        """Analyze data quality for a conversation.

        Args:
            conversation: The conversation to analyze.

        Returns:
            DataQualityMetrics with the quality check results.
        """
        messages = conversation.messages

        has_non_alternating = False
        has_user = False
        has_system_not_at_start = False
        empty_count = 0
        patterns_found: set[str] = set()
        prev_non_system_role: Role | None = None
        search_invalid = _INVALID_VALUE_PATTERN.search
        finditer_invalid = _INVALID_VALUE_PATTERN.finditer

        for idx, message in enumerate(messages):
            role = message.role
            if role == Role.USER:
                has_user = True
            elif role == Role.SYSTEM and idx > 0:
                has_system_not_at_start = True

            if role != Role.SYSTEM:
                if (
                    prev_non_system_role is not None
                    and role == prev_non_system_role
                    and role != Role.TOOL
                ):
                    has_non_alternating = True
                prev_non_system_role = role

            content = message.content
            if (
                isinstance(content, str)
                and not message.tool_calls
                and len(patterns_found) < _NUM_INVALID_PATTERNS
            ):
                if not content.strip():
                    empty_count += 1
                match = search_invalid(content)
                if match is not None:
                    patterns_found.add(match.group(1))
                    if len(patterns_found) < _NUM_INVALID_PATTERNS:
                        for m in finditer_invalid(content):
                            patterns_found.add(m.group(1))
                            if len(patterns_found) == _NUM_INVALID_PATTERNS:
                                break
                continue

            text = (
                content
                if isinstance(content, str) and not message.tool_calls
                else _get_text_for_invalid_values(message)
            )
            if not text.strip():
                empty_count += 1
            if len(patterns_found) < _NUM_INVALID_PATTERNS:
                match = search_invalid(text)
                if match is not None:
                    patterns_found.add(match.group(1))
                    if len(patterns_found) < _NUM_INVALID_PATTERNS:
                        for m in finditer_invalid(text):
                            patterns_found.add(m.group(1))
                            if len(patterns_found) == _NUM_INVALID_PATTERNS:
                                break

        return DataQualityMetrics(
            has_non_alternating_turns=has_non_alternating,
            has_no_user_message=not has_user,
            has_system_message_not_at_start=has_system_not_at_start,
            has_empty_turns=empty_count > 0,
            empty_turn_count=empty_count,
            has_invalid_values=len(patterns_found) > 0,
            invalid_value_patterns=sorted(patterns_found),
        )
