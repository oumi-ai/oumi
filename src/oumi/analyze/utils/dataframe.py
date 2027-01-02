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

"""DataFrame conversion utilities for typed analysis results."""

import logging
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd
from pydantic import BaseModel

from oumi.analyze.base import BaseAnalyzer
from oumi.core.types.conversation import Conversation

logger = logging.getLogger(__name__)


def _has_custom_serializers(model_cls: type[BaseModel]) -> bool:
    """Return True if a Pydantic model defines custom field/model serializers."""
    decorators = getattr(model_cls, "__pydantic_decorators__", None)
    if decorators is None:
        return True
    return bool(
        getattr(decorators, "field_serializers", None)
        or getattr(decorators, "model_serializers", None)
    )


def _set_col_value(
    columns: dict[str, list[Any]], col_name: str, row_idx: int, value: Any
) -> None:
    """Assign ``value`` at ``row_idx`` in column ``col_name``, backfilling with None."""
    col = columns.get(col_name)
    if col is None:
        col = [None] * row_idx
        columns[col_name] = col
    col.append(value)


def _append_model_to_columns(
    columns: dict[str, list[Any]],
    result: BaseModel | dict[str, Any],
    prefix: str,
    row_idx: int,
    field_specs: list[tuple[str, str]] | None = None,
) -> None:
    """Append fields from a result object/dict into columnar lists at ``row_idx``."""
    if isinstance(result, dict):
        for field_name, value in result.items():
            column_name = f"{prefix}__{field_name}"
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    _set_col_value(
                        columns, f"{column_name}__{nested_key}", row_idx, nested_value
                    )
            elif (
                isinstance(value, list)
                and len(value) > 0
                and isinstance(value[0], dict)
            ):
                logger.debug(f"Skipping complex field {column_name}: list of dicts")
            else:
                _set_col_value(columns, column_name, row_idx, value)
        return

    if field_specs is not None:
        for field_name, column_name in field_specs:
            value = getattr(result, field_name)
            if isinstance(value, dict):
                for nested_key, nested_value in value.items():
                    _set_col_value(
                        columns, f"{column_name}__{nested_key}", row_idx, nested_value
                    )
            elif isinstance(value, list) and value and isinstance(value[0], dict):
                logger.debug(f"Skipping complex field {column_name}: list of dicts")
            else:
                _set_col_value(columns, column_name, row_idx, value)
        return

    for field_name, value in result.model_dump().items():
        column_name = f"{prefix}__{field_name}"
        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                _set_col_value(
                    columns, f"{column_name}__{nested_key}", row_idx, nested_value
                )
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
            logger.debug(f"Skipping complex field {column_name}: list of dicts")
        else:
            _set_col_value(columns, column_name, row_idx, value)


def _build_direct_field_specs(
    model_cls: type[BaseModel], prefix: str
) -> list[tuple[str, str]] | None:
    """Build fast direct-attribute extraction specs when no custom serializers exist."""
    if _has_custom_serializers(model_cls):
        return None
    return [
        (field_name, f"{prefix}__{field_name}") for field_name in model_cls.model_fields
    ]


_SCALAR_TYPES = (int, float, str, bool, type(None))


def _append_model_to_prebound_columns(
    analyzer_cols: dict[str, list[Any]],
    prebound: list[tuple[str, str, list[Any]]],
    skipped_cols: set[str],
    result: BaseModel,
    row_idx: int,
) -> None:
    """Append fields from a BaseModel into pre-bound column lists at ``row_idx``."""
    for field_name, column_name, col_list in prebound:
        value = getattr(result, field_name)
        if type(value) in _SCALAR_TYPES:
            if not col_list:
                if row_idx:
                    col_list.extend([None] * row_idx)
                analyzer_cols[column_name] = col_list
            col_list.append(value)
        elif isinstance(value, dict):
            if col_list:
                col_list.append(None)
            for nested_key, nested_value in value.items():
                _set_col_value(
                    analyzer_cols, f"{column_name}__{nested_key}", row_idx, nested_value
                )
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            logger.debug(f"Skipping complex field {column_name}: list of dicts")
            if not col_list:
                skipped_cols.add(column_name)
            else:
                col_list.append(None)
        else:
            if not col_list:
                if row_idx:
                    col_list.extend([None] * row_idx)
                analyzer_cols[column_name] = col_list
            col_list.append(value)


def _finalize_analyzer_columns(
    columns: dict[str, list[Any]],
    analyzer_cols: dict[str, list[Any]],
    skipped_cols: set[str],
    expected_len: int,
    empty_conv_indices: list[int] | None = None,
) -> None:
    """Merge an analyzer's populated column lists into ``columns``."""
    for col_name, col_list in analyzer_cols.items():
        if col_name not in skipped_cols and col_list:
            if empty_conv_indices:
                for idx in empty_conv_indices:
                    col_list.insert(idx, None)
            if len(col_list) == expected_len:
                columns[col_name] = col_list


def to_analysis_dataframe(
    conversations: list[Conversation],
    results: Mapping[str, Sequence[BaseModel] | BaseModel],
    message_to_conversation_idx: list[int] | None = None,
) -> pd.DataFrame:
    """Convert typed analysis results to a pandas DataFrame.

    Creates a DataFrame with one row per conversation, with columns for
    conversation metadata and all analyzer metrics. Analyzer field names
    are prefixed with the analyzer name to avoid collisions.

    Example:
        >>> results = {"LengthAnalyzer": [LengthMetrics(...), LengthMetrics(...)]}
        >>> df = to_analysis_dataframe(conversations, results)
        >>> print(df.columns.tolist())
        ['conversation_id', 'conversation_index', 'num_messages',
         'length__total_chars', 'length__total_words', ...]

    Args:
        conversations: List of conversations that were analyzed.
        results: Dictionary mapping analyzer names to results.
            - For per-conversation results: list of BaseModel (len = num conversations)
            - For message-level results: list of BaseModel (len = num messages)
            - For dataset-level results: single BaseModel (will be repeated)
        message_to_conversation_idx: Optional mapping from message index to
            conversation index. Required for proper aggregation of message-level
            results. If provided, message-level results will be aggregated per
            conversation.

    Returns:
        DataFrame with conversation metadata and all metrics as columns.
    """
    num_conversations = len(conversations)
    if num_conversations == 0:
        return pd.DataFrame()

    total_messages = sum(len(conv.messages) for conv in conversations)

    col_conv_index: list[int] = list(range(num_conversations))
    col_conv_id: list[str] = [
        conv.conversation_id or f"conv_{i}" for i, conv in enumerate(conversations)
    ]
    col_num_messages: list[int] = [len(conv.messages) for conv in conversations]

    columns: dict[str, list[Any]] = {
        "conversation_index": col_conv_index,
        "conversation_id": col_conv_id,
        "num_messages": col_num_messages,
    }

    # Built once, when the first message-level results are found.
    conversation_to_message_idx: dict[int, list[int]] | None = None

    for analyzer_name, analyzer_results in results.items():
        prefix = _get_column_prefix(analyzer_name)

        if isinstance(analyzer_results, list):
            result_count = len(analyzer_results)

            if result_count == num_conversations:
                first_item = analyzer_results[0] if result_count > 0 else None
                field_specs = (
                    _build_direct_field_specs(type(first_item), prefix)
                    if isinstance(first_item, BaseModel)
                    else None
                )
                if field_specs is not None:
                    prebound = [(fn, cn, []) for fn, cn in field_specs]
                    analyzer_cols: dict[str, list[Any]] = {}
                    skipped_cols: set[str] = set()
                    for i, result in enumerate(analyzer_results):
                        if type(result) is type(first_item):
                            _append_model_to_prebound_columns(
                                analyzer_cols, prebound, skipped_cols, result, i
                            )
                        else:
                            _append_model_to_columns(analyzer_cols, result, prefix, i)
                    _finalize_analyzer_columns(
                        columns, analyzer_cols, skipped_cols, num_conversations
                    )
                else:
                    for i, result in enumerate(analyzer_results):
                        _append_model_to_columns(columns, result, prefix, i)

            elif result_count == total_messages and message_to_conversation_idx:
                if conversation_to_message_idx is None:
                    conversation_to_message_idx = _group_messages_by_conversation(
                        message_to_conversation_idx
                    )
                first_item = analyzer_results[0] if result_count > 0 else None
                field_specs = (
                    _build_direct_field_specs(type(first_item), prefix)
                    if isinstance(first_item, BaseModel)
                    else None
                )
                count_col_name = f"{prefix}__message_count"
                count_col: list[Any] = []
                if field_specs is not None:
                    prebound = [(fn, cn, []) for fn, cn in field_specs]
                    analyzer_cols = {}
                    skipped_cols = set()
                    empty_conv_indices: list[int] | None = None
                    populated_count = 0
                    for i in range(num_conversations):
                        msg_indices = conversation_to_message_idx.get(i)
                        if msg_indices:
                            result = analyzer_results[msg_indices[0]]
                            if type(result) is type(first_item):
                                _append_model_to_prebound_columns(
                                    analyzer_cols,
                                    prebound,
                                    skipped_cols,
                                    result,
                                    populated_count,
                                )
                            else:
                                _append_model_to_columns(
                                    analyzer_cols, result, prefix, i
                                )
                            populated_count += 1
                            count_col.append(len(msg_indices))
                        else:
                            if empty_conv_indices is None:
                                empty_conv_indices = [i]
                            else:
                                empty_conv_indices.append(i)
                            count_col.append(None)
                    _finalize_analyzer_columns(
                        columns,
                        analyzer_cols,
                        skipped_cols,
                        num_conversations,
                        empty_conv_indices,
                    )
                    if any(v is not None for v in count_col):
                        columns[count_col_name] = count_col
                else:
                    existing_keys = set(columns.keys())
                    for i in range(num_conversations):
                        msg_indices = conversation_to_message_idx.get(i)
                        if msg_indices:
                            _append_model_to_columns(
                                columns,
                                analyzer_results[msg_indices[0]],
                                prefix,
                                i,
                            )
                            _set_col_value(columns, count_col_name, i, len(msg_indices))
                    for col_name, col_values in columns.items():
                        if col_name not in existing_keys:
                            while len(col_values) < num_conversations:
                                col_values.append(None)

            elif result_count > 0:
                logger.warning(
                    f"Analyzer '{analyzer_name}' returned {result_count} "
                    f"results for {num_conversations} conversations "
                    f"(expected equal "
                    f"counts or {total_messages} for message-level). Some "
                    "conversations may have missing metric values.",
                )
                first_item = analyzer_results[0]
                field_specs = (
                    _build_direct_field_specs(type(first_item), prefix)
                    if isinstance(first_item, BaseModel)
                    else None
                )
                existing_keys = set(columns.keys())
                for i in range(result_count):
                    _append_model_to_columns(
                        columns, analyzer_results[i], prefix, i, field_specs
                    )
                if result_count < num_conversations:
                    pad_tail = [None] * (num_conversations - result_count)
                    for col_name, col_values in columns.items():
                        if col_name not in existing_keys:
                            col_values.extend(pad_tail)
            else:
                logger.warning(
                    f"Analyzer '{analyzer_name}' returned {result_count} "
                    f"results for {num_conversations} conversations. "
                    f"Conversations "
                    f"{result_count}-{num_conversations - 1} will have "
                    "missing values.",
                )

        elif isinstance(analyzer_results, BaseModel):
            field_specs = _build_direct_field_specs(type(analyzer_results), prefix)
            if field_specs is not None:
                for field_name, column_name in field_specs:
                    value = getattr(analyzer_results, field_name)
                    if isinstance(value, dict):
                        for nested_key, nested_value in value.items():
                            columns[f"{column_name}__{nested_key}"] = [
                                nested_value
                            ] * num_conversations
                    elif (
                        isinstance(value, list) and value and isinstance(value[0], dict)
                    ):
                        logger.debug(
                            f"Skipping complex field {column_name}: list of dicts"
                        )
                    else:
                        columns[column_name] = [value] * num_conversations
            else:
                dumped = analyzer_results.model_dump()
                for field_name, value in dumped.items():
                    column_name = f"{prefix}__{field_name}"
                    if isinstance(value, dict):
                        for nested_key, nested_value in value.items():
                            columns[f"{column_name}__{nested_key}"] = [
                                nested_value
                            ] * num_conversations
                    elif (
                        isinstance(value, list)
                        and len(value) > 0
                        and isinstance(value[0], dict)
                    ):
                        logger.debug(
                            f"Skipping complex field {column_name}: list of dicts"
                        )
                    else:
                        columns[column_name] = [value] * num_conversations

    return pd.DataFrame(columns)


def to_message_dataframe(
    conversations: list[Conversation],
    results: Mapping[str, Sequence[BaseModel]],
) -> pd.DataFrame:
    """Convert message-level analysis results to a pandas DataFrame.

    Creates a DataFrame with one row per message, including conversation
    context and message-level metrics.

    Args:
        conversations: List of conversations that were analyzed.
        results: Dictionary mapping analyzer names to message-level results.
            Must have one result per message (flattened across conversations).

    Returns:
        DataFrame with one row per message.
    """
    col_conv_index: list[int] = []
    col_conv_id: list[str] = []
    col_msg_index: list[int] = []
    col_msg_id: list[str] = []
    col_role: list[str] = []
    col_text: list[str] = []

    get_text = BaseAnalyzer.get_text_content
    for conv_idx, conv in enumerate(conversations):
        conv_id = conv.conversation_id or f"conv_{conv_idx}"
        for msg_idx, message in enumerate(conv.messages):
            col_conv_index.append(conv_idx)
            col_conv_id.append(conv_id)
            col_msg_index.append(msg_idx)
            col_msg_id.append(message.id or f"msg_{conv_idx}_{msg_idx}")
            col_role.append(message.role.value)
            content = message.content
            col_text.append(
                content
                if isinstance(content, str) and not message.tool_calls
                else get_text(message)
            )

    total_rows = len(col_conv_index)
    columns: dict[str, list[Any]] = {
        "conversation_index": col_conv_index,
        "conversation_id": col_conv_id,
        "message_index": col_msg_index,
        "message_id": col_msg_id,
        "role": col_role,
        "text_content": col_text,
    }

    for analyzer_name, analyzer_results in results.items():
        prefix = _get_column_prefix(analyzer_name)
        result_count = len(analyzer_results)
        limit = min(result_count, total_rows)
        if limit == 0:
            continue
        first_item = analyzer_results[0]
        field_specs = (
            _build_direct_field_specs(type(first_item), prefix)
            if isinstance(first_item, BaseModel)
            else None
        )
        if field_specs is not None:
            prebound = [(fn, cn, []) for fn, cn in field_specs]
            analyzer_cols: dict[str, list[Any]] = {}
            skipped_cols: set[str] = set()
            for i in range(limit):
                result = analyzer_results[i]
                if type(result) is type(first_item):
                    _append_model_to_prebound_columns(
                        analyzer_cols, prebound, skipped_cols, result, i
                    )
                else:
                    _append_model_to_columns(analyzer_cols, result, prefix, i)
            if limit < total_rows:
                pad_tail = [None] * (total_rows - limit)
                for col_list in analyzer_cols.values():
                    col_list.extend(pad_tail)
            _finalize_analyzer_columns(columns, analyzer_cols, skipped_cols, total_rows)
        else:
            for i in range(limit):
                _append_model_to_columns(columns, analyzer_results[i], prefix, i)

    return pd.DataFrame(columns)


def _group_messages_by_conversation(
    message_to_conversation_idx: list[int],
) -> dict[int, list[int]]:
    """Map each conversation index to the indices of its messages."""
    conversation_to_message_idx: dict[int, list[int]] = defaultdict(list)
    for msg_idx, conv_idx in enumerate(message_to_conversation_idx):
        conversation_to_message_idx[conv_idx].append(msg_idx)
    return conversation_to_message_idx


def _get_column_prefix(analyzer_name: str) -> str:
    """Convert analyzer name to lowercase column prefix."""
    name = analyzer_name
    for suffix in ["Analyzer", "Metrics"]:
        if name.endswith(suffix):
            name = name[: -len(suffix)]

    return name.lower()


def _add_result_to_row(
    row: dict[str, Any],
    result: BaseModel | dict[str, Any],
    prefix: str,
) -> None:
    """Add fields from result model to row with prefixed column names."""
    if isinstance(result, dict):
        result_dict = result
    else:
        result_dict = result.model_dump()

    for field_name, value in result_dict.items():
        column_name = f"{prefix}__{field_name}"

        if isinstance(value, dict):
            for nested_key, nested_value in value.items():
                row[f"{column_name}__{nested_key}"] = nested_value
        elif isinstance(value, list) and len(value) > 0 and isinstance(value[0], dict):
            logger.debug(f"Skipping complex field {column_name}: list of dicts")
        else:
            row[column_name] = value


def results_to_dict(
    results: Mapping[str, Sequence[BaseModel] | BaseModel],
) -> dict[str, list[dict[str, Any]] | dict[str, Any]]:
    """Convert typed results to a serializable dictionary.

    Useful for saving results to JSON or other formats.

    Args:
        results: Dictionary of analyzer results.

    Returns:
        Dictionary with Pydantic models converted to dicts.
    """
    output: dict[str, list[dict[str, Any]] | dict[str, Any]] = {}

    for name, result in results.items():
        if isinstance(result, list):
            output[name] = [r.model_dump() for r in result]
        elif isinstance(result, BaseModel):
            output[name] = result.model_dump()

    return output
