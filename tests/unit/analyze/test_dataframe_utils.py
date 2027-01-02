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

"""Tests for DataFrame conversion utilities."""

import pandas as pd
import pytest
from pydantic import BaseModel

from oumi.analyze.utils.dataframe import (
    _add_result_to_row,
    _get_column_prefix,
    results_to_dict,
    to_analysis_dataframe,
    to_message_dataframe,
)
from oumi.core.types.conversation import Conversation, Message, Role

# -----------------------------------------------------------------------------
# Test Result Models
# -----------------------------------------------------------------------------


class SimpleMetrics(BaseModel):
    """Simple metrics for testing."""

    score: int
    name: str


class MetricsWithList(BaseModel):
    """Metrics containing a list field."""

    values: list[int]
    total: int


class MetricsWithNested(BaseModel):
    """Metrics with nested structure."""

    stats: dict[str, int]
    label: str


class DatasetMetrics(BaseModel):
    """Dataset-level metrics for testing."""

    total_count: int
    avg_score: float


class MessageMetrics(BaseModel):
    """Message-level metrics for testing."""

    char_count: int
    word_count: int


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def sample_conversations() -> list[Conversation]:
    """Create sample conversations for testing."""
    return [
        Conversation(
            conversation_id="conv1",
            messages=[
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.ASSISTANT, content="Hi there!"),
            ],
        ),
        Conversation(
            conversation_id="conv2",
            messages=[
                Message(role=Role.USER, content="How are you?"),
                Message(role=Role.ASSISTANT, content="I'm doing well, thanks!"),
                Message(role=Role.USER, content="Great!"),
            ],
        ),
    ]


@pytest.fixture
def conversation_without_id() -> list[Conversation]:
    """Create conversations without explicit IDs."""
    return [
        Conversation(
            messages=[
                Message(role=Role.USER, content="Test"),
            ],
        ),
    ]


# -----------------------------------------------------------------------------
# Tests: _get_column_prefix
# -----------------------------------------------------------------------------


def test_get_column_prefix_removes_analyzer_suffix():
    """Test that 'Analyzer' suffix is removed."""
    assert _get_column_prefix("LengthAnalyzer") == "length"
    assert _get_column_prefix("QualityAnalyzer") == "quality"
    assert _get_column_prefix("DataQualityAnalyzer") == "dataquality"


def test_get_column_prefix_removes_metrics_suffix():
    """Test that 'Metrics' suffix is removed."""
    assert _get_column_prefix("LengthMetrics") == "length"
    assert _get_column_prefix("TurnStatsMetrics") == "turnstats"


def test_get_column_prefix_no_suffix():
    """Test names without common suffixes."""
    assert _get_column_prefix("CustomName") == "customname"
    assert _get_column_prefix("MyChecker") == "mychecker"


def test_get_column_prefix_lowercase():
    """Test that result is always lowercase."""
    assert _get_column_prefix("UPPERCASE") == "uppercase"
    assert _get_column_prefix("MixedCase") == "mixedcase"


# -----------------------------------------------------------------------------
# Tests: _add_result_to_row
# -----------------------------------------------------------------------------


def test_add_result_to_row_scalar_fields():
    """Test adding scalar fields to a row."""
    row: dict = {}
    result = SimpleMetrics(score=85, name="test")

    _add_result_to_row(row, result, "simple")

    assert row["simple__score"] == 85
    assert row["simple__name"] == "test"


def test_add_result_to_row_list_field():
    """Test adding list fields to a row."""
    row: dict = {}
    result = MetricsWithList(values=[1, 2, 3], total=6)

    _add_result_to_row(row, result, "metrics")

    assert row["metrics__values"] == [1, 2, 3]
    assert row["metrics__total"] == 6


def test_add_result_to_row_nested_dict():
    """Test that nested dicts are flattened."""
    row: dict = {}
    result = MetricsWithNested(stats={"min": 0, "max": 100}, label="test")

    _add_result_to_row(row, result, "nested")

    assert row["nested__stats__min"] == 0
    assert row["nested__stats__max"] == 100
    assert row["nested__label"] == "test"


def test_add_result_to_row_preserves_existing():
    """Test that existing row data is preserved."""
    row: dict = {"existing_key": "existing_value"}
    result = SimpleMetrics(score=50, name="added")

    _add_result_to_row(row, result, "new")

    assert row["existing_key"] == "existing_value"
    assert row["new__score"] == 50


def test_add_result_to_row_handles_dict():
    """Test that raw dicts (from cache) are handled correctly."""
    row: dict = {}
    # Simulate cached result loaded from JSON (raw dict, not Pydantic model)
    cached_result = {"score": 75, "name": "from_cache"}

    _add_result_to_row(row, cached_result, "cached")

    assert row["cached__score"] == 75
    assert row["cached__name"] == "from_cache"


# -----------------------------------------------------------------------------
# Tests: to_analysis_dataframe
# -----------------------------------------------------------------------------


def test_to_analysis_dataframe_basic(sample_conversations: list[Conversation]):
    """Test basic DataFrame creation."""
    results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="first"),
            SimpleMetrics(score=90, name="second"),
        ]
    }

    result_df = to_analysis_dataframe(sample_conversations, results)

    assert len(result_df) == 2
    assert "conversation_id" in result_df.columns
    assert "conversation_index" in result_df.columns
    assert "num_messages" in result_df.columns
    assert "simple__score" in result_df.columns
    assert "simple__name" in result_df.columns


def test_to_analysis_dataframe_conversation_metadata(
    sample_conversations: list[Conversation],
):
    """Test that conversation metadata is correct."""
    result_df = to_analysis_dataframe(sample_conversations, {})

    assert result_df.iloc[0]["conversation_id"] == "conv1"
    assert result_df.iloc[0]["conversation_index"] == 0
    assert result_df.iloc[0]["num_messages"] == 2

    assert result_df.iloc[1]["conversation_id"] == "conv2"
    assert result_df.iloc[1]["conversation_index"] == 1
    assert result_df.iloc[1]["num_messages"] == 3


def test_to_analysis_dataframe_fallback_conversation_id(
    conversation_without_id: list[Conversation],
):
    """Test fallback ID when conversation has no ID."""
    result_df = to_analysis_dataframe(conversation_without_id, {})

    assert result_df.iloc[0]["conversation_id"] == "conv_0"


def test_to_analysis_dataframe_dataset_level_result(
    sample_conversations: list[Conversation],
):
    """Test that dataset-level results are repeated for each row."""
    results = {
        "DatasetAnalyzer": DatasetMetrics(total_count=100, avg_score=75.5),
    }

    result_df = to_analysis_dataframe(sample_conversations, results)

    # Dataset-level result should appear in both rows
    assert result_df.iloc[0]["dataset__total_count"] == 100
    assert result_df.iloc[0]["dataset__avg_score"] == 75.5
    assert result_df.iloc[1]["dataset__total_count"] == 100
    assert result_df.iloc[1]["dataset__avg_score"] == 75.5


def test_to_analysis_dataframe_message_level_result(
    sample_conversations: list[Conversation],
):
    """Test that message-level results are matched to their conversation."""
    conversations = [
        sample_conversations[0],
        Conversation(conversation_id="empty", messages=[]),
        sample_conversations[1],
    ]
    results = {
        "MessageAnalyzer": [
            MessageMetrics(char_count=i, word_count=i * 10) for i in range(5)
        ],
    }

    result_df = to_analysis_dataframe(
        conversations, results, message_to_conversation_idx=[0, 0, 2, 2, 2]
    )

    # Each row has the metrics of the conversation's first message.
    with_messages = result_df[result_df["conversation_id"] != "empty"]
    assert with_messages["message__char_count"].tolist() == [0, 2]
    assert with_messages["message__word_count"].tolist() == [0, 20]
    assert with_messages["message__message_count"].tolist() == [2, 3]

    empty = result_df[result_df["conversation_id"] == "empty"].iloc[0]
    assert pd.isna(empty["message__char_count"])
    assert pd.isna(empty["message__message_count"])


@pytest.mark.parametrize(
    "results_per_conversation, expected_scans",
    [
        (2, 1),  # Message-level results: scanned once, not for every conversation.
        (1, 0),  # Conversation-level results: not needed.
    ],
)
def test_to_analysis_dataframe_message_index_scans(
    results_per_conversation: int, expected_scans: int
):
    """Test that the message index is scanned at most once, and only if needed."""

    class CountingList(list):
        num_scans = 0

        def __iter__(self):
            self.num_scans += 1
            return super().__iter__()

    num_conversations = 50
    conversations = [
        Conversation(
            messages=[
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.ASSISTANT, content="Hi there!"),
            ]
        )
        for _ in range(num_conversations)
    ]
    message_to_conversation_idx = CountingList(
        conv_idx for conv_idx in range(num_conversations) for _ in range(2)
    )
    results = {
        "TestAnalyzer": [
            MessageMetrics(char_count=1, word_count=1)
            for _ in range(num_conversations * results_per_conversation)
        ],
    }

    to_analysis_dataframe(
        conversations,
        results,
        message_to_conversation_idx=message_to_conversation_idx,
    )

    assert message_to_conversation_idx.num_scans == expected_scans


def test_to_analysis_dataframe_multiple_analyzers(
    sample_conversations: list[Conversation],
):
    """Test multiple analyzers in results."""
    results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="a"),
            SimpleMetrics(score=90, name="b"),
        ],
        "ListAnalyzer": [
            MetricsWithList(values=[1, 2], total=3),
            MetricsWithList(values=[4, 5], total=9),
        ],
    }

    result_df = to_analysis_dataframe(sample_conversations, results)

    assert "simple__score" in result_df.columns
    assert "list__values" in result_df.columns


def test_to_analysis_dataframe_empty_conversations():
    """Test with empty conversation list."""
    result_df = to_analysis_dataframe([], {})

    assert len(result_df) == 0


def test_to_analysis_dataframe_empty_results(
    sample_conversations: list[Conversation],
):
    """Test with empty results dictionary."""
    result_df = to_analysis_dataframe(sample_conversations, {})

    assert len(result_df) == 2
    assert "conversation_id" in result_df.columns
    # Only metadata columns, no analyzer columns
    assert len(result_df.columns) == 3


# -----------------------------------------------------------------------------
# Tests: to_message_dataframe
# -----------------------------------------------------------------------------


def test_to_message_dataframe_basic(sample_conversations: list[Conversation]):
    """Test basic message-level DataFrame creation."""
    # 5 total messages: 2 in conv1 + 3 in conv2
    results = {
        "MessageAnalyzer": [
            MessageMetrics(char_count=5, word_count=1),  # "Hello"
            MessageMetrics(char_count=10, word_count=2),  # "Hi there!"
            MessageMetrics(char_count=12, word_count=3),  # "How are you?"
            MessageMetrics(char_count=22, word_count=4),  # "I'm doing well, thanks!"
            MessageMetrics(char_count=6, word_count=1),  # "Great!"
        ],
    }

    result_df = to_message_dataframe(sample_conversations, results)

    assert len(result_df) == 5
    assert "conversation_id" in result_df.columns
    assert "message_index" in result_df.columns
    assert "role" in result_df.columns
    assert "text_content" in result_df.columns
    assert "message__char_count" in result_df.columns


def test_to_message_dataframe_message_metadata(
    sample_conversations: list[Conversation],
):
    """Test that message metadata is correct."""
    result_df = to_message_dataframe(sample_conversations, {})

    # First message of first conversation
    assert result_df.iloc[0]["conversation_id"] == "conv1"
    assert result_df.iloc[0]["conversation_index"] == 0
    assert result_df.iloc[0]["message_index"] == 0
    assert result_df.iloc[0]["role"] == "user"
    assert result_df.iloc[0]["text_content"] == "Hello"

    # Second message of first conversation
    assert result_df.iloc[1]["message_index"] == 1
    assert result_df.iloc[1]["role"] == "assistant"

    # First message of second conversation
    assert result_df.iloc[2]["conversation_id"] == "conv2"
    assert result_df.iloc[2]["conversation_index"] == 1
    assert result_df.iloc[2]["message_index"] == 0


def test_to_message_dataframe_empty_conversations():
    """Test with empty conversation list."""
    result_df = to_message_dataframe([], {})

    assert len(result_df) == 0


# -----------------------------------------------------------------------------
# Tests: results_to_dict
# -----------------------------------------------------------------------------


def test_results_to_dict_list_results():
    """Test converting list results to dict."""
    results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="a"),
            SimpleMetrics(score=90, name="b"),
        ],
    }

    output = results_to_dict(results)

    assert "SimpleAnalyzer" in output
    assert isinstance(output["SimpleAnalyzer"], list)
    assert len(output["SimpleAnalyzer"]) == 2
    assert output["SimpleAnalyzer"][0]["score"] == 80
    assert output["SimpleAnalyzer"][1]["score"] == 90


def test_results_to_dict_single_result():
    """Test converting single (dataset-level) result to dict."""
    results = {
        "DatasetAnalyzer": DatasetMetrics(total_count=100, avg_score=75.5),
    }

    output = results_to_dict(results)

    assert "DatasetAnalyzer" in output
    assert isinstance(output["DatasetAnalyzer"], dict)
    assert output["DatasetAnalyzer"]["total_count"] == 100
    assert output["DatasetAnalyzer"]["avg_score"] == 75.5


def test_results_to_dict_mixed_results():
    """Test converting mixed list and single results."""
    results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="a"),
        ],
        "DatasetAnalyzer": DatasetMetrics(total_count=50, avg_score=60.0),
    }

    output = results_to_dict(results)

    assert isinstance(output["SimpleAnalyzer"], list)
    assert isinstance(output["DatasetAnalyzer"], dict)


def test_results_to_dict_empty():
    """Test with empty results."""
    output = results_to_dict({})
    assert output == {}


def test_to_analysis_dataframe_short_results_padded_with_nan(
    sample_conversations: list[Conversation],
):
    """Short analyzer result lists pad remaining conversation rows with NaN."""
    convs = [
        *sample_conversations,
        Conversation(
            conversation_id="conv3",
            messages=[Message(role=Role.USER, content="Extra")],
        ),
    ]
    results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="first"),
            SimpleMetrics(score=90, name="second"),
        ],
    }

    result_df = to_analysis_dataframe(convs, results)
    assert len(result_df) == 3
    assert result_df["simple__score"].iloc[0] == 80
    assert result_df["simple__score"].iloc[1] == 90
    assert pd.isna(result_df["simple__score"].iloc[2])
    assert pd.isna(result_df["simple__name"].iloc[2])


def test_to_analysis_dataframe_model_matches_cached_dict(
    sample_conversations: list[Conversation],
):
    """Direct BaseModel extraction produces identical DataFrames to raw dict input."""
    model_results = {
        "SimpleAnalyzer": [
            SimpleMetrics(score=80, name="a"),
            SimpleMetrics(score=90, name="b"),
        ],
        "NestedAnalyzer": [
            MetricsWithNested(stats={"min": 1, "max": 5}, label="x"),
            MetricsWithNested(stats={"min": 2, "max": 6}, label="y"),
        ],
    }
    dict_results = results_to_dict(model_results)

    df_model = to_analysis_dataframe(sample_conversations, model_results)
    df_dict = to_analysis_dataframe(sample_conversations, dict_results)
    pd.testing.assert_frame_equal(df_model, df_dict)


def test_to_message_dataframe_model_matches_cached_dict(
    sample_conversations: list[Conversation],
):
    """Direct BaseModel extraction in to_message_dataframe matches cached dict input."""
    model_results = {
        "SimpleAnalyzer": [
            MessageMetrics(char_count=10, word_count=2),
            MessageMetrics(char_count=20, word_count=4),
            MessageMetrics(char_count=30, word_count=6),
            MessageMetrics(char_count=40, word_count=8),
            MessageMetrics(char_count=50, word_count=10),
        ],
    }
    dict_results = results_to_dict(model_results)

    df_model = to_message_dataframe(sample_conversations, model_results)
    df_dict = to_message_dataframe(sample_conversations, dict_results)
    pd.testing.assert_frame_equal(df_model, df_dict)
