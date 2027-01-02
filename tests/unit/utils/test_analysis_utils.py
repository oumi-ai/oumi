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

import json
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import jsonlines
import pandas as pd
import pytest

from oumi.core.configs.analyze_config import AnalyzeConfig
from oumi.core.datasets import BaseMapDataset
from oumi.core.types.conversation import ContentItem, Conversation, Message, Role, Type
from oumi.datasets import TextSftJsonLinesDataset, VLJsonlinesDataset
from oumi.utils.analysis_utils import (
    compute_statistics,
    conversation_to_dataframes,
    convert_dataset_to_dataframes,
    load_dataset_from_config,
    render_conversation_as_text,
)


@pytest.fixture
def mock_dataset_class_and_instance():
    """Fixture to create mock dataset class and instance."""
    mock_dataset_class = Mock()
    mock_dataset_instance = Mock(spec=BaseMapDataset)
    mock_dataset_class.return_value = mock_dataset_instance
    return mock_dataset_class, mock_dataset_instance


@pytest.fixture
def mock_registry():
    """Fixture to patch the registry."""
    with patch("oumi.utils.analysis_utils.REGISTRY") as mock_registry:
        yield mock_registry


@pytest.fixture
def sample_conversation_data():
    """Sample conversation format data."""
    return [
        {
            "messages": [
                {"role": "user", "content": "Hello, how are you?"},
                {"role": "assistant", "content": "I'm doing well, thank you!"},
            ]
        },
        {
            "messages": [
                {"role": "user", "content": "What's the weather like?"},
                {
                    "role": "assistant",
                    "content": "I don't have access to real-time weather data.",
                },
            ]
        },
    ]


@pytest.fixture
def sample_alpaca_data():
    """Sample alpaca format data."""
    return [
        {
            "instruction": "What's the weather like in Seattle today?",
            "input": "",
            "output": "I apologize, but I don't have access to real-time weather "
            "information for Seattle.",
        },
        {
            "instruction": "Compute the average of the presented numbers.",
            "input": "5, 6, 10",
            "output": "The average for the numbers: 5, 6, 10 can be computed by "
            "adding first all of them, and then dividing this sum by their total "
            "number. First, 5+6+10 = 21. Then, 21 / 3 = 7. The average is 7.",
        },
    ]


@pytest.fixture
def sample_vision_language_data():
    """Sample vision-language data."""
    return [
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "content": "https://example.com/image_of_dog.jpg",
                        },
                        {"type": "text", "content": "What breed is this dog?"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "This appears to be a Shih Tzu puppy.",
                },
            ]
        },
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "content": "https://example.com/scenic_view.jpg",
                        },
                        {"type": "text", "content": "Describe this image:"},
                    ],
                },
                {
                    "role": "assistant",
                    "content": "A scenic view of the puget sound with mountains in "
                    "the background.",
                },
            ]
        },
    ]


@pytest.fixture
def temp_conversation_file(sample_conversation_data):
    """Create a temporary conversation format file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(sample_conversation_data, f)
        f.flush()  # Ensure data is written to disk
        yield f.name
    Path(f.name).unlink()  # Cleanup


@pytest.fixture
def temp_alpaca_file(sample_alpaca_data):
    """Create a temporary alpaca format file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
        json.dump(sample_alpaca_data, f)
        f.flush()  # Ensure data is written to disk
        yield f.name
    Path(f.name).unlink()  # Cleanup


@pytest.fixture
def temp_vision_language_file(sample_vision_language_data):
    """Create a temporary vision-language format file."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
        with jsonlines.open(f.name, mode="w") as writer:
            writer.write_all(sample_vision_language_data)
        yield f.name
    Path(f.name).unlink()  # Cleanup


def test_load_dataset_from_config_success(
    mock_dataset_class_and_instance, mock_registry
):
    """Test successful dataset loading."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        split="train",
    )

    mock_dataset_class, mock_dataset_instance = mock_dataset_class_and_instance
    mock_registry.get_dataset.return_value = mock_dataset_class

    result = load_dataset_from_config(config)

    assert result == mock_dataset_instance
    assert mock_registry.get_dataset.called


def test_load_dataset_from_config_missing_dataset_info():
    """Test error handling when no dataset info is provided."""
    config = AnalyzeConfig(split="train")

    with pytest.raises(
        ValueError, match="Either dataset_name or dataset_path must be provided"
    ):
        load_dataset_from_config(config)


def test_load_dataset_from_config_dataset_not_registered(mock_registry):
    """Test error handling when dataset is not found in registry."""
    config = AnalyzeConfig(
        dataset_name="nonexistent_dataset",
        split="train",
    )

    mock_registry.get_dataset.return_value = None

    with pytest.raises(
        NotImplementedError,
        match=(
            "Dataset 'nonexistent_dataset' is not registered in the REGISTRY. "
            "Loading from HuggingFace Hub is not yet implemented."
        ),
    ):
        load_dataset_from_config(config)


def test_load_dataset_from_config_for_non_basemapdataset(mock_registry):
    """Test error handling when dataset class doesn't inherit from BaseMapDataset."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        split="train",
    )

    mock_dataset_class = Mock()
    mock_dataset_instance = Mock()  # Not a BaseMapDataset
    mock_dataset_class.return_value = mock_dataset_instance

    mock_registry.get_dataset.return_value = mock_dataset_class

    with pytest.raises(
        NotImplementedError,
        match=(
            "Dataset type .* is not supported for analysis. "
            "Please use a dataset that inherits from BaseMapDataset."
        ),
    ):
        load_dataset_from_config(config)


def test_load_dataset_from_config_registry_exception(mock_registry):
    """Test error handling when registry.get_dataset raises an exception."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        split="train",
    )

    mock_registry.get_dataset.side_effect = Exception("Registry error")

    with pytest.raises(Exception, match="Registry error"):
        load_dataset_from_config(config)


def test_load_dataset_from_config_with_processor_parameters(
    mock_dataset_class_and_instance, mock_registry
):
    """Test dataset loading with processor parameters."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        processor_name="Salesforce/blip2-opt-2.7b",
        processor_kwargs={"image_size": 224},
        trust_remote_code=True,
    )

    mock_dataset_class, mock_dataset_instance = mock_dataset_class_and_instance
    mock_registry.get_dataset.return_value = mock_dataset_class

    result = load_dataset_from_config(config)

    # Verify the dataset was called with processor parameters
    mock_dataset_class.assert_called_once()
    call_kwargs = mock_dataset_class.call_args[1]
    assert call_kwargs["processor_name"] == "Salesforce/blip2-opt-2.7b"
    assert call_kwargs["processor_kwargs"] == {"image_size": 224}
    assert call_kwargs["trust_remote_code"] is True
    assert result == mock_dataset_instance


def test_load_dataset_from_config_with_tokenizer(
    mock_dataset_class_and_instance, mock_registry
):
    """Test dataset loading with provided tokenizer."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        split="train",
    )

    mock_tokenizer = Mock()
    mock_dataset_class, mock_dataset_instance = mock_dataset_class_and_instance
    mock_registry.get_dataset.return_value = mock_dataset_class

    result = load_dataset_from_config(config, tokenizer=mock_tokenizer)

    # Verify the dataset was called with tokenizer
    mock_dataset_class.assert_called_once()
    call_kwargs = mock_dataset_class.call_args[1]
    assert call_kwargs["tokenizer"] == mock_tokenizer
    assert result == mock_dataset_instance


def test_load_dataset_from_config_without_tokenizer(
    mock_dataset_class_and_instance, mock_registry
):
    """Test dataset loading without tokenizer."""
    config = AnalyzeConfig(
        dataset_name="test_dataset",
        split="train",
    )

    mock_dataset_class, mock_dataset_instance = mock_dataset_class_and_instance
    mock_registry.get_dataset.return_value = mock_dataset_class

    result = load_dataset_from_config(config)

    # Verify the dataset was called without tokenizer
    mock_dataset_class.assert_called_once()
    call_kwargs = mock_dataset_class.call_args[1]
    assert "tokenizer" not in call_kwargs
    assert result == mock_dataset_instance


# Custom dataset loading tests
def test_load_custom_dataset_conversation_format(temp_conversation_file):
    """Test loading custom dataset in conversation format (auto-detected)."""
    config = AnalyzeConfig(
        dataset_path=temp_conversation_file,
    )

    dataset = load_dataset_from_config(config)

    assert isinstance(dataset, TextSftJsonLinesDataset)
    assert len(dataset) == 2

    # Check first conversation
    conv1 = dataset.conversation(0)
    assert len(conv1.messages) == 2
    assert conv1.messages[0].role == "user"
    assert conv1.messages[0].content == "Hello, how are you?"
    assert conv1.messages[1].role == "assistant"
    assert conv1.messages[1].content == "I'm doing well, thank you!"


def test_load_custom_dataset_alpaca_format(temp_alpaca_file):
    """Test loading custom dataset in alpaca format (auto-detected)."""
    config = AnalyzeConfig(
        dataset_path=temp_alpaca_file,
    )

    dataset = load_dataset_from_config(config)

    assert isinstance(dataset, TextSftJsonLinesDataset)
    assert len(dataset) == 2

    # Check conversation structure
    conv1 = dataset.conversation(0)
    assert len(conv1.messages) == 2
    assert conv1.messages[0].role == "user"
    assert conv1.messages[1].role == "assistant"


def test_load_custom_dataset_multi_modal(temp_vision_language_file):
    """Test loading custom multimodal dataset with processor."""
    # Create a mock tokenizer with required attributes
    mock_tokenizer = Mock()
    mock_tokenizer.pad_token_id = 0  # Set a valid pad_token_id
    mock_tokenizer.convert_tokens_to_ids.return_value = 0

    config = AnalyzeConfig(
        dataset_path=temp_vision_language_file,
        processor_name="HuggingFaceTB/SmolVLM-256M-Instruct",  # Processor provided
    )

    dataset = load_dataset_from_config(config, tokenizer=mock_tokenizer)
    assert isinstance(dataset, VLJsonlinesDataset)
    assert len(dataset) == 2


def test_load_custom_dataset_text(temp_conversation_file):
    """Test that text-only datasets are correctly detected and loaded as
    TextSftJsonLinesDataset."""
    config = AnalyzeConfig(
        dataset_path=temp_conversation_file,
    )

    dataset = load_dataset_from_config(config)

    # Should be detected as text-only and loaded as TextSftJsonLinesDataset
    assert isinstance(dataset, TextSftJsonLinesDataset)
    assert len(dataset) == 2


def test_load_custom_dataset_file_not_found():
    """Test error handling when custom dataset file doesn't exist."""
    config = AnalyzeConfig(
        dataset_path="nonexistent_file.json",
    )

    with pytest.raises(
        FileNotFoundError, match="Dataset file not found: nonexistent_file.json"
    ):
        load_dataset_from_config(config)


def test_load_custom_dataset_directory_path():
    """Test error handling when custom dataset path is a directory."""
    with tempfile.TemporaryDirectory() as temp_dir:
        config = AnalyzeConfig(
            dataset_path=temp_dir,
        )

        with pytest.raises(
            ValueError, match="Dataset path must be a file, not a directory"
        ):
            load_dataset_from_config(config)


def test_compute_statistics_empty_series():
    """Test compute_statistics with empty pandas Series."""
    empty_series = pd.Series([], dtype=float)
    result = compute_statistics(empty_series)

    expected = {
        "count": 0,
        "mean": 0.0,
        "std": 0.0,
        "min": 0,
        "max": 0,
        "median": 0.0,
    }
    assert result == expected


def test_compute_statistics_single_value():
    """Test compute_statistics with single value (edge case for NaN std)."""
    single_series = pd.Series([42.5])
    result = compute_statistics(single_series)

    expected = {
        "count": 1,
        "mean": 42.5,
        "std": 0.0,  # Standard deviation is 0 for single value
        "min": 42.5,
        "max": 42.5,
        "median": 42.5,
    }
    assert result == expected


def test_compute_statistics_multiple_values():
    """Test compute_statistics with multiple values."""
    series = pd.Series([1, 2, 3, 4, 5])
    result = compute_statistics(series)

    expected = {
        "count": 5,
        "mean": 3.0,
        "std": 1.58,
        "min": 1,
        "max": 5,
        "median": 3.0,
    }
    assert result == expected


def test_compute_statistics_multiple_values_with_precision():
    """Test compute_statistics with multiple values and custom decimal precision."""
    series = pd.Series([1.1, 2.2, 3.3, 4.4, 5.5])
    result = compute_statistics(series, decimal_precision=1)

    expected = {
        "count": 5,
        "mean": 3.3,
        "std": 1.7,
        "min": 1.1,
        "max": 5.5,
        "median": 3.3,
    }
    assert result == expected


class _StubConversationDataset:
    def __init__(self, conversations: list[Conversation]):
        self._conversations = conversations

    def conversation(self, idx: int) -> Conversation:
        return self._conversations[idx]


def _reference_convert_via_concat(
    dataset: _StubConversationDataset, items_to_analyze: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    conv_dfs = []
    msg_dfs = []
    for idx in range(items_to_analyze):
        conv = dataset.conversation(idx)
        conv_id = conv.conversation_id or str(idx)
        cdf, mdf = conversation_to_dataframes(conv, conv_id, idx)
        if not cdf.empty:
            conv_dfs.append(cdf)
        if not mdf.empty:
            msg_dfs.append(mdf)
    return (
        pd.concat(conv_dfs, ignore_index=True) if conv_dfs else pd.DataFrame(),
        pd.concat(msg_dfs, ignore_index=True) if msg_dfs else pd.DataFrame(),
    )


def test_convert_dataset_to_dataframes_matches_concat_and_skips_pd_concat():
    """Verify columnar conversion matches per-item concat without calling pd.concat."""
    conversations = [
        Conversation(
            conversation_id="conv_a",
            messages=[
                Message(id="m0", role=Role.SYSTEM, content="System prompt."),
                Message(role=Role.USER, content="Hello!"),
                Message(id="m2", role=Role.ASSISTANT, content="Hi there."),
            ],
        ),
        Conversation(
            conversation_id=None,
            messages=[
                Message(role=Role.USER, content="No conv id."),
                Message(role=Role.ASSISTANT, content="Handled with index."),
            ],
        ),
        Conversation(conversation_id="empty_conv", messages=[]),
        Conversation(
            conversation_id="conv_mm",
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(type=Type.IMAGE_PATH, content="/tmp/sample.png"),
                        ContentItem(type=Type.TEXT, content="What is shown?"),
                    ],
                ),
                Message(role=Role.ASSISTANT, content="A sample image."),
            ],
        ),
    ]
    dataset = _StubConversationDataset(conversations)
    expected_conv_df, expected_msg_df = _reference_convert_via_concat(
        dataset, len(conversations)
    )

    with patch("oumi.utils.analysis_utils.pd.concat") as mock_concat:
        conv_df, msg_df = convert_dataset_to_dataframes(
            dataset, items_to_analyze=len(conversations), dataset_name="test"
        )
        mock_concat.assert_not_called()

    pd.testing.assert_frame_equal(conv_df, expected_conv_df)
    pd.testing.assert_frame_equal(msg_df, expected_msg_df)


def test_convert_dataset_to_dataframes_flattens_multimodal_content_once():
    """Verify non-string message text is flattened once per message."""
    flatten_calls = 0
    original_flatten = Message.compute_flattened_text_content

    def _counting_flatten(self: Message) -> str:
        nonlocal flatten_calls
        flatten_calls += 1
        return original_flatten(self)

    conversations = [
        Conversation(
            conversation_id="mm_0",
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(type=Type.TEXT, content="Part one."),
                        ContentItem(
                            type=Type.IMAGE_BINARY, binary=b"\x89PNG\r\n\x1a\n"
                        ),
                    ],
                ),
                Message(
                    role=Role.ASSISTANT,
                    content=[ContentItem(type=Type.TEXT, content="Part two.")],
                ),
            ],
        )
    ]
    dataset = _StubConversationDataset(conversations)

    with patch.object(Message, "compute_flattened_text_content", _counting_flatten):
        conv_df, msg_df = convert_dataset_to_dataframes(
            dataset, items_to_analyze=1, dataset_name="mm"
        )

    assert flatten_calls == 2
    assert conv_df.loc[0, "conversation_text_content"] == render_conversation_as_text(
        conversations[0]
    )
    assert msg_df.loc[0, "text_content"] == original_flatten(
        conversations[0].messages[0]
    )
    assert msg_df.loc[1, "text_content"] == original_flatten(
        conversations[0].messages[1]
    )


def test_convert_dataset_to_dataframes_empty_and_zero_items():
    """Verify empty conversations and zero-item conversions return empty DataFrames."""
    empty_only = _StubConversationDataset(
        [Conversation(conversation_id="c0", messages=[])]
    )
    conv_df, msg_df = convert_dataset_to_dataframes(
        empty_only, items_to_analyze=1, dataset_name="empty"
    )
    expected_conv_df, expected_msg_df = _reference_convert_via_concat(empty_only, 1)
    pd.testing.assert_frame_equal(conv_df, expected_conv_df)
    pd.testing.assert_frame_equal(msg_df, expected_msg_df)
    assert len(conv_df) == 1
    assert msg_df.empty

    zero_conv_df, zero_msg_df = convert_dataset_to_dataframes(
        empty_only, items_to_analyze=0, dataset_name="zero"
    )
    assert zero_conv_df.empty
    assert zero_msg_df.empty


def test_conversation_to_dataframes_single_pass_matches_render():
    """Verify conversation_to_dataframes matches rendered and per-message text."""
    conv = Conversation(
        conversation_id="c1",
        messages=[
            Message(role=Role.USER, content="Hi"),
            Message(
                role=Role.ASSISTANT,
                content=[
                    ContentItem(type=Type.TEXT, content="Hello "),
                    ContentItem(type=Type.TEXT, content="world"),
                ],
            ),
        ],
    )
    conv_df, msg_df = conversation_to_dataframes(conv, "c1", 7)
    assert conv_df.loc[0, "conversation_text_content"] == render_conversation_as_text(
        conv
    )
    assert msg_df["text_content"].tolist() == ["Hi", "Hello  world"]
    assert msg_df["message_id"].tolist() == ["msg_0", "msg_1"]
