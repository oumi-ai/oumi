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

import tempfile
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch

import jsonlines
import pandas as pd
import pytest
import torch

from oumi.core.tokenizers.base_tokenizer import BaseTokenizer
from oumi.datasets.vision_language.vision_dpo_jsonlines import VisionDpoJsonlinesDataset

_IMAGE_TOKEN = "<image_token>"
_IMAGE_TOKEN_ID = 32001


@pytest.fixture
def mock_processor():
    processor = Mock()
    processor.processor_name = "llava-hf/llava-1.5-7b-hf"
    processor.tokenizer = Mock()
    processor.image_processor = Mock()
    processor.image_processor.size = {"longest_edge": 224}
    processor.chat_template = None
    processor.image_token = _IMAGE_TOKEN
    processor.image_token_id = _IMAGE_TOKEN_ID
    processor.label_ignore_index = -100
    return processor


@pytest.fixture
def mock_tokenizer() -> MagicMock:
    def _convert_tokens_to_ids(token: str) -> int:
        if token == _IMAGE_TOKEN:
            return _IMAGE_TOKEN_ID
        return 101

    mock = MagicMock(spec=BaseTokenizer)
    mock.pad_token_id = 0
    mock.convert_tokens_to_ids = MagicMock(side_effect=_convert_tokens_to_ids)
    return mock


@pytest.fixture
def sample_vision_dpo_data():
    return [
        {
            "prompt": "What do you see in this image?",
            "images": ["https://picsum.photos/200/300"],
            "chosen": [
                {"role": "assistant", "content": "I see a beautiful landscape."}
            ],
            "rejected": [{"role": "assistant", "content": "I see nothing."}],
        },
        {
            "prompt": "Describe the main subject of this image.",
            "images": ["path/to/local/image.jpg"],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "The main subject is a golden retriever dog.",
                }
            ],
            "rejected": [
                {"role": "assistant", "content": "The main subject is a cat."}
            ],
        },
        {
            "prompt": "What activity is happening in this image?",
            "images": [],
            "chosen": [
                {
                    "role": "assistant",
                    "content": "The image shows children playing soccer.",
                }
            ],
            "rejected": [
                {"role": "assistant", "content": "The image shows people swimming."}
            ],
        },
    ]


def test_init_with_data(sample_vision_dpo_data, mock_tokenizer, mock_processor):
    dataset = VisionDpoJsonlinesDataset(
        data=sample_vision_dpo_data, tokenizer=mock_tokenizer, processor=mock_processor
    )

    assert len(dataset._data) == 3
    assert isinstance(dataset._data, pd.DataFrame)
    assert list(dataset._data.columns) == ["prompt", "images", "chosen", "rejected"]

    # Check first row
    first_row = dataset._data.iloc[0]
    assert first_row["prompt"] == "What do you see in this image?"
    assert first_row["images"] == ["https://picsum.photos/200/300"]
    assert first_row["chosen"] == [
        {"role": "assistant", "content": "I see a beautiful landscape."}
    ]
    assert first_row["rejected"] == [{"role": "assistant", "content": "I see nothing."}]


def test_init_with_dataset_path(sample_vision_dpo_data, mock_tokenizer, mock_processor):
    with tempfile.TemporaryDirectory() as folder:
        jsonl_file = Path(folder) / "vision_dpo_test.jsonl"
        with jsonlines.open(jsonl_file, mode="w") as writer:
            writer.write_all(sample_vision_dpo_data)

        dataset = VisionDpoJsonlinesDataset(
            dataset_path=str(jsonl_file),
            tokenizer=mock_tokenizer,
            processor=mock_processor,
        )

        assert len(dataset._data) == 3
        assert isinstance(dataset._data, pd.DataFrame)

        # Check that data was loaded correctly
        first_row = dataset._data.iloc[0]
        assert first_row["prompt"] == "What do you see in this image?"
        assert first_row["images"] == ["https://picsum.photos/200/300"]


def test_init_validation_errors(sample_vision_dpo_data, mock_tokenizer, mock_processor):
    # Test missing both dataset_path and data
    with pytest.raises(
        ValueError, match="Either dataset_path or data must be provided"
    ):
        VisionDpoJsonlinesDataset(tokenizer=mock_tokenizer, processor=mock_processor)

    # Test providing both dataset_path and data
    with tempfile.TemporaryDirectory() as folder:
        jsonl_file = Path(folder) / "test.jsonl"
        jsonl_file.write_text('{"test": "data"}')

        with pytest.raises(
            ValueError, match="Only one of dataset_path or data must be provided"
        ):
            VisionDpoJsonlinesDataset(
                dataset_path=str(jsonl_file),
                data=sample_vision_dpo_data,
                tokenizer=mock_tokenizer,
                processor=mock_processor,
            )


def test_transform_preference(sample_vision_dpo_data, mock_tokenizer, mock_processor):
    dataset = VisionDpoJsonlinesDataset(
        data=sample_vision_dpo_data, tokenizer=mock_tokenizer, processor=mock_processor
    )

    sample = sample_vision_dpo_data[0]

    with (
        patch.object(dataset, "_load_image") as mock_load_image,
        patch.object(dataset, "_resize_image") as mock_resize_image,
    ):
        mock_image = Mock()
        mock_load_image.return_value = mock_image
        mock_resize_image.return_value = mock_image

        result = dataset.transform_preference(sample)

        assert "prompt" in result
        assert "chosen" in result
        assert "rejected" in result
        assert "images" in result


class TestVisionDpoDatasetColumnNames:
    """Tests for Vision DPO dataset column name handling based on TRL version."""

    @pytest.fixture
    def mock_processor_with_call(self, mock_processor):
        """Create a mock processor that can be called."""

        def mock_call(images, text):
            return {
                "input_ids": torch.tensor([[1, 2, 3]]),
                "pixel_values": torch.tensor([[[[0.5]]]]),
            }

        mock_processor.__call__ = mock_call
        mock_processor.return_value = mock_call(None, None)
        return mock_processor

    @pytest.fixture
    def mock_tokenizer_with_call(self, mock_tokenizer):
        """Create a mock tokenizer that can be called."""
        mock_tokenizer.eos_token_id = 2

        def mock_call(text, add_special_tokens=True):
            return {"input_ids": [1, 2, 3]}

        mock_tokenizer.__call__ = mock_call
        mock_tokenizer.return_value = mock_call("")

        def mock_apply_chat_template(messages, tokenize=True):
            return "mock_template_output"

        mock_tokenizer.apply_chat_template = mock_apply_chat_template

        return mock_tokenizer

    def test_column_names_trl_pre_029(
        self,
        sample_vision_dpo_data,
        mock_tokenizer_with_call,
        mock_processor_with_call,
    ):
        """Test that pre-0.29 TRL column names are used when TRL < 0.29."""
        with (
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset.is_trl_v0_29_or_later",
                return_value=False,
            ),
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._load_image"
            ) as mock_load_image,
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._resize_image"
            ) as mock_resize_image,
        ):
            mock_image = Mock()
            mock_load_image.return_value = mock_image
            mock_resize_image.return_value = mock_image

            dataset = VisionDpoJsonlinesDataset(
                data=sample_vision_dpo_data,
                tokenizer=mock_tokenizer_with_call,
                processor=mock_processor_with_call,
            )

            result = dataset[0]

            # Pre-0.29 TRL uses *_input_ids suffix
            assert "prompt_input_ids" in result
            assert "chosen_input_ids" in result
            assert "rejected_input_ids" in result
            # New column names should NOT be present
            assert "prompt_ids" not in result
            assert "chosen_ids" not in result
            assert "rejected_ids" not in result

    def test_column_names_trl_029_or_later(
        self,
        sample_vision_dpo_data,
        mock_tokenizer_with_call,
        mock_processor_with_call,
    ):
        """Test that 0.29+ TRL column names are used when TRL >= 0.29."""
        with (
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset.is_trl_v0_29_or_later",
                return_value=True,
            ),
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._load_image"
            ) as mock_load_image,
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._resize_image"
            ) as mock_resize_image,
        ):
            mock_image = Mock()
            mock_load_image.return_value = mock_image
            mock_resize_image.return_value = mock_image

            dataset = VisionDpoJsonlinesDataset(
                data=sample_vision_dpo_data,
                tokenizer=mock_tokenizer_with_call,
                processor=mock_processor_with_call,
            )

            result = dataset[0]

            # TRL 0.29+ uses shorter *_ids suffix
            assert "prompt_ids" in result
            assert "chosen_ids" in result
            assert "rejected_ids" in result
            # Old column names should NOT be present
            assert "prompt_input_ids" not in result
            assert "chosen_input_ids" not in result
            assert "rejected_input_ids" not in result

    def test_does_not_duplicate_trailing_eos_token(
        self,
        sample_vision_dpo_data,
        mock_tokenizer_with_call,
        mock_processor_with_call,
    ):
        mock_tokenizer_with_call.side_effect = lambda text, add_special_tokens=False: {
            "input_ids": [10, 11, mock_tokenizer_with_call.eos_token_id]
        }
        with (
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset.is_trl_v0_29_or_later",
                return_value=True,
            ),
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._load_image"
            ) as mock_load_image,
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._resize_image"
            ) as mock_resize_image,
        ):
            mock_image = Mock()
            mock_load_image.return_value = mock_image
            mock_resize_image.return_value = mock_image

            dataset = VisionDpoJsonlinesDataset(
                data=sample_vision_dpo_data,
                tokenizer=mock_tokenizer_with_call,
                processor=mock_processor_with_call,
            )
            result = dataset[0]

        assert result["chosen_ids"] == [10, 11, mock_tokenizer_with_call.eos_token_id]
        assert result["rejected_ids"] == [10, 11, mock_tokenizer_with_call.eos_token_id]

    def test_skips_eos_when_eos_token_id_is_none(
        self,
        sample_vision_dpo_data,
        mock_tokenizer_with_call,
        mock_processor_with_call,
    ):
        mock_tokenizer_with_call.eos_token_id = None
        mock_tokenizer_with_call.side_effect = lambda text, add_special_tokens=False: {
            "input_ids": [10, 11]
        }
        with (
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset.is_trl_v0_29_or_later",
                return_value=True,
            ),
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._load_image"
            ) as mock_load_image,
            patch(
                "oumi.core.datasets.vision_language_dpo_dataset."
                "VisionLanguageDpoDataset._resize_image"
            ) as mock_resize_image,
        ):
            mock_image = Mock()
            mock_load_image.return_value = mock_image
            mock_resize_image.return_value = mock_image

            dataset = VisionDpoJsonlinesDataset(
                data=sample_vision_dpo_data,
                tokenizer=mock_tokenizer_with_call,
                processor=mock_processor_with_call,
            )
            result = dataset[0]

        assert result["chosen_ids"] == [10, 11]
        assert result["rejected_ids"] == [10, 11]
