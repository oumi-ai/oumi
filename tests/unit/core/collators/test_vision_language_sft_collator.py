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

from unittest.mock import MagicMock, patch

import pytest
import torch

from oumi.core.collators.vision_language_sft_collator import VisionLanguageSftCollator
from oumi.core.types.conversation import Conversation, Message, Role


def _make_mock_tokenizer(
    pad_token_id: int = 50256, padding_side: str = "right"
) -> MagicMock:
    tokenizer = MagicMock()
    tokenizer.pad_token_id = pad_token_id
    tokenizer.padding_side = padding_side
    return tokenizer


def _build_collator(
    *,
    pad_token_id: int = 50256,
    padding_side: str = "right",
    label_ignore_index: int | None = -100,
    processor_label_ignore_index: int | None = -100,
    allow_multi_image_inputs: bool = True,
) -> VisionLanguageSftCollator:
    tokenizer = _make_mock_tokenizer(
        pad_token_id=pad_token_id, padding_side=padding_side
    )
    with patch(
        "oumi.core.collators.vision_language_sft_collator"
        ".VisionLanguageConversationFeatureGenerator"
    ) as mock_fg_cls:
        mock_fg = MagicMock()
        mock_fg._special_tokens.pad_token_id = pad_token_id
        mock_fg._special_tokens.label_ignore_index = processor_label_ignore_index
        mock_fg_cls.return_value = mock_fg
        return VisionLanguageSftCollator(
            tokenizer=tokenizer,
            processor_name="dummy/processor",
            label_ignore_index=label_ignore_index,
            allow_multi_image_inputs=allow_multi_image_inputs,
            process_individually=True,
        )


def test_collate_individual_results_right_padding_uses_pad_and_ignore_ids():
    collator = _build_collator(
        pad_token_id=50256, padding_side="right", label_ignore_index=-100
    )

    result = collator._collate_individual_results(
        [
            {
                "input_ids": torch.tensor([10, 20, 30, 40]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "labels": torch.tensor([10, 20, 30, 40]),
                "pixel_values": torch.ones((3, 2, 2)),
            },
            {
                "input_ids": torch.tensor([11, 22]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([11, 22]),
                "pixel_values": torch.full((3, 2, 2), 2.0),
            },
        ]
    )

    assert result["input_ids"].tolist() == [
        [10, 20, 30, 40],
        [11, 22, 50256, 50256],
    ]
    assert result["attention_mask"].tolist() == [
        [1, 1, 1, 1],
        [1, 1, 0, 0],
    ]
    assert result["labels"].tolist() == [
        [10, 20, 30, 40],
        [11, 22, -100, -100],
    ]
    assert result["pixel_values"].shape == (2, 3, 2, 2)


def test_collate_individual_results_left_padding():
    collator = _build_collator(
        pad_token_id=50256, padding_side="left", label_ignore_index=-100
    )

    result = collator._collate_individual_results(
        [
            {
                "input_ids": torch.tensor([10, 20, 30, 40]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "labels": torch.tensor([10, 20, 30, 40]),
                "pixel_values": torch.ones((1, 3, 2, 2)),
            },
            {
                "input_ids": torch.tensor([11, 22]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([11, 22]),
                "pixel_values": torch.full((2, 3, 2, 2), 2.0),
            },
        ]
    )

    assert result["input_ids"].tolist() == [
        [10, 20, 30, 40],
        [50256, 50256, 11, 22],
    ]
    assert result["attention_mask"].tolist() == [
        [1, 1, 1, 1],
        [0, 0, 1, 1],
    ]
    assert result["labels"].tolist() == [
        [10, 20, 30, 40],
        [-100, -100, 11, 22],
    ]
    # Non-sequence vision tensors stay right-padded with 0.
    assert torch.equal(result["pixel_values"][0, 1:], torch.zeros((1, 3, 2, 2)))


@pytest.mark.parametrize(
    "label_ignore_index,processor_ignore_index,expected_label_pad",
    [
        (-100, -100, -100),
        (0, -100, 0),
        (None, -100, -100),
        (None, None, 50256),
    ],
)
def test_collate_individual_results_label_ignore_index_fallbacks(
    label_ignore_index: int | None,
    processor_ignore_index: int | None,
    expected_label_pad: int,
):
    collator = _build_collator(
        pad_token_id=50256,
        padding_side="right",
        label_ignore_index=label_ignore_index,
        processor_label_ignore_index=processor_ignore_index,
    )

    result = collator._collate_individual_results(
        [
            {
                "input_ids": torch.tensor([10, 20, 30]),
                "attention_mask": torch.tensor([1, 1, 1]),
                "labels": torch.tensor([10, 20, 30]),
            },
            {
                "input_ids": torch.tensor([11]),
                "attention_mask": torch.tensor([1]),
                "labels": torch.tensor([11]),
            },
        ]
    )

    assert result["labels"][1].tolist() == [11, expected_label_pad, expected_label_pad]


def test_call_process_individually_pads_sequence_features_correctly():
    tokenizer = _make_mock_tokenizer(pad_token_id=999, padding_side="left")
    conv1 = Conversation(
        messages=[
            Message(role=Role.USER, content="Longer question"),
            Message(role=Role.ASSISTANT, content="Longer answer"),
        ]
    )
    conv2 = Conversation(
        messages=[
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content="Ok"),
        ]
    )

    with patch(
        "oumi.core.collators.vision_language_sft_collator"
        ".VisionLanguageConversationFeatureGenerator"
    ) as mock_fg_cls:
        mock_fg = MagicMock()
        mock_fg._special_tokens.pad_token_id = 999
        mock_fg._special_tokens.label_ignore_index = -100
        mock_fg.transform_conversations.side_effect = [
            {
                "input_ids": torch.tensor([1, 2, 3, 4]),
                "attention_mask": torch.tensor([1, 1, 1, 1]),
                "labels": torch.tensor([1, 2, 3, 4]),
                "pixel_values": torch.ones((1, 3, 2, 2)),
            },
            {
                "input_ids": torch.tensor([5, 6]),
                "attention_mask": torch.tensor([1, 1]),
                "labels": torch.tensor([5, 6]),
                "pixel_values": torch.ones((1, 3, 2, 2)),
            },
        ]
        mock_fg_cls.return_value = mock_fg

        collator = VisionLanguageSftCollator(
            tokenizer=tokenizer,
            processor_name="dummy/processor",
            label_ignore_index=-100,
            process_individually=True,
        )
        batch = collator(
            [
                {"conversation_json": conv1.to_json()},
                {"conversation_json": conv2.to_json()},
            ]
        )

    assert batch["input_ids"].tolist() == [[1, 2, 3, 4], [999, 999, 5, 6]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]
    assert batch["labels"].tolist() == [[1, 2, 3, 4], [-100, -100, 5, 6]]
