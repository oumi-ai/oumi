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

import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig

from oumi.builders import build_tokenizer
from oumi.core.collators.padding_free_collator import PaddingFreeCollator
from oumi.core.collators.text_collator_with_padding import TextCollatorWithPadding
from oumi.core.configs import ModelParams


@pytest.fixture
def padded_collator():
    tokenizer = build_tokenizer(
        ModelParams(
            model_name="openai-community/gpt2",
            tokenizer_pad_token="<|endoftext|>",
        )
    )
    return TextCollatorWithPadding(tokenizer, max_length=None, label_ignore_index=-100)


_BATCH = [
    {"input_ids": [1, 2, 3], "labels": [1, 2, 3]},
    {"input_ids": [4, 5, 6, 7, 8], "labels": [-100, -100, 6, 7, 8]},
    {"input_ids": [9], "labels": [9]},
]


def test_concatenates_examples(padded_collator):
    result = PaddingFreeCollator(padded_collator, label_ignore_index=-100)(_BATCH)

    assert set(result) == {"input_ids", "labels", "position_ids"}
    assert result["input_ids"].tolist() == [[1, 2, 3, 4, 5, 6, 7, 8, 9]]
    assert result["position_ids"].tolist() == [[0, 1, 2, 0, 1, 2, 3, 4, 0]]
    assert result["labels"].tolist() == [[-100, 2, 3, -100, -100, 6, 7, 8, -100]]


def test_does_not_add_labels(padded_collator):
    batch = [{"input_ids": example["input_ids"]} for example in _BATCH]

    result = PaddingFreeCollator(padded_collator, label_ignore_index=-100)(batch)

    assert set(result) == {"input_ids", "position_ids"}


def test_unsupported_keys(padded_collator):
    def collator(batch):
        return {**padded_collator(batch), "pixel_values": torch.zeros(3, 1)}

    with pytest.raises(ValueError, match="don't support: \\['pixel_values'\\]"):
        PaddingFreeCollator(collator, label_ignore_index=-100)(_BATCH)


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager"])
def test_loss_matches_padded_batch(padded_collator, attn_implementation):
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=50257,  # GPT-2 pads with its last token.
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        use_cache=False,
    )
    model = AutoModelForCausalLM.from_config(
        config, attn_implementation=attn_implementation
    )
    padded = padded_collator(_BATCH)
    padding_free = PaddingFreeCollator(padded_collator, label_ignore_index=-100)(_BATCH)

    torch.testing.assert_close(model(**padding_free).loss, model(**padded).loss)
