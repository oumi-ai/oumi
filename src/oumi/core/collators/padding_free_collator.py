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

from collections.abc import Callable
from typing import Any

from transformers import DataCollatorWithFlattening

_SUPPORTED_KEYS = {"input_ids", "labels"}


class PaddingFreeCollator:
    """Collates a batch into a single row without padding.

    The examples are concatenated, and their position ids restart at 0. FlashAttention
    and the SDPA and eager attention of transformers use them to keep the examples from
    attending to each other (https://arxiv.org/abs/2407.09105). This skips the compute
    spent on padding tokens.
    """

    def __init__(self, collator: Callable, label_ignore_index: int):
        """Initializes the collator.

        Args:
            collator: The text collator to remove the padding from.
            label_ignore_index: The label of tokens that aren't trained on.
        """
        self._collator = collator
        self._flatten = DataCollatorWithFlattening(separator_id=label_ignore_index)

    def __call__(self, batch: list[Any]) -> dict[str, Any]:
        """Collates the batch and removes its padding."""
        result = self._collator(batch)
        masks = result.pop("attention_mask").bool()
        if unsupported := set(result) - _SUPPORTED_KEYS:
            raise ValueError(
                f"Padding-free batches don't support: {sorted(unsupported)}"
            )
        flat = self._flatten(
            [
                {key: value[i][mask] for key, value in result.items()}
                for i, mask in enumerate(masks)
            ]
        )
        if "labels" not in result:
            # Transformers adds them, but the padded batch doesn't have them either.
            del flat["labels"]
        return flat
