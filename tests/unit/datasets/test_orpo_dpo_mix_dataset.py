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

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from oumi.core.tokenizers.base_tokenizer import BaseTokenizer
from oumi.datasets.preference_tuning.orpo_dpo_mix import OrpoDpoMix40kDataset


def _user(content: str) -> dict:
    return {"role": "user", "content": content}


def _assistant(content: str) -> dict:
    return {"role": "assistant", "content": content}


_ROWS = [
    {
        "prompt": "2+2?",
        "chosen": [_user("2+2?"), _assistant("4")],
        "rejected": [_user("2+2?"), _assistant("5")],
    },
    {
        "prompt": "Hi",
        "chosen": [_user("Hi"), _assistant("Hello"), _user("2+2?"), _assistant("4")],
        "rejected": [_user("Hi"), _assistant("Hello"), _user("2+2?"), _assistant("5")],
    },
]


@pytest.fixture
def dataset() -> OrpoDpoMix40kDataset:
    tokenizer = MagicMock(spec=BaseTokenizer)
    tokenizer.eos_token_id = -1
    tokenizer.side_effect = lambda text, add_special_tokens: {
        "input_ids": [ord(c) for c in text]
    }
    tokenizer.apply_chat_template.side_effect = lambda messages, tokenize: "".join(
        f"<{m['role']}>{m['content']}" for m in messages
    )
    with patch.object(
        OrpoDpoMix40kDataset, "_load_data", return_value=pd.DataFrame(_ROWS)
    ):
        return OrpoDpoMix40kDataset(tokenizer=tokenizer)


@pytest.mark.parametrize(
    "idx,expected_prompt",
    [
        (0, "<user>2+2?"),
        (1, "<user>Hi<assistant>Hello<user>2+2?"),
    ],
)
def test_prompt_is_not_repeated_in_responses(dataset, idx, expected_prompt):
    with patch(
        "oumi.core.datasets.base_dpo_dataset.is_trl_v0_29_or_later",
        return_value=True,
    ):
        row = dataset[idx]

    def decode(ids: list[int]) -> str:
        return "".join(chr(i) for i in ids if i >= 0)

    assert decode(row["prompt_ids"]) == expected_prompt
    assert decode(row["chosen_ids"]) == "<assistant>4"
    assert decode(row["rejected_ids"]) == "<assistant>5"
