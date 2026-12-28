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

from unittest.mock import patch

import datasets
import pytest

from oumi.datasets.preference_tuning.kto_mix import KtoMix14kDataset

_PROMPT = [{"role": "user", "content": "2+2?"}]
_COMPLETION = [{"role": "assistant", "content": "4"}]


def _to_hf(rows: list[dict]) -> datasets.Dataset:
    # Go through `to_pandas()`, as when loading from the HF Hub.
    data = datasets.Dataset.from_list(rows).to_pandas()
    with patch.object(KtoMix14kDataset, "_load_data", return_value=data):
        result = KtoMix14kDataset().to_hf()
    assert isinstance(result, datasets.Dataset)
    return result


@pytest.mark.parametrize(
    "prompt,completion,expected_completion",
    [
        pytest.param(_PROMPT, _COMPLETION, _COMPLETION, id="messages"),
        pytest.param("2+2?", "4", "4", id="strings"),
        pytest.param("2+2?", _COMPLETION, "4", id="string-prompt-only"),
    ],
)
def test_to_hf(prompt, completion, expected_completion):
    rows = [
        {"prompt": prompt, "completion": completion, "label": label}
        for label in (True, False)
    ]
    assert _to_hf(rows).to_list() == [
        {"prompt": prompt, "completion": expected_completion, "label": label}
        for label in (True, False)
    ]
