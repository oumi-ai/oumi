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

from pathlib import Path

import pytest
import safetensors
import torch
from safetensors.torch import load_file, save_file

from oumi.utils.checkpoint_utils import average_last_checkpoints

_FILES = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


def _save(path: Path, value: float) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(_FILES):
        tensors = {f"w{i}": torch.full((2, 2), value + i, dtype=torch.bfloat16)}
        save_file(tensors, path / name, metadata={"format": "pt"})


@pytest.fixture
def output_dir(tmp_path: Path) -> Path:
    # Sorted by name, checkpoint-10 would come before checkpoint-9.
    for step in (8, 9, 10):
        _save(tmp_path / f"checkpoint-{step}", step)
    _save(tmp_path, 10)
    return tmp_path


@pytest.mark.parametrize("num_checkpoints,expected", [(2, 9.5), (3, 9.0)])
def test_average_last_checkpoints(output_dir, num_checkpoints, expected):
    average_last_checkpoints(output_dir, num_checkpoints)

    for i, name in enumerate(_FILES):
        tensor = load_file(output_dir / name)[f"w{i}"]
        assert tensor.dtype == torch.bfloat16
        expected_tensor = torch.full((2, 2), expected + i, dtype=torch.bfloat16)
        assert torch.equal(tensor, expected_tensor)
        with safetensors.safe_open(str(output_dir / name), framework="pt") as f:
            assert f.metadata() == {"format": "pt"}
    # Checkpoints are kept.
    assert load_file(output_dir / "checkpoint-8" / _FILES[0])["w0"][0, 0] == 8


def test_average_last_checkpoints_too_few(output_dir):
    with pytest.raises(ValueError, match="only has 3"):
        average_last_checkpoints(output_dir, 4)


def test_average_last_checkpoints_missing_file(output_dir):
    (output_dir / "checkpoint-10" / _FILES[1]).unlink()

    with pytest.raises(ValueError, match="missing model files"):
        average_last_checkpoints(output_dir, 2)
