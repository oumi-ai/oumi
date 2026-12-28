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

import re
from pathlib import Path

import safetensors
import torch
from safetensors.torch import load_file, save_file

_CHECKPOINT_DIR_PATTERN = re.compile(r"checkpoint-(\d+)")


def average_last_checkpoints(output_dir: str | Path, num_checkpoints: int) -> None:
    """Replaces the final model in `output_dir` with the average of the checkpoints.

    Every `.safetensors` file of the final model is averaged over the last
    `num_checkpoints` `checkpoint-<step>` directories in `output_dir`, one file at a
    time to limit memory use.

    Args:
        output_dir: The training output directory, with the final model.
        num_checkpoints: How many of the last checkpoints to average.

    Raises:
        ValueError: If there are fewer checkpoints, or a checkpoint is missing a file.
    """
    output_dir = Path(output_dir)
    checkpoints = sorted(
        (int(m.group(1)), path)
        for path in output_dir.iterdir()
        if (m := _CHECKPOINT_DIR_PATTERN.fullmatch(path.name)) and path.is_dir()
    )
    checkpoints = [path for _, path in checkpoints[-num_checkpoints:]]
    if len(checkpoints) < num_checkpoints:
        raise ValueError(
            f"Can't average the last {num_checkpoints} checkpoints, since "
            f"{output_dir} only has {len(checkpoints)}."
        )
    model_files = sorted(output_dir.glob("*.safetensors"))
    if not model_files:
        raise ValueError(f"No safetensors model files found in {output_dir}.")

    for model_file in model_files:
        paths = [checkpoint / model_file.name for checkpoint in checkpoints]
        if missing := [str(path) for path in paths if not path.exists()]:
            raise ValueError(f"Checkpoints are missing model files: {missing}")
        with safetensors.safe_open(str(model_file), framework="pt") as f:
            metadata = f.metadata()
        first = load_file(paths[0])
        dtypes = {name: tensor.dtype for name, tensor in first.items()}
        average = {name: tensor.to(torch.float32) for name, tensor in first.items()}
        del first
        for path in paths[1:]:
            for name, tensor in load_file(path).items():
                average[name] += tensor
        save_file(
            {name: (t / len(paths)).to(dtypes[name]) for name, t in average.items()},
            model_file,
            metadata=metadata,
        )
