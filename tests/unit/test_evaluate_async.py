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

from pathlib import Path
from unittest.mock import patch

from oumi.core.configs import (
    AsyncEvaluationConfig,
    EvaluationConfig,
    EvaluationTaskParams,
    ModelParams,
)
from oumi.evaluate_async import _get_checkpoints, evaluate_async


def _make_config(checkpoints_dir: Path, output_dir: Path) -> AsyncEvaluationConfig:
    return AsyncEvaluationConfig(
        evaluation=EvaluationConfig(
            output_dir=str(output_dir),
            tasks=[
                EvaluationTaskParams(
                    evaluation_backend="lm_harness",
                    task_name="mmlu",
                    num_samples=1,
                )
            ],
            model=ModelParams(model_name="base-model", trust_remote_code=False),
        ),
        polling_interval=0.0,
        num_retries=2,
        checkpoints_dir=str(checkpoints_dir),
    )


def test_get_checkpoints_missing_dir_returns_empty(tmp_path: Path):
    missing_dir = tmp_path / "not_created_yet"
    assert _get_checkpoints(missing_dir) == []


def test_get_checkpoints_file_path_returns_empty(tmp_path: Path):
    file_path = tmp_path / "checkpoint_file"
    file_path.write_text("not a directory", encoding="utf-8")
    assert _get_checkpoints(file_path) == []


def test_get_checkpoints_sorts_numerically_and_ignores_non_checkpoints(tmp_path: Path):
    for name in ("checkpoint-100", "checkpoint-2", "checkpoint-10", "checkpoint-20"):
        (tmp_path / name).mkdir()
    # Ignored entries: non-matching names and regular files.
    (tmp_path / "checkpoint-abc").mkdir()
    (tmp_path / "runs").mkdir()
    (tmp_path / "checkpoint-1").write_text("file", encoding="utf-8")

    checkpoints = _get_checkpoints(tmp_path)

    assert [p.name for p in checkpoints] == [
        "checkpoint-2",
        "checkpoint-10",
        "checkpoint-20",
        "checkpoint-100",
    ]


def test_evaluate_async_waits_for_missing_dir_and_evaluates_in_step_order(
    tmp_path: Path,
):
    checkpoints_dir = tmp_path / "checkpoints"
    output_dir = tmp_path / "eval_output"
    evaluated_models: list[str] = []

    def fake_evaluate(eval_config: EvaluationConfig) -> None:
        evaluated_models.append(eval_config.model.model_name)
        # Create a later checkpoint while evaluating to verify seen tracking.
        if len(evaluated_models) == 1:
            (checkpoints_dir / "checkpoint-100").mkdir(parents=True, exist_ok=True)

    sleep_calls = 0

    def fake_sleep(_seconds: float) -> None:
        nonlocal sleep_calls
        sleep_calls += 1
        if sleep_calls == 2:
            (checkpoints_dir / "checkpoint-10").mkdir(parents=True, exist_ok=True)
            (checkpoints_dir / "checkpoint-2").mkdir(parents=True, exist_ok=True)

    with (
        patch("oumi.evaluate_async.evaluate", side_effect=fake_evaluate),
        patch("oumi.evaluate_async.time.sleep", side_effect=fake_sleep),
    ):
        evaluate_async(_make_config(checkpoints_dir, output_dir))

    assert evaluated_models == [
        str(checkpoints_dir / "checkpoint-2"),
        str(checkpoints_dir / "checkpoint-10"),
        str(checkpoints_dir / "checkpoint-100"),
    ]
