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
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pandas as pd
import pytest
from transformers import TrainerControl, TrainerState

from oumi.core.configs import ModelParams, TuningConfig
from oumi.core.configs.params.tuning_params import TuningParams
from oumi.core.evaluation.evaluation_result import EvaluationResult
from oumi.core.registry import REGISTRY, RegistryType, register_evaluation_function
from oumi.tune import tune


def test_tune_custom_eval_starts_every_trial_from_base_model(tmp_path):
    metric_name = "test_tune_custom_metric"
    trained_models = []
    evaluated_models = []

    def fake_train(config, **kwargs):
        trained_models.append(config.model.model_name)
        return {"eval_loss": 1.0}

    def fake_evaluate(config):
        evaluated_models.append(config.model.model_name)
        return [{metric_name: 0.5}]

    @register_evaluation_function(metric_name)
    def _metric():
        return {}

    try:
        config = TuningConfig(
            model=ModelParams(model_name="base-model"),
            tuning=TuningParams(
                n_trials=3,
                output_dir=str(tmp_path),
                tunable_training_params={
                    "learning_rate": {"type": "loguniform", "low": 1e-5, "high": 1e-2}
                },
                evaluation_metrics=["eval_loss"],
                evaluation_direction=["minimize"],
                custom_eval_metrics=[metric_name],
            ),
        )
        with (
            patch("oumi.tune.train", side_effect=fake_train),
            patch("oumi.evaluate.evaluate", side_effect=fake_evaluate),
            patch("oumi.tune.build_tuner") as mock_build_tuner,
        ):
            mock_build_tuner.return_value.optimize.side_effect = (
                lambda objective, n_trials: [
                    objective({"learning_rate": 1e-3}, {}, i) for i in range(n_trials)
                ]
            )
            tune(config)
    finally:
        REGISTRY._registry.pop(
            next(
                k
                for k in REGISTRY._registry
                if k.name == metric_name
                and k.registry_type == RegistryType.EVALUATION_FUNCTION
            )
        )

    assert trained_models == ["base-model"] * 3
    assert evaluated_models == [str(tmp_path / f"trial_{i}") for i in range(3)]
    assert config.model.model_name == "base-model"


def _run_trial_with_custom_metric(
    evaluation_fn: Callable, output_dir: Path
) -> dict[str, float]:
    """Runs one trial with mocked training, and returns the metrics it reports."""
    with (
        patch(
            "oumi.core.evaluation.evaluator.REGISTRY.get_evaluation_function",
            return_value=evaluation_fn,
        ),
        patch("oumi.tune.train", return_value={"eval_loss": 1.0}),
        patch("oumi.tune.build_tuner") as mock_build_tuner,
    ):
        tune(
            TuningConfig(
                model=ModelParams(model_name="base-model"),
                tuning=TuningParams(
                    n_trials=1,
                    output_dir=str(output_dir),
                    evaluation_metrics=["eval_loss", "custom_metric"],
                    evaluation_direction=["minimize", "maximize"],
                    custom_eval_metrics=["custom_metric"],
                ),
            )
        )
        objective = mock_build_tuner.return_value.optimize.call_args.args[0]
        return objective({}, {}, 0)


@pytest.mark.parametrize(
    "evaluation_output",
    [
        {"custom_metric": 0.5, "other_metric": 0.1},
        EvaluationResult(task_name="custom_metric", task_result={"custom_metric": 0.5}),
        EvaluationResult(
            task_name="custom_metric",
            task_result={"results": {"custom_metric": {"custom_metric": 0.5}}},
        ),
    ],
    ids=["dict", "flat_evaluation_result", "nested_evaluation_result"],
)
def test_tune_reads_custom_metric(
    evaluation_output: dict[str, Any] | EvaluationResult, tmp_path: Path
):
    metrics = _run_trial_with_custom_metric(lambda: evaluation_output, tmp_path)

    assert metrics == {"eval_loss": 1.0, "custom_metric": 0.5}


def test_tune_custom_metric_missing_from_results(tmp_path: Path):
    with pytest.raises(
        ValueError,
        match=r"`custom_metric` must return a value for `custom_metric`.*'accuracy'",
    ):
        _run_trial_with_custom_metric(lambda: {"accuracy": 0.5}, tmp_path)


def test_tune_stops_bad_trials_early(tmp_path: Path):
    pytest.importorskip("optuna")
    losses = [1.0, 2.0, 0.5]
    stopped = []

    def fake_train(config, additional_callbacks, **kwargs):
        loss = losses[len(stopped)]
        control = TrainerControl()
        additional_callbacks[0].on_evaluate(
            config.training,
            TrainerState(global_step=10),
            control,
            metrics={"eval_loss": loss},
        )
        stopped.append(control.should_training_stop)
        return {"eval_loss": loss}

    with patch("oumi.tune.train", side_effect=fake_train):
        tune(
            TuningConfig(
                model=ModelParams(model_name="base-model"),
                tuning=TuningParams(
                    n_trials=3,
                    output_dir=str(tmp_path),
                    fixed_training_params={"eval_strategy": "steps"},
                    tuner_pruner="MedianPruner",
                    tuner_pruner_kwargs={"n_startup_trials": 1},
                ),
            )
        )

    assert stopped == [False, True, False]
    results = pd.read_csv(tmp_path / "trials_results.csv")
    assert results["state"].tolist() == ["COMPLETE", "PRUNED", "COMPLETE"]


@pytest.mark.parametrize("empty_eval_results", [{}, None])
def test_tune_raises_value_error_when_eval_results_empty(
    empty_eval_results: dict[str, float] | None, tmp_path: Path
):
    with (
        patch("oumi.tune.train", return_value=empty_eval_results),
        patch("oumi.tune.build_tuner") as mock_build_tuner,
    ):
        with pytest.raises(
            ValueError, match="Eval results must be a non-empty dictionary of metrics"
        ):
            tune(
                TuningConfig(
                    model=ModelParams(model_name="base-model"),
                    tuning=TuningParams(
                        n_trials=1,
                        output_dir=str(tmp_path),
                    ),
                )
            )
            objective = mock_build_tuner.return_value.optimize.call_args.args[0]
            objective({}, {}, 0)


def test_tune_raises_value_error_on_custom_eval_result_count_mismatch(tmp_path: Path):
    metric_name = "test_tune_mismatch_metric"

    @register_evaluation_function(metric_name)
    def _metric():
        return {}

    try:
        with (
            patch("oumi.tune.train", return_value={"eval_loss": 1.0}),
            patch("oumi.evaluate.evaluate", return_value=[]),
            patch("oumi.tune.build_tuner") as mock_build_tuner,
        ):
            with pytest.raises(
                ValueError, match="Expected 1 custom evaluation results, got 0"
            ):
                tune(
                    TuningConfig(
                        model=ModelParams(model_name="base-model"),
                        tuning=TuningParams(
                            n_trials=1,
                            output_dir=str(tmp_path),
                            evaluation_metrics=["eval_loss"],
                            evaluation_direction=["minimize"],
                            custom_eval_metrics=[metric_name],
                        ),
                    )
                )
                objective = mock_build_tuner.return_value.optimize.call_args.args[0]
                objective({}, {}, 0)
    finally:
        REGISTRY._registry.pop(
            next(
                k
                for k in REGISTRY._registry
                if k.name == metric_name
                and k.registry_type == RegistryType.EVALUATION_FUNCTION
            )
        )
