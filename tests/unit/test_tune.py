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

from unittest.mock import patch

from oumi.core.configs import ModelParams, TuningConfig
from oumi.core.configs.params.tuning_params import TuningParams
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
