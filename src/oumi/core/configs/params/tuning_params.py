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

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from oumi.core.configs.params.base_params import BaseParams
from oumi.core.configs.params.peft_params import PeftParams
from oumi.core.configs.params.telemetry_params import TelemetryParams
from oumi.core.configs.params.training_params import (
    TrainerType,
    TrainingParams,
)
from oumi.core.registry import REGISTRY, RegistryType
from oumi.exceptions import OumiConfigError
from oumi.utils.logging import logger
from oumi.utils.str_utils import sanitize_run_name


class TunerType(Enum):
    """Enum representing the supported tuners."""

    OPTUNA = "optuna"


class ParamType(Enum):
    """Enum representing the type of parameter to tune."""

    CATEGORICAL = "categorical"
    INT = "int"
    FLOAT = "float"
    LOGUNIFORM = "loguniform"
    UNIFORM = "uniform"

    @staticmethod
    def verify_param_spec(
        param_name: str,
        param_spec: dict,
        valid_training_params: set[str],
        type_name: str = "",
    ) -> None:
        """Verifies that a parameter specification is valid."""
        if param_name not in valid_training_params:
            raise OumiConfigError(
                f"Invalid tunable parameter: {param_name}. "
                f"Must be a valid `{type_name}` field."
            )
        elif isinstance(param_spec, dict):
            # Validate required keys
            if "type" not in param_spec:
                raise OumiConfigError(
                    f"Tunable parameter '{param_name}' must have 'type' key"
                )

            param_type_str = param_spec["type"]

            # Validate type is a valid ParamType
            try:
                param_type = ParamType(param_type_str)
            except ValueError:
                valid_types = [t.value for t in ParamType]
                raise OumiConfigError(
                    f"Invalid type '{param_type_str}' for parameter"
                    f" '{param_name}'. Must be one of: {valid_types}"
                )
            # Validate based on parameter type
            if param_type == ParamType.CATEGORICAL:
                if "choices" not in param_spec:
                    raise OumiConfigError(
                        f"Categorical parameter '{param_name}' must have 'choices' key"
                    )
                if (
                    not isinstance(param_spec["choices"], list)
                    or len(param_spec["choices"]) == 0
                ):
                    raise OumiConfigError(
                        f"Categorical parameter '{param_name}' must have"
                        " non-empty choices list"
                    )
            else:
                # All other types need low and high
                required_keys = {"low", "high"}
                if not required_keys.issubset(param_spec.keys()):
                    raise OumiConfigError(
                        f"Parameter '{param_name}' must have 'low' and 'high' keys"
                    )
        else:
            raise OumiConfigError(f"Tunable parameter '{param_name}' must be a dict")


@dataclass
class TuningParams(BaseParams):
    n_trials: int = field(default_factory=int)
    """Number of tuning trials to perform.

    This defines how many different hyperparameter configurations will be evaluated
    during the tuning process.
    """

    tunable_training_params: dict[str, dict] = field(default_factory=dict)
    """Dictionary mapping parameter names to their search spaces.

    Each value should be a dict specifying the parameter type and range::

        {
            "type": "float",  # or ParamType enum value
            "low": 1e-5,
            "high": 1e-2
        }

    Supported types from ParamType enum:

    - ``CATEGORICAL``: List of discrete choices
    - ``INT``: Integer range
    - ``FLOAT``: Float range (uniform sampling)
    - ``LOGUNIFORM``: Float range with log-scale sampling
    - ``UNIFORM``: Float range with uniform sampling
    """

    fixed_training_params: dict = field(default_factory=dict)
    """A dictionary containing the fixed parameters for the training process.

    These parameters will remain constant throughout the tuning process and will not be
    modified. This allows you to set certain training parameters that you do not wish to
    tune, while still allowing other parameters to be optimized.
    """

    tunable_peft_params: dict[str, dict] = field(default_factory=dict)
    """Dictionary mapping PEFT parameter names to their search spaces.

    Each value should be a dict specifying the parameter type and range::

        {
            "type": "categorical",  # or ParamType enum value
            "choices": ["8", "16", "32"]
        }

    Supported types from ParamType enum:

    - CATEGORICAL: List of discrete choices
    - INT: Integer range
    - FLOAT: Float range (uniform sampling)
    - LOGUNIFORM: Float range with log-scale sampling
    - UNIFORM: Float range with uniform sampling
    """

    fixed_peft_params: dict = field(default_factory=dict)
    """A dictionary containing the fixed parameters for the PEFT configuration.

    These parameters will remain constant throughout the tuning process and will not be
    modified. This allows you to set certain PEFT parameters that you do not wish to
    tune, while still allowing other parameters to be optimized.
    """

    output_dir: str = "output"
    """Directory where the output files will be saved.

    This includes all trained models, evaluation results, and any other artifacts
    produced during the tuning process.
    """

    tuning_study_name: str | None = "oumi-tuning"
    """A unique identifier for the current tuning run.

    This name is used to identify the tuning study in logging outputs, saved model
    checkpoints, and experiment tracking tools like Weights & Biases or
    TensorBoard.
    """

    evaluation_metrics: list[str] = field(default_factory=lambda: ["eval_loss"])
    """The metrics used to evaluate the performance of the model during tuning.

    These metrics are used to compare different hyperparameter configurations and select
    the best-performing parameter configuration.
    """

    evaluation_direction: list[str] = field(default_factory=lambda: ["minimize"])
    """The direction of optimization for each evaluation metric.

    This can be either "minimize" or "maximize", depending on whether lower or higher
    values of the evaluation metric indicate better performance. If only one value is
    provided, it is applied to all metrics.
    """

    log_level: str = "info"
    """The logging level for the main Oumi logger.

    Possible values are "debug", "info", "warning", "error", "critical".
    """

    logging_strategy: str = "trials"
    """The strategy to use for logging during the tuning process.

    Possible values are:
    - "trials": Log every `logging_steps` steps.
    - "epoch": Log at the end of each epoch for each trail configuration.
    - "no": Disable logging.
    """

    logging_dir: str | None = None
    """The directory where training logs will be saved.

    If not specified, defaults to a "logs" subdirectory within the `output_dir`.
    """

    log_examples: bool = False
    """Whether to log an example of the data in the first step for debugging purposes.

    If True, the example will be logged to the console.
    """

    telemetry: TelemetryParams = field(default_factory=TelemetryParams)
    """Parameters for telemetry.

    This field contains telemetry configuration options.
    """

    load_if_exists: bool = field(default_factory=bool)
    """Whether to load an existing tuning study if it exists.

    If True, the tuner will attempt to load a previously saved tuning study from disk.
    If no existing study is found, a new one will be created.
    """

    storage: str | None = None
    """The storage URL for the tuning study.

    This can be a database URL (e.g., SQLite, PostgreSQL) or a file path for local
    storage. If not specified, the study will be stored in memory and will not persist.

    NOTE: In-memory storage does not support loading existing studies later.
    If something breaks during tuning, all progress will be lost.
    """

    tuner_type: TunerType = TunerType.OPTUNA
    """The type of tuner to use for hyperparameter optimization.

    Possible values are:

    - ``OPTUNA``: Optuna tuner.
    """

    trainer_type: TrainerType = TrainerType.TRL_SFT
    """The type of trainer to use for model training.

    Possible values are:

    - ``TRL_SFT``: TRL's SFT Trainer

    TODO: Add more options in the future.
    """

    tuner_sampler: str | None = None
    """The sampler to use for the tuner.

    This is specific to the tuner type. For Optuna, this could be "TPESampler",
    "RandomSampler", etc. If not specified, the default sampler for the tuner will be
    used.
    """

    tuner_pruner: str | None = None
    """The pruner to use for stopping unpromising trials early.

    This is specific to the tuner type. For Optuna, this could be "MedianPruner",
    "SuccessiveHalvingPruner" or "HyperbandPruner". Trials are compared after every
    evaluation during training, so `eval_strategy` must be set. If not specified, every
    trial trains to the end.
    """

    tuner_pruner_kwargs: dict[str, Any] = field(default_factory=dict)
    """Keyword arguments for the pruner, e.g. `{"n_startup_trials": 3}`.

    Resources and warmup are counted in training steps.
    """

    custom_eval_metrics: list[str] | None = field(default_factory=list)
    """Custom evaluation metrics.

    This specifies if the tuner will use user defined evaluation metrics to tune the
    model parameters.
    """

    def __post_init__(self):
        """Verifies params."""
        if self.logging_dir is None:
            self.logging_dir = f"{self.output_dir}/logs"

        # Validate logging strategy
        valid_logging_strategies = {"trials", "epoch", "no"}
        if self.logging_strategy not in valid_logging_strategies:
            raise OumiConfigError(
                f"Invalid logging_strategy: {self.logging_strategy}. "
                f"Choose from {valid_logging_strategies}."
            )

        # Validate evaluation metrics and directions
        if len(self.evaluation_metrics) != len(self.evaluation_direction):
            if len(self.evaluation_direction) == 1:
                self.evaluation_direction *= len(self.evaluation_metrics)
                logger.warning(
                    "Single evaluation_direction provided. "
                    "Applying it to all evaluation_metrics."
                )
            else:
                raise OumiConfigError(
                    "Length of evaluation_metrics must match length of "
                    "evaluation_direction, or evaluation_direction must be of length 1."
                )

        # Validate each evaluation direction
        for direction in self.evaluation_direction:
            if direction not in {"minimize", "maximize"}:
                raise OumiConfigError(
                    f"Invalid evaluation_direction: {direction}. "
                    'Choose either "minimize" or "maximize".'
                )

        # Warn if using multiple metrics with incompatible logging strategy
        if len(self.evaluation_metrics) > 1 and self.logging_strategy == "epoch":
            logger.warning(
                "Using multiple evaluation_metrics with 'epoch' logging_strategy "
                "may lead to ambiguous logging. Consider using 'trials' instead."
            )

        # Validate trainer type
        # TODO: Add more options in the future.
        if self.trainer_type != TrainerType.TRL_SFT:
            raise OumiConfigError(
                f"Invalid trainer_type: {self.trainer_type}. "
                f"Choose from {[t.value for t in [TrainerType.TRL_SFT]]}."
            )

        # Validate that the params keys are valid TrainingParams fields
        valid_training_params = {
            field.name for field in TrainingParams.__dataclass_fields__.values()
        }

        # Verify fixed training params keys are valid TrainingParams fields
        for param_name in self.fixed_training_params.keys():
            if param_name not in valid_training_params:
                raise OumiConfigError(
                    f"Invalid fixed parameter: {param_name}. "
                    f"Must be a valid `TrainingParams` field."
                )

        # Ensure tunable_training_params values are valid
        for param_name, param_spec in self.tunable_training_params.items():
            ParamType.verify_param_spec(
                param_name, param_spec, valid_training_params, "TrainingParams"
            )

        # Validate that the params keys are valid PEFTParams fields
        valid_training_params = {
            field.name for field in PeftParams.__dataclass_fields__.values()
        }
        # Verify fixed training params keys are valid PEFT fields
        for param_name in self.fixed_peft_params.keys():
            if param_name not in valid_training_params:
                raise OumiConfigError(
                    f"Invalid fixed parameter: {param_name}. "
                    f"Must be a valid `PeftParams` field."
                )

        # Ensure tunable_training_params values are valid
        for param_name, param_spec in self.tunable_peft_params.items():
            ParamType.verify_param_spec(
                param_name, param_spec, valid_training_params, "PeftParams"
            )

        self._validate_pruner()

        self.tuning_study_name = sanitize_run_name(self.tuning_study_name)

        # Validate custom evaluation metrics are registered in Oumi
        if self.custom_eval_metrics:
            try:
                import oumi.evaluation.registry  # noqa: F401
            except Exception:
                # Best-effort: continue, REGISTRY decorator may still lazy-load
                pass

            unknown: list[str] = []
            for name in self.custom_eval_metrics:
                if not isinstance(name, str) or not name:
                    unknown.append(str(name))
                    continue
                if REGISTRY.get_evaluation_function(name) is None:
                    unknown.append(name)

            if unknown:
                available = sorted(
                    REGISTRY.get_all(RegistryType.EVALUATION_FUNCTION).keys()
                )
                raise OumiConfigError(
                    "Unregistered custom_eval_metrics detected: "
                    f"{unknown}. Available evaluation functions: {available}"
                )

    def _validate_pruner(self) -> None:
        """Checks that trials report the metric that the pruner compares."""
        if self.tuner_pruner is None:
            if self.tuner_pruner_kwargs:
                raise OumiConfigError("tuner_pruner_kwargs requires tuner_pruner.")
            return
        if len(self.evaluation_metrics) != 1:
            raise OumiConfigError(
                "tuner_pruner supports a single metric in evaluation_metrics. "
                f"Actual: {self.evaluation_metrics}"
            )
        if self.custom_eval_metrics:
            raise OumiConfigError(
                "tuner_pruner does not support custom_eval_metrics, because they are "
                "computed after training."
            )
        if (
            "eval_strategy" not in self.tunable_training_params
            and self.fixed_training_params.get("eval_strategy", "no") == "no"
        ):
            raise OumiConfigError(
                "tuner_pruner needs evaluations during training. Set `eval_strategy` "
                "in fixed_training_params."
            )

    @property
    def telemetry_dir(self) -> Path | None:
        """Returns the telemetry stats output directory."""
        result: Path | None = None
        if self.telemetry.telemetry_dir:
            result = Path(self.telemetry.telemetry_dir)

        if self.output_dir:
            output_dir = Path(self.output_dir)
            # If `telemetry.telemetry_dir` is relative, then treat it
            # as a sub-directory of `output_dir`.
            if result and not result.is_absolute():
                result = output_dir / result

        return result
