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

"""Configuration module for the Oumi (Open Universal Machine Intelligence) library.

This module provides various configuration classes and parameters used throughout
the Oumi framework for tasks such as training, evaluation, inference,
and job management.

The configurations are organized into different categories:

- Evaluation:
    - :class:`~oumi.core.configs.async_evaluation_config.AsyncEvaluationConfig`
    - :class:`~oumi.core.configs.evaluation_config.EvaluationConfig`
    - :class:`~oumi.core.configs.evaluation_config.EvaluationFramework`
- Generation and Inference:
    - :class:`~oumi.core.configs.params.generation_params.GenerationParams`
    - :class:`~oumi.core.configs.inference_config.InferenceConfig`
    - :class:`~oumi.core.configs.inference_engine_type.InferenceEngineType`
- Job Management:
    - :class:`~oumi.core.configs.job_config.JobConfig`
    - :class:`~oumi.core.configs.job_config.JobResources`
    - :class:`~oumi.core.configs.job_config.StorageMount`
- Data:
    - :class:`~oumi.core.configs.params.data_params.DataParams`
    - :class:`~oumi.core.configs.params.data_params.DatasetParams`
    - :class:`~oumi.core.configs.params.data_params.DatasetSplit`
    - :class:`~oumi.core.configs.params.data_params.DatasetSplitParams`
    - :class:`~oumi.core.configs.params.data_params.MixtureStrategy`
- Model:
    - :class:`~oumi.core.configs.params.model_params.ModelParams`
    - :class:`~oumi.core.configs.params.peft_params.PeftParams`
    - :class:`~oumi.core.configs.params.fsdp_params.FSDPParams`
- Training:
    - :class:`~oumi.core.configs.training_config.TrainingConfig`
    - :class:`~oumi.core.configs.params.training_params.TrainingParams`
    - :class:`~oumi.core.configs.params.training_params.MixedPrecisionDtype`
    - :class:`~oumi.core.configs.params.training_params.SchedulerType`
    - :class:`~oumi.core.configs.params.training_params.TrainerType`
    - :class:`~oumi.core.configs.params.peft_params.LoraWeightInitialization`
    - :class:`~oumi.core.configs.params.peft_params.PeftSaveMode`
    - :class:`~oumi.core.configs.params.grpo_params.GrpoParams`
- Profiling:
    - :class:`~oumi.core.configs.params.profiler_params.ProfilerParams`
- Telemetry:
    - :class:`~oumi.core.configs.params.telemetry_params.TelemetryParams`
- Judge:
    - :class:`~oumi.core.configs.judge_config.JudgeConfig`
    - :class:`~oumi.core.configs.params.judge_params.JudgeOutputType`
    - :class:`~oumi.core.configs.params.judge_params.JudgeResponseFormat`
    - :class:`~oumi.core.configs.params.rubric_judge_params.JudgeAggregation`
    - :class:`~oumi.core.configs.params.rubric_judge_params.JudgeCriterion`
    - :class:`~oumi.core.configs.params.rubric_judge_params.RubricJudgeParams`

Example:
    >>> from oumi.core.configs import ModelParams, TrainingConfig, TrainingParams
    >>> model_params = ModelParams(model_name="gpt2")
    >>> training_params = TrainingParams(num_train_epochs=3)
    >>> training_config = TrainingConfig(
    ...     model=model_params,
    ...     training=training_params,
    ... )
    >>> # Use the training_config in your training pipeline

Note:
    All configuration classes inherit from
        :class:`~oumi.core.configs.base_config.BaseConfig`,
        which provides common functionality such as serialization and validation.
"""

import importlib
from typing import TYPE_CHECKING, Any

from oumi.exceptions import OumiConfigError

if TYPE_CHECKING:
    from oumi.core.configs.analyze_config import (
        AnalyzeConfig,
        DatasetSource,
        SampleAnalyzerParams,
    )
    from oumi.core.configs.async_evaluation_config import AsyncEvaluationConfig
    from oumi.core.configs.base_config import BaseConfig
    from oumi.core.configs.environment_config import EnvironmentConfig
    from oumi.core.configs.evaluation_config import EvaluationConfig
    from oumi.core.configs.inference_config import InferenceConfig
    from oumi.core.configs.inference_engine_type import InferenceEngineType
    from oumi.core.configs.job_config import JobConfig, JobResources, StorageMount
    from oumi.core.configs.judge_config import JudgeConfig
    from oumi.core.configs.params.data_params import (
        DataParams,
        DatasetParams,
        DatasetSplit,
        DatasetSplitParams,
        MixtureStrategy,
        TrainTarget,
    )
    from oumi.core.configs.params.evaluation_params import (
        EvaluationBackend,
        EvaluationTaskParams,
        LMHarnessTaskParams,
    )
    from oumi.core.configs.params.fsdp_params import (
        AutoWrapPolicy,
        BackwardPrefetch,
        FSDPParams,
        ShardingStrategy,
        StateDictType,
    )
    from oumi.core.configs.params.generation_params import GenerationParams
    from oumi.core.configs.params.grpo_params import GrpoParams
    from oumi.core.configs.params.guided_decoding_params import GuidedDecodingParams
    from oumi.core.configs.params.judge_params import (
        JudgeOutputType,
        JudgeResponseFormat,
    )
    from oumi.core.configs.params.model_params import ModelParams
    from oumi.core.configs.params.peft_params import (
        LoraWeightInitialization,
        PeftParams,
        PeftSaveMode,
    )
    from oumi.core.configs.params.profiler_params import ProfilerParams
    from oumi.core.configs.params.remote_params import RemoteParams
    from oumi.core.configs.params.rubric_judge_params import (
        JudgeAggregation,
        JudgeCriterion,
        RubricJudgeParams,
    )
    from oumi.core.configs.params.synthesis_params import (
        DatasetSource as DatasetSourceParam,
    )
    from oumi.core.configs.params.synthesis_params import (
        DocumentSegmentationParams,
        DocumentSource,
        ExampleSource,
        GeneralSynthesisParams,
        GeneratedAttribute,
        GeneratedAttributePostprocessingParams,
        MultiTurnAttribute,
        SampledAttribute,
        SampledAttributeValue,
        SegmentationStrategy,
        TextConversation,
        TextMessage,
        TransformationStrategy,
        TransformationType,
        TransformedAttribute,
    )
    from oumi.core.configs.params.telemetry_params import TelemetryParams
    from oumi.core.configs.params.training_params import (
        MixedPrecisionDtype,
        SchedulerType,
        TrainerType,
        TrainingParams,
    )
    from oumi.core.configs.params.tuning_params import (
        TunerType,
        TuningParams,
    )
    from oumi.core.configs.quantization_config import QuantizationConfig
    from oumi.core.configs.synthesis_config import SynthesisConfig
    from oumi.core.configs.training_config import TrainingConfig
    from oumi.core.configs.tuning_config import TuningConfig

# The module in this package that defines each name. Modules are only imported when
# one of their names is first used: importing all of them also imports `trl`, `peft`
# and a large part of `transformers`, which takes seconds.
_LAZY_IMPORTS = {
    "AnalyzeConfig": "analyze_config",
    "DatasetSource": "analyze_config",
    "SampleAnalyzerParams": "analyze_config",
    "AsyncEvaluationConfig": "async_evaluation_config",
    "BaseConfig": "base_config",
    "EnvironmentConfig": "environment_config",
    "EvaluationConfig": "evaluation_config",
    "InferenceConfig": "inference_config",
    "InferenceEngineType": "inference_engine_type",
    "JobConfig": "job_config",
    "JobResources": "job_config",
    "StorageMount": "job_config",
    "JudgeConfig": "judge_config",
    "DataParams": "params.data_params",
    "DatasetParams": "params.data_params",
    "DatasetSplit": "params.data_params",
    "DatasetSplitParams": "params.data_params",
    "MixtureStrategy": "params.data_params",
    "TrainTarget": "params.data_params",
    "EvaluationBackend": "params.evaluation_params",
    "EvaluationTaskParams": "params.evaluation_params",
    "LMHarnessTaskParams": "params.evaluation_params",
    "AutoWrapPolicy": "params.fsdp_params",
    "BackwardPrefetch": "params.fsdp_params",
    "FSDPParams": "params.fsdp_params",
    "ShardingStrategy": "params.fsdp_params",
    "StateDictType": "params.fsdp_params",
    "GenerationParams": "params.generation_params",
    "GrpoParams": "params.grpo_params",
    "GuidedDecodingParams": "params.guided_decoding_params",
    "JudgeOutputType": "params.judge_params",
    "JudgeResponseFormat": "params.judge_params",
    "ModelParams": "params.model_params",
    "LoraWeightInitialization": "params.peft_params",
    "PeftParams": "params.peft_params",
    "PeftSaveMode": "params.peft_params",
    "ProfilerParams": "params.profiler_params",
    "RemoteParams": "params.remote_params",
    "JudgeAggregation": "params.rubric_judge_params",
    "JudgeCriterion": "params.rubric_judge_params",
    "RubricJudgeParams": "params.rubric_judge_params",
    "DatasetSourceParam": "params.synthesis_params",
    "DocumentSegmentationParams": "params.synthesis_params",
    "DocumentSource": "params.synthesis_params",
    "ExampleSource": "params.synthesis_params",
    "GeneralSynthesisParams": "params.synthesis_params",
    "GeneratedAttribute": "params.synthesis_params",
    "GeneratedAttributePostprocessingParams": "params.synthesis_params",
    "MultiTurnAttribute": "params.synthesis_params",
    "SampledAttribute": "params.synthesis_params",
    "SampledAttributeValue": "params.synthesis_params",
    "SegmentationStrategy": "params.synthesis_params",
    "TextConversation": "params.synthesis_params",
    "TextMessage": "params.synthesis_params",
    "TransformationStrategy": "params.synthesis_params",
    "TransformationType": "params.synthesis_params",
    "TransformedAttribute": "params.synthesis_params",
    "TelemetryParams": "params.telemetry_params",
    "MixedPrecisionDtype": "params.training_params",
    "SchedulerType": "params.training_params",
    "TrainerType": "params.training_params",
    "TrainingParams": "params.training_params",
    "TunerType": "params.tuning_params",
    "TuningParams": "params.tuning_params",
    "QuantizationConfig": "quantization_config",
    "SynthesisConfig": "synthesis_config",
    "TrainingConfig": "training_config",
    "TuningConfig": "tuning_config",
}

# Names that are exported under a different name than the one they are defined with.
_RENAMED_IMPORTS = {"DatasetSourceParam": "DatasetSource"}

__all__ = [
    "AsyncEvaluationConfig",
    "AutoWrapPolicy",
    "BackwardPrefetch",
    "BaseConfig",
    "DataParams",
    "DatasetParams",
    "DatasetSplit",
    "DatasetSplitParams",
    "AnalyzeConfig",
    "DatasetSource",
    "SampleAnalyzerParams",
    "EvaluationTaskParams",
    "EvaluationConfig",
    "EvaluationBackend",
    "EvaluationConfig",
    "EnvironmentConfig",
    "EvaluationTaskParams",
    "FSDPParams",
    "GenerationParams",
    "GrpoParams",
    "GuidedDecodingParams",
    "InferenceConfig",
    "InferenceEngineType",
    "JobConfig",
    "JobResources",
    "JudgeAggregation",
    "JudgeConfig",
    "JudgeCriterion",
    "JudgeOutputType",
    "JudgeResponseFormat",
    "LMHarnessTaskParams",
    "LoraWeightInitialization",
    "MixedPrecisionDtype",
    "TrainTarget",
    "MixtureStrategy",
    "ModelParams",
    "OumiConfigError",
    "PeftParams",
    "PeftSaveMode",
    "ProfilerParams",
    "RubricJudgeParams",
    "QuantizationConfig",
    "RemoteParams",
    "SchedulerType",
    "ShardingStrategy",
    "StateDictType",
    "StorageMount",
    "SynthesisConfig",
    "TelemetryParams",
    "TrainerType",
    "TrainingConfig",
    "TrainingParams",
    "TunerType",
    "TuningConfig",
    "TuningParams",
    "DatasetSourceParam",
    "DocumentSegmentationParams",
    "DocumentSource",
    "ExampleSource",
    "GeneratedAttributePostprocessingParams",
    "GeneralSynthesisParams",
    "GeneratedAttribute",
    "SampledAttribute",
    "SampledAttributeValue",
    "SegmentationStrategy",
    "TextConversation",
    "TextMessage",
    "TransformationStrategy",
    "TransformationType",
    "TransformedAttribute",
    "MultiTurnAttribute",
]


def __getattr__(name: str) -> Any:
    """Imports a config the first time it's accessed."""
    if name not in _LAZY_IMPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    module = importlib.import_module(f"{__name__}.{_LAZY_IMPORTS[name]}")
    value = getattr(module, _RENAMED_IMPORTS.get(name, name))
    # Cache the value so that later lookups don't go through `__getattr__`.
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Includes the configs that haven't been imported yet."""
    return sorted(globals().keys() | _LAZY_IMPORTS.keys())
