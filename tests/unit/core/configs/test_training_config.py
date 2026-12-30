from unittest.mock import patch

import pytest

from oumi.core.configs import (
    DataParams,
    DatasetParams,
    DatasetSplitParams,
    FSDPParams,
    MixedPrecisionDtype,
    ModelParams,
    PeftParams,
    PeftSaveMode,
    TrainerType,
    TrainingConfig,
    TrainingParams,
)
from oumi.exceptions import OumiConfigError


def test_training_config_processor_kwargs():
    """Test that json, regex, and choice parameters are mutually exclusive."""
    config = TrainingConfig(
        model=ModelParams(
            model_name="llava-hf/llava-1.5-7b-hf",
            processor_kwargs={"num_patches": 16},
        ),
        data=DataParams(
            train=DatasetSplitParams(
                collator_name="llava_collator",
                datasets=[
                    DatasetParams(
                        dataset_name="merve/vqav2-small",
                        split="train",
                        dataset_kwargs={"processor_name": "llava-hf/llava-1.5-7b-hf"},
                    ),
                    DatasetParams(
                        dataset_name="HuggingFaceH4/llava-instruct-mix-vsft",
                        split="train",
                        dataset_kwargs={
                            "processor_name": "llava-hf/llava-1.5-7b-hf",
                            "processor_kwargs": {"num_patches": 32, "foo": "bar"},
                        },
                    ),
                    DatasetParams(
                        dataset_name="HuggingFaceM4/the_cauldron",
                        split="train",
                        subset="ocrvqa",
                        dataset_kwargs={
                            "processor_name": "microsoft/Phi-3-vision-128k-instruct"
                        },
                    ),
                    DatasetParams(
                        dataset_name="HuggingFaceM4/the_cauldron",
                        split="test",
                        subset="ocrvqa",
                        dataset_kwargs={
                            "processor_name": "llava-hf/llava-1.5-7b-hf",
                            "processor_kwargs": {},
                        },
                    ),
                ],
            ),
            validation=DatasetSplitParams(
                collator_name="llava_collator",
                datasets=[
                    DatasetParams(
                        dataset_name="merve/vqav2-small",
                        split="validation",
                        dataset_kwargs={"processor_name": "llava-hf/llava-1.5-7b-hf"},
                    )
                ],
            ),
            test=DatasetSplitParams(
                collator_name="llava_collator",
                datasets=[
                    DatasetParams(
                        dataset_name="HuggingFaceH4/llava-instruct-mix-vsft",
                        split="test",
                        dataset_kwargs={"processor_name": "llava-hf/llava-1.5-7b-hf"},
                    )
                ],
            ),
        ),
    )
    assert len(config.data.train.datasets) == 4
    assert config.data.train.datasets[0] == DatasetParams(
        dataset_name="merve/vqav2-small",
        split="train",
        dataset_kwargs={
            "processor_name": "llava-hf/llava-1.5-7b-hf",
            "processor_kwargs": {
                "num_patches": 16,
            },
        },
    )
    assert config.data.train.datasets[1] == DatasetParams(
        dataset_name="HuggingFaceH4/llava-instruct-mix-vsft",
        split="train",
        dataset_kwargs={
            "processor_name": "llava-hf/llava-1.5-7b-hf",
            "processor_kwargs": {"num_patches": 32, "foo": "bar"},
        },
    )
    assert config.data.train.datasets[2] == DatasetParams(
        dataset_name="HuggingFaceM4/the_cauldron",
        split="train",
        subset="ocrvqa",
        dataset_kwargs={"processor_name": "microsoft/Phi-3-vision-128k-instruct"},
    )
    assert config.data.train.datasets[3] == DatasetParams(
        dataset_name="HuggingFaceM4/the_cauldron",
        split="test",
        subset="ocrvqa",
        dataset_kwargs={
            "processor_name": "llava-hf/llava-1.5-7b-hf",
            "processor_kwargs": {},
        },
    )

    assert len(config.data.validation.datasets) == 1
    assert config.data.validation.datasets[0] == DatasetParams(
        dataset_name="merve/vqav2-small",
        split="validation",
        dataset_kwargs={
            "processor_name": "llava-hf/llava-1.5-7b-hf",
            "processor_kwargs": {
                "num_patches": 16,
            },
        },
    )

    assert len(config.data.test.datasets) == 1
    assert config.data.test.datasets[0] == DatasetParams(
        dataset_name="HuggingFaceH4/llava-instruct-mix-vsft",
        split="test",
        dataset_kwargs={
            "processor_name": "llava-hf/llava-1.5-7b-hf",
            "processor_kwargs": {
                "num_patches": 16,
            },
        },
    )


def _verl_grpo_config(model: ModelParams) -> TrainingConfig:
    return TrainingConfig(
        model=model,
        data=DataParams(
            validation=DatasetSplitParams(
                datasets=[DatasetParams(dataset_name="text_sft_jsonl")]
            )
        ),
        training=TrainingParams(trainer_type=TrainerType.VERL_GRPO),
    )


@patch("oumi.core.configs.training_config.logger")
def test_verl_grpo_warns_text_only_is_ignored(mock_logger):
    _verl_grpo_config(ModelParams(model_name="Qwen/Qwen3.5-4B", text_only=True))

    messages = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert any("model.text_only has no effect for VERL_GRPO" in m for m in messages)


@patch("oumi.core.configs.training_config.logger")
def test_verl_grpo_warns_freeze_layers_is_ignored(mock_logger):
    _verl_grpo_config(
        ModelParams(model_name="Qwen/Qwen3.5-4B", freeze_layers=["model.visual"])
    )

    messages = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert any("model.freeze_layers" in m and "VERL_GRPO" in m for m in messages)


@patch("oumi.core.configs.training_config.logger")
def test_verl_grpo_no_warning_without_ignored_model_options(mock_logger):
    _verl_grpo_config(ModelParams(model_name="Qwen/Qwen3.5-4B"))

    messages = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert not any("VERL_GRPO" in m for m in messages)


@patch("oumi.core.configs.training_config.logger")
def test_text_only_does_not_warn_for_hf_trainers(mock_logger):
    TrainingConfig(
        model=ModelParams(model_name="Qwen/Qwen3.5-4B", text_only=True),
        training=TrainingParams(trainer_type=TrainerType.TRL_SFT),
    )

    messages = [c.args[0] for c in mock_logger.warning.call_args_list]
    assert not any("text_only" in m for m in messages)


def test_mixed_precision_requires_fp32_model():
    with pytest.raises(OumiConfigError, match="model.torch_dtype_str: float32"):
        TrainingConfig(
            model=ModelParams(model_name="Qwen/Qwen3.5-4B", torch_dtype_str="bfloat16"),
            training=TrainingParams(mixed_precision_dtype=MixedPrecisionDtype.BF16),
        )


def _lora_mixed_precision_config(
    *,
    torch_dtype_str: str = "float32",
    mixed_precision_dtype: MixedPrecisionDtype = MixedPrecisionDtype.BF16,
    use_peft: bool = True,
    enable_fsdp: bool = True,
    enable_gradient_checkpointing: bool = True,
) -> TrainingConfig:
    return TrainingConfig(
        model=ModelParams(
            model_name="Qwen/Qwen3.5-4B", torch_dtype_str=torch_dtype_str
        ),
        training=TrainingParams(
            mixed_precision_dtype=mixed_precision_dtype,
            use_peft=use_peft,
            enable_gradient_checkpointing=enable_gradient_checkpointing,
        ),
        fsdp=FSDPParams(enable_fsdp=enable_fsdp),
    )


@pytest.mark.parametrize(
    "mixed_precision_dtype", [MixedPrecisionDtype.BF16, MixedPrecisionDtype.FP16]
)
def test_lora_fsdp_checkpointing_rejects_fp32_mixed_precision(mixed_precision_dtype):
    with pytest.raises(OumiConfigError, match="LoRA with FSDP"):
        _lora_mixed_precision_config(mixed_precision_dtype=mixed_precision_dtype)


@pytest.mark.parametrize(
    "overrides",
    [
        {"use_peft": False},
        {"enable_fsdp": False},
        {"enable_gradient_checkpointing": False},
        {
            "torch_dtype_str": "bfloat16",
            "mixed_precision_dtype": MixedPrecisionDtype.NONE,
        },
    ],
)
def test_lora_fsdp_checkpointing_allows_other_precision_setups(overrides):
    _lora_mixed_precision_config(**overrides)


@pytest.mark.parametrize(
    "training,peft,match",
    [
        (TrainingParams(trainer_type=TrainerType.OUMI), None, "not supported by"),
        (TrainingParams(save_final_model=False), None, "requires save_final_model"),
        (TrainingParams(save_steps=0), None, "requires save_final_model"),
        (
            TrainingParams(use_peft=True),
            PeftParams(peft_save_mode=PeftSaveMode.MERGED),
            "ADAPTER_ONLY",
        ),
    ],
)
def test_average_last_checkpoints_invalid(training, peft, match):
    training.average_last_checkpoints = 2
    with pytest.raises(OumiConfigError, match=match):
        TrainingConfig(training=training, peft=peft or PeftParams())
