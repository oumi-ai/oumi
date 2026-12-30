import math
from unittest.mock import MagicMock, patch

import pytest
import torch
from transformers import BatchEncoding

from oumi.core.configs import (
    DataParams,
    DatasetParams,
    DatasetSplitParams,
    GrpoParams,
    ModelParams,
    TrainerType,
    TrainingConfig,
    TrainingParams,
)
from oumi.exceptions import OumiConfigError
from oumi.utils import grpo_reward_check
from oumi.utils.grpo_reward_check import (
    RewardCheckReport,
    ScoredCompletion,
    check_rewards,
)

_GSM8K_EXAMPLE = {
    "data_source": "gsm8k",
    "prompt": [{"role": "user", "content": "What is 70 + 2?"}],
    "reward_model": {"style": "rule", "ground_truth": "72"},
    "extra_info": {"split": "train"},
}
_LETTER_EXAMPLE = {
    "prompt": [{"role": "user", "content": "How many r's are in strawberry?"}],
    "letter_count": 3,
}


def _config(trainer_type: TrainerType, reward: str, **kwargs) -> TrainingConfig:
    split = DatasetSplitParams(datasets=[DatasetParams(dataset_name="my_data")])
    return TrainingConfig(
        data=DataParams(train=split, validation=split),
        model=ModelParams(model_name="test-model"),
        training=TrainingParams(
            trainer_type=trainer_type, reward_functions=[reward], **kwargs
        ),
    )


def _check(config: TrainingConfig, dataset: list, samples: list):
    with (
        patch.object(grpo_reward_check, "build_tokenizer"),
        patch.object(grpo_reward_check, "build_model"),
        patch.object(grpo_reward_check, "build_dataset_mixture", return_value=dataset),
        patch.object(grpo_reward_check, "_sample_completions", return_value=samples),
    ):
        return check_rewards(config)


def test_verl_rewards():
    report = _check(
        _config(TrainerType.VERL_GRPO, "gsm8k"),
        [_GSM8K_EXAMPLE, _GSM8K_EXAMPLE],
        [("#### 72", False), ("The answer is 72.", False), ("70 + 2 is", True)],
    )

    assert report.rewards == [1.0, 0.0, 0.0] * 2
    assert report.reward_rate == pytest.approx(1 / 3)
    assert report.cut_off_rate == pytest.approx(1 / 3)
    assert report.same_reward_rate == 0.0
    assert [c.text for c in report.missed_answers] == ["The answer is 72."] * 2
    assert "No reward, expected '72'" in report.to_text()


def test_trl_rewards_get_dataset_columns():
    report = _check(
        _config(TrainerType.TRL_GRPO, "count_letters", reward_weights=[2.0]),
        [_LETTER_EXAMPLE],
        [(r"\boxed{3}", False), ("three", False)],
    )

    assert report.rewards == [0.0, -6.0]
    # 0 is the best score of this function, so a reward rate of 0 is fine.
    assert report.reward_rate == 0.0
    assert report.warnings() == []


def test_trl_skips_missing_scores():
    with patch.object(
        grpo_reward_check,
        "build_reward_functions",
        return_value=[lambda **_: [None, math.nan], lambda **_: [1.0, 2.0]],
    ):
        report = _check(
            _config(TrainerType.TRL_GRPO, "count_letters"),
            [_LETTER_EXAMPLE] * 20,
            [("a", False), ("b", False)],
        )

    # Only 16 of the 20 prompts are checked.
    assert report.rewards == [1.0, 2.0] * 16


def test_conversation_dataset():
    conversation = (
        '{"messages": [{"role": "user", "content": "What is 70 + 2?"},'
        ' {"role": "assistant", "content": "72"}]}'
    )

    report = _check(
        _config(TrainerType.VERL_GRPO, "gsm8k"),
        [{"conversation_json": conversation}],
        [("#### 72", False)] * 2,
    )

    assert report.rewards == [1.0, 1.0]


def test_warnings_for_bad_setup():
    completions = [
        ScoredCompletion(i // 4, "It is 72.", 0.0, i % 4 > 0, "72") for i in range(8)
    ]
    warnings = RewardCheckReport(completions).warnings()

    assert len(warnings) == 4
    assert "same reward" in warnings[0]
    assert "cut off" in warnings[1]
    assert "Almost no completion" in warnings[2]
    assert "too strict" in warnings[3]


def test_no_reward_warnings_when_zero_is_the_best_score():
    completions = [
        ScoredCompletion(0, "It is 72.", 0.0, False, "72"),
        ScoredCompletion(0, "It is 70.", -2.0, False, "72"),
    ]
    assert RewardCheckReport(completions).warnings() == []


@pytest.mark.parametrize(
    "text,reward,expected",
    [
        ("It costs $1,234.", 0.0, True),
        ("It costs $1,234.", 1.0, False),
        ("It costs 11234", 0.0, False),
        ("It costs 1234.5", 0.0, False),
        ("First add 1234.\nThe answer is 5.", 0.0, False),
    ],
)
def test_missed_answer(text, reward, expected):
    completion = ScoredCompletion(0, text, reward, False, "1234")
    assert completion.missed_answer is expected


def test_cut_off_completion_is_not_a_missed_answer():
    assert not ScoredCompletion(0, "It costs 1234", 0.0, True, "1234").missed_answer


def test_generation_kwargs_match_trainer():
    trl = _config(TrainerType.TRL_GRPO, "count_letters")
    verl = _config(
        TrainerType.VERL_GRPO,
        "gsm8k",
        grpo=GrpoParams(max_completion_length=100, temperature=0.5),
        verl_config_overrides={
            "data": {"max_response_length": 1024},
            "actor_rollout_ref": {"rollout": {"n": 16}},
        },
    )

    defaults = {
        "do_sample": True,
        "top_p": 1.0,
        "top_k": 0,
        "repetition_penalty": 1.0,
    }
    assert grpo_reward_check._get_generation_kwargs(trl) == {
        **defaults,
        "num_return_sequences": 8,
        "max_new_tokens": 256,
        "temperature": 0.9,
    }
    assert grpo_reward_check._get_generation_kwargs(verl) == {
        **defaults,
        "num_return_sequences": 16,
        "max_new_tokens": 1024,
        "temperature": 0.5,
    }


@pytest.mark.parametrize("prompt", ["Hi", [{"role": "user", "content": "Hi"}]])
def test_sample_completions_finds_cut_off(prompt):
    prompt_ids = torch.tensor([[5, 6]])
    inputs = BatchEncoding({"input_ids": prompt_ids})
    tokenizer = MagicMock(eos_token_id=2, pad_token_id=0, return_value=inputs)
    tokenizer.apply_chat_template.return_value = inputs
    tokenizer.batch_decode.return_value = ["done", "not done"]
    model = MagicMock(device="cpu")
    model.generation_config.eos_token_id = [1, 2]
    model.generate.return_value = torch.tensor([[5, 6, 7, 1, 0], [5, 6, 7, 8, 9]])

    samples = grpo_reward_check._sample_completions(
        model, tokenizer, prompt, {"temperature": 0.9}
    )

    assert model.generate.call_args.kwargs["temperature"] == 0.9
    assert samples == [("done", False), ("not done", True)]
    assert tokenizer.batch_decode.call_args.args[0].tolist() == [[7, 1, 0], [7, 8, 9]]


def test_unsupported_configs():
    with pytest.raises(OumiConfigError, match="needs a GRPO trainer"):
        check_rewards(
            TrainingConfig(training=TrainingParams(trainer_type=TrainerType.TRL_SFT))
        )
    with pytest.raises(OumiConfigError, match="reward_functions"):
        check_rewards(
            TrainingConfig(training=TrainingParams(trainer_type=TrainerType.TRL_GRPO))
        )
    with pytest.raises(OumiConfigError, match="rollout functions"):
        check_rewards(
            _config(
                TrainerType.TRL_GRPO,
                "count_letters",
                grpo=GrpoParams(rollout_function="my_rollout"),
            )
        )
    with pytest.raises(ValueError, match="text prompts"):
        _check(
            _config(TrainerType.VERL_GRPO, "gsm8k"),
            [{**_GSM8K_EXAMPLE, "images": ["image"]}],
            [],
        )
