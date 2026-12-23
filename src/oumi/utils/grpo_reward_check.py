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

"""Checks the reward setup of a GRPO config before training on it."""

import itertools
import math
import random
import re
from dataclasses import dataclass
from typing import Any

import torch
from tqdm.auto import tqdm

from oumi.builders import (
    build_dataset_mixture,
    build_model,
    build_reward_functions,
    build_tokenizer,
)
from oumi.core.configs import DatasetSplit, TrainerType, TrainingConfig
from oumi.core.trainers.verl_grpo_rewards import VERL_REWARD_SCORE_KEY, combined_reward
from oumi.core.trainers.verl_grpo_trainer import VerlGrpoTrainer
from oumi.exceptions import OumiConfigError
from oumi.utils.grpo_utils import try_prepare_trl_grpo_example

_MAX_EXAMPLES = 3
_MAX_EXAMPLE_CHARS = 200


@dataclass
class ScoredCompletion:
    """A sampled completion and the reward it got."""

    prompt_index: int
    text: str
    reward: float
    cut_off: bool
    """Whether the completion hit the max length before the model finished."""

    expected_answer: str | None = None

    @property
    def last_line(self) -> str:
        """The last line of the text, which usually has the final answer."""
        return self.text.strip().rpartition("\n")[-1]

    @property
    def missed_answer(self) -> bool:
        """Whether the completion ends with the expected answer but got no reward."""
        if self.reward > 0 or self.cut_off or not self.expected_answer:
            return False
        # Don't match 72 inside 172, 720 or 72.5.
        pattern = rf"(?<![\w.]){re.escape(self.expected_answer)}(?!\w|\.\d)"
        return re.search(pattern, self.last_line.replace(",", "")) is not None


@dataclass
class RewardCheckReport:
    """Summary of the rewards that a model's completions get before training."""

    completions: list[ScoredCompletion]

    @property
    def rewards(self) -> list[float]:
        """The reward of every completion."""
        return [c.reward for c in self.completions]

    @property
    def reward_rate(self) -> float:
        """Share of completions with a reward above 0."""
        return sum(r > 0 for r in self.rewards) / len(self.completions)

    @property
    def cut_off_rate(self) -> float:
        """Share of completions cut off by the max completion length."""
        return sum(c.cut_off for c in self.completions) / len(self.completions)

    @property
    def same_reward_rate(self) -> float:
        """Share of prompts whose completions all got the same reward."""
        groups: dict[int, set[float]] = {}
        for c in self.completions:
            groups.setdefault(c.prompt_index, set()).add(c.reward)
        return sum(len(rewards) == 1 for rewards in groups.values()) / len(groups)

    @property
    def missed_answers(self) -> list[ScoredCompletion]:
        """Completions that end with the expected answer but got no reward."""
        return [c for c in self.completions if c.missed_answer]

    def warnings(self) -> list[str]:
        """Returns a message for each number that is likely to hurt training."""
        warnings = []
        if self.same_reward_rate > 0.5:
            warnings.append(
                "Most prompts give every completion the same reward, so GRPO learns "
                "nothing from them. They may be too easy or too hard for the model."
            )
        if self.cut_off_rate > 0.5:
            warnings.append(
                "Most completions are cut off. Consider raising "
                "`training.grpo.max_completion_length`."
            )
        # Some rewards are never positive, e.g. 0 for a perfect answer.
        if min(self.rewards) < 0:
            return warnings
        if self.reward_rate < 0.05:
            warnings.append(
                "Almost no completion gets a reward. Check that the prompt asks for "
                "the format that the reward function looks for."
            )
        if len(self.missed_answers) >= 0.1 * len(self.completions):
            warnings.append(
                "Many completions end with the expected answer but get no reward. The "
                "reward function may be too strict."
            )
        return warnings

    def to_text(self) -> str:
        """Formats the report for the terminal."""
        rewards = self.rewards
        num_prompts = len({c.prompt_index for c in self.completions})
        lines = [
            f"Reward check: {len(rewards)} completions for {num_prompts} prompts",
            f"  Reward min / mean / max:       {min(rewards):.3g} / "
            f"{sum(rewards) / len(rewards):.3g} / {max(rewards):.3g}",
            f"  Completions with a reward > 0: {self.reward_rate:.1%}",
            f"  Prompts with equal rewards:    {self.same_reward_rate:.1%}",
            f"  Completions cut off:           {self.cut_off_rate:.1%}",
            f"  Answer found but no reward:    {len(self.missed_answers)}",
        ]
        for c in self.missed_answers[:_MAX_EXAMPLES]:
            example = c.last_line[-_MAX_EXAMPLE_CHARS:]
            lines += ["", f"No reward, expected {c.expected_answer!r}:", f"  {example}"]
        lines += ["", *(f"WARNING: {warning}" for warning in self.warnings())]
        return "\n".join(lines).rstrip()


def _get_generation_kwargs(config: TrainingConfig) -> dict[str, Any]:
    """Returns the sampling settings that training would use."""
    grpo = config.training.grpo
    # Set top_p and top_k since trl and verl don't use the model's own defaults.
    kwargs: dict[str, Any] = {"do_sample": True, "top_p": 1.0, "top_k": 0}
    if config.training.trainer_type == TrainerType.TRL_GRPO:
        return kwargs | {
            "num_return_sequences": grpo.num_generations or 8,
            "max_new_tokens": grpo.max_completion_length or 256,
            "temperature": grpo.temperature,
            "repetition_penalty": grpo.repetition_penalty,
        }
    overrides = config.training.verl_config_overrides
    rollout = overrides.get("actor_rollout_ref", {}).get("rollout", {})
    max_length = overrides.get("data", {}).get("max_response_length")
    return kwargs | {
        # A single completion has nothing to be compared with.
        "num_return_sequences": max(2, rollout.get("n") or grpo.num_generations or 1),
        "max_new_tokens": max_length or grpo.max_completion_length or 512,
        "temperature": rollout.get("temperature", grpo.temperature),
        "repetition_penalty": 1.0,
    }


def _load_examples(config: TrainingConfig, tokenizer: Any, num_prompts: int) -> list:
    """Loads a few training examples in the format the trainer would see."""
    dataset: Any = build_dataset_mixture(
        config.data,
        tokenizer,
        DatasetSplit.TRAIN,
        seq_length=config.model.model_max_length,
    )
    if hasattr(dataset, "__len__"):
        rng = random.Random(config.training.seed)
        num_prompts = min(num_prompts, len(dataset))
        examples = [dataset[i] for i in rng.sample(range(len(dataset)), num_prompts)]
    else:
        examples = list(itertools.islice(dataset, num_prompts))
    if not examples:
        raise ValueError("The training dataset is empty.")

    if config.training.trainer_type == TrainerType.TRL_GRPO:
        examples = [try_prepare_trl_grpo_example(example) for example in examples]
    elif "conversation_json" in examples[0]:
        source = VerlGrpoTrainer._get_data_source_name(config.data.train)
        examples = [
            VerlGrpoTrainer._create_verl_data_entry_from_conversation(
                example, i, source, "train"
            )
            for i, example in enumerate(examples)
        ]
    if any(e.get("images") or e.get("agent_name") for e in examples):
        raise ValueError("The reward check only supports text prompts without tools.")
    return examples


@torch.inference_mode()
def _sample_completions(
    model: Any, tokenizer: Any, prompt: str | list[dict], generation_kwargs: dict
) -> list[tuple[str, bool]]:
    """Samples completions for a prompt, and whether each one was cut off."""
    if isinstance(prompt, str):
        inputs = tokenizer(prompt, return_tensors="pt")
    else:
        inputs = tokenizer.apply_chat_template(
            prompt, add_generation_prompt=True, return_tensors="pt", return_dict=True
        )
    inputs = inputs.to(model.device)
    output_ids = model.generate(
        **inputs, **generation_kwargs, pad_token_id=tokenizer.pad_token_id
    )[:, inputs["input_ids"].shape[1] :]

    eos_ids = model.generation_config.eos_token_id
    eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
    eos_ids.add(tokenizer.eos_token_id)
    texts = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    return [
        (text, eos_ids.isdisjoint(ids)) for text, ids in zip(texts, output_ids.tolist())
    ]


def _score_trl(config: TrainingConfig, example: dict, texts: list[str]) -> list[float]:
    """Scores completions of one prompt the way trl's GRPO trainer does."""
    prompt = example["prompt"]
    completions: list = texts
    if not isinstance(prompt, str):
        completions = [[{"role": "assistant", "content": text}] for text in texts]
    # trl passes every other column on, repeated for each completion.
    columns = {
        key: [value] * len(texts)
        for key, value in example.items()
        if key not in ("prompt", "completion")
    }
    functions = build_reward_functions(config.training)
    weights = config.training.reward_weights or [1.0] * len(functions)
    totals = [0.0] * len(texts)
    for function, weight in zip(functions, weights, strict=True):
        scores = function(
            prompts=[prompt] * len(texts), completions=completions, **columns
        )
        for i, score in enumerate(scores):
            if score is not None and not math.isnan(score):
                totals[i] += weight * float(score)
    return totals


def _score_verl(config: TrainingConfig, example: dict, texts: list[str]) -> list[float]:
    """Scores completions of one prompt the way verl does."""
    scores = [
        combined_reward(
            data_source=example["data_source"],
            solution_str=text,
            ground_truth=example["reward_model"]["ground_truth"],
            extra_info=example.get("extra_info"),
            reward_function_names=config.training.reward_functions or [],
            reward_weights=config.training.reward_weights,
            reward_function_kwargs=config.training.reward_function_kwargs,
        )[VERL_REWARD_SCORE_KEY]
        for text in texts
    ]
    return [float(score) for score in scores]  # type: ignore[arg-type]


def check_rewards(config: TrainingConfig, num_prompts: int = 16) -> RewardCheckReport:
    """Samples completions for a few training prompts and scores them.

    Uses the model, data, sampling settings and reward functions of the config, so the
    rewards are the ones that the first training steps would see.

    Args:
        config: A `TRL_GRPO` or `VERL_GRPO` training config.
        num_prompts: The number of training prompts to sample completions for.

    Returns:
        A report on the rewards.
    """
    trainer_type = config.training.trainer_type
    if trainer_type not in (TrainerType.TRL_GRPO, TrainerType.VERL_GRPO):
        raise OumiConfigError(
            f"The reward check needs a GRPO trainer. Actual: {trainer_type}"
        )
    if not config.training.reward_functions:
        raise OumiConfigError("The reward check needs `training.reward_functions`.")
    if config.training.grpo.rollout_function:
        raise OumiConfigError("The reward check doesn't support rollout functions.")

    is_trl = trainer_type == TrainerType.TRL_GRPO
    score = _score_trl if is_trl else _score_verl
    generation_kwargs = _get_generation_kwargs(config)
    tokenizer = build_tokenizer(config.model)
    examples = _load_examples(config, tokenizer, num_prompts)
    model = build_model(config.model).eval()

    completions = []
    for index, example in enumerate(tqdm(examples, desc="Checking rewards")):
        samples = _sample_completions(
            model, tokenizer, example["prompt"], generation_kwargs
        )
        rewards = score(config, example, [text for text, _ in samples])
        # trl has no standard column for the expected answer.
        answer = None if is_trl else example["reward_model"]["ground_truth"]
        answer = str(answer) if isinstance(answer, str | int | float) else None
        completions += [
            ScoredCompletion(index, text, reward, cut_off, answer)
            for (text, cut_off), reward in zip(samples, rewards)
        ]
    return RewardCheckReport(completions)
