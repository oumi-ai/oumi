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

import re
from typing import Any

from oumi.core.registry import RegistryType, register

_BOXED_INT_PATTERN = re.compile(r"\\boxed\{([-+]?[0-9]+)\}")
_MAX_INT_DIGITS = 4300


def _extract_prediction(response: str) -> int | None:
    r"""Returns the numeric answer extracted from `\boxed{...}`, or None otherwise."""
    if "\\boxed{" not in response:
        return None
    first = _BOXED_INT_PATTERN.search(response)
    if first is None:
        return None
    # Conflicting answers invalidate the prediction.
    if _BOXED_INT_PATTERN.search(response, first.end()) is not None:
        return None
    number_str = first.group(1)
    sign = ""
    digits = number_str
    if digits[0] in "+-":
        sign = digits[0]
        digits = digits[1:].lstrip("0") or "0"
    else:
        digits = digits.lstrip("0") or "0"
    if len(digits) > _MAX_INT_DIGITS:
        return None
    try:
        return int(f"{sign}{digits}" if sign else digits)
    except ValueError:
        return None


def compute_letter_count_reward(completion: str, target_count: int) -> float:
    """Computes the rewards for counting the letters in a string.

    Args:
        completion: The completion string from the LLM.
        target_count: The target count of letters.

    Returns:
        The reward value.
    """
    count = _extract_prediction(completion)

    # Lowest reward goes to unparseable responses
    if count is None:
        return -3.0

    delta = abs(count - target_count)

    # Reward scales from [0, -2) as delta increases
    # Ensures that "worse" answers (where the counts are off by a higher amount) are
    # penalized while never reaching -3.0 which is reserved for unparseable answers.
    return (1 / (delta + 0.5)) - 2


@register("count_letters", RegistryType.REWARD_FUNCTION)
def _count_letters(
    completions: list[list[dict[str, Any]]],
    letter_count: list[int],
    **kwargs: dict[str, Any],
) -> list[float]:
    """Custom reward function for counting letters in a string.

    For more details on custom reward functions used in trl's GRPOTrainer, see:
    https://huggingface.co/docs/trl/main/en/grpo_trainer#using-a-custom-reward-function.

    Args:
        completions: The list of completions from the LLM.
        letter_count: The list of target count of letters.
        kwargs: Unused.

    Returns:
        The reward values for each completion, calculated as the negative of the
        absolute difference between the count and the target count. The count is assumed
        to be the last group of consecutive digits in the completion string.
    """
    completions_strs = [c[0]["content"] for c in completions]
    return [
        compute_letter_count_reward(c, t)
        for c, t in zip(completions_strs, letter_count, strict=True)
    ]
