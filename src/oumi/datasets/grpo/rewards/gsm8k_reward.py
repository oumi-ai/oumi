# Copyright 2024 Bytedance Ltd. and/or its affiliates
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

"""Derived from https://github.com/volcengine/verl/blob/main/verl/utils/reward_score/gsm8k.py.

This file was slightly modified to add additional args to gsm8k_reward.
"""

import re

from oumi.core.registry import RegistryType, register

# Keep these patterns linear, since completions can have long whitespace or dot runs.
_NUMBER_PATTERN = r"-?[0-9.,]+"

# Models often put markdown bold or a dollar sign between "####" and the answer.
_STRICT_PATTERN = rf"####[\s*$]*({_NUMBER_PATTERN})"


def _extract_solution(solution_str, method="strict"):
    """Extract the solution from the response."""
    assert method in ["strict", "flexible"]

    if method == "strict":
        # this also tests the formatting of the model
        solutions = re.findall(_STRICT_PATTERN, solution_str)
    else:
        solutions = re.findall(_NUMBER_PATTERN, solution_str)

    # Drop a trailing "." or "," (e.g. at the end of a sentence), and any match that
    # has no digits.
    solutions = [s.rstrip(".,") for s in solutions if re.search("[0-9]", s)]

    if len(solutions) == 0:
        # no reward is there is no answer
        return None
    # take the last solution
    return solutions[-1].replace(",", "")


def _is_equal(answer: str, ground_truth: str) -> bool:
    """Compares the answers as numbers, so that e.g. "72.00" matches "72"."""
    try:
        return float(answer) == float(ground_truth)
    except ValueError:
        return answer == ground_truth


@register("gsm8k", RegistryType.REWARD_FUNCTION)
def gsm8k_reward(
    data_source,
    solution_str,
    ground_truth,
    extra_info,
    method="strict",
    format_score=0.0,
    score=1.0,
):
    """The scoring function for GSM8K.

    Reference: Trung, Luong, et al. "Reft: Reasoning with reinforced fine-tuning." Proceedings of the 62nd Annual
    Meeting of the Association for Computational Linguistics (Volume 1: Long Papers). 2024.

    Args:
        data_source: the data source
        solution_str: the solution text
        ground_truth: the ground truth
        extra_info: extra info
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """  # noqa: E501
    answer = _extract_solution(solution_str=solution_str, method=method)
    if answer is None:
        return 0
    else:
        if _is_equal(answer, ground_truth):
            return score
        else:
            return format_score
