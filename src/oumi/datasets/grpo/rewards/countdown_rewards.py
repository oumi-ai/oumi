# Copyright 2025 - Jiayi Pan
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

"""Derived from https://github.com/Jiayi-Pan/TinyZero/blob/main/verl/utils/reward_score/countdown.py.

This file was slightly modified to be an Oumi reward registry function.
"""

import math
import re
from typing import Any

from oumi.core.registry import RegistryType, register

_ANSWER_PATTERN = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

# Models write multiplication and division as Unicode or LaTeX as often as ASCII.
_ASCII_TOKEN_RE = re.compile(r"\s*(?:([0-9]+)|([+\-*/()]))\s*")
_ASCII_VALID_RE = re.compile(r"[0-9+\-*/()\s]+")
_FULL_TOKEN_RE = re.compile(
    r"\s*(?:([0-9]+)|([+\-*×·/÷−–()])|(\\(?:times|cdot|div)))\s*"
)
_FULL_VALID_RE = re.compile(r"(?:[0-9]+|[+\-*×·/÷−–()\s]|\\(?:times|cdot|div))+")
_UNICODE_OP_MAP: dict[str, str] = {
    "×": "*",
    "·": "*",
    "÷": "/",
    "−": "-",
    "–": "-",
    r"\times": "*",
    r"\cdot": "*",
    r"\div": "/",
}
_MAX_EQUATION_DEPTH = 32
_MAX_INT_DIGITS = 4300


def _extract_solution(solution_str: str) -> str | None:
    """Extracts the equation from the solution string.

    Args:
        solution_str: The response from the LLM.

    Returns:
        The equation from the solution string, or None if not found.
    """
    # Search the whole completion: models often add prose after </answer>.
    if "<answer>" not in solution_str:
        return None
    last_match: str | None = None
    pos = 0
    while (match := _ANSWER_PATTERN.search(solution_str, pos)) is not None:
        last_match = match.group(1)
        pos = match.end()
    return last_match.strip() if last_match is not None else None


def _validate_equation(equation_str: str, available_numbers: list[int]) -> bool:
    """Validates that equation only uses available numbers and each number once.

    Args:
        equation_str: The equation to validate.
        available_numbers: The list of available numbers.

    Returns:
        True if the equation uses each available number exactly once, else False.
    """
    try:
        numbers_in_eq = [int(n) for n in re.findall(r"[0-9]+", equation_str)]
        return sorted(numbers_in_eq) == sorted(available_numbers)
    except Exception:
        return False


def _tokenize_and_validate_equation(
    equation_str: str, numbers: list[int]
) -> list[int | str] | None:
    """Tokenize an arithmetic equation and verify exact multiset number usage."""
    if not equation_str:
        return None

    available: dict[int, int] = {}
    for n in numbers:
        available[n] = available.get(n, 0) + 1
    remaining_total = len(numbers)

    tokens: list[int | str] = []
    if equation_str.isascii() and "\\" not in equation_str:
        if _ASCII_VALID_RE.fullmatch(equation_str) is None:
            return None
        for num_s, op in _ASCII_TOKEN_RE.findall(equation_str):
            if num_s:
                if len(num_s) > _MAX_INT_DIGITS:
                    return None
                val = int(num_s)
                avail = available.get(val, 0)
                if avail <= 0:
                    return None
                available[val] = avail - 1
                remaining_total -= 1
                tokens.append(val)
            else:
                tokens.append(op)
    else:
        if _FULL_VALID_RE.fullmatch(equation_str) is None:
            return None
        op_map = _UNICODE_OP_MAP
        for num_s, op, latex_op in _FULL_TOKEN_RE.findall(equation_str):
            if num_s:
                if len(num_s) > _MAX_INT_DIGITS:
                    return None
                val = int(num_s)
                avail = available.get(val, 0)
                if avail <= 0:
                    return None
                available[val] = avail - 1
                remaining_total -= 1
                tokens.append(val)
            else:
                raw_op: str = latex_op or op
                tokens.append(op_map.get(raw_op, raw_op))

    if remaining_total != 0 or not tokens:
        return None
    return tokens


def _parse_equation_tokens(tokens: list[int | str]) -> int | float | None:
    """Evaluate tokenized arithmetic via depth-bounded recursive descent."""
    n_tokens = len(tokens)
    pos = 0
    depth = 0

    def parse_expr() -> int | float:
        nonlocal pos
        val = parse_term()
        while pos < n_tokens:
            op = tokens[pos]
            if op != "+" and op != "-":
                break
            pos += 1
            rhs = parse_term()
            val = val + rhs if op == "+" else val - rhs
        return val

    def parse_term() -> int | float:
        nonlocal pos
        val = parse_factor()
        while pos < n_tokens:
            op = tokens[pos]
            if op != "*" and op != "/":
                break
            pos += 1
            rhs = parse_factor()
            if op == "*":
                val = val * rhs
            else:
                if rhs == 0:
                    raise ZeroDivisionError("Division by zero in equation.")
                val = val / rhs
        return val

    def parse_factor() -> int | float:
        nonlocal pos, depth
        if pos >= n_tokens:
            raise ValueError("Unexpected end of equation.")
        tok = tokens[pos]
        if type(tok) is int:
            pos += 1
            return tok
        if tok == "+":
            pos += 1
            return parse_factor()
        if tok == "-":
            pos += 1
            return -parse_factor()
        if tok == "(":
            depth += 1
            if depth > _MAX_EQUATION_DEPTH:
                raise ValueError("Equation nesting depth exceeded.")
            pos += 1
            val = parse_expr()
            if pos >= n_tokens or tokens[pos] != ")":
                raise ValueError("Missing closing parenthesis.")
            pos += 1
            depth -= 1
            return val
        raise ValueError(f"Unexpected token: {tok}")

    try:
        result = parse_expr()
        if pos != n_tokens:
            return None
        if isinstance(result, float) and not math.isfinite(result):
            return None
        return result
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _evaluate_equation(equation_str: str) -> float | None:
    """Safely evaluates the arithmetic equation without eval()."""
    if not equation_str:
        return None
    tokens: list[int | str] = []
    if equation_str.isascii() and "\\" not in equation_str:
        if _ASCII_VALID_RE.fullmatch(equation_str) is None:
            return None
        for num_s, op in _ASCII_TOKEN_RE.findall(equation_str):
            if num_s:
                if len(num_s) > _MAX_INT_DIGITS:
                    return None
                tokens.append(int(num_s))
            else:
                tokens.append(op)
    else:
        if _FULL_VALID_RE.fullmatch(equation_str) is None:
            return None
        op_map = _UNICODE_OP_MAP
        for num_s, op, latex_op in _FULL_TOKEN_RE.findall(equation_str):
            if num_s:
                if len(num_s) > _MAX_INT_DIGITS:
                    return None
                tokens.append(int(num_s))
            else:
                raw_op: str = latex_op or op
                tokens.append(op_map.get(raw_op, raw_op))

    if not tokens:
        return None
    return _parse_equation_tokens(tokens)


@register("countdown", RegistryType.REWARD_FUNCTION)
def countdown_reward(
    data_source: str,
    solution_str: str,
    ground_truth: dict[str, Any],
    extra_info: dict[str, Any],
    format_score=0.0,
    score=1.0,
) -> float:
    """Custom reward function for the Countdown task.

    Currently, this function only works with the VERL_GRPO trainer.

    Args:
        data_source: The data source.
        solution_str: The response from the LLM.
        ground_truth: Dictionary containing target number and available numbers
        extra_info: Extra information about the sample.
        format_score: The score for correct format but wrong answer.
        score: The score for the correct answer.

    Returns:
        `score` if the equation is valid and correct,
        `format_score` if the answer was parsed properly but the equation is incorrect,
        `0` if the answer was not parsed properly.
    """
    target = ground_truth["target"]
    numbers = ground_truth["numbers"]

    equation = _extract_solution(solution_str=solution_str)

    if equation is None:
        return 0

    tokens = _tokenize_and_validate_equation(equation, numbers)
    if tokens is None:
        return format_score

    result = _parse_equation_tokens(tokens)
    if result is None:
        return format_score

    try:
        is_match = abs(result - target) < 1e-5  # Account for floating point precision
    except OverflowError:
        is_match = False
    return score if is_match else format_score
