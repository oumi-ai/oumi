import time

import pytest

from oumi.datasets.grpo.rewards import gsm8k_reward


@pytest.mark.parametrize(
    "s,ground_truth,reward",
    [
        # No answer after "####"
        ("The answer is 72.", "72", 0),
        ("#### Final Answer: 72", "72", 0),
        # Incorrect answer
        ("#### 71", "72", 0),
        ("#### -72", "72", 0),
        # Correct answer
        ("#### 72", "72", 1),
        ("#### 1,072", "1072", 1),
        ("#### 72 clips", "72", 1),
        # Models often format the answer
        ("#### 72.", "72", 1),
        ("####72", "72", 1),
        ("#### $72", "72", 1),
        ("#### **72**", "72", 1),
        ("#### **$72**", "72", 1),
        ("#### 72.00", "72", 1),
        # Punctuation without digits is not an answer
        ("#### 72\n#### ...", "72", 1),
        # The last answer wins
        ("#### 70\n\nWait, it's #### 72", "72", 1),
    ],
)
def test_strict(s, ground_truth, reward):
    assert gsm8k_reward("gsm8k", s, ground_truth, {}) == reward


@pytest.mark.parametrize(
    "s,ground_truth,reward",
    [
        # No answer
        ("I don't know.", "72", 0),
        # Incorrect answer, the last number is used
        ("She has 72 clips, not 70.", "72", 0),
        # Correct answer
        ("The answer is 72", "72", 1),
        ("The answer is 72.", "72", 1),
        ("It costs $1,072.", "1072", 1),
        ("So she earns **$72.00**.", "72", 1),
        ("The answer is 72 -.", "72", 1),
    ],
)
def test_flexible(s, ground_truth, reward):
    assert gsm8k_reward("gsm8k", s, ground_truth, {}, method="flexible") == reward


@pytest.mark.parametrize("method", ["strict", "flexible"])
@pytest.mark.parametrize("filler", [" " * 1_000, "\n" * 1_000, "." * 50_000])
def test_long_runs_are_fast(method, filler):
    start = time.perf_counter()
    assert gsm8k_reward("gsm8k", f"####{filler}x", "72", {}, method=method) == 0
    assert time.perf_counter() - start < 1


def test_scores():
    kwargs = {"method": "strict", "format_score": 0.1, "score": 2.0}

    assert gsm8k_reward("gsm8k", "#### 72", "72", {}, **kwargs) == 2.0
    assert gsm8k_reward("gsm8k", "#### 71", "72", {}, **kwargs) == 0.1
    assert gsm8k_reward("gsm8k", "No answer", "72", {}, **kwargs) == 0


def test_non_numeric_ground_truth():
    assert gsm8k_reward("gsm8k", "#### 72", "seventy-two", {}) == 0.0
