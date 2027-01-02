import pytest

from oumi.datasets.grpo.rewards import (
    compute_sharp_target_token_length_reward,
    compute_soft_target_token_length_reward,
)
from oumi.datasets.grpo.rewards.completion_length_rewards import (
    _compute_completion_sharp_target_token_length_reward,
    _compute_completion_soft_target_token_length_reward,
    _sharp_5tokens_completions,
    _sharp_10tokens_completions,
    _sharp_20tokens_completions,
    _soft_5tokens_completions,
    _soft_20tokens_completions,
)


def test_compute_soft_target_token_length_reward():
    assert compute_soft_target_token_length_reward(
        0, target_tokens=10
    ) == pytest.approx(0, 1e-5)

    assert compute_soft_target_token_length_reward(
        1, target_tokens=10
    ) == pytest.approx(0.24596031, 1e-5)

    assert compute_soft_target_token_length_reward(
        5, target_tokens=10
    ) == pytest.approx(0.824360635, 1e-5)

    assert compute_soft_target_token_length_reward(
        10, target_tokens=10
    ) == pytest.approx(1.0, 1e-5)

    assert compute_soft_target_token_length_reward(
        20, target_tokens=10
    ) == pytest.approx(0.7357588, 1e-5)

    assert compute_soft_target_token_length_reward(
        100, target_tokens=10
    ) == pytest.approx(0.001234098, 1e-5)

    assert compute_soft_target_token_length_reward(
        1000, target_tokens=10
    ) == pytest.approx(0, 1e-5)


def test_compute_sharp_target_token_length_reward():
    assert compute_sharp_target_token_length_reward(0, target_tokens=10) == -10
    assert compute_sharp_target_token_length_reward(1, target_tokens=10) == -9
    assert compute_sharp_target_token_length_reward(10, target_tokens=10) == 0
    assert compute_sharp_target_token_length_reward(20, target_tokens=19) == -1
    assert compute_sharp_target_token_length_reward(100, target_tokens=20) == -80


def test_completion_length_rewards_ignore_leading_trailing_and_empty_whitespace():
    # Empty and whitespace-only completions must have 0 tokens (not 1 or 2).
    assert _soft_5tokens_completions(["", "   \n\t  "]) == [0.0, 0.0]
    assert _sharp_5tokens_completions(["", "   \n\t  "]) == [-5, -5]
    # Leading/trailing whitespace must not inflate token count.
    assert _soft_5tokens_completions(["  one two three four five  "]) == [
        pytest.approx(1.0, 1e-12)
    ]
    assert _sharp_5tokens_completions(["  one two three four five  "]) == [0]


def test_completion_length_rewards_input_validation():
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        compute_soft_target_token_length_reward(5, target_tokens=0)
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        compute_soft_target_token_length_reward(5, target_tokens=-3)
    with pytest.raises(ValueError, match="num_tokens must be non-negative"):
        compute_soft_target_token_length_reward(-1, target_tokens=5)
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        compute_sharp_target_token_length_reward(5, target_tokens=0)
    with pytest.raises(ValueError, match="num_tokens must be non-negative"):
        compute_sharp_target_token_length_reward(-1, target_tokens=5)
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        _compute_completion_soft_target_token_length_reward(
            ["one two"], target_tokens=0
        )
    with pytest.raises(ValueError, match="target_tokens must be positive"):
        _compute_completion_sharp_target_token_length_reward(
            ["one two"], target_tokens=0
        )
    assert _soft_5tokens_completions(["a b c d e"]) == [pytest.approx(1.0, 1e-12)]
    assert _sharp_5tokens_completions(["a b c d e"]) == [0]
    assert _sharp_10tokens_completions(["a b c d e"]) == [-5]
    assert _sharp_20tokens_completions(["a b c d e"]) == [-15]


def test_soft_20tokens_matches_scalar_helper():
    samples = ["", "a b c", "  " + " ".join(["w"] * 20) + "\n", " ".join(["x"] * 35)]
    batched = _soft_20tokens_completions(samples)
    expected = [
        compute_soft_target_token_length_reward(len(s.split()), target_tokens=20)
        for s in samples
    ]
    for got, exp in zip(batched, expected, strict=True):
        assert got == pytest.approx(exp, rel=1e-12, abs=1e-15)
