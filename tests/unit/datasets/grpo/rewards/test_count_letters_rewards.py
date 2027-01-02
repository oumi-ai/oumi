import pytest

from oumi.datasets.grpo.rewards import compute_letter_count_reward
from oumi.datasets.grpo.rewards.count_letters_rewards import _count_letters


@pytest.mark.parametrize(
    "s,target_count,reward",
    [
        # No valid answer
        ("foo bar 1", 1, -3),
        # Valid correct answer
        (r"\boxed{1}", 1, 0.0),
        # Valid correct answer
        (r"\boxed{+1}", 1, 0.0),
        # Valid incorrect answer
        (r"\boxed{4}", 1, -1.71429),
        # Valid incorrect answer
        (r"\boxed{-1}", 1, -1.6),
        # Invalid answer
        (r"The answer is \boxed{one}", 0, -3.0),
        # Conflicting answers
        (r"\boxed{1} \boxed{2}", 1, -3.0),
        # Valid incorrect answer
        (r"The number of 'r's in strawberry is \boxed{10}.", 3, -1.86667),
    ],
)
def test_compute_soft_target_token_length_reward(s, target_count, reward):
    calculated_reward = compute_letter_count_reward(s, target_count=target_count)
    assert calculated_reward == pytest.approx(reward, rel=1e-3)


def test_count_letters_extreme_and_unicode_inputs():
    # Overlong digit sequence must safely return unparseable reward instead of crashing.
    assert compute_letter_count_reward(r"\boxed{" + "9" * 5000 + "}", 3) == -3.0
    # Leading zeros should still parse cleanly even beyond int string-digit limit.
    assert compute_letter_count_reward(r"\boxed{" + "0" * 5000 + "3}", 3) == 0.0
    # Non-ASCII Unicode digits must not be parsed as ASCII integers.
    assert compute_letter_count_reward(r"\boxed{٣}", 3) == -3.0


def test_count_letters_mismatched_lengths_raises():
    completions = [[{"role": "assistant", "content": r"\boxed{3}"}]]
    with pytest.raises(ValueError, match="zip"):
        _count_letters(completions, [3, 4])


def test_count_letters_batch_happy_path():
    completions = [
        [{"role": "assistant", "content": r"The answer is \boxed{3}"}],
        [{"role": "assistant", "content": r"\boxed{4}"}],
    ]
    rewards = _count_letters(completions, [3, 3])
    assert rewards[0] == 0.0
    assert rewards[1] == pytest.approx((1 / 1.5) - 2)
