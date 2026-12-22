import pytest

from oumi.datasets.grpo.rewards import countdown_reward


@pytest.mark.parametrize(
    "s,nums,target,reward",
    [
        # No valid answer
        ("foo bar 1", [], 1, 0),
        # Valid answer format, incorrect numbers
        ("<answer>1 + 2</answer>", [1, 3], 2, 0),
        ("<answer>1 / 2</answer>", [1, 2, 3], 6, 0),
        # Invalid equation
        ("<answer></answer>", [], 1, 0),
        ("<answer>1 foo 2 bar 3</answer>", [1, 2, 3], 1, 0),
        ("<answer>1.0 * 2.0 * 3.0</answer>", [1, 2, 3], 1, 0),
        # Operators the task does not allow, even when they reach the target
        ("<answer>2 ** 3</answer>", [2, 3], 8, 0),
        ("<answer>2**3</answer>", [2, 3], 8, 0),
        ("<answer>7 // 2</answer>", [2, 7], 3, 0),
        # A decimal point joining two of the numbers (1 and 5 -> 1.5)
        ("<answer>1.5 * 2</answer>", [1, 2, 5], 3, 0),
        # Incorrect answer
        ("<answer>1 + 2 + 3</answer>", [1, 2, 3], 1, 0),
        ("<answer> (1 * 2) / 3</answer>", [1, 2, 3], 1, 0),
        # Correct answer
        ("<answer> ( 3 - 2 ) * 1 </answer>", [1, 2, 3], 1, 1),
        ("<answer>(3-2)*1</answer>", [1, 2, 3], 1, 1),
        # Models write operators as Unicode or LaTeX, not just ASCII
        ("<answer> ( 3 − 2 ) × 1 </answer>", [1, 2, 3], 1, 1),
        ("<answer> ( 3 - 2 ) ÷ 1 </answer>", [1, 2, 3], 1, 1),
        ("<answer> ( 3 - 2 ) \\times 1 </answer>", [1, 2, 3], 1, 1),
        # The answer tag is not always the last line of the completion
        ("<answer> ( 3 - 2 ) * 1 </answer>\n", [1, 2, 3], 1, 1),
        ("<answer> ( 3 - 2 ) * 1 </answer>\n\nLet me double check.", [1, 2, 3], 1, 1),
        ("<answer>\n( 3 - 2 ) * 1\n</answer>", [1, 2, 3], 1, 1),
        # The last answer tag wins
        (
            "<answer>1 + 1 + 1</answer> then <answer>( 3 - 2 ) * 1</answer>",
            [1, 2, 3],
            1,
            1,
        ),
    ],
)
def test_compute_soft_target_token_length_reward(s, nums, target, reward):
    ground_truth = {"target": target, "numbers": nums}
    assert countdown_reward("data_source", s, ground_truth, {}) == reward
