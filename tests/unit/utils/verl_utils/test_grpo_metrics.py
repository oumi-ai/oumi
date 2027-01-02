import logging
import math
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
import torch

from oumi.utils.verl_utils import grpo_metrics
from oumi.utils.verl_utils.grpo_metrics import (
    compute_grpo_reward_group_metrics,
    install_verl_grpo_reward_group_metrics_patch,
)


def _make_batch(rows: list[tuple[str, list[float]]]):
    return SimpleNamespace(
        batch={
            "token_level_rewards": torch.tensor(
                [token_rewards for _, token_rewards in rows], dtype=torch.float32
            )
        },
        non_tensor_batch={"uid": [uid for uid, _ in rows]},
    )


def test_compute_reward_group_metrics_for_binary_rewards():
    # The UIDs are deliberately interleaved because verl may reorder rollouts when
    # balancing sequence lengths across data-parallel ranks.
    batch = _make_batch(
        [
            ("always-fails", [0.0, 0.0]),
            ("mixed", [0.0, 0.0]),
            ("always-succeeds", [1.0, 0.0]),
            ("mixed", [1.0, 0.0]),
            ("always-fails", [0.0, 0.0]),
            ("mixed", [0.0, 0.0]),
            ("always-succeeds", [1.0, 0.0]),
            ("mixed", [1.0, 0.0]),
            ("always-fails", [0.0, 0.0]),
            ("always-succeeds", [1.0, 0.0]),
            ("always-fails", [0.0, 0.0]),
            ("always-succeeds", [1.0, 0.0]),
        ]
    )

    metrics = compute_grpo_reward_group_metrics(
        batch,
        low_std_threshold=0.1,
    )

    mixed_std = torch.tensor([0.0, 1.0, 0.0, 1.0]).std().item()
    expected_stds = torch.tensor([0.0, mixed_std, 0.0])
    expected_quantiles = torch.quantile(expected_stds, torch.tensor([0.5, 0.9]))
    assert metrics["grpo/frac_reward_zero_std"] == pytest.approx(2 / 3)
    assert metrics["grpo/frac_reward_low_std"] == pytest.approx(2 / 3)
    assert metrics["grpo/reward_group_std/mean"] == pytest.approx(
        expected_stds.mean().item()
    )
    assert metrics["grpo/reward_group_std/p50"] == pytest.approx(
        expected_quantiles[0].item()
    )
    assert metrics["grpo/reward_group_std/p90"] == pytest.approx(
        expected_quantiles[1].item()
    )


def test_compute_reward_group_metrics_sums_token_rewards_and_uses_threshold():
    batch = _make_batch(
        [
            ("low", [0.01, 0.01]),
            ("high", [0.0, 0.0]),
            ("low", [0.02, 0.01]),
            ("high", [1.0, 0.0]),
        ]
    )
    rewards_before = batch.batch["token_level_rewards"].clone()

    metrics = compute_grpo_reward_group_metrics(
        batch,
        low_std_threshold=0.01,
    )

    assert metrics["grpo/frac_reward_zero_std"] == 0.0
    assert metrics["grpo/frac_reward_low_std"] == 0.5
    torch.testing.assert_close(
        batch.batch["token_level_rewards"],
        rewards_before,
    )


def test_compute_reward_group_metrics_treats_singleton_as_zero_std():
    batch = _make_batch([("only", [0.5])])

    metrics = compute_grpo_reward_group_metrics(
        batch,
        low_std_threshold=0.0,
    )

    assert metrics == {
        "grpo/frac_reward_zero_std": 1.0,
        "grpo/frac_reward_low_std": 1.0,
        "grpo/reward_group_std/mean": 0.0,
        "grpo/reward_group_std/p50": 0.0,
        "grpo/reward_group_std/p90": 0.0,
    }


def test_low_std_fraction_includes_effectively_zero_groups():
    batch = _make_batch([("prompt", [0.0]), ("prompt", [1e-9])])

    metrics = compute_grpo_reward_group_metrics(
        batch,
        low_std_threshold=0.0,
    )

    assert metrics["grpo/frac_reward_zero_std"] == 1.0
    assert metrics["grpo/frac_reward_low_std"] == 1.0


@pytest.mark.parametrize("threshold", [-1.0, math.inf, -math.inf, math.nan])
def test_compute_reward_group_metrics_rejects_invalid_threshold(threshold):
    batch = _make_batch([("prompt", [0.0]), ("prompt", [1.0])])

    with pytest.raises(ValueError, match="low_std_threshold"):
        compute_grpo_reward_group_metrics(batch, low_std_threshold=threshold)


def test_compute_reward_group_metrics_validates_batch_shape():
    batch = _make_batch([("prompt", [0.0]), ("prompt", [1.0])])
    batch.non_tensor_batch["uid"].pop()

    with pytest.raises(ValueError, match="number of prompt UIDs"):
        compute_grpo_reward_group_metrics(batch, low_std_threshold=0.1)


def test_install_patch_preserves_original_metrics_and_upstream_values(monkeypatch):
    upstream_mean = 123.0

    def original_collector(batch, use_critic=True):
        return {
            "original": use_critic,
            "grpo/reward_group_std/mean": upstream_mean,
        }

    fake_module = SimpleNamespace(compute_data_metrics=original_collector)
    monkeypatch.setattr(
        grpo_metrics,
        "import_module",
        lambda _: fake_module,
    )
    install_verl_grpo_reward_group_metrics_patch(low_std_threshold=0.1)

    metrics = fake_module.compute_data_metrics(
        _make_batch([("prompt", [0.0]), ("prompt", [1.0])]),
        use_critic=False,
    )

    assert metrics["original"] is False
    assert metrics["grpo/reward_group_std/mean"] == upstream_mean
    assert "grpo/frac_reward_zero_std" in metrics
    assert "grpo/frac_reward_low_std" in metrics


def test_install_patch_is_idempotent_and_updates_threshold(monkeypatch):
    def original_collector(batch, use_critic=True):
        return {"original": use_critic}

    fake_module = SimpleNamespace(compute_data_metrics=original_collector)
    monkeypatch.setattr(
        grpo_metrics,
        "import_module",
        lambda _: fake_module,
    )
    batch = _make_batch([("prompt", [0.0]), ("prompt", [0.2])])

    install_verl_grpo_reward_group_metrics_patch(low_std_threshold=0.1)
    wrapper = fake_module.compute_data_metrics
    assert wrapper(batch)["grpo/frac_reward_low_std"] == 0.0

    install_verl_grpo_reward_group_metrics_patch(low_std_threshold=0.2)
    assert fake_module.compute_data_metrics is wrapper
    assert wrapper(batch)["grpo/frac_reward_low_std"] == 1.0


def test_install_patch_warns_once_and_preserves_training_metrics(
    monkeypatch,
    caplog,
):
    def original_collector(batch, use_critic=True):
        return {"original": use_critic}

    fake_module = SimpleNamespace(compute_data_metrics=original_collector)
    monkeypatch.setattr(
        grpo_metrics,
        "import_module",
        lambda _: fake_module,
    )
    install_verl_grpo_reward_group_metrics_patch(low_std_threshold=0.1)
    invalid_batch = SimpleNamespace(batch={}, non_tensor_batch={})

    with caplog.at_level(logging.WARNING, logger="oumi"):
        first_metrics = fake_module.compute_data_metrics(invalid_batch)
        second_metrics = fake_module.compute_data_metrics(invalid_batch)

    assert first_metrics == {"original": True}
    assert second_metrics == {"original": True}
    assert caplog.text.count("Failed to compute Oumi's verl GRPO") == 1


def test_install_patch_rejects_incompatible_collector(monkeypatch):
    fake_module = SimpleNamespace(compute_data_metrics=lambda data: {})
    monkeypatch.setattr(
        grpo_metrics,
        "import_module",
        lambda _: fake_module,
    )

    with pytest.raises(RuntimeError, match="does not accept a 'batch' argument"):
        install_verl_grpo_reward_group_metrics_patch()


def test_install_patch_rejects_missing_collector(monkeypatch):
    monkeypatch.setattr(
        grpo_metrics,
        "import_module",
        lambda _: SimpleNamespace(),
    )

    with pytest.raises(RuntimeError, match="does not expose a callable"):
        install_verl_grpo_reward_group_metrics_patch()


def test_install_patch_rejects_invalid_threshold_before_import(monkeypatch):
    import_mock = MagicMock()
    monkeypatch.setattr(grpo_metrics, "import_module", import_mock)

    with pytest.raises(ValueError, match="low_std_threshold"):
        install_verl_grpo_reward_group_metrics_patch(low_std_threshold=-1.0)

    import_mock.assert_not_called()


def _reference_group_metrics(rewards_2d: torch.Tensor, uids) -> dict[str, float]:
    sequence_rewards = rewards_2d.sum(dim=-1).float()
    uid_values = uids.tolist() if isinstance(uids, torch.Tensor) else uids
    grouped: dict[object, list[torch.Tensor]] = defaultdict(list)
    for uid, reward in zip(uid_values, sequence_rewards, strict=True):
        grouped[uid].append(reward)
    stds = torch.stack(
        [
            torch.stack(vals).std() if len(vals) > 1 else vals[0].new_zeros(())
            for vals in grouped.values()
        ]
    )
    quantiles = torch.quantile(stds, torch.tensor([0.5, 0.9], dtype=stds.dtype))
    zero_std = torch.isclose(stds, torch.zeros_like(stds), rtol=0.0, atol=1e-8)
    return {
        "grpo/frac_reward_zero_std": zero_std.float().mean().item(),
        "grpo/frac_reward_low_std": ((stds <= 0.1) | zero_std).float().mean().item(),
        "grpo/reward_group_std/mean": stds.mean().item(),
        "grpo/reward_group_std/p50": quantiles[0].item(),
        "grpo/reward_group_std/p90": quantiles[1].item(),
    }


@pytest.mark.parametrize(
    "uid_kind",
    [
        "list_str",
        "ndarray_str",
        "ndarray_int",
        "list_tuple",
        "series_str",
        "tensor_int",
    ],
)
def test_compute_reward_group_metrics_matches_reference_across_uid_types(uid_kind):
    rng = np.random.default_rng(123)
    num_groups, group_size = 32, 6
    n = num_groups * group_size
    rewards_2d = torch.from_numpy(rng.uniform(0.0, 2.0, size=(n, 4)).astype(np.float32))
    rewards_2d.requires_grad_(True)

    base_uids = [f"prompt_{g}" for g in range(num_groups) for _ in range(group_size)]
    perm = rng.permutation(n)
    shuffled = [base_uids[i] for i in perm]
    if uid_kind == "list_str":
        uids = shuffled
    elif uid_kind == "ndarray_str":
        uids = np.array(shuffled)
    elif uid_kind == "ndarray_int":
        uids = np.array([int(s.split("_")[1]) for s in shuffled], dtype=np.int64)
    elif uid_kind == "list_tuple":
        uids = [(int(s.split("_")[1]), g % 3) for g, s in enumerate(shuffled)]
    elif uid_kind == "series_str":
        uids = pd.Series(shuffled)
    else:
        uids = torch.tensor([int(s.split("_")[1]) for s in shuffled], dtype=torch.long)

    batch = SimpleNamespace(
        batch={"token_level_rewards": rewards_2d},
        non_tensor_batch={"uid": uids},
    )
    actual = compute_grpo_reward_group_metrics(batch, low_std_threshold=0.1)
    expected = _reference_group_metrics(rewards_2d.detach(), uids)

    for key, exp_val in expected.items():
        assert actual[key] == pytest.approx(exp_val, rel=1e-5, abs=1e-6), key


def test_compute_reward_group_metrics_large_offset_and_device_path_equivalence():
    # Shifted rewards verify two-pass float64 variance avoids cancellation.
    offset = 1e4
    rewards_2d = torch.tensor(
        [
            [offset, 0.0],
            [offset, 0.0],
            [offset, 0.0],
            [offset + 1.0, 0.0],
            [offset + 1.0, 0.0],
            [offset + 2.0, 0.0],
            [offset + 5.0, 0.0],  # singleton group
        ],
        dtype=torch.float32,
    )
    uids = ["const", "spread", "const", "spread", "const", "spread", "single"]
    batch = SimpleNamespace(
        batch={"token_level_rewards": rewards_2d},
        non_tensor_batch={"uid": uids},
    )

    cpu_metrics = compute_grpo_reward_group_metrics(batch, low_std_threshold=0.1)
    expected = _reference_group_metrics(rewards_2d, uids)
    for key, exp_val in expected.items():
        assert cpu_metrics[key] == pytest.approx(exp_val, rel=1e-5, abs=1e-6), key

    # Even at 1e6 where E[X^2] - E[X]^2 loses all precision, constant group stays 0.0
    # and spread group [1e6+1, 1e6+1, 1e6+2] matches exact float64 std = 1/sqrt(3).
    huge_offset = 1e6
    huge_rewards = torch.tensor(
        [
            [huge_offset, 0.0],
            [huge_offset, 0.0],
            [huge_offset + 1.0, 0.0],
            [huge_offset + 1.0, 0.0],
            [huge_offset + 2.0, 0.0],
        ],
        dtype=torch.float32,
    )
    huge_stds = grpo_metrics._compute_group_stds_cpu(
        huge_rewards.sum(dim=-1).numpy(),
        ["const", "const", "spread", "spread", "spread"],
    )
    assert huge_stds[0].item() == 0.0
    assert huge_stds[1].item() == pytest.approx(math.sqrt(1.0 / 3.0), rel=1e-5)

    # Also directly exercise the device-side scatter_add_ path.
    seq_rewards = rewards_2d.sum(dim=-1).float()
    device_stds = grpo_metrics._compute_group_stds_device(seq_rewards, uids)
    cpu_stds = grpo_metrics._compute_group_stds_cpu(seq_rewards.numpy(), uids)
    torch.testing.assert_close(
        device_stds.sort().values, cpu_stds.sort().values, rtol=1e-5, atol=1e-6
    )
