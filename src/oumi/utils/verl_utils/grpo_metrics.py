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

"""Oumi-provided reward-group metrics for the VERL GRPO trainer."""

import array
import inspect
import math
from collections.abc import Callable, Iterable
from functools import wraps
from importlib import import_module
from typing import Any, cast

import numpy as np
import pandas as pd
import torch

from oumi.utils.logging import logger

DEFAULT_REWARD_GROUP_LOW_STD_THRESHOLD = 1e-3
REWARD_GROUP_LOW_STD_CONFIG_KEY = "oumi_reward_group_low_std_threshold"

_PATCH_MARKER = "_oumi_grpo_reward_group_metrics_patch"
_PATCH_THRESHOLD = "_oumi_grpo_reward_group_low_std_threshold"
_PATCH_WARNING_EMITTED = "_oumi_grpo_reward_group_metrics_warning_emitted"
_ZERO_STD_ATOL = 1e-8


def _validate_low_std_threshold(low_std_threshold: float) -> float:
    try:
        threshold = float(low_std_threshold)
    except (TypeError, ValueError) as e:
        raise ValueError("low_std_threshold must be a finite number.") from e
    if not math.isfinite(threshold):
        raise ValueError("low_std_threshold must be finite.")
    if threshold < 0:
        raise ValueError("low_std_threshold must be non-negative.")
    return threshold


def _encode_group_ids_python(
    uids: Iterable[Any],
) -> tuple[np.ndarray[Any, np.dtype[np.intp]], int]:
    """Map arbitrary hashable Python UIDs to dense 0..G-1 group indices."""
    uid_to_id: dict[Any, int] = {}
    group_ids = array.array("q")
    append_id = group_ids.append
    get_id = uid_to_id.get
    next_id = 0
    for uid in uids:
        gid = get_id(uid)
        if gid is None:
            gid = next_id
            uid_to_id[uid] = gid
            next_id += 1
        append_id(gid)
    return np.frombuffer(group_ids, dtype=np.int64).astype(np.intp, copy=False), next_id


def _compute_group_stds_cpu(
    rewards_np: np.ndarray[Any, np.dtype[np.float32]],
    uids: Any,
) -> torch.Tensor:
    """Compute per-group sample standard deviations (correction=1) on CPU."""
    if isinstance(uids, torch.Tensor):
        uids_arr: Any = uids.detach().cpu().numpy()
    else:
        uids_arr = uids

    if isinstance(uids_arr, np.ndarray) and np.issubdtype(uids_arr.dtype, np.integer):
        _, group_ids_np, counts_np = np.unique(
            uids_arr, return_inverse=True, return_counts=True
        )
        num_groups = len(counts_np)
        counts = counts_np
    elif isinstance(uids_arr, (pd.Series, pd.Index)) or (
        isinstance(uids_arr, np.ndarray) and uids_arr.dtype.kind in ("U", "S")
    ):
        group_ids_raw, uniques = pd.factorize(uids_arr, sort=False)
        group_ids_np = np.asarray(group_ids_raw, dtype=np.intp)
        num_groups = len(uniques)
        counts = np.bincount(group_ids_np, minlength=num_groups)
    else:
        group_ids_np, num_groups = _encode_group_ids_python(uids_arr)
        counts = np.bincount(group_ids_np, minlength=num_groups)

    # Two-pass variance in float64 avoids catastrophic cancellation on shifted rewards
    # and matches PyTorch's sample std (correction=1).
    rewards_f64 = rewards_np.astype(np.float64, copy=False)
    sums = np.bincount(group_ids_np, weights=rewards_f64, minlength=num_groups)
    means = sums / counts
    diffs = rewards_f64 - means[group_ids_np]
    sum_sq = np.bincount(group_ids_np, weights=diffs * diffs, minlength=num_groups)
    denom = np.maximum(counts - 1, 1)
    stds_np = np.where(counts > 1, np.sqrt(sum_sq / denom), 0.0).astype(
        np.float32, copy=False
    )
    return torch.from_numpy(stds_np)


def _compute_group_stds_device(
    rewards: torch.Tensor,
    uids: Any,
) -> torch.Tensor:
    """Compute per-group sample standard deviations (correction=1) on tensor device."""
    uid_list = uids.detach().cpu().tolist() if isinstance(uids, torch.Tensor) else uids
    uid_to_id: dict[Any, int] = {}
    group_ids_list: list[int] = []
    append_id = group_ids_list.append
    get_id = uid_to_id.get
    next_id = 0
    for uid in uid_list:
        gid = get_id(uid)
        if gid is None:
            gid = next_id
            uid_to_id[uid] = gid
            next_id += 1
        append_id(gid)

    device = rewards.device
    group_ids = torch.tensor(group_ids_list, dtype=torch.long, device=device)
    rewards_f64 = rewards.detach().to(torch.float64)
    counts = torch.bincount(group_ids, minlength=next_id).to(torch.float64)
    sums = torch.zeros(next_id, dtype=torch.float64, device=device)
    sums.scatter_add_(0, group_ids, rewards_f64)
    means = sums / counts
    diffs = rewards_f64 - means.index_select(0, group_ids)
    sum_sq = torch.zeros(next_id, dtype=torch.float64, device=device)
    sum_sq.scatter_add_(0, group_ids, diffs * diffs)
    denom = (counts - 1.0).clamp(min=1.0)
    stds = torch.where(
        counts > 1.0, torch.sqrt(sum_sq / denom), torch.zeros_like(sum_sq)
    )
    return stds.to(torch.float32)


def compute_grpo_reward_group_metrics(
    batch: Any,
    *,
    low_std_threshold: float,
) -> dict[str, float]:
    """Computes reward dispersion metrics across GRPO prompt groups.

    The sequence rewards and prompt UIDs are the same values verl uses to compute
    GRPO advantages. Each prompt group therefore has equal weight in the returned
    aggregates, independent of response length or rollout ordering.

    Args:
        batch: A verl ``DataProto`` containing token-level rewards and prompt UIDs.
        low_std_threshold: Maximum group reward standard deviation considered low.

    Returns:
        Group reward standard-deviation fractions and summary statistics.

    Raises:
        ValueError: If the threshold is negative or non-finite, or the batch is empty.
        KeyError: If the batch does not contain rewards or prompt UIDs.
    """
    low_std_threshold = _validate_low_std_threshold(low_std_threshold)

    sequence_rewards = batch.batch["token_level_rewards"].sum(dim=-1).float()
    uids = batch.non_tensor_batch["uid"]
    if sequence_rewards.numel() == 0:
        raise ValueError("Cannot compute reward-group metrics for an empty batch.")
    if len(uids) != sequence_rewards.shape[0]:
        raise ValueError(
            "The number of prompt UIDs must match the number of sequence rewards."
        )

    with torch.no_grad():
        if sequence_rewards.device.type == "cpu":
            stds = _compute_group_stds_cpu(sequence_rewards.detach().numpy(), uids)
        else:
            stds = _compute_group_stds_device(sequence_rewards, uids)

        quantiles = torch.quantile(
            stds,
            torch.tensor([0.5, 0.9], device=stds.device, dtype=stds.dtype),
        )
        zero_std = torch.isclose(
            stds,
            torch.zeros_like(stds),
            rtol=0.0,
            atol=_ZERO_STD_ATOL,
        )

    return {
        "grpo/frac_reward_zero_std": zero_std.float().mean().item(),
        "grpo/frac_reward_low_std": ((stds <= low_std_threshold) | zero_std)
        .float()
        .mean()
        .item(),
        "grpo/reward_group_std/mean": stds.mean().item(),
        "grpo/reward_group_std/p50": quantiles[0].item(),
        "grpo/reward_group_std/p90": quantiles[1].item(),
    }


def install_verl_grpo_reward_group_metrics_patch(
    *,
    low_std_threshold: float = DEFAULT_REWARD_GROUP_LOW_STD_THRESHOLD,
) -> None:
    """Adds Oumi's reward-group metrics to verl's driver-side metric collector.

    The patch is installed in the Ray trainer process, where verl owns the complete
    rollout batch. It is idempotent; installing it again updates the threshold used
    by the existing wrapper instead of nesting another wrapper.

    Args:
        low_std_threshold: Maximum group reward standard deviation considered low.

    Raises:
        RuntimeError: If the installed verl metric collector is incompatible.
        ValueError: If the threshold is negative or non-finite.
    """
    low_std_threshold = _validate_low_std_threshold(low_std_threshold)

    ray_trainer_module = import_module("verl.trainer.ppo.ray_trainer")
    current_collector = getattr(ray_trainer_module, "compute_data_metrics", None)
    if not callable(current_collector):
        raise RuntimeError(
            "The installed verl version does not expose a callable "
            "verl.trainer.ppo.ray_trainer.compute_data_metrics."
        )

    if getattr(current_collector, _PATCH_MARKER, False):
        setattr(current_collector, _PATCH_THRESHOLD, float(low_std_threshold))
        return

    collector_signature = inspect.signature(current_collector)
    if "batch" not in collector_signature.parameters:
        raise RuntimeError(
            "The installed verl compute_data_metrics function has an incompatible "
            "signature: it does not accept a 'batch' argument."
        )

    original_collector = cast(Callable[..., dict[str, Any]], current_collector)

    @wraps(original_collector)
    def _compute_data_metrics_with_reward_groups(*args, **kwargs):
        metrics = original_collector(*args, **kwargs)
        bound_args = collector_signature.bind_partial(*args, **kwargs)
        batch = bound_args.arguments["batch"]
        threshold = getattr(
            _compute_data_metrics_with_reward_groups,
            _PATCH_THRESHOLD,
        )
        try:
            group_metrics = compute_grpo_reward_group_metrics(
                batch,
                low_std_threshold=threshold,
            )
        except Exception:
            if not getattr(
                _compute_data_metrics_with_reward_groups,
                _PATCH_WARNING_EMITTED,
                False,
            ):
                logger.warning(
                    "Failed to compute Oumi's verl GRPO reward-group metrics. "
                    "Training will continue without them.",
                    exc_info=True,
                )
                setattr(
                    _compute_data_metrics_with_reward_groups,
                    _PATCH_WARNING_EMITTED,
                    True,
                )
            return metrics

        # Prefer a future upstream implementation if verl begins emitting any of
        # these metric names itself.
        for name, value in group_metrics.items():
            metrics.setdefault(name, value)
        return metrics

    setattr(_compute_data_metrics_with_reward_groups, _PATCH_MARKER, True)
    setattr(
        _compute_data_metrics_with_reward_groups,
        _PATCH_THRESHOLD,
        float(low_std_threshold),
    )
    setattr(_compute_data_metrics_with_reward_groups, _PATCH_WARNING_EMITTED, False)
    setattr(
        ray_trainer_module,
        "compute_data_metrics",
        _compute_data_metrics_with_reward_groups,
    )
    logger.info(
        "Installed verl GRPO reward-group metrics with low-std threshold %s.",
        low_std_threshold,
    )
