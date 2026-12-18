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

"""oumi's GRPO metrics for verl 0.9.1's ``PPOTrainer._compute_metrics``."""

import logging
import os
from types import ModuleType
from typing import Any

import numpy as np

from oumi_verl_ext.tool_episode import DROPPED_CALLS_KEY, MALFORMED_CALLS_KEY
from oumi_verl_ext.user_episode import (
    ASSISTANT_CAP_HIT_KEY,
    CONTEXT_EXHAUSTED_KEY,
    SAMPLES_PER_EPISODE_KEY,
    USER_ENDED_KEY,
    USER_TURNS_KEY,
)

logger = logging.getLogger(__name__)
# verl's import leaves the root logger at WARNING, which would drop the transcripts.
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "INFO"))


def compute_grpo_metrics(
    rewards: np.ndarray,
    group_ids: np.ndarray,
    response_lengths: np.ndarray,
    max_response_length: int,
) -> dict[str, float]:
    """Computes the reward spread within each prompt group and the truncation ratio."""
    if rewards.size == 0 or group_ids.size == 0:
        return {}
    _, group_index = np.unique(group_ids, return_inverse=True)
    groups = [rewards[group_index == i] for i in range(group_index.max() + 1)]
    stds = np.array([group.std(ddof=1) if group.size > 1 else 0.0 for group in groups])
    p50, p90 = np.quantile(stds, [0.5, 0.9])
    return {
        "grpo/frac_reward_zero_std": float((stds <= 1e-8).mean()),
        "grpo/frac_reward_low_std": float((stds <= 1e-3).mean()),
        "grpo/reward_group_std/mean": float(stds.mean()),
        "grpo/reward_group_std/p50": float(p50),
        "grpo/reward_group_std/p90": float(p90),
        "oumi/response_truncation_ratio": float(
            (response_lengths >= max_response_length).mean()
        ),
    }


def patch_compute_metrics(trainer_base: ModuleType) -> None:
    """Makes ``PPOTrainer._compute_metrics`` also log oumi's GRPO metrics.

    verl's sync and async trainers all inherit this method.
    """
    compute_verl_metrics = trainer_base.PPOTrainer._compute_metrics

    def compute_metrics(self, batch, metrics, *args, **kwargs) -> None:
        compute_verl_metrics(self, batch, metrics, *args, **kwargs)
        try:
            metrics.update(_step_metrics(trainer_base.tq, self.config, batch))
        except Exception:
            logger.warning("Skipped oumi's GRPO metrics for this step.", exc_info=True)
        try:
            # One read serves both: the rows carry every session's transcript.
            data = trainer_base.tq.kv_batch_get(
                keys=_last_output_per_session(batch),
                partition_id=batch.partition_id,
                select_fields=["extra_fields"],
            )
            # Indexing a non-tensor field gives a plain list; verl pops it for the
            # stack.
            rows = data.pop("extra_fields").tolist()
            metrics.update(
                _mean_metrics(rows, (MALFORMED_CALLS_KEY, DROPPED_CALLS_KEY))
            )
            metrics.update(
                _mean_metrics(
                    rows,
                    (
                        USER_TURNS_KEY,
                        USER_ENDED_KEY,
                        ASSISTANT_CAP_HIT_KEY,
                        SAMPLES_PER_EPISODE_KEY,
                        CONTEXT_EXHAUSTED_KEY,
                    ),
                )
            )
            for row in [r for r in rows if USER_TURNS_KEY in r][:2]:
                logger.info(
                    "Sample simulated-user transcript: %s",
                    row["oumi_tool_transcript_json"],
                )
        except Exception:
            logger.warning(
                "Skipped oumi's tool-call and simulated-user metrics for this step.",
                exc_info=True,
            )

    trainer_base.PPOTrainer._compute_metrics = compute_metrics


def _last_output_per_session(batch: Any) -> list[str]:
    # Keys are {uid}_{session}_{index}.
    last: dict[str, tuple[int, str]] = {}
    for key, tag in zip(batch.keys, batch.tags, strict=True):
        if tag.get("is_padding", False):
            continue
        session, index = key.rsplit("_", 1)
        if session not in last or int(index) > last[session][0]:
            last[session] = (int(index), key)
    return [key for _, key in last.values()]


def _step_metrics(tq: Any, config: Any, batch: Any) -> dict[str, float]:
    keys = _last_output_per_session(batch)
    if not keys:
        return {}
    reward_field = (
        "token_level_rewards" if config.algorithm.use_kl_in_reward else "rm_scores"
    )
    data = tq.kv_batch_get(
        # verl computes GRPO advantages from each session's last output.
        keys=keys,
        partition_id=batch.partition_id,
        select_fields=["uid", reward_field, "response_mask"],
    )
    # Counts tool tokens too, since they count toward the length cap.
    lengths = np.asarray(data["response_mask"].offsets().diff().tolist())
    data = data.to_padded_tensor()
    return compute_grpo_metrics(
        rewards=np.asarray(data[reward_field].sum(-1).tolist(), dtype=np.float64),
        group_ids=np.asarray(data.pop("uid").tolist()),
        response_lengths=lengths,
        max_response_length=config.actor_rollout_ref.rollout.response_length,
    )


def _mean_metrics(extra_fields: list[dict], keys: tuple[str, ...]) -> dict[str, float]:
    """Averages ``keys`` over the trajectories that carry the first of them."""
    rows = [f for f in extra_fields if keys[0] in f]
    if not rows:
        return {}
    return {
        f"oumi/{key.removeprefix('oumi_')}/mean": float(np.mean([r[key] for r in rows]))
        for key in keys
    }
