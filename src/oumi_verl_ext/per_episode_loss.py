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

"""Experimental: makes every GRPO episode count the same in the policy loss.

An episode can be several training rows, and verl averages its loss over all
trainable tokens, so long episodes count more. With ``oumi.per_episode_loss`` on, the
policy loss is averaged within each episode over all its rows, then across episodes.

The clipped policy loss is proportional to the advantage, so this scales advantages
and leaves verl's loss alone. The entropy and KL terms stay averaged per token.
"""

from collections import Counter
from collections.abc import Sequence
from types import ModuleType

import torch
from omegaconf import DictConfig, OmegaConf

# Under other values verl would skip this patch, average the scaled advantages
# another way, or use a loss that isn't proportional to them. Without the shuffle,
# rows stay in the order episodes finish. The first mini-batch then holds the short
# episodes, and they count more, since verl divides by each mini-batch's own tokens.
_REQUIRED_SETTINGS = {
    "trainer.use_v1": True,
    "actor_rollout_ref.actor.shuffle": True,
    "actor_rollout_ref.actor.loss_agg_mode": "token-mean",
    "actor_rollout_ref.actor.policy_loss.loss_mode": "vanilla",
    "distillation.enabled": False,
}


def per_episode_loss_enabled(config: DictConfig) -> bool:
    """Returns ``oumi.per_episode_loss``, raising if it is on but can't take effect."""
    if not OmegaConf.select(config, "oumi.per_episode_loss"):
        return False
    for key, required in _REQUIRED_SETTINGS.items():
        value = OmegaConf.select(config, key)
        if value != required:
            raise ValueError(
                f"oumi.per_episode_loss needs {key}={required}, but it is {value}."
            )
    return True


def _advantage_scales(keys: Sequence[str], token_counts: Sequence[int]) -> list[float]:
    """Mean trainable tokens per episode, over the tokens of each row's episode."""
    # Keys are {uid}_{session}_{index}; an episode's rows differ in the index only.
    episodes = [key.rsplit("_", 1)[0] for key in keys]
    totals: Counter[str] = Counter()
    for episode, count in zip(episodes, token_counts, strict=True):
        totals[episode] += count
    # Padding rows and episodes with no trainable tokens add no loss, so they don't
    # count as episodes.
    counted = sum(total > 0 for total in totals.values())
    mean = sum(token_counts) / max(counted, 1)
    return [mean / max(totals[episode], 1) for episode in episodes]


def patch_compute_advantage(trainer_base: ModuleType) -> None:
    """Makes ``PPOTrainer._compute_advantage`` scale advantages per episode.

    verl's sync and async trainers all inherit this method. verl's
    ``critic/advantages`` metrics then show the scaled advantages.
    """
    compute_verl_advantage = trainer_base.PPOTrainer._compute_advantage

    def compute_advantage(self, batch, metrics):
        enabled = per_episode_loss_enabled(self.config)
        batch = compute_verl_advantage(self, batch, metrics)
        if not enabled:
            return batch
        # verl's rollout correction can shrink the mask, so this reads what it stored.
        data = trainer_base.tq.kv_batch_get(
            keys=batch.keys,
            partition_id=batch.partition_id,
            select_fields=["advantages", "response_mask"],
        )
        token_counts = [int(mask.sum()) for mask in data["response_mask"].unbind()]
        scales = _advantage_scales(batch.keys, token_counts)
        rows = zip(data["advantages"].unbind(), scales, strict=True)
        data["advantages"] = torch.nested.as_nested_tensor(
            [advantages * scale for advantages, scale in rows], layout=torch.jagged
        )
        return trainer_base.tq.kv_batch_put(
            keys=batch.keys,
            partition_id=batch.partition_id,
            fields=data.select("advantages"),
        )

    trainer_base.PPOTrainer._compute_advantage = compute_advantage
