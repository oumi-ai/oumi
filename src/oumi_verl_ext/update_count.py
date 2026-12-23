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

"""Keeps the number of actor updates per step fixed in multi-turn runs.

verl 0.9.1 cuts a batch into actor mini-batches of ``ppo_mini_batch_size *
rollout.n`` rows. A multi-turn episode can become several training rows, so verl
takes more updates the more its episodes split. This takes the configured number
and lets the rows per mini-batch vary.

Remove once the pinned verl fixes the count itself, tracked in
verl-project/verl#8099 (verl-project/verl#6025 is an open PR for it): its own
``PPOTrainer._update_actor`` then sends ``num_mini_batch``.
"""

import functools
import itertools
import logging
import math
from types import ModuleType

import numpy as np

logger = logging.getLogger(__name__)


@functools.cache  # The config doesn't change, and the warning shows once.
def _fixed_update_count(trainer) -> int | None:
    """Returns the updates to take per batch, or None to keep verl's mini-batches."""
    config = trainer.config.actor_rollout_ref
    # A critic's mini-batches need verl's padding.
    if not config.rollout.multi_turn.enable or trainer.use_critic:
        return None
    # Without dynamic batch sizes, verl fails when a mini-batch doesn't split into
    # whole micro-batches. verl requires the rollout's setting to match the actor's.
    if not (config.actor.use_dynamic_bsz and config.ref.log_prob_use_dynamic_bsz):
        logger.warning(
            "Episodes that split into several rows add actor updates in this run. "
            "To keep the configured number, set actor.use_dynamic_bsz and "
            "ref.log_prob_use_dynamic_bsz."
        )
        return None
    # verl's async trainers split a step's prompts over several batches.
    prompts = trainer.config.data.train_batch_size / trainer.parameter_sync_step
    return math.ceil(prompts / config.actor.ppo_mini_batch_size)


def _spread_padding(tags: list[dict], gpus: int, count: int) -> list[int]:
    """Returns a row order that shares the padding rows evenly among the updates.

    verl puts them last, which can leave the last updates with no real rows.
    """
    rows_per_update = len(tags) // (gpus * count)  # On one GPU.
    order: list[int] = []
    placed = 0
    for rows in np.split(np.arange(len(tags)), gpus):
        is_padding = np.array([tags[row].get("is_padding", False) for row in rows])
        real = iter(rows[~is_padding].tolist())
        padding = np.array_split(rows[is_padding], count)
        # Start at the update after the last GPU's, so their padding doesn't line up.
        start = placed % count
        placed += is_padding.sum()
        for part in padding[-start:] + padding[:-start]:
            order.extend(itertools.islice(real, rows_per_update - len(part)))
            order.extend(part.tolist())
    return order


def _send_with_count(send, count: int, batch):
    """Sends a batch to the workers with an update count, not a mini-batch size."""
    del batch.extra_info["mini_batch_size"]
    batch.extra_info["num_mini_batch"] = count
    # The seq-mean loss modes divide by the rows in a mini-batch.
    batch.extra_info["global_batch_size"] = len(batch) // count
    return send(batch)


def patch_update_count(trainer_base: ModuleType) -> None:
    """Makes ``PPOTrainer`` cut each multi-turn batch into a fixed number of updates."""
    trainer_class = trainer_base.PPOTrainer
    verl_batch_multiple = trainer_class._get_required_batch_multiple
    verl_balance_batch = trainer_class._balance_batch
    verl_update_actor = trainer_class._update_actor

    def batch_multiple(self, dp_size):
        count = _fixed_update_count(self)
        if count is None:
            return verl_batch_multiple(self, dp_size)
        return dp_size * count

    def balance_batch(self, batch, metrics):
        batch = verl_balance_batch(self, batch, metrics)
        count = _fixed_update_count(self)
        if count is not None:
            gpus = max(self.actor_rollout_wg._dispatch_info["actor"]) + 1
            batch.reorder(_spread_padding(batch.tags, gpus, count))
        return batch

    def update_actor(self, batch, metrics):
        count = _fixed_update_count(self)
        if count is None:
            return verl_update_actor(self, batch, metrics)
        # verl sets the mini-batch size just before it calls the workers, so this
        # replaces it on the way there.
        workers = self.actor_rollout_wg
        send = workers.update_actor
        workers.update_actor = functools.partial(_send_with_count, send, count)
        batch = verl_update_actor(self, batch, metrics)
        workers.update_actor = send
        return batch

    trainer_class._get_required_batch_multiple = batch_multiple
    trainer_class._balance_batch = balance_batch
    trainer_class._update_actor = update_actor
