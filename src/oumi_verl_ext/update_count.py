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
import logging
import math
from types import ModuleType

logger = logging.getLogger(__name__)


def patch_update_count(trainer_base: ModuleType) -> None:
    """Makes ``PPOTrainer`` cut each multi-turn batch into a fixed number of updates.

    The count is what verl takes when every episode is one row. Single-turn runs
    and runs with a critic, whose mini-batches need verl's padding, keep verl's
    mini-batches. So do runs without dynamic batch sizes, since verl fails when a
    mini-batch doesn't split into whole micro-batches.
    """
    trainer_class = trainer_base.PPOTrainer
    verl_required_batch_multiple = trainer_class._get_required_batch_multiple
    verl_update_actor = trainer_class._update_actor

    @functools.cache  # The config doesn't change, and the warning shows once.
    def fixed_update_count(trainer) -> int | None:
        """Returns the updates per batch, or None to keep verl's mini-batches."""
        config = trainer.config.actor_rollout_ref
        if not config.rollout.multi_turn.enable or trainer.use_critic:
            return None
        # verl requires the rollout's setting to match the actor's.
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

    def get_required_batch_multiple(self, dp_size):
        count = fixed_update_count(self)
        if count is None:
            return verl_required_batch_multiple(self, dp_size)
        return dp_size * count

    def update_actor(self, batch, metrics):
        count = fixed_update_count(self)
        if count is None:
            return verl_update_actor(self, batch, metrics)
        workers = self.actor_rollout_wg
        send = workers.update_actor

        def send_with_fixed_count(batch):
            del batch.extra_info["mini_batch_size"]
            batch.extra_info["num_mini_batch"] = count
            # The seq-mean loss modes divide by the rows in a mini-batch.
            batch.extra_info["global_batch_size"] = len(batch) // count
            return send(batch)

        workers.update_actor = send_with_fixed_count
        try:
            return verl_update_actor(self, batch, metrics)
        finally:
            workers.update_actor = send

    trainer_class._get_required_batch_multiple = get_required_batch_multiple
    trainer_class._update_actor = update_actor
