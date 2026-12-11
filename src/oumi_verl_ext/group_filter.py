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

"""Drops GRPO groups that lost more than half their rollouts.

A rollout whose episode fails leaves no sample, and a group with few samples
left gives a poor advantage baseline.
"""

from collections import defaultdict
from types import ModuleType


def patch_min_group_eviction(replay_buffer: ModuleType) -> None:
    """Makes the sync ``ReplayBuffer`` evict train groups below half their rollouts.

    They join verl's failed groups, which verl replaces with fresh prompts. Only
    groups whose sessions have all ended count: one still generating has few
    samples so far. A step that replaces more failed groups than
    ``max_num_gen_batches`` batches hold fails the run, since verl would
    otherwise keep replacing them while every new group fails too. Runs where
    verl does not replace failed groups keep verl's eviction, and so do async
    runs: ``ReplayBufferAsync`` overrides the method.
    """
    terminal_eviction_reasons = replay_buffer.ReplayBuffer._terminal_eviction_reasons

    def eviction_reasons(self, global_steps, partition_id):
        reasons = terminal_eviction_reasons(self, global_steps, partition_id)
        rollouts_per_prompt = self.sampler_kwargs.get("rollouts_per_prompt")
        if (
            rollouts_per_prompt is None
            or partition_id != "train"
            or not self.sync_refill_failed_groups
        ):
            return reasons
        stale, dapo, failed, dapo_counts = reasons
        # Keys are {uid}_{session}_{index} or {uid}_{session}, and a session split
        # into several samples counts once.
        sessions: dict[str, set[str]] = defaultdict(set)
        for key in self.partitions[partition_id]:
            uid, session = key.split("_")[:2]
            sessions[uid].add(session)
        below = {uid for uid, s in sessions.items() if 2 * len(s) < rollouts_per_prompt}
        terminal = self.finished_keys[partition_id] | self.failure_keys[partition_id]
        # verl already replaces the groups its own filter drops.
        failed = failed | ((below & terminal) - dapo)

        step, count = getattr(self, "_failed_groups_in_step", (global_steps, 0))
        count = len(failed) + (count if step == global_steps else 0)
        self._failed_groups_in_step = (global_steps, count)
        limit = (
            self.sampler_kwargs.get("max_num_gen_batches") or 0
        ) * self.train_batch_size
        if 0 < limit < count:
            raise RuntimeError(
                f"Step {global_steps}: {count} groups failed or lost more than half "
                f"their rollouts, over the limit of {limit} "
                "(algorithm.filter_groups.max_num_gen_batches batches). Check the "
                "services the rollouts call."
            )
        return stale, dapo, failed, dapo_counts

    replay_buffer.ReplayBuffer._terminal_eviction_reasons = eviction_reasons
