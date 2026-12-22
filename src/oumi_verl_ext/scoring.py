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

"""Changes to how verl 0.9.1's agent loop workers score an episode."""

from types import ModuleType


def patch_compute_score(agent_loop_tq: ModuleType) -> None:
    """Makes verl's V1 workers score only the last output and keep the row's metadata.

    verl batches an episode's outputs for its reward manager, padding each field on
    its own. That fails for an M-RoPE model, whose ``(4, seq_len)`` position id rows
    of different lengths can't be stacked, and for every model it misplaces the last
    row's response. verl's reward managers score only the last output, and the worker
    copies its reward to the episode's other outputs.

    verl's validation dump has a column for each key in ``reward_extra_info``, but
    none for the dataset row. Adding the row's metadata there as ``row_metadata``
    lets a saved episode be scored again without looking its row up.

    Ray wraps an actor class's methods when it defines the actor, so a patched
    method wouldn't reach the workers. This swaps in a subclass, which
    ``AgentLoopManagerTQ`` starts its workers from. A custom agent loop manager that
    doesn't build on ``AgentLoopManagerTQ`` won't get either change.
    """

    class OumiAgentLoopWorker(agent_loop_tq.AgentLoopWorkerTQ.__ray_actor_class__):
        async def _compute_score(self, outputs, kwargs) -> None:
            await super()._compute_score(outputs[-1:], kwargs=kwargs)
            metadata = kwargs.get("extra_info", {}).get("metadata")
            # verl averages any value that isn't a string into a validation metric,
            # and oumi writes "{}" for a conversation without metadata.
            if isinstance(metadata, str) and metadata != "{}":
                # verl sets reward_extra_info only when its reward workers score.
                info = outputs[-1].extra_fields.setdefault("reward_extra_info", {})
                info["row_metadata"] = metadata

    setattr(
        agent_loop_tq,
        "AgentLoopWorkerTQ",
        agent_loop_tq.ray.remote(OumiAgentLoopWorker),
    )
