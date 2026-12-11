import types
from collections import Counter

import pytest

from oumi_verl_ext.group_filter import patch_min_group_eviction


def _patched_buffer(verl_reasons, **extra_kwargs):
    class ReplayBuffer:
        sampler_kwargs = {"rollouts_per_prompt": 4, **extra_kwargs}
        sync_refill_failed_groups = True
        train_batch_size = 2
        # "short" and "both" have one session, "full" two, and "running" is still
        # generating.
        partitions = {
            "train": dict.fromkeys(
                "short_0_0 short_0_1 both_0_0 full_0_0 full_1_0 running_0_0".split(), {}
            )
        }
        finished_keys = {"train": {"full", "both"}}
        failure_keys = {"train": {"short"}}

        def _terminal_eviction_reasons(self, global_steps, partition_id):
            return verl_reasons

    replay_buffer = types.ModuleType("replay_buffer")
    replay_buffer.__dict__.update(ReplayBuffer=ReplayBuffer)
    patch_min_group_eviction(replay_buffer)
    return ReplayBuffer()


def test_patch_evicts_terminal_train_groups_below_half_their_rollouts():
    verl_reasons = (set(), {"both"}, {"failed"}, Counter({1.0: 1}))
    buffer = _patched_buffer(verl_reasons)

    assert buffer._terminal_eviction_reasons(1, "train") == (
        set(),
        {"both"},
        {"failed", "short"},
        Counter({1.0: 1}),
    )
    assert buffer._terminal_eviction_reasons(1, "val") == verl_reasons
    buffer.sync_refill_failed_groups = False
    assert buffer._terminal_eviction_reasons(1, "train") == verl_reasons
    buffer.sync_refill_failed_groups = True
    buffer.sampler_kwargs = {}
    assert buffer._terminal_eviction_reasons(1, "train") == verl_reasons


def test_patch_fails_a_step_that_replaces_too_many_failed_groups():
    # Three failed groups per poll, and two batches of two allowed per step.
    buffer = _patched_buffer(
        (set(), set(), {"failed"}, Counter()), max_num_gen_batches=2
    )

    buffer._terminal_eviction_reasons(1, "train")
    with pytest.raises(RuntimeError, match="Step 1: 6 groups"):
        buffer._terminal_eviction_reasons(1, "train")
    buffer._terminal_eviction_reasons(2, "train")
