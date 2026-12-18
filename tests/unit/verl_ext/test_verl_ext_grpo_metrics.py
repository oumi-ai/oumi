import logging
import types
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from oumi_verl_ext.grpo_metrics import compute_grpo_metrics, patch_compute_metrics
from oumi_verl_ext.tool_episode import DROPPED_CALLS_KEY, MALFORMED_CALLS_KEY
from oumi_verl_ext.user_episode import (
    ASSISTANT_CAP_HIT_KEY,
    CONTEXT_EXHAUSTED_KEY,
    SAMPLES_PER_EPISODE_KEY,
    USER_ENDED_KEY,
    USER_TURNS_KEY,
)

# Keys are {uid}_{session}_{index}: p_0_1 supersedes p_0_0, and pad_0_0 is padding.
ROWS = {
    "p_0_0": ("p", [0.0]),
    "p_0_1": ("p", [0.0, 0.0, 0.0, 1.0]),
    "p_1_0": ("p", [0.0, 0.5]),
    "pad_0_0": ("pad", [1.0]),
}
BATCH = SimpleNamespace(
    keys=list(ROWS), tags=[{}, {}, {}, {"is_padding": True}], partition_id="train"
)

# u_0 to u_2 ran in the multi-turn loop, and t_0 in the multi-step loop.
USER_RUN = SimpleNamespace(
    keys=["u_0_0", "t_0_0", "u_1_0", "u_2_0"], tags=[{}] * 4, partition_id="train"
)
_USER_KEYS = (
    USER_TURNS_KEY,
    USER_ENDED_KEY,
    ASSISTANT_CAP_HIT_KEY,
    SAMPLES_PER_EPISODE_KEY,
    CONTEXT_EXHAUSTED_KEY,
    "oumi_tool_transcript_json",
)
USER_RUN_FIELDS = {
    "u_0_0": dict(zip(_USER_KEYS, (2, True, False, 1, False, "u_0 transcript"))),
    "t_0_0": {MALFORMED_CALLS_KEY: 0, DROPPED_CALLS_KEY: 0},
    "u_1_0": dict(zip(_USER_KEYS, (4, False, True, 3, True, "u_1 transcript"))),
    "u_2_0": dict(zip(_USER_KEYS, (3, True, False, 2, False, "u_2 transcript"))),
}


class _Columns(dict):
    """Stands in for the TensorDict that verl's ``tq.kv_batch_get`` returns."""

    def __getitem__(self, key):
        # A TensorDict unwraps a non-tensor field to a plain list when indexed.
        value = super().__getitem__(key)
        return value.tolist() if isinstance(value, np.ndarray) else value

    def to_padded_tensor(self):
        return {
            k: v if k == "uid" else v.to_padded_tensor(0.0) for k, v in self.items()
        }


def _kv_batch_get(keys, partition_id, select_fields):
    if select_fields == ["extra_fields"]:
        counts = {"p_0_1": {MALFORMED_CALLS_KEY: 1, DROPPED_CALLS_KEY: 0}}
        return _Columns(extra_fields=np.array([counts.get(k, {}) for k in keys]))
    scores = [torch.tensor(ROWS[key][1]) for key in keys]
    return _Columns(
        uid=np.array([ROWS[key][0] for key in keys]),
        rm_scores=torch.nested.as_nested_tensor(scores, layout=torch.jagged),
        response_mask=torch.nested.as_nested_tensor(
            [torch.ones_like(s) for s in scores], layout=torch.jagged
        ),
    )


def _user_run_kv_batch_get(keys, partition_id, select_fields):
    if select_fields == ["extra_fields"]:
        return _Columns(extra_fields=np.array([USER_RUN_FIELDS[k] for k in keys]))
    # Every session reuses p_0_1's reward row for the GRPO metrics.
    return _kv_batch_get(["p_0_1"] * len(keys), partition_id, select_fields)


def _patched_trainer(kv_batch_get):
    class PPOTrainer:
        config = SimpleNamespace(
            algorithm=SimpleNamespace(use_kl_in_reward=False),
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(response_length=4)
            ),
        )

        def _compute_metrics(self, batch, metrics, timing_raw, global_steps, epoch):
            metrics["critic/rewards/mean"] = 0.75

    trainer_base = types.ModuleType("trainer_base")
    trainer_base.__dict__.update(
        PPOTrainer=PPOTrainer, tq=SimpleNamespace(kv_batch_get=kv_batch_get)
    )
    patch_compute_metrics(trainer_base)
    return PPOTrainer()


def _step(trainer, batch=BATCH) -> dict:
    metrics = {}
    trainer._compute_metrics(batch, metrics, {}, global_steps=1, epoch=0)
    return metrics


def test_compute_grpo_metrics():
    std = np.std([0.0, 1.0], ddof=1)
    assert compute_grpo_metrics(
        rewards=np.array([1.0, 1.0, 0.0, 1.0]),
        group_ids=np.array(["a", "a", "b", "b"]),
        response_lengths=np.array([4, 2, 3, 1]),
        max_response_length=4,
    ) == pytest.approx(
        {
            "grpo/frac_reward_zero_std": 0.5,
            "grpo/frac_reward_low_std": 0.5,
            "grpo/reward_group_std/mean": std / 2,
            "grpo/reward_group_std/p50": std / 2,
            "grpo/reward_group_std/p90": 0.9 * std,
            "oumi/response_truncation_ratio": 0.25,
        }
    )


def test_compute_grpo_metrics_empty_batch():
    assert (
        compute_grpo_metrics(
            rewards=np.array([], dtype=np.float64),
            group_ids=np.array([], dtype=object),
            response_lengths=np.array([], dtype=np.int64),
            max_response_length=4,
        )
        == {}
    )


def test_patch_adds_metrics_from_each_session_s_last_output():
    requested = []

    def kv_batch_get(keys, partition_id, select_fields):
        requested.append(keys)
        return _kv_batch_get(keys, partition_id, select_fields)

    metrics = _step(_patched_trainer(kv_batch_get))

    assert requested == [["p_0_1", "p_1_0"]] * 2
    assert metrics["critic/rewards/mean"] == 0.75
    assert metrics["grpo/reward_group_std/mean"] == pytest.approx(
        np.std([1.0, 0.5], ddof=1)
    )
    assert metrics["oumi/response_truncation_ratio"] == 0.5
    # p_1_0 carries no counts, so the means cover p_0_1 alone.
    assert metrics["oumi/tool_calls_malformed/mean"] == 1.0
    assert metrics["oumi/tool_calls_dropped/mean"] == 0.0


def test_a_metrics_failure_keeps_verl_s_metrics(caplog):
    def kv_batch_get(**kwargs):
        raise ValueError("not ready")

    assert _step(_patched_trainer(kv_batch_get)) == {"critic/rewards/mean": 0.75}
    assert "Skipped oumi's GRPO metrics" in caplog.text


def test_a_step_without_tool_counts_logs_no_tool_metrics(caplog):
    # Rows run in verl's own tool loop carry no counts.
    def kv_batch_get(keys, partition_id, select_fields):
        if select_fields == ["extra_fields"]:
            return _Columns(extra_fields=np.array([{} for _ in keys]))
        return _kv_batch_get(keys, partition_id, select_fields)

    metrics = _step(_patched_trainer(kv_batch_get))

    assert not any("tool_calls" in key for key in metrics)
    assert "oumi/user_turns/mean" not in metrics
    assert "Skipped" not in caplog.text


def test_a_tool_metrics_failure_keeps_the_grpo_metrics(caplog):
    def kv_batch_get(keys, partition_id, select_fields):
        if select_fields == ["extra_fields"]:
            raise ValueError("not ready")
        return _kv_batch_get(keys, partition_id, select_fields)

    metrics = _step(_patched_trainer(kv_batch_get))

    assert "grpo/reward_group_std/mean" in metrics
    assert "Skipped oumi's tool-call and simulated-user metrics" in caplog.text


def test_user_metrics_average_over_sessions_that_have_them():
    metrics = _step(_patched_trainer(_user_run_kv_batch_get), USER_RUN)

    # t_0 carries no user counts, so the means cover u_0, u_1 and u_2.
    assert metrics["oumi/user_turns/mean"] == 3
    assert metrics["oumi/user_ended/mean"] == pytest.approx(2 / 3)
    assert metrics["oumi/assistant_cap_hit/mean"] == pytest.approx(1 / 3)
    assert metrics["oumi/samples_per_episode/mean"] == 2
    assert metrics["oumi/context_exhausted/mean"] == pytest.approx(1 / 3)


def test_sample_transcripts_are_logged_each_step(caplog):
    # No caplog.set_level: the root logger stays at WARNING, as verl leaves it, and
    # the module's own default level has to let the transcripts through.
    _step(_patched_trainer(_user_run_kv_batch_get), USER_RUN)

    logged = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert len(logged) == 2
    assert "u_0 transcript" in logged[0] and "u_1 transcript" in logged[1]
