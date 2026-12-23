import types
from types import SimpleNamespace

import pytest

from oumi_verl_ext.update_count import patch_update_count

VERL_MULTIPLE = 32
VERL_SETTINGS = {"mini_batch_size": 32, "global_batch_size": 32, "epochs": 1}


class _Batch(list):
    def __init__(self, rows: int):
        super().__init__(range(rows))
        self.extra_info = {}


def _patched_trainer(
    *,
    multi_turn=True,
    use_critic=False,
    actor_dynamic=True,
    ref_dynamic=True,
    train_batch_size=64,
    parameter_sync_step=1,
):
    class PPOTrainer:
        actor_rollout_wg = SimpleNamespace(update_actor=lambda batch: None)

        def _get_required_batch_multiple(self, dp_size):
            return VERL_MULTIPLE

        def _update_actor(self, batch, metrics):
            batch.extra_info.update(VERL_SETTINGS)
            self.actor_rollout_wg.update_actor(batch)
            return batch

    trainer_base = types.ModuleType("trainer_base")
    trainer_base.__dict__.update(PPOTrainer=PPOTrainer)
    patch_update_count(trainer_base)

    trainer = PPOTrainer()
    trainer.__dict__.update(
        use_critic=use_critic,
        parameter_sync_step=parameter_sync_step,
        config=SimpleNamespace(
            data=SimpleNamespace(train_batch_size=train_batch_size),
            actor_rollout_ref=SimpleNamespace(
                rollout=SimpleNamespace(multi_turn=SimpleNamespace(enable=multi_turn)),
                actor=SimpleNamespace(
                    ppo_mini_batch_size=16, use_dynamic_bsz=actor_dynamic
                ),
                ref=SimpleNamespace(log_prob_use_dynamic_bsz=ref_dynamic),
            ),
        ),
    )
    return trainer


@pytest.mark.parametrize(
    "batch_sizes, count",
    [
        ({"train_batch_size": 64}, 4),
        ({"train_batch_size": 72}, 5),
        ({"train_batch_size": 64, "parameter_sync_step": 4}, 1),
    ],
)
def test_multi_turn_runs_take_the_configured_number_of_updates(batch_sizes, count):
    trainer = _patched_trainer(**batch_sizes)

    assert trainer._get_required_batch_multiple(dp_size=2) == 2 * count
    batch = trainer._update_actor(_Batch(rows=100 * count), {})
    assert batch.extra_info == {
        "num_mini_batch": count,
        "global_batch_size": 100,
        "epochs": 1,
    }


@pytest.mark.parametrize(
    "run, warnings",
    [
        ({"multi_turn": False}, 0),
        ({"use_critic": True}, 0),
        ({"actor_dynamic": False}, 1),
        ({"ref_dynamic": False}, 1),
    ],
)
def test_other_runs_keep_verl_s_mini_batches(run, warnings, caplog):
    trainer = _patched_trainer(**run)

    assert trainer._get_required_batch_multiple(dp_size=2) == VERL_MULTIPLE
    assert trainer._update_actor(_Batch(rows=64), {}).extra_info == VERL_SETTINGS
    assert caplog.text.count("add actor updates") == warnings


def test_a_failed_update_restores_the_worker_method():
    def fail(batch):
        raise RuntimeError("worker died")

    trainer = _patched_trainer()
    trainer.actor_rollout_wg.update_actor = fail

    with pytest.raises(RuntimeError, match="worker died"):
        trainer._update_actor(_Batch(rows=64), {})
    assert trainer.actor_rollout_wg.update_actor is fail
