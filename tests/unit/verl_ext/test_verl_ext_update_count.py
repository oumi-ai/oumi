from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from omegaconf import OmegaConf

from oumi_verl_ext.update_count import patch_update_count

VERL_MULTIPLE = 32
VERL_SETTINGS = {"mini_batch_size": 32, "global_batch_size": 32, "epochs": 1}

# Four updates per step: 64 prompts, 16 per update.
CONFIG = """
data: {train_batch_size: 64}
actor_rollout_ref:
  rollout: {multi_turn: {enable: true}}
  actor: {ppo_mini_batch_size: 16, use_dynamic_bsz: true}
  ref: {log_prob_use_dynamic_bsz: true}
"""


class _Batch:
    def __init__(self, rows: int, tags=()):
        self.rows = rows
        self.tags = list(tags)
        self.extra_info = {}

    def __len__(self):
        return self.rows

    def reorder(self, indexes):
        self.tags = [self.tags[index] for index in indexes]


class _VerlTrainer:
    """Stands in for the parts of verl's ``PPOTrainer`` that the patch uses."""

    def __init__(self, config, use_critic, parameter_sync_step):
        self.config = config
        self.use_critic = use_critic
        self.parameter_sync_step = parameter_sync_step
        self.actor_rollout_wg = SimpleNamespace(
            update_actor=lambda batch: None, _dispatch_info={"actor": [0, 1]}
        )

    def _get_required_batch_multiple(self, dp_size):
        return VERL_MULTIPLE

    def _balance_batch(self, batch, metrics):
        return batch

    def _update_actor(self, batch, metrics):
        batch.extra_info.update(VERL_SETTINGS)
        self.actor_rollout_wg.update_actor(batch)
        return batch


def _patched_trainer(overrides=(), use_critic=False, parameter_sync_step=1):
    trainer_class = type("PPOTrainer", (_VerlTrainer,), {})
    trainer_base = ModuleType("trainer_base")
    vars(trainer_base)["PPOTrainer"] = trainer_class
    patch_update_count(trainer_base)

    config = OmegaConf.create(CONFIG)
    config.merge_with_dotlist(list(overrides))
    return trainer_class(config, use_critic, parameter_sync_step)


@pytest.mark.parametrize(
    "run, count",
    [
        ({}, 4),
        ({"overrides": ["data.train_batch_size=72"]}, 5),
        ({"parameter_sync_step": 4}, 1),
    ],
)
def test_multi_turn_runs_take_the_configured_number_of_updates(run, count):
    trainer = _patched_trainer(**run)
    assert trainer._get_required_batch_multiple(dp_size=2) == 2 * count

    # The second step fails if the first leaves its changes on the workers.
    for rows_per_update in (100, 90):
        batch = trainer._update_actor(_Batch(rows_per_update * count), {})
        assert batch.extra_info == {
            "num_mini_batch": count,
            "global_batch_size": rows_per_update,
            "epochs": 1,
        }


def test_every_update_has_a_real_row():
    # Each of the 2 GPUs has 2 real rows, then 6 padding rows. These 4 real rows are
    # the fewest that can cover 4 updates, so the GPUs must fill different ones.
    tags = [{"row": row, "is_padding": row % 8 >= 2} for row in range(16)]

    batch = _patched_trainer()._balance_batch(_Batch(16, tags), {})

    # Each GPU keeps its own 8 rows and cuts them into 4 updates, in order.
    rows = np.array([tag["row"] for tag in batch.tags]).reshape(2, 8)
    assert np.sort(rows).tolist() == [[*range(8)], [*range(8, 16)]]
    real_rows = (rows % 8 < 2).reshape(2, 4, 2).sum(axis=(0, 2))
    assert real_rows.tolist() == [1, 1, 1, 1]


@pytest.mark.parametrize(
    "run, warnings",
    [
        ({"overrides": ["actor_rollout_ref.rollout.multi_turn.enable=false"]}, 0),
        ({"use_critic": True}, 0),
        ({"overrides": ["actor_rollout_ref.actor.use_dynamic_bsz=false"]}, 1),
        ({"overrides": ["actor_rollout_ref.ref.log_prob_use_dynamic_bsz=false"]}, 1),
    ],
)
def test_other_runs_keep_verl_s_mini_batches(run, warnings, caplog):
    trainer = _patched_trainer(**run)
    tags = [{"is_padding": row >= 60} for row in range(64)]

    assert trainer._get_required_batch_multiple(dp_size=2) == VERL_MULTIPLE
    assert trainer._balance_batch(_Batch(64, tags), {}).tags == tags
    assert trainer._update_actor(_Batch(64), {}).extra_info == VERL_SETTINGS
    assert caplog.text.count("add actor updates") == warnings
