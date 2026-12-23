import types
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from oumi.verl_grpo.config import merge_verl_config
from oumi_verl_ext.per_episode_loss import patch_compute_advantage

# Episode a_0 is split into two rows, a_1 is one row, a_2 has no trainable tokens,
# and pad_0 is padding.
MASKS = {
    "a_0_0": [0, 1],
    "a_0_1": [1, 1, 1],
    "a_1_0": [1, 1],
    "a_2_0": [0],
    "pad_0_0": [0],
}


ON = {
    "oumi": {"per_episode_loss": True},
    "actor_rollout_ref": {"actor": {"shuffle": True}},
}


class _Fields(dict):
    """Stands in for the TensorDict that verl's ``tq.kv_batch_get`` returns."""

    def select(self, key):
        return {key: self[key]}


def _advantages(verl_config) -> list[list[float]]:
    """Each row's advantages after a step where verl gives every token 1."""
    masks = torch.nested.as_nested_tensor(
        [torch.tensor(mask) for mask in MASKS.values()], layout=torch.jagged
    )
    stored = _Fields(response_mask=masks)

    class PPOTrainer:
        config = verl_config

        def _compute_advantage(self, batch, metrics):
            stored["advantages"] = masks.float()
            return batch

    tq = SimpleNamespace(
        kv_batch_get=lambda **_: stored,
        kv_batch_put=lambda fields, **_: stored.update(fields),
    )
    trainer_base = types.ModuleType("trainer_base")
    trainer_base.__dict__.update(PPOTrainer=PPOTrainer, tq=tq)
    patch_compute_advantage(trainer_base)
    batch = SimpleNamespace(keys=list(MASKS), partition_id="train")
    PPOTrainer()._compute_advantage(batch, {})
    return [row.tolist() for row in stored["advantages"].unbind()]


def test_every_episode_with_trainable_tokens_gets_the_same_weight():
    config = merge_verl_config(ON)

    # Two episodes share six tokens, so each one's advantages sum to three.
    assert _advantages(config) == [[0, 0.75], [0.75] * 3, [1.5, 1.5], [0], [0]]


@pytest.mark.parametrize("config", [merge_verl_config(), OmegaConf.create({})])
def test_off_keeps_verl_s_advantages(config):
    assert _advantages(config) == list(MASKS.values())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("trainer.use_v1", False),
        ("actor_rollout_ref.actor.shuffle", False),
        ("actor_rollout_ref.actor.loss_agg_mode", "seq-mean-token-mean"),
        ("actor_rollout_ref.actor.policy_loss.loss_mode", "sapo"),
        ("distillation.enabled", True),
    ],
)
def test_a_run_the_setting_cannot_work_in_fails(key, value):
    config = merge_verl_config(ON)
    OmegaConf.update(config, key, value)

    with pytest.raises(ValueError, match=f"needs {key}=.*, but it is {value}"):
        _advantages(config)
