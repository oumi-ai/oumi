import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pandas as pd
import pytest
from datasets import Dataset
from omegaconf import OmegaConf

from oumi.builders.rewards import build_reward_functions
from oumi.core.configs import (
    DataParams,
    DatasetParams,
    DatasetSplitParams,
    ModelParams,
    TrainerType,
    TrainingConfig,
    TrainingParams,
)
from oumi.core.constants import VERL_METRICS_FILENAME
from oumi.core.registry import RegistryType, register
from oumi.core.trainers import verl_grpo_trainer
from oumi.core.trainers.verl_grpo_trainer import (
    VerlGrpoTrainer,
    _preserve_verl_lora_base_weights,
)
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    Role,
    Type,
)
from oumi.core.types.tool_call import FunctionCall, ToolCall
from oumi.datasets.grpo.rewards.gsm8k_reward import gsm8k_reward
from oumi.utils.verl_utils.grpo_metrics import REWARD_GROUP_LOW_STD_CONFIG_KEY

try:
    verl_import_failed = False
    import verl  # pyright: ignore[reportMissingImports]  # noqa: F401
except ModuleNotFoundError:
    verl_import_failed = True


def _example(conversation: Conversation) -> dict:
    return {"conversation_json": conversation.to_json()}


@pytest.mark.parametrize(
    ("lora_rank", "lora", "expected_sleep_level"),
    [
        (64, {}, 1),
        (0, {"rank": 64}, 1),
        (64, {"merge": True}, 2),
        (0, {}, 2),
    ],
)
def test_verl_lora_sleep_level_matches_adapter_mode(
    lora_rank: int, lora: dict, expected_sleep_level: int
):
    rollout = SimpleNamespace(sleep_level=2)
    model_config = SimpleNamespace(lora_rank=lora_rank, lora=lora)

    _preserve_verl_lora_base_weights(rollout, model_config)

    assert rollout.sleep_level == expected_sleep_level


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_init_without_verl():
    with patch("oumi.core.trainers.verl_grpo_trainer.verl", None):
        with pytest.raises(RuntimeError, match="verl is not installed"):
            VerlGrpoTrainer(
                processing_class=MagicMock(),
                config=MagicMock(),
                reward_funcs=[MagicMock()],
                train_dataset=MagicMock(),
                eval_dataset=MagicMock(),
            )


def test_create_verl_data_entry_single_turn():
    convo = Conversation(
        messages=[
            Message(role=Role.USER, content="What is 2+2?"),
            Message(role=Role.ASSISTANT, content="4"),
        ]
    )
    entry = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 7, "my_dataset", "train"
    )
    assert entry["data_source"] == "my_dataset"
    assert entry["prompt"] == [{"role": "user", "content": "What is 2+2?"}]
    assert entry["images"] == []
    assert entry["reward_model"] == {"style": "rule", "ground_truth": "4"}
    assert entry["extra_info"]["split"] == "train"
    assert entry["extra_info"]["index"] == 7
    assert entry["extra_info"]["answer"] == "4"


def test_create_verl_data_entry_prefers_the_metadata_ground_truth():
    convo = Conversation(
        messages=[
            Message(role=Role.USER, content="What is 2+2?"),
            Message(role=Role.ASSISTANT, content="The answer is 4."),
        ],
        metadata={"ground_truth": 4},
    )
    entry = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "my_dataset", "train"
    )
    assert entry["prompt"] == [{"role": "user", "content": "What is 2+2?"}]
    assert entry["reward_model"]["ground_truth"] == "4"
    assert entry["extra_info"]["answer"] == "4"


def _conversation(answer: str | None = None, **metadata) -> Conversation:
    messages = [Message(role=Role.USER, content="What is 2+2?")]
    if answer is not None:
        messages.append(Message(role=Role.ASSISTANT, content=answer))
    return Conversation(messages=messages, metadata=metadata)


_TOOL_AGENT_CONVERSATION = _conversation(
    agent_name="tool_agent",
    ground_truth="SELECT count(*) FROM t",
    tools_kwargs={"run_sql": {"create_kwargs": {"schema_sql": "CREATE TABLE t;"}}},
)


@pytest.mark.parametrize(
    ("train", "validation", "ground_truths", "warns"),
    [
        pytest.param(
            [_conversation("4"), _conversation("5")],
            [_conversation("6")],
            ["4", "5", "6"],
            True,
            id="fallback_in_both_splits",
        ),
        pytest.param(
            [_conversation("Four.", ground_truth="4")],
            [_conversation("6")],
            ["4", "6"],
            True,
            id="fallback_in_validation_only",
        ),
        pytest.param(
            [_conversation("Four.", ground_truth="4")],
            [_conversation(ground_truth="6")],
            ["4", "6"],
            False,
            id="metadata_everywhere",
        ),
        pytest.param(
            [_conversation()],
            [_conversation()],
            ["", ""],
            False,
            id="no_ground_truth",
        ),
        pytest.param(
            [_TOOL_AGENT_CONVERSATION, _conversation(ground_truth="4")],
            [_TOOL_AGENT_CONVERSATION],
            ["SELECT count(*) FROM t", "4", "SELECT count(*) FROM t"],
            False,
            id="tool_agent",
        ),
    ],
)
def test_dataset_files_warn_once_about_the_final_message_fallback(
    tmp_path, train, validation, ground_truths, warns
):
    trainer = _make_trainer_for_config(save_steps=1, save_final_model=False)
    trainer._cache_dir = tmp_path
    trainer._train_dataset = Dataset.from_list([_example(c) for c in train])
    trainer._eval_dataset = Dataset.from_list([_example(c) for c in validation])

    with patch.object(verl_grpo_trainer, "logger") as logger:
        trainer._create_dataset_files(
            VerlGrpoTrainer._create_verl_data_entry_from_conversation
        )

    rows = pd.concat(
        [
            pd.read_parquet(trainer._train_filepath),
            pd.read_parquet(trainer._val_filepath),
        ]
    )
    assert [r["ground_truth"] for r in rows["reward_model"]] == ground_truths
    assert logger.warning.call_count == int(warns)
    if warns:
        assert "is deprecated" in logger.warning.call_args.args[0]


def test_create_verl_data_entry_multi_turn():
    convo = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="You are helpful."),
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content="Hello!"),
            Message(role=Role.USER, content="What is 2+2?"),
            Message(role=Role.ASSISTANT, content="4"),
        ]
    )
    entry = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "my_dataset", "validation"
    )
    assert entry["prompt"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello!"},
        {"role": "user", "content": "What is 2+2?"},
    ]
    assert entry["images"] == []
    assert entry["reward_model"]["ground_truth"] == "4"
    assert json.loads(entry["extra_info"]["prompt_json"]) == entry["prompt"]


def test_create_verl_data_entry_single_turn_image_prepends_marker():
    convo = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_BINARY, binary=b"imgbytes"),
                    ContentItem(type=Type.TEXT, content="Describe this."),
                ],
            ),
            Message(role=Role.ASSISTANT, content="A cat."),
        ]
    )
    entry = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "my_dataset", "train"
    )
    assert entry["prompt"] == [{"role": "user", "content": "<image>Describe this."}]
    assert entry["images"] == [{"bytes": b"imgbytes"}]


def test_create_verl_data_entry_single_turn_image_with_system():
    convo = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="You are helpful."),
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_BINARY, binary=b"imgbytes"),
                    ContentItem(type=Type.TEXT, content="Describe this."),
                ],
            ),
            Message(role=Role.ASSISTANT, content="A cat."),
        ]
    )
    entry = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "my_dataset", "train"
    )
    assert entry["prompt"] == [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "<image>Describe this."},
    ]
    assert entry["images"] == [{"bytes": b"imgbytes"}]


def test_create_verl_data_entry_multi_turn_with_images_raises():
    convo = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_BINARY, binary=b"imgbytes"),
                    ContentItem(type=Type.TEXT, content="Describe this."),
                ],
            ),
            Message(role=Role.ASSISTANT, content="A cat."),
            Message(role=Role.USER, content="And this one?"),
            Message(role=Role.ASSISTANT, content="A dog."),
        ]
    )
    with pytest.raises(ValueError, match="multi-turn"):
        VerlGrpoTrainer._create_verl_data_entry_from_conversation(
            _example(convo), 0, "my_dataset", "train"
        )


@register("test_trainer_constant", RegistryType.REWARD_FUNCTION)
def _constant_reward(data_source, solution_str, ground_truth, extra_info, value=1.0):
    return value


def _two_reward_params(**overrides) -> TrainingParams:
    params = {
        "trainer_type": TrainerType.VERL_GRPO,
        "reward_functions": ["gsm8k", "test_trainer_constant"],
        "reward_function_kwargs": {
            "test_trainer_constant": {"value": 0.5},
            # Kwargs for a function the run does not use are not shipped.
            "countdown": {"unused": True},
        },
    }
    return TrainingParams(**{**params, **overrides})


def test_custom_reward_function_config_points_at_a_single_function():
    reward_config = verl_grpo_trainer._custom_reward_function_config(
        [gsm8k_reward], _two_reward_params(reward_functions=["gsm8k"])
    )

    assert reward_config is not None
    assert reward_config.path == "pkg://oumi.datasets.grpo.rewards.gsm8k_reward"
    assert reward_config.name == "gsm8k_reward"
    assert reward_config.reward_kwargs is None


def test_custom_reward_function_config_passes_a_single_functions_kwargs():
    params = TrainingParams(
        trainer_type=TrainerType.VERL_GRPO,
        reward_functions=["test_trainer_constant"],
        reward_function_kwargs={"test_trainer_constant": {"value": 0.5}},
    )

    reward_config = verl_grpo_trainer._custom_reward_function_config(
        build_reward_functions(params), params
    )

    # verl imports the registered function by name, not the wrapper that
    # build_reward_functions bound the kwargs to, so they have to ride along.
    assert reward_config is not None
    assert reward_config.name == "_constant_reward"
    assert reward_config.reward_kwargs == {"value": 0.5}


def test_custom_reward_function_config_is_none_without_rewards():
    assert (
        verl_grpo_trainer._custom_reward_function_config(
            [], TrainingParams(trainer_type=TrainerType.VERL_GRPO)
        )
        is None
    )


def test_custom_reward_function_config_combines_several_functions():
    reward_config = verl_grpo_trainer._custom_reward_function_config(
        [gsm8k_reward, MagicMock()], _two_reward_params(reward_weights=[1, 0.2])
    )

    assert reward_config is not None
    assert reward_config.path == "pkg://oumi.core.trainers.verl_grpo_rewards"
    assert reward_config.name == "combined_reward"
    assert reward_config.reward_kwargs == {
        "reward_function_names": ["gsm8k", "test_trainer_constant"],
        "reward_weights": [1.0, 0.2],
        "reward_function_kwargs": {"test_trainer_constant": {"value": 0.5}},
    }


def test_custom_reward_function_config_omits_unset_weights():
    reward_config = verl_grpo_trainer._custom_reward_function_config(
        [gsm8k_reward, MagicMock()], _two_reward_params()
    )

    assert reward_config is not None
    assert reward_config.reward_kwargs == {
        "reward_function_names": ["gsm8k", "test_trainer_constant"],
        "reward_function_kwargs": {"test_trainer_constant": {"value": 0.5}},
    }


def test_combined_reward_kwargs_drops_blank_names():
    # A blank entry must not reach a worker, where resolving "" in the registry
    # would fail only once the cluster is already running.
    reward_kwargs = verl_grpo_trainer._combined_reward_kwargs(
        _two_reward_params(reward_functions=["", "gsm8k", "", "test_trainer_constant"])
    )

    assert reward_kwargs["reward_function_names"] == [
        "gsm8k",
        "test_trainer_constant",
    ]


def test_compute_score_function_combines_several_functions():
    compute_score = verl_grpo_trainer._compute_score_function(
        [gsm8k_reward, MagicMock()], _two_reward_params(reward_weights=[1, 0.5])
    )

    assert compute_score is not None
    output = compute_score(
        data_source="gsm8k",
        solution_str="#### 42",
        ground_truth="42",
        extra_info={},
    )
    assert output == {
        "score": pytest.approx(1.0 + 0.5 * 0.5),
        "gsm8k": 1.0,
        "test_trainer_constant": 0.5,
    }


def test_compute_score_function_passes_a_single_function_through():
    assert (
        verl_grpo_trainer._compute_score_function(
            [gsm8k_reward], _two_reward_params(reward_functions=["gsm8k"])
        )
        is gsm8k_reward
    )
    assert (
        verl_grpo_trainer._compute_score_function(
            [], TrainingParams(trainer_type=TrainerType.VERL_GRPO)
        )
        is None
    )


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_init_with_multiple_reward_funcs():
    # `__init__` reads the first sample of each split to pick a post-processing
    # function, then writes both splits to Parquet. A MagicMock dataset iterates
    # as empty, so those steps are replaced rather than exercised here.
    with (
        patch.object(VerlGrpoTrainer, "_detect_dataset_process_fn", return_value=None),
        patch.object(VerlGrpoTrainer, "_create_dataset_files"),
        patch.object(VerlGrpoTrainer, "_setup_verl_trainer"),
    ):
        trainer = VerlGrpoTrainer(
            processing_class=MagicMock(),
            config=MagicMock(),
            reward_funcs=[MagicMock(), MagicMock()],
            train_dataset=MagicMock(),
            eval_dataset=MagicMock(),
        )
    assert len(trainer._reward_funcs) == 2


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_create_config_wires_combined_reward_for_several_functions():
    trainer = _make_trainer_for_config(save_steps=1, save_final_model=False)
    trainer._oumi_config.training.reward_functions = ["gsm8k", "countdown"]
    trainer._oumi_config.training.reward_weights = [1.0, 0.2]
    trainer._reward_funcs = [gsm8k_reward, MagicMock()]

    config = trainer._create_config()

    reward_config = config.reward.custom_reward_function
    assert reward_config.path == "pkg://oumi.core.trainers.verl_grpo_rewards"
    assert reward_config.name == "combined_reward"
    assert OmegaConf.to_container(reward_config.reward_kwargs) == {
        "reward_function_names": ["gsm8k", "countdown"],
        "reward_weights": [1.0, 0.2],
    }


def test_create_verl_data_entry_tool_agent_carries_metadata():
    convo = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="You can call run_sql."),
            Message(role=Role.USER, content="How many rows in t?"),
        ],
        metadata={
            "agent_name": "tool_agent",
            "ground_truth": "SELECT count(*) FROM t",
            "tools_kwargs": {
                "run_sql": {
                    "create_kwargs": {"schema_sql": "CREATE TABLE t(x INTEGER);"}
                }
            },
        },
    )
    row = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "nl2sql", "train"
    )
    assert row["agent_name"] == "tool_agent"
    assert row["reward_model"]["ground_truth"] == "SELECT count(*) FROM t"
    assert row["extra_info"]["need_tools_kwargs"] is True
    assert "run_sql" in row["extra_info"]["tools_kwargs"]
    assert row["prompt"][-1]["role"] == "user"


def test_create_verl_data_entry_tool_agent_preserves_structured_history():
    tool_call = ToolCall(
        id="call_1",
        function=FunctionCall(
            name="run_sql", arguments='{"query":"SELECT count(*) FROM t"}'
        ),
    )
    convo = Conversation(
        messages=[
            Message(role=Role.USER, content="How many rows in t?"),
            Message(role=Role.ASSISTANT, content=None, tool_calls=[tool_call]),
            Message(role=Role.TOOL, content='{"rows":[[2]]}', tool_call_id="call_1"),
        ],
        metadata={
            "agent_name": "tool_agent",
            "ground_truth": "SELECT count(*) FROM t",
            "tools_kwargs": {"run_sql": {}},
        },
    )

    row = VerlGrpoTrainer._create_verl_data_entry_from_conversation(
        _example(convo), 0, "nl2sql", "train"
    )

    assert row["prompt"] == [
        {"role": "user", "content": "How many rows in t?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "run_sql",
                        "arguments": '{"query":"SELECT count(*) FROM t"}',
                    },
                }
            ],
        },
        {"role": "tool", "content": '{"rows":[[2]]}', "tool_call_id": "call_1"},
    ]
    assert json.loads(row["extra_info"]["prompt_json"]) == row["prompt"]
    assert json.loads(json.dumps(row["prompt"])) == row["prompt"]


def _make_trainer_for_config(
    save_steps: int,
    save_final_model: bool,
    save_epoch: bool = False,
    output_dir: str = "/tmp/oumi-verl-unit-test",
):
    """Builds a trainer with just enough state for `_create_config`.

    `_create_config` only reads `_oumi_config`, `_train_filepath`, `_val_filepath`,
    `_reward_funcs` and `_temp_output_dir`, so we bypass `__init__` entirely. That
    keeps this a unit test: no tokenizer download, no Ray, no GPU. `_export_hf_model`
    additionally reads `_final_output_dir`.
    """
    trainer = object.__new__(VerlGrpoTrainer)
    trainer._oumi_config = TrainingConfig(
        model=ModelParams(model_name="Qwen/Qwen2.5-0.5B-Instruct"),
        data=DataParams(
            train=DatasetSplitParams(
                datasets=[DatasetParams(dataset_name="d1shs0ap/countdown")]
            ),
            # verl requires a validation split.
            validation=DatasetSplitParams(
                datasets=[DatasetParams(dataset_name="d1shs0ap/countdown")]
            ),
        ),
        training=TrainingParams(
            trainer_type=TrainerType.VERL_GRPO,
            max_steps=2,
            save_steps=save_steps,
            save_epoch=save_epoch,
            save_final_model=save_final_model,
            enable_wandb=False,
            output_dir=output_dir,
        ),
    )
    trainer._train_filepath = "/tmp/train.parquet"
    trainer._val_filepath = "/tmp/val.parquet"
    trainer._reward_funcs = []
    trainer._final_output_dir = Path(output_dir)
    trainer._temp_output_dir = Path(output_dir) / "verl_output"
    return trainer


def _make_trainer_for_setup(adv_estimator: str, low_std_threshold: float):
    trainer = object.__new__(VerlGrpoTrainer)
    verl_config = MagicMock()
    verl_config.algorithm.adv_estimator = adv_estimator
    verl_config.algorithm.get.side_effect = lambda key, default: (
        low_std_threshold if key == REWARD_GROUP_LOW_STD_CONFIG_KEY else default
    )
    verl_config.trainer.n_gpus_per_node = 1
    verl_config.trainer.nnodes = 1
    trainer._create_config = MagicMock(return_value=verl_config)
    trainer._processing_class = MagicMock()
    trainer._processor = None
    trainer._reward_funcs = []
    return trainer


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_create_config_preserves_reward_group_low_std_threshold_override():
    trainer = _make_trainer_for_config(save_steps=-1, save_final_model=False)
    trainer._oumi_config.training.verl_config_overrides = {
        "algorithm": {REWARD_GROUP_LOW_STD_CONFIG_KEY: 0.25}
    }

    verl_config = trainer._create_config()

    assert verl_config.algorithm.get(REWARD_GROUP_LOW_STD_CONFIG_KEY) == 0.25


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_create_config_continues_a_trainable_adapter(tmp_path):
    adapter_dir = tmp_path / "adapter"
    adapter_dir.mkdir()
    (adapter_dir / "adapter_config.json").write_text(json.dumps({"r": 16}))
    trainer = _make_trainer_for_config(save_steps=-1, save_final_model=False)
    trainer._oumi_config.model.adapter_model = str(adapter_dir)
    trainer._oumi_config.model.adapter_trainable = True
    # A preset's fresh-adapter rank must not cap vLLM's LoRA rank below the
    # saved adapter's.
    trainer._oumi_config.training.verl_config_overrides = {
        "actor_rollout_ref": {"model": {"lora_rank": 8}}
    }

    verl_config = trainer._create_config()

    assert verl_config.actor_rollout_ref.model.lora_adapter_path == str(adapter_dir)
    assert verl_config.actor_rollout_ref.model.lora_rank == 16


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_create_config_rejects_a_frozen_adapter(tmp_path):
    trainer = _make_trainer_for_config(save_steps=-1, save_final_model=False)
    trainer._oumi_config.model.adapter_model = str(tmp_path)

    with pytest.raises(ValueError, match="adapter_trainable"):
        trainer._create_config()


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_setup_installs_grpo_reward_group_metrics_before_trainer_construction():
    trainer = _make_trainer_for_setup("grpo", 0.25)
    events = []

    with (
        patch(
            "oumi.core.trainers.verl_grpo_trainer."
            "install_verl_grpo_reward_group_metrics_patch",
            side_effect=lambda **_: events.append("install"),
        ) as install_patch,
        patch(
            "oumi.core.trainers.verl_grpo_trainer.RayPPOTrainer",
            side_effect=lambda **_: events.append("construct") or MagicMock(),
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.ResourcePoolManager",
            return_value=MagicMock(),
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.ray.remote", side_effect=lambda x: x
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.is_verl_v0_7_or_later",
            return_value=True,
        ),
    ):
        trainer._setup_verl_trainer()

    install_patch.assert_called_once_with(low_std_threshold=0.25)
    assert events == ["install", "construct"]


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_setup_does_not_install_reward_group_metrics_for_other_estimators():
    trainer = _make_trainer_for_setup("gae", 0.25)

    with (
        patch(
            "oumi.core.trainers.verl_grpo_trainer."
            "install_verl_grpo_reward_group_metrics_patch"
        ) as install_patch,
        patch(
            "oumi.core.trainers.verl_grpo_trainer.RayPPOTrainer",
            return_value=MagicMock(),
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.ResourcePoolManager",
            return_value=MagicMock(),
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.ray.remote", side_effect=lambda x: x
        ),
        patch(
            "oumi.core.trainers.verl_grpo_trainer.is_verl_v0_7_or_later",
            return_value=True,
        ),
    ):
        trainer._setup_verl_trainer()

    install_patch.assert_not_called()


class _TrackingWithFileBackend:
    supported_backend = ["console", "wandb", "file"]


class _TrackingWithoutFileBackend:
    supported_backend = ["console", "wandb"]


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_file_logger_mirrors_metrics_under_output_dir(monkeypatch, tmp_path):
    """Metrics are written to verl_metrics.jsonl in the output dir by default."""
    monkeypatch.delenv("VERL_FILE_LOGGER_PATH", raising=False)
    trainer = _make_trainer_for_config(
        save_steps=5, save_final_model=True, output_dir=str(tmp_path)
    )

    with patch.object(verl_grpo_trainer, "VerlTracking", _TrackingWithFileBackend):
        config = trainer._create_config()

    assert "file" in config.trainer.logger
    assert os.environ["VERL_FILE_LOGGER_PATH"] == str(tmp_path / VERL_METRICS_FILENAME)


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_file_logger_respects_preset_path(monkeypatch, tmp_path):
    """A caller-provided VERL_FILE_LOGGER_PATH wins over the default."""
    monkeypatch.setenv("VERL_FILE_LOGGER_PATH", "/elsewhere/metrics.jsonl")
    trainer = _make_trainer_for_config(
        save_steps=5, save_final_model=True, output_dir=str(tmp_path)
    )

    with patch.object(verl_grpo_trainer, "VerlTracking", _TrackingWithFileBackend):
        config = trainer._create_config()

    assert "file" in config.trainer.logger
    assert os.environ["VERL_FILE_LOGGER_PATH"] == "/elsewhere/metrics.jsonl"


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_file_logger_skipped_when_verl_lacks_backend(monkeypatch, tmp_path):
    """Older verl without the ``file`` backend keeps the plain logger list."""
    monkeypatch.delenv("VERL_FILE_LOGGER_PATH", raising=False)
    trainer = _make_trainer_for_config(
        save_steps=5, save_final_model=True, output_dir=str(tmp_path)
    )

    with patch.object(verl_grpo_trainer, "VerlTracking", _TrackingWithoutFileBackend):
        config = trainer._create_config()

    assert "file" not in config.trainer.logger
    assert "VERL_FILE_LOGGER_PATH" not in os.environ


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
@pytest.mark.parametrize(
    "save_steps,save_final_model,expect_checkpoint",
    [
        # `save_steps: -1` is what configs/examples/grpo_verl_countdown ships.
        # verl only writes a checkpoint when save_freq > 0, so without the
        # override the run would train fine and export nothing.
        (-1, True, True),
        (0, True, True),
        # An explicit cadence is left alone.
        (5, True, True),
        # Nothing will be exported, so no checkpoint needs forcing.
        (-1, False, False),
    ],
)
def test_save_freq_guarantees_a_checkpoint_to_export(
    save_steps, save_final_model, expect_checkpoint
):
    """save_final_model requires a verl checkpoint to merge into HF format."""
    verl_config = _make_trainer_for_config(
        save_steps, save_final_model
    )._create_config()

    # verl saves when `save_freq > 0 and (is_last_step or step % save_freq == 0)`,
    # so any positive value guarantees the final step is checkpointed.
    if expect_checkpoint:
        assert verl_config.trainer.save_freq > 0
    else:
        assert verl_config.trainer.save_freq <= 0

    if save_steps > 0:
        # An explicit cadence must not be silently overridden.
        assert verl_config.trainer.save_freq == save_steps
    elif save_final_model:
        # Forced value must be large enough that only the last step matches,
        # otherwise we would checkpoint every step.
        assert verl_config.trainer.save_freq > verl_config.trainer.total_training_steps


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_verl_train_saves_final_model():
    """The verl path must reach save_model(); it returns before the shared one."""
    from oumi.train import _verl_train

    trainer = MagicMock()
    config = MagicMock()
    config.training.save_final_model = True

    import ray  # pyright: ignore[reportMissingImports]

    # Run the remote function inline so call order is observable.
    with (
        patch.object(ray, "is_initialized", return_value=True),
        patch.object(
            ray, "remote", lambda fn: type("_F", (), {"remote": staticmethod(fn)})
        ),
        patch.object(ray, "get", lambda x: x),
    ):
        _verl_train(lambda: trainer, config)

    trainer.train.assert_called_once()
    trainer.save_model.assert_called_once_with(config=config)
    assert trainer.method_calls.index(call.train()) < trainer.method_calls.index(
        call.save_model(config=config)
    )


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_verl_train_respects_save_final_model_false():
    """save_final_model=False must not export."""
    from oumi.train import _verl_train

    trainer = MagicMock()
    config = MagicMock()
    config.training.save_final_model = False

    import ray  # pyright: ignore[reportMissingImports]

    with (
        patch.object(ray, "is_initialized", return_value=True),
        patch.object(
            ray, "remote", lambda fn: type("_F", (), {"remote": staticmethod(fn)})
        ),
        patch.object(ray, "get", lambda x: x),
    ):
        _verl_train(lambda: trainer, config)

    trainer.train.assert_called_once()
    trainer.save_model.assert_not_called()


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
@pytest.mark.parametrize("save_steps", [-1, 0, 100, 500])
@pytest.mark.parametrize("save_final_model", [True, False])
def test_save_epoch_is_effectively_dead_on_verl(save_steps, save_final_model):
    """BUG: `save_epoch=True` collapses every cadence to final-checkpoint-only.

    `_create_config` only copies `save_steps` into verl's `save_freq` when
    `save_epoch` is False, so turning `save_epoch` on leaves `save_freq` at
    verl's `-1` default. The `save_final_model` guard then rewrites that to
    `_SAVE_FINAL_STEP_ONLY_FREQ`, which is deliberately too large for
    `step % save_freq` to ever match. Two things go wrong:

    1. No per-epoch checkpoint is written -- exactly what `save_epoch` asked for.
    2. An explicit `save_steps` is silently dropped, inverting the precedence
       documented on `TrainingParams.save_epoch` ("If both `save_steps` and
       `save_epoch` are set, then `save_steps` takes precedence").
    """
    verl_config = _make_trainer_for_config(
        save_steps, save_final_model=save_final_model, save_epoch=True
    )._create_config()

    # An explicitly requested cadence never reaches verl. (`save_steps <= 0` is
    # not asserted here: it coincides with the `-1` default verl already has.)
    if save_steps > 0:
        assert verl_config.trainer.save_freq != save_steps

    if save_final_model:
        # Too large for `global_step % save_freq` to ever match: final step only.
        assert verl_config.trainer.save_freq > verl_config.trainer.total_training_steps
    else:
        # Fails verl's `save_freq > 0` check: no checkpoint at all.
        assert verl_config.trainer.save_freq <= 0


@pytest.mark.skipif(verl_import_failed, reason="verl not available")
def test_verl_checkpoint_and_export_paths(tmp_path):
    """Documents the on-disk layout verl checkpoints into.

        <output_dir>/                          <- `_final_output_dir`, HF export target
        └── verl_output/                   <- `_temp_output_dir` == verl's
            │                                 `trainer.default_local_dir`
            ├── global_step_5/
            │   └── actor/                 <- FSDP shards; merge source
            │       └── huggingface/       <- config/tokenizer, i.e.
            │                                 `hf_model_config_path`
            └── global_step_10/
                └── actor/
                    └── huggingface/

    `_export_hf_model` picks the `global_step_N` with the largest N and merges
    it up into `<output_dir>` itself, so the exported HF model sits alongside
    the raw verl checkpoints rather than inside them.
    """
    trainer = _make_trainer_for_config(
        save_steps=5, save_final_model=True, output_dir=str(tmp_path)
    )

    # verl is pointed at the nested directory, never at the export directory.
    verl_config = trainer._create_config()
    assert verl_config.trainer.default_local_dir == str(tmp_path / "verl_output")

    for step in (5, 10):
        (tmp_path / "verl_output" / f"global_step_{step}" / "actor").mkdir(parents=True)
    # A bare checkpoint with no `actor/` payload must be ignored, not crash the
    # export by looking like the newest step.
    (tmp_path / "verl_output" / "global_step_20").mkdir()

    with patch(
        "oumi.core.trainers.verl_grpo_trainer.FSDPModelMerger"
    ) as mock_merger_cls:
        assert trainer._export_hf_model() is True

    merger_config = mock_merger_cls.call_args.args[0]
    latest = tmp_path / "verl_output" / "global_step_10"
    assert merger_config.local_dir == str(latest / "actor")
    assert merger_config.hf_model_config_path == str(latest / "actor" / "huggingface")
    assert merger_config.target_dir == str(tmp_path)
    mock_merger_cls.return_value.merge_and_save.assert_called_once()
