# Copyright 2025 - Oumi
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

"""Volcano Engine Reinforcement Learning (verl) GRPO Trainer."""

import copy
import functools
import importlib.metadata
import inspect
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from pprint import pformat
from typing import Any, cast

from datasets import Dataset
from omegaconf import DictConfig, OmegaConf

from oumi.core.constants import VERL_METRICS_FILENAME
from oumi.core.types.conversation import Conversation
from oumi.core.types.conversation import Role as ConversationRole
from oumi.core.types.tool_call import ToolDefinition
from oumi.utils.conversation_utils import create_list_of_message_json_dicts
from oumi.utils.grpo_utils import (
    extract_prompt_images_completion_from_conversation,
)

try:
    import ray  # pyright: ignore[reportMissingImports]
    import verl  # pyright: ignore[reportMissingImports]
    from verl.trainer.ppo.ray_trainer import (  # pyright: ignore[reportMissingImports]
        RayPPOTrainer,
        ResourcePoolManager,
        Role,
    )
    from verl.workers.fsdp_workers import (  # pyright: ignore[reportMissingImports]
        ActorRolloutRefWorker,
        AsyncActorRolloutRefWorker,
        CriticWorker,
    )
    from verl.workers.reward_manager import (  # pyright: ignore[reportMissingImports]
        NaiveRewardManager,
    )
except ModuleNotFoundError:
    verl = None
    ray = None

try:
    from verl.utils.tracking import (  # pyright: ignore[reportMissingImports]
        Tracking as VerlTracking,
    )
except ModuleNotFoundError:
    VerlTracking = None

from oumi.core.configs import DatasetSplitParams, TrainingConfig, TrainingParams
from oumi.core.processors.base_processor import BaseProcessor
from oumi.core.tokenizers import BaseTokenizer
from oumi.core.trainers.base_trainer import BaseTrainer
from oumi.core.trainers.verl_grpo_rewards import combined_reward
from oumi.utils.logging import logger
from oumi.utils.packaging import is_verl_v0_7_or_later
from oumi.utils.peft_utils import get_lora_rank
from oumi.utils.verl_utils.grpo_metrics import (
    DEFAULT_REWARD_GROUP_LOW_STD_THRESHOLD,
    REWARD_GROUP_LOW_STD_CONFIG_KEY,
    install_verl_grpo_reward_group_metrics_patch,
)
from oumi.utils.verl_utils.model_merger import FSDPModelMerger, ModelMergerConfig

# Every step's metrics are mirrored to this file under the output dir so callers
# can read reward curves.
_VERL_FILE_LOGGER_BACKEND = "file"
_VERL_FILE_LOGGER_PATH_ENV = "VERL_FILE_LOGGER_PATH"

# Dataset processing function type. This function takes the following arguments:
# 1. a dataset sample.
# 2. index of the sample.
# 3. data source name
# 4. split name (train, validation, etc.)
# Returns an example converted to verl format.
_DatasetProcessFn = Callable[[dict, int, str, str], dict]

# verl's reward callback receives extra_info but not the structured prompt column.
_PROMPT_JSON_EXTRA_INFO_KEY = "prompt_json"

# A row's tool schemas, JSON-encoded. verl forwards every non-tensor column to the
# agent loop's `run()`, while `extra_info` is the only payload that reaches the
# reward function, so the schemas ride in both under this key.
_TOOLS_JSON_KEY = "tools_json"

# The agent loop that renders those schemas, and the file registering it with
# verl. The name must match the `name:` in that file; a unit test asserts it.
_AGENT_LOOP_CONFIG_FILENAME = "verl_agent_loop_config.yaml"
_OUMI_SINGLE_TURN_AGENT_NAME = "oumi_single_turn_agent"

# Passes verl's `save_freq > 0` check (which enables its last-step save) while
# being too large for `step % save_freq` to ever match: final checkpoint only.
_SAVE_FINAL_STEP_ONLY_FREQ = 10**9


def _verl_supports_file_logger() -> bool:
    """Whether the installed verl has the ``file`` tracking backend (>=0.6)."""
    if VerlTracking is None:
        return False
    return _VERL_FILE_LOGGER_BACKEND in getattr(VerlTracking, "supported_backend", ())


@dataclass(frozen=True)
class _CustomRewardFunctionConfig:
    """What verl's ``reward.custom_reward_function`` block points at."""

    path: str
    name: str
    reward_kwargs: dict[str, Any] | None = None


def _importable_location(reward_fn: Callable) -> tuple[str, str]:
    """The ``pkg://`` module path and attribute name verl imports a function by."""
    fn_module = inspect.getmodule(reward_fn)
    if fn_module is None or fn_module.__name__ is None:
        raise ValueError(
            "Could not determine module for reward function "
            f"{reward_fn!r}. verl >=0.7 requires reward functions "
            "to be defined in importable modules."
        )
    return f"pkg://{fn_module.__name__}", reward_fn.__name__


def _combined_reward_kwargs(training_params: TrainingParams) -> dict[str, Any]:
    """The kwargs ``combined_reward`` needs to rebuild the reward list on a worker."""
    names = [name for name in (training_params.reward_functions or []) if name]
    reward_kwargs: dict[str, Any] = {"reward_function_names": names}
    if training_params.reward_weights is not None:
        reward_kwargs["reward_weights"] = [
            float(weight) for weight in training_params.reward_weights
        ]
    if training_params.reward_function_kwargs:
        reward_kwargs["reward_function_kwargs"] = {
            name: dict(kwargs)
            for name, kwargs in training_params.reward_function_kwargs.items()
            if name in names
        }
    return reward_kwargs


def _single_reward_kwargs(training_params: TrainingParams) -> dict[str, Any] | None:
    """The configured kwargs of the run's only reward function, if it has any."""
    names = [name for name in (training_params.reward_functions or []) if name]
    if len(names) != 1:
        return None
    kwargs = (training_params.reward_function_kwargs or {}).get(names[0])
    return dict(kwargs) if kwargs else None


def _custom_reward_function_config(
    reward_funcs: list[Callable], training_params: TrainingParams
) -> _CustomRewardFunctionConfig | None:
    """Where verl >=0.7 should load the run's reward function from.

    One reward function is referenced directly. verl imports it by module and
    name, bypassing the wrapper that bound its configured kwargs, so those
    travel through ``reward_kwargs``. Several are combined by ``combined_reward``,
    the way TRL sums its ``reward_funcs``; their names, weights and kwargs travel
    through ``reward_kwargs``.
    """
    if len(reward_funcs) == 0:
        return None
    if len(reward_funcs) == 1:
        path, name = _importable_location(reward_funcs[0])
        return _CustomRewardFunctionConfig(
            path=path, name=name, reward_kwargs=_single_reward_kwargs(training_params)
        )
    path, name = _importable_location(combined_reward)
    return _CustomRewardFunctionConfig(
        path=path, name=name, reward_kwargs=_combined_reward_kwargs(training_params)
    )


def _compute_score_function(
    reward_funcs: list[Callable], training_params: TrainingParams
) -> Callable | None:
    """The scorer handed to verl <0.7's reward manager: one function or the sum."""
    if len(reward_funcs) == 0:
        return None
    if len(reward_funcs) == 1:
        return reward_funcs[0]
    return functools.partial(
        combined_reward, **_combined_reward_kwargs(training_params)
    )


def _preserve_verl_lora_base_weights(rollout: Any, model_config: Any) -> None:
    """Match VERL's vLLM server sleep level for a separately loaded LoRA.

    VERL 0.7.1's server sleeps at level 1 for unmerged LoRA, but its client
    advertises level 2 with recent vLLM. That makes FSDP resend the unchanged
    base model before every adapter update.
    """
    lora_as_adapter = (
        model_config.lora_rank > 0 or model_config.lora.get("rank", 0) > 0
    ) and not model_config.lora.get("merge", False)
    if lora_as_adapter:
        rollout.sleep_level = 1


if verl is not None:

    class _OumiAsyncActorRolloutRefWorker(AsyncActorRolloutRefWorker):
        """Correct the actor-side sleep level after VERL builds its rollout."""

        def _build_rollout(self, trust_remote_code=False):
            super()._build_rollout(trust_remote_code=trust_remote_code)
            if self.config.rollout.name == "vllm":
                _preserve_verl_lora_base_weights(self.rollout, self.model_config)


class VerlGrpoTrainer(BaseTrainer):
    """verl GRPO Trainer.

    This class wraps verl's RayPPOTrainer. This class' name is misleading as it supports
    other RL algorithms as well, including GRPO, which we use here.

    For documentation on the underlying verl RayPPOTrainer, see
    https://verl.readthedocs.io/en/latest/examples/config.html.
    """

    def __init__(
        self,
        processing_class: BaseTokenizer | None,
        config: TrainingConfig,
        reward_funcs: list[Callable],
        train_dataset: Dataset,
        eval_dataset: Dataset,
        processor: BaseProcessor | None = None,
        cache_dir: str | Path | None = None,
        **kwargs,
    ):
        """Initializes the verl trainer.

        Args:
            processing_class: The tokenizer for the model.
            config: Training config.
            reward_funcs: List of reward functions to use.
            train_dataset: Training dataset.
            eval_dataset: Validation dataset. This is required by verl.
            processor: Optional processor for the dataset. Required for VLM-s.
            cache_dir: Directory to cache verl Parquet datasets.
            **kwargs: Additional keyword arguments.
        """
        if verl is None:
            raise RuntimeError(
                "verl is not installed. "
                "Please install it with 'pip install `oumi[gpu]`'."
            )
        logger.warning(
            "VerlGrpoTrainer is experimental, and the interface is subject to change."
        )
        self._processing_class = processing_class
        self._oumi_config = copy.deepcopy(config)
        self._final_output_dir: Path | None = (
            Path(self._oumi_config.training.output_dir).absolute().resolve()
            if self._oumi_config.training.output_dir
            else None
        )
        self._temp_output_dir: Path | None = (
            self._final_output_dir / "verl_output" if self._final_output_dir else None
        )

        if not self._final_output_dir and config.training.save_final_model:
            raise ValueError(
                "Output directory must be specified when saving final model is enabled."
            )

        self._reward_funcs = reward_funcs

        if cache_dir:
            self._cache_dir = Path(cache_dir)
        elif self._final_output_dir:
            # Keep dataset files private to this run: a shared default location
            # lets concurrent verl runs overwrite each other's Parquet files.
            self._cache_dir = self._final_output_dir / "verl_datasets"
        else:
            self._cache_dir = Path.home() / ".cache" / "oumi" / "verl_datasets"
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._train_dataset = train_dataset
        self._eval_dataset = eval_dataset
        # verl trainer uses private methods and properties of `transformers`
        # processor, so we need to pass the raw processor here.
        self._processor = processor.raw_processor if processor is not None else None
        # Detect what dataset post-processing function to use (if any).
        process_fn = self._detect_dataset_process_fn()
        # Generate files and set self._train_filepath and self._val_filepath.
        self._create_dataset_files(process_fn)
        self._setup_verl_trainer()

    def _detect_dataset_process_fn(
        self,
    ) -> _DatasetProcessFn | None:
        """Returns a post-processing function to convert data to verl format.

        Examines dataset samples to determine what post-processing function to use.

        Returns:
            A post-processing function to convert data to verl format.
            If no post-processing is needed, returns `None`.
        """
        first_train_sample = next(iter(self._train_dataset))
        first_eval_sample = next(iter(self._eval_dataset))

        if not isinstance(first_train_sample, dict):
            raise ValueError(
                "Element type of training dataset must be a dictionary. "
                f"Got {type(first_train_sample)} instead."
            )
        if not isinstance(first_eval_sample, dict):
            raise ValueError(
                "Element type of validation dataset must be a dictionary. "
                f"Got {type(first_eval_sample)} instead."
            )

        # Detect datasets containing Conversation-s.
        if "conversation_json" in first_train_sample:
            if "conversation_json" not in first_eval_sample:
                raise ValueError(
                    "Training and validation datasets must both have the same key: "
                    "'conversation_json'."
                )
            try:
                # Check if the conversation_json is valid.
                _ = Conversation.from_json(first_train_sample["conversation_json"])
                _ = Conversation.from_json(first_eval_sample["conversation_json"])
            except Exception as e:
                raise ValueError(
                    "Invalid conversation_json in training or validation dataset."
                ) from e
            return VerlGrpoTrainer._create_verl_data_entry_from_conversation
        return None

    @staticmethod
    def _get_data_source_name(params: DatasetSplitParams) -> str:
        """Returns the verl data source name."""
        dataset_names = list({ds.dataset_name for ds in params.datasets})
        if len(dataset_names) != 1:
            if len(dataset_names) > 1:
                raise ValueError(
                    f"Multiple dataset names found: {dataset_names}. "
                    f"Please specify a single dataset name."
                )
            else:
                raise ValueError(
                    "No dataset names found. Please check the dataset split parameters."
                )
        return dataset_names[0]

    @staticmethod
    def _extract_prompt_images_answer_from_conversation(
        example: dict,
    ) -> tuple[list[dict], list, str]:
        """Finds prompt, answer, and optional images in a conversation.

        Supports both single-turn and multi-turn conversations. The prompt is
        returned in verl's chat format (a list of ``{"role", "content"}`` dicts)
        and the answer is the final assistant message's text (the ground truth).
        Prompt-only conversations use an empty ground truth for reward functions
        that score without a reference answer.

        Args:
            example: A dictionary containing the conversation JSON.

        Returns:
            A tuple containing the prompt messages, images, and answer.
            The list of images is empty for text-only conversations.

        Raises:
            ValueError: If the conversation contains images but is multi-turn.
                Images are only supported for single-turn conversations.
        """
        prompt_messages, images, answer = (
            extract_prompt_images_completion_from_conversation(
                example, allow_prompt_only=True
            )
        )

        if len(images) > 0:
            user_messages = [m for m in prompt_messages if m["role"] == "user"]
            if len(user_messages) != 1:
                raise ValueError(
                    "Images are only supported for single-turn conversations, "
                    f"but the prompt has {len(user_messages)} user messages "
                    "(multi-turn). Please use a text-only multi-turn conversation."
                )
            # TODO: Generalize. This only works for QwenVL 2.5, which is the only
            # VLM supported by verl as of 2025-05-15.
            content = user_messages[0]["content"]
            if not content.startswith("<image>"):
                user_messages[0]["content"] = "<image>" + content
        return (prompt_messages, images, answer)

    @staticmethod
    def _create_verl_data_entry_from_tool_agent_conversation(
        conversation: Conversation,
        ground_truth: str,
        tools_kwargs: dict[str, Any],
        ability: str,
        idx: int,
        data_source: str,
        split: str,
    ) -> dict:
        """Build a verl row from a structured tool-agent prompt."""
        if any(
            message.count_content_items().image_items
            for message in conversation.messages
        ):
            raise ValueError("Tool-agent conversations do not support images.")
        if not conversation.messages or conversation.messages[-1].role not in (
            ConversationRole.USER,
            ConversationRole.TOOL,
        ):
            raise ValueError(
                "Tool-agent conversation prompts must end with a user or tool message."
            )

        prompt_messages = create_list_of_message_json_dicts(
            conversation.messages,
            group_adjacent_same_role_turns=False,
        )
        return {
            "data_source": data_source,
            "prompt": prompt_messages,
            "images": [],
            "ability": ability,
            "agent_name": "tool_agent",
            # `datasets.map` derives one schema from every row it returns, so a
            # dataset mixing tool-agent and plain rows needs this key from both
            # builders. This path's tools come from verl's run-level config.
            _TOOLS_JSON_KEY: None,
            "reward_model": {"style": "rule", "ground_truth": ground_truth},
            "extra_info": {
                "split": split,
                "index": idx,
                _PROMPT_JSON_EXTRA_INFO_KEY: json.dumps(prompt_messages),
                "need_tools_kwargs": True,
                "tools_kwargs": tools_kwargs,
            },
        }

    @staticmethod
    def _tools_json_from_conversation_dict(conversation_dict: dict) -> str | None:
        """Serializes a conversation's tool schemas for the verl row.

        JSON rather than a nested column: ``datasets.map`` infers one Arrow
        struct type per column, and tool ``parameters`` are arbitrary JSON
        Schema, so a nested column would either graft one row's parameters onto
        another or fail on a type conflict. ``prompt_json`` is encoded this way
        for the same reason.

        Args:
            conversation_dict: The row's deserialized ``conversation_json``.

        Returns:
            The tool schemas as a JSON array string, or ``None`` if there are none.

        Raises:
            pydantic.ValidationError: If a tool is not a valid tool definition.
        """
        raw_tools = conversation_dict.get("tools")
        if not raw_tools:
            return None
        serialized = []
        for raw_tool in raw_tools:
            tool = ToolDefinition.model_validate(raw_tool)
            # `exclude_unset` keeps the caller's JSON Schema byte-for-byte;
            # `exclude_none` would strip its explicit nulls, such as a
            # parameter declaring `"default": null`.
            dumped = tool.model_dump(mode="json", exclude_unset=True)
            dumped.setdefault("type", tool.type.value)
            serialized.append(dumped)
        return json.dumps(serialized)

    @staticmethod
    def _create_verl_data_entry_from_conversation(
        example: dict, idx: int, data_source: str, split: str
    ) -> dict:
        # Peek at metadata off the raw JSON so only the branch that needs a
        # `Conversation` pays for building one.
        raw_conversation = example["conversation_json"]
        conversation_dict = json.loads(raw_conversation)
        metadata = conversation_dict.get("metadata") or {}
        if metadata.get("agent_name") == "tool_agent":
            conversation = Conversation.from_json(raw_conversation)
            ground_truth = metadata.get("ground_truth")
            if not isinstance(ground_truth, str) or not ground_truth:
                raise ValueError(
                    "Tool-agent conversation metadata must include a non-empty "
                    "string 'ground_truth'."
                )
            tools_kwargs = metadata.get("tools_kwargs")
            tools_kwargs_error = (
                "Tool-agent conversation metadata 'tools_kwargs' must be a "
                "mapping of tool names to dictionaries."
            )
            if not isinstance(tools_kwargs, dict):
                raise ValueError(
                    f"{tools_kwargs_error} Got {type(tools_kwargs).__name__}."
                )
            for tool_name, tool_kwargs in tools_kwargs.items():
                if not isinstance(tool_name, str) or not isinstance(tool_kwargs, dict):
                    raise ValueError(
                        f"{tools_kwargs_error} Got {tool_name!r}: "
                        f"{type(tool_kwargs).__name__}."
                    )
            ability = metadata.get("ability", "tool_agent")
            if not isinstance(ability, str):
                raise ValueError(
                    "Tool-agent conversation metadata 'ability' must be a string."
                )
            return VerlGrpoTrainer._create_verl_data_entry_from_tool_agent_conversation(
                conversation,
                ground_truth,
                tools_kwargs,
                ability,
                idx,
                data_source,
                split,
            )
        prompt_messages, images, answer = (
            VerlGrpoTrainer._extract_prompt_images_answer_from_conversation(example)
        )
        tools_json = VerlGrpoTrainer._tools_json_from_conversation_dict(
            conversation_dict
        )
        data = {
            "data_source": data_source,
            "prompt": prompt_messages,
            "images": images,
            "ability": "math",
            _TOOLS_JSON_KEY: tools_json,
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {
                "split": split,
                "index": idx,
                "answer": answer,
                _PROMPT_JSON_EXTRA_INFO_KEY: json.dumps(prompt_messages),
                _TOOLS_JSON_KEY: tools_json,
                "metadata": json.dumps(metadata),
            },
        }
        return data

    def _filter_prompts_overlong_with_tools(
        self, dataset: Dataset, split: str
    ) -> Dataset:
        """Drops rows whose prompt only fits before its tool schemas are rendered.

        verl's own overlong-prompt filter measures with the run-level schemas
        from ``tool_config_path``, never a row's own, so a row carrying tools can
        pass it and still exceed ``prompt_length`` once the template renders its
        tool block. Rollouts are padded to ``prompt_length`` without truncation,
        making that overflow a shape error mid-training rather than a dropped row.

        Args:
            dataset: The verl-format dataset, after conversion.
            split: Split name, for logging.

        Returns:
            The dataset without the rows that overflow once tools are rendered.

        Raises:
            ValueError: If every row overflows, which leaves nothing to train on.
        """
        max_prompt_length = self._oumi_config.training.grpo.max_prompt_length
        if max_prompt_length is None:
            logger.warning(
                f"Not length-checking the '{split}' split against its rendered "
                "tool schemas because grpo.max_prompt_length is unset; a row whose "
                "tool block pushes it past verl's prompt_length will fail the run."
            )
            return dataset

        tokenizer = self._processing_class
        if tokenizer is None:
            logger.warning(
                f"Not length-checking the '{split}' split against its rendered "
                "tool schemas because the trainer has no tokenizer."
            )
            return dataset

        def prompt_fits(example: dict) -> bool:
            tools_json = example.get(_TOOLS_JSON_KEY)
            if not tools_json:
                # verl's own filter already measures a tool-less prompt correctly.
                return True
            tokenized = cast(
                dict[str, list[int]],
                tokenizer.apply_chat_template(
                    example["prompt"],
                    tools=json.loads(tools_json),
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                ),
            )
            return len(tokenized["input_ids"]) <= max_prompt_length

        filtered = dataset.filter(prompt_fits)
        num_dropped = len(dataset) - len(filtered)
        if num_dropped > 0:
            logger.warning(
                f"Dropped {num_dropped} of {len(dataset)} '{split}' rows whose "
                f"prompt exceeds max_prompt_length={max_prompt_length} once their "
                "tool definitions are rendered."
            )
        if len(filtered) == 0:
            raise ValueError(
                f"Every '{split}' row exceeds max_prompt_length="
                f"{max_prompt_length} once its tool definitions are rendered. "
                "Raise grpo.max_prompt_length or shorten the tool schemas."
            )
        return filtered

    def _create_dataset_files(
        self, process_fn: _DatasetProcessFn | None = None
    ) -> None:
        """Creates dataset files for verl in Parquet format.

        The Parquet files are saved to the output directory.

        Args:
            process_fn: Optional function to convert the dataset samples to verl format.
        """
        train_file = self._cache_dir / "train.parquet"
        train_dataset = self._train_dataset

        # Limit the max number of sub-processes to 8 to avoid overloading the system
        # with too many processes.
        # TODO: Make this configurable.
        num_proc = min(8, os.cpu_count() or 1)

        if process_fn is not None:
            train_data_source = self._get_data_source_name(self._oumi_config.data.train)
            train_dataset = train_dataset.map(
                function=lambda example, idx: process_fn(
                    example,
                    idx,
                    train_data_source,
                    "train",
                ),
                with_indices=True,
                num_proc=num_proc,
            )
            train_dataset = self._filter_prompts_overlong_with_tools(
                train_dataset, "train"
            )

        train_dataset.to_parquet(train_file)
        self._train_filepath = str(train_file)

        val_file = self._cache_dir / "val.parquet"
        eval_dataset = self._eval_dataset
        if process_fn is not None:
            validation_data_source = self._get_data_source_name(
                self._oumi_config.data.validation
            )
            eval_dataset = eval_dataset.map(
                function=lambda example, idx: process_fn(
                    example,
                    idx,
                    validation_data_source,
                    "validation",
                ),
                with_indices=True,
                num_proc=num_proc,
            )
            eval_dataset = self._filter_prompts_overlong_with_tools(
                eval_dataset, "validation"
            )
        eval_dataset.to_parquet(val_file)
        self._val_filepath = str(val_file)

    def _create_config(self) -> DictConfig:
        """Creates a verl config."""
        model_params = self._oumi_config.model
        model_name = model_params.model_name

        # 1. Read verl default dict config from the installed verl package.
        # This ensures the config always matches the installed verl version.
        verl_config_path = (
            Path(verl.__file__).parent  # pyright: ignore[reportArgumentType, reportOptionalMemberAccess]
            / "trainer"
            / "config"
            / "_generated_ppo_trainer.yaml"
        )
        if verl_config_path.exists():
            config = OmegaConf.load(verl_config_path)
        else:
            # Fallback to bundled config for older verl versions.
            yaml_path = Path(__file__).parent / "verl_trainer_config.yaml"
            config = OmegaConf.load(yaml_path)
        config = cast(DictConfig, config)

        # 2. Set config values, ex. from Oumi config values
        config.algorithm.adv_estimator = "grpo"
        config.data.train_files = self._train_filepath
        config.data.val_files = self._val_filepath

        grpo_params = self._oumi_config.training.grpo
        training_params = self._oumi_config.training

        if grpo_params.num_generations is not None:
            config.actor_rollout_ref.rollout.n = grpo_params.num_generations
        if grpo_params.max_prompt_length is not None:
            config.data.max_prompt_length = grpo_params.max_prompt_length
        if grpo_params.max_completion_length is not None:
            config.data.max_response_length = grpo_params.max_completion_length
        config.actor_rollout_ref.model.path = model_name
        config.actor_rollout_ref.actor.optim.lr = training_params.learning_rate
        config.actor_rollout_ref.model.enable_gradient_checkpointing = (
            training_params.enable_gradient_checkpointing
        )
        if grpo_params.use_vllm:
            config.actor_rollout_ref.rollout.name = "vllm"
        else:
            config.actor_rollout_ref.rollout.name = "hf"
        config.actor_rollout_ref.rollout.temperature = grpo_params.temperature
        config.actor_rollout_ref.rollout.gpu_memory_utilization = (
            grpo_params.vllm_gpu_memory_utilization
        )

        # Route rollouts through the agent loop that renders each row's tool
        # schemas (see `verl_agent_loops`). Set before user overrides so a run
        # can still name an agent loop of its own. Gated on 0.7 because earlier
        # verl defaults `rollout.mode` to "sync" and only builds the agent loop
        # when it is "async", so a loop registered there would never run.
        if is_verl_v0_7_or_later():
            agent_config = config.actor_rollout_ref.rollout.agent
            if agent_config.get("agent_loop_config_path"):
                logger.info(
                    "Keeping the configured agent_loop_config_path; a row's tool "
                    "definitions will only be rendered if that agent loop does so."
                )
            else:
                agent_config.agent_loop_config_path = str(
                    Path(__file__).parent / _AGENT_LOOP_CONFIG_FILENAME
                )
                agent_config.default_agent_loop = _OUMI_SINGLE_TURN_AGENT_NAME

        # Normally, training steps is determined by the number of epochs.
        # If max_steps is set, it will override this.
        config.trainer.total_epochs = training_params.num_train_epochs
        if training_params.max_steps != -1:
            config.trainer.total_training_steps = training_params.max_steps

        if training_params.eval_strategy == "steps":
            config.trainer.test_freq = training_params.eval_steps
        if not training_params.save_epoch:
            config.trainer.save_freq = training_params.save_steps

        # The HF export merges a verl checkpoint, and verl only writes one when
        # save_freq > 0. Without this, `save_steps: -1` + save_final_model trains
        # fine and exports nothing.
        if training_params.save_final_model and config.trainer.save_freq <= 0:
            config.trainer.save_freq = _SAVE_FINAL_STEP_ONLY_FREQ
            logger.info(
                f"save_steps={training_params.save_steps} would write no checkpoint "
                "to export from; checkpointing the final step instead."
            )

        # Specific checkpoint to resume from takes precedence over starting
        # from last checkpoint.
        if training_params.resume_from_checkpoint:
            config.trainer.resume_mode = "resume_path"
            config.trainer.resume_from_path = training_params.resume_from_checkpoint
        elif training_params.try_resume_from_last_checkpoint:
            config.trainer.resume_mode = "auto"

        config.trainer.logger = []
        if training_params.logging_strategy != "no":
            config.trainer.logger.append("console")
        if training_params.enable_wandb:
            config.trainer.logger.append("wandb")
        if self._final_output_dir is not None and _verl_supports_file_logger():
            os.environ.setdefault(
                _VERL_FILE_LOGGER_PATH_ENV,
                str(self._final_output_dir / VERL_METRICS_FILENAME),
            )
            config.trainer.logger.append(_VERL_FILE_LOGGER_BACKEND)
        config.trainer.project_name = os.environ.get("WANDB_PROJECT", "oumi_verl")
        config.trainer.experiment_name = training_params.run_name
        config.trainer.default_local_dir = str(self._temp_output_dir or "")

        # 3. Wire reward functions into verl config.
        if is_verl_v0_7_or_later():
            # verl >=0.7 discovers reward functions via config rather than
            # accepting them as constructor args. Point the config at a module
            # function that verl's `load_extern_object` can import.
            reward_config = _custom_reward_function_config(
                self._reward_funcs, training_params
            )
            if reward_config is not None:
                config.reward.custom_reward_function.path = reward_config.path
                config.reward.custom_reward_function.name = reward_config.name
                if reward_config.reward_kwargs is not None:
                    config.reward.custom_reward_function.reward_kwargs = (
                        OmegaConf.create(reward_config.reward_kwargs)
                    )

        # 4. Apply user overrides
        overrides_config = OmegaConf.create(training_params.verl_config_overrides)
        config = cast(DictConfig, OmegaConf.merge(config, overrides_config))

        # Pass the saved adapter to verl. lora_rank needs to be explicitly set for
        # vLLM rollout.
        if model_params.adapter_model:
            if not model_params.adapter_trainable:
                raise ValueError(
                    "VERL_GRPO trains the adapter at model.adapter_model; set "
                    "model.adapter_trainable: true to continue it."
                )
            config.actor_rollout_ref.model.lora_adapter_path = (
                model_params.adapter_model
            )
            config.actor_rollout_ref.model.lora_rank = get_lora_rank(
                model_params.adapter_model
            )

        # 4. Finalize and validate config.

        # Resolves the value of all interpolation fields in the config.
        # ex. `prompt_length: ${data.max_prompt_length}`
        # https://omegaconf.readthedocs.io/en/2.3_branch/usage.html#omegaconf-resolve
        OmegaConf.resolve(config)

        if (
            config.actor_rollout_ref.actor.strategy == "fsdp"
            and config.actor_rollout_ref.actor.strategy != config.critic.strategy
        ):
            raise ValueError(
                "Actor and critic must use the same strategy when using FSDP."
            )
        return config

    def _setup_verl_trainer(self):
        """Sets up verl's RayPPOTrainer."""
        if ray is None:
            raise RuntimeError(
                "ray is not installed. "
                "Please install it with 'pip install `oumi[gpu]`'."
            )
        self._verl_config = self._create_config()
        logger.info(f"verl config: {pformat(self._verl_config)}")

        if self._verl_config.algorithm.adv_estimator == "grpo":
            low_std_threshold = self._verl_config.algorithm.get(
                REWARD_GROUP_LOW_STD_CONFIG_KEY,
                DEFAULT_REWARD_GROUP_LOW_STD_THRESHOLD,
            )
            install_verl_grpo_reward_group_metrics_patch(
                low_std_threshold=low_std_threshold
            )

        tokenizer = self._processing_class

        # verl >=0.7 requires AsyncActorRolloutRefWorker for the checkpoint
        # engine's weight sync.
        _verl_v07 = is_verl_v0_7_or_later()
        if _verl_v07:
            _actor_worker_cls = AsyncActorRolloutRefWorker
            # Keep this downstream fix scoped to the VERL release it was verified on.
            if importlib.metadata.version("verl") == "0.7.1":
                _actor_worker_cls = _OumiAsyncActorRolloutRefWorker
        else:
            _actor_worker_cls = ActorRolloutRefWorker
        role_worker_mapping = {
            Role.ActorRollout: ray.remote(_actor_worker_cls),
            Role.Critic: ray.remote(CriticWorker),
            Role.RefPolicy: ray.remote(_actor_worker_cls),
        }

        # Create resource pool manager
        global_pool_id = "global_pool"
        resource_pool_spec = {
            global_pool_id: [self._verl_config.trainer.n_gpus_per_node]
            * self._verl_config.trainer.nnodes,
        }
        # Note: verl >=0.7 annotates mapping as dict[int, str], but at runtime
        # it looks up keys using Role enum members (not .value), so we always
        # use Role enum members as keys for both old and new versions.
        mapping: dict[Any, str] = {
            Role.ActorRollout: global_pool_id,
            Role.Critic: global_pool_id,
            Role.RefPolicy: global_pool_id,
        }

        resource_pool_manager = ResourcePoolManager(
            resource_pool_spec=resource_pool_spec,
            mapping=mapping,  # pyright: ignore[reportArgumentType]
        )

        # verl >=0.7 removed reward_fn/val_reward_fn from RayPPOTrainer
        trainer_kwargs: dict[str, Any] = dict(
            config=self._verl_config,
            tokenizer=tokenizer,
            processor=self._processor,
            role_worker_mapping=role_worker_mapping,
            resource_pool_manager=resource_pool_manager,
        )
        if not _verl_v07:
            compute_score = _compute_score_function(
                self._reward_funcs, self._oumi_config.training
            )
            trainer_kwargs["reward_fn"] = NaiveRewardManager(
                tokenizer=tokenizer, num_examine=0, compute_score=compute_score
            )
            trainer_kwargs["val_reward_fn"] = NaiveRewardManager(
                tokenizer=tokenizer, num_examine=1, compute_score=compute_score
            )

        self._verl_trainer = RayPPOTrainer(**trainer_kwargs)  # pyright: ignore[reportCallIssue]

    def train(self) -> None:
        """Trains the model using verl's RayPPOTrainer."""
        logger.info("Initializing verl trainer workers...")
        self._verl_trainer.init_workers()
        logger.info("Starting verl training...")
        self._verl_trainer.fit()

    # TODO: OPE-1192 - Implement saving model/trainer state. verl training should
    # already handle saving models, including the final checkpoint.

    def save_state(self) -> None:
        """Saves the training state."""
        pass

    def save_model(self, config: TrainingConfig, final: bool = True) -> None:
        """Saves the model.

        Args:
            config: The Oumi training config.
            final: Whether this is the final model being saved during training.
        """
        if final:
            self._export_hf_model()

    def _export_hf_model(self) -> bool:
        """Exports the tuned model to HF format.

        This method is called after training is complete.

        Returns:
            True if the model is exported successfully, False otherwise.
        """
        if not (self._final_output_dir and self._temp_output_dir):
            return False
        final_dir = Path(self._final_output_dir)
        temp_dir = Path(self._temp_output_dir)
        all_checkpoint_dirs: list[Path] = [
            f.absolute()
            for f in temp_dir.iterdir()
            if f.is_dir()
            and f.name.startswith("global_step_")
            and (f / "actor").exists()
            and (f / "actor").is_dir()
        ]

        # Find sub-directory named `global_step_NNN` with the largest NNN.
        latest_checkpoint_step = -1
        latest_checkpoint_dir: Path | None = None
        for d in all_checkpoint_dirs:
            step_str = str(d.name.removeprefix("global_step_"))
            try:
                step = int(step_str)
            except Exception as e:
                raise RuntimeError(f"Failed to extract step number from {d}") from e
            if step > latest_checkpoint_step:
                latest_checkpoint_dir = d
                latest_checkpoint_step = step

        if not latest_checkpoint_dir:
            logger.warning(f"No checkpoints found under {temp_dir}")
            return False

        logger.info(
            f"Merging and exporting model from '{latest_checkpoint_dir}' "
            f"to '{final_dir}' ..."
        )

        config = ModelMergerConfig(
            operation="merge",
            backend="fsdp",
            # TODO: Detect if tie-word-embedding is enabled, or add a config parameter.
            tie_word_embedding=False,
            local_dir=str(latest_checkpoint_dir / "actor"),
            hf_model_config_path=str(latest_checkpoint_dir / "actor" / "huggingface"),
            target_dir=str(final_dir),
        )
        merger = FSDPModelMerger(config)
        merger.merge_and_save()
        logger.info(f"Successfully exported model to '{final_dir}'!")
        return True

    def get_last_eval_metrics(self) -> dict[str, Any]:
        """TODO: This should be implemented in the future to enable verl grpo in the hyper parameters tuning loops."""  # noqa: E501
        raise NotImplementedError
