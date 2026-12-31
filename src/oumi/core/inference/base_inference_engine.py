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

import contextvars
import copy
import dataclasses
import hashlib
import json
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import jsonlines
import pydantic
from hdrh.histogram import HdrHistogram
from tqdm import tqdm

from oumi.core.configs import (
    GenerationParams,
    GuidedDecodingParams,
    InferenceConfig,
    ModelParams,
)
from oumi.core.inference.progress_reporter import ProgressFileReporter
from oumi.core.types.conversation import Conversation
from oumi.utils.logging import logger
from oumi.utils.math_utils import is_power_of_two

# Per-call, not per-engine: concurrent infer() calls must not share a scratch file.
_dataset_hash_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "oumi_inference_dataset_hash", default=None
)
_generation_params_json_var: contextvars.ContextVar[str | None] = (
    contextvars.ContextVar("oumi_inference_generation_params_json", default=None)
)


def _generation_params_to_json(generation_params: GenerationParams) -> str:
    """Returns the generation parameters as text, to include them in a hash."""

    def _convert(value: Any) -> Any:
        if isinstance(value, GuidedDecodingParams):
            return vars(value)
        # `guided_decoding.json` can be a Pydantic model class.
        if isinstance(value, type) and issubclass(value, pydantic.BaseModel):
            return value.model_json_schema()
        return str(value)

    return json.dumps(vars(generation_params), default=_convert)


@dataclass
class BatchResult:
    """Result of a partial batch retrieval, separating successes from failures."""

    successful: list[tuple[int, Conversation]]
    """List of (original_index, conversation) for successful requests."""

    failed_indices: list[int]
    """Indices of requests that failed."""

    error_messages: dict[int, str]
    """Mapping of failed index to error message."""

    @property
    def has_failures(self) -> bool:
        """Return True if any requests failed."""
        return len(self.failed_indices) > 0


class InferenceErrorType(str, Enum):
    """Failure category for an inference request."""

    API_STATUS = "api_status"
    """The API returned a non-success HTTP status code."""

    CONNECTION = "connection"
    """A network-level error prevented reaching the API."""

    RUNTIME = "runtime"
    """An error was raised while running inference."""

    CONFIG = "config"
    """The request failed due to invalid configuration."""

    PARSE_ERROR = "parse_error"
    """The API response could not be parsed into a conversation."""

    ENGINE_FAILURE = "engine_failure"
    """The inference engine itself failed."""

    REFUSAL = "refusal"
    """The model declined to answer the request."""

    UNKNOWN = "unknown"
    """Default and catch-all: the failure fits no other category."""


class ModelRefusalError(RuntimeError):
    """The model declined to answer; resending the request is unlikely to help."""


@dataclass(frozen=True)
class FailureDetail:
    """Details about a single failed inference request."""

    error_message: str
    """Human-readable description of the failure."""

    status_code: int | None = None
    """HTTP status code of the final failed attempt, if applicable."""

    is_retryable: bool = True
    """Whether resubmitting this request could plausibly succeed."""

    error_type: InferenceErrorType = InferenceErrorType.UNKNOWN
    """Failure category for this request."""


@dataclass
class InferenceResult:
    """Result of partial online inference, separating successes from failures."""

    successful: list[tuple[int, Conversation]]
    """List of (original_index, conversation) for successful requests."""

    failures: dict[int, FailureDetail]
    """Mapping of failed index to structured failure info."""

    @property
    def failed_indices(self) -> list[int]:
        """Sorted indices of requests that failed."""
        return sorted(self.failures)

    @property
    def error_messages(self) -> dict[int, str]:
        """Mapping of failed index to error message."""
        return {idx: detail.error_message for idx, detail in self.failures.items()}

    @property
    def has_failures(self) -> bool:
        """Return True if any requests failed."""
        return len(self.failures) > 0


@dataclass
class _PreparedInferenceRun:
    """Validated inputs shared by infer() and infer_partial()."""

    inference_config: InferenceConfig | None
    """The inference config, possibly updated with the engine's generation params."""

    conversations: list[Conversation]
    """All conversations to process, with conversation ids assigned."""

    completed_from_scratch: list[Conversation]
    """Conversations already completed in a previous run, loaded from scratch."""

    remaining: list[Conversation]
    """Conversations that still need inference."""


class BaseInferenceEngine(ABC):
    """Base class for running model inference."""

    _model_params: ModelParams
    """The model parameters."""

    _generation_params: GenerationParams
    """The generation parameters."""

    def __init__(
        self,
        model_params: ModelParams,
        *,
        generation_params: GenerationParams | None = None,
    ):
        """Initializes the inference engine.

        Args:
            model_params: The model parameters.
            generation_params: The generation parameters.
        """
        self._model_params = copy.deepcopy(model_params)
        if generation_params:
            self._check_unsupported_params(generation_params)
        else:
            generation_params = GenerationParams()
        self._generation_params = generation_params

        self._latency_histogram_online = HdrHistogram(1, 60 * 1000, 1)
        self._latency_histogram_from_file = HdrHistogram(20, 180 * 1000, 1)

    @property
    def _dataset_hash(self) -> str | None:
        """Dataset hash of the ``infer()`` call running in this execution context."""
        return _dataset_hash_var.get()

    @_dataset_hash.setter
    def _dataset_hash(self, value: str | None) -> None:
        _dataset_hash_var.set(value)

    def _prepare_inference_run(
        self,
        input: list[Conversation] | None = None,
        inference_config: InferenceConfig | None = None,
    ) -> _PreparedInferenceRun:
        """Validates inputs and prepares conversations for an inference run.

        Args:
            input: A list of conversations to run inference on. Optional.
            inference_config: Parameters for inference.

        Returns:
            _PreparedInferenceRun: The validated, prepared run inputs.
        """
        if input is not None and (
            inference_config and inference_config.input_path is not None
        ):
            raise ValueError(
                "Only one of input or inference_config.input_path should be provided."
            )

        # Ensure the inference config has up-to-date generation parameters.
        if inference_config:
            if inference_config.generation:
                self._check_unsupported_params(inference_config.generation)
            elif self._generation_params:
                inference_config = copy.deepcopy(inference_config)
                inference_config.generation = self._generation_params

                # Warn the user: They provided an inference config without generation
                # params, so what was the point of providing it in the first place?
                logger.warning(
                    "No generation parameters provided in the inference config. Using "
                    "the generation parameters that the engine was initialized with."
                )

        output_path = inference_config.output_path if inference_config else None

        # Load input conversations either from file or use provided input
        conversations_to_process: list[Conversation] = []
        if input is not None:
            conversations_to_process = input
        elif inference_config and inference_config.input_path is not None:
            conversations_to_process = self._read_conversations(
                inference_config.input_path,
            )
        else:
            raise ValueError(
                "One of input or inference_config.input_path must be provided."
            )

        unique_conversation_ids = set()
        for idx, conversation in enumerate(conversations_to_process):
            if conversation.conversation_id is not None:
                if conversation.conversation_id in unique_conversation_ids:
                    raise ValueError(
                        f"Conversation ID {conversation.conversation_id} is not unique."
                    )
                unique_conversation_ids.add(conversation.conversation_id)
                continue

            # Generate a deterministic conversation ID based on index if none exists
            messages = conversation.messages
            all_str_message_content = ",".join(
                [
                    message.content
                    for message in messages
                    if isinstance(message.content, str)
                ]
            )
            content_hash = hashlib.sha256(all_str_message_content.encode()).hexdigest()
            id_name = str(idx) + "_" + content_hash

            conversation.conversation_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_DNS,
                    id_name,
                )
            )
            unique_conversation_ids.add(conversation.conversation_id)

        # Calculate the hash of the dataset to use for referencing the inference
        # filename between runs, given the same model and generation parameters.
        dataset_hash = ""
        if len(conversations_to_process) > 0:
            row_hashes = [
                hashlib.sha256(c.to_json().encode()).hexdigest()
                for c in conversations_to_process
            ]
            dataset_hash = hashlib.sha256(",".join(row_hashes).encode()).hexdigest()
        if output_path is None:
            # The temp scratch path is derived from content alone, so concurrent
            # calls with identical conversations would share (and delete) one
            # file; resume across runs only applies when output_path is set.
            dataset_hash = f"{dataset_hash}_{uuid.uuid4().hex}"
        self._dataset_hash = dataset_hash

        # The scratch filepath also depends on the generation parameters. Use the ones
        # of this run: `inference_config` overrides those the engine was created with.
        _generation_params_json_var.set(
            _generation_params_to_json(
                inference_config.generation
                if inference_config
                else self._generation_params
            )
        )

        completed_conversations = self._load_from_scratch(output_path)

        # Filter out already completed conversations
        remaining_conversations = self._filter_incomplete_conversations(
            conversations_to_process, completed_conversations
        )

        if len(remaining_conversations) < len(conversations_to_process):
            logger.info(
                f"Found {len(completed_conversations)} completed conversations. "
                f"Processing remaining {len(remaining_conversations)} conversations."
            )

        return _PreparedInferenceRun(
            inference_config=inference_config,
            conversations=conversations_to_process,
            completed_from_scratch=completed_conversations,
            remaining=remaining_conversations,
        )

    def infer(
        self,
        input: list[Conversation] | None = None,
        inference_config: InferenceConfig | None = None,
    ) -> list[Conversation]:
        """Runs model inference.

        Args:
            input: A list of conversations to run inference on. Optional.
            inference_config: Parameters for inference.
                If not specified, a default config is inferred.

        Returns:
            List[Conversation]: Inference output.
        """
        prepared = self._prepare_inference_run(input, inference_config)
        inference_config = prepared.inference_config
        conversations_to_process = prepared.conversations
        remaining_conversations = prepared.remaining
        output_path = inference_config.output_path if inference_config else None

        # Run inference only on remaining conversations
        start_time = time.perf_counter()
        histogram = self._latency_histogram_online
        inference_results = self._infer_online(
            remaining_conversations, inference_config
        )
        histogram.record_value((time.perf_counter() - start_time) * 1e3)
        self._maybe_log_latency_histogram(histogram)

        if len(inference_results) == len(conversations_to_process):
            final_results = inference_results
        else:
            # Incomplete inference results were saved to scratch file.
            # Load all results from scratch to get all results.
            final_results = self._load_from_scratch(output_path)
            if len(final_results) != len(conversations_to_process):
                scratch_filepath = self._get_scratch_filepath(output_path)
                raise ValueError(
                    f"Number of final results ({len(final_results)}) does not match "
                    f"number of conversations to process "
                    f"({len(conversations_to_process)}). "
                    f"This typically occurs when the inference configuration has been "
                    f"changed after partial processing. Cached results are stored at: "
                    f"{scratch_filepath}. With the updated caching logic, this should "
                    f"automatically resolve in future runs."
                )

        self._cleanup_scratch_file(output_path)

        sorted_conversations = {
            conv.conversation_id: conv for conv in conversations_to_process
        }

        for conv in final_results:
            sorted_conversations[conv.conversation_id] = conv

        final_results = list(sorted_conversations.values())

        if inference_config and inference_config.output_path:
            self._save_conversations(final_results, inference_config.output_path)

        return final_results

    def infer_partial(
        self,
        input: list[Conversation] | None = None,
        inference_config: InferenceConfig | None = None,
        *,
        progress_path: str | None = None,
    ) -> InferenceResult:
        """Runs model inference, tolerating per-row failures.

        Unlike infer(), which raises if any conversation fails, this returns
        an InferenceResult pairing each successful conversation with its
        original input index and reporting per-row failures separately, so
        callers can keep successes and decide which failures to resubmit.

        Args:
            input: A list of conversations to run inference on. Optional.
            inference_config: Parameters for inference.
            progress_path: Path to a JSON file where progress counters are
                periodically written for external pollers. Takes precedence
                over inference_config.progress_path.

        Returns:
            InferenceResult: Successful conversations and per-row failures.
        """
        prepared = self._prepare_inference_run(input, inference_config)
        inference_config = prepared.inference_config
        output_path = inference_config.output_path if inference_config else None

        id_to_index = {
            conversation.conversation_id: idx
            for idx, conversation in enumerate(prepared.conversations)
        }

        # Seed successes with conversations completed in a previous run,
        # ignoring stale scratch entries that aren't part of this input.
        successful: list[tuple[int, Conversation]] = [
            (id_to_index[conversation.conversation_id], conversation)
            for conversation in prepared.completed_from_scratch
            if conversation.conversation_id in id_to_index
        ]

        if progress_path is None and inference_config:
            progress_path = inference_config.progress_path
        progress: ProgressFileReporter | None = None
        if progress_path:
            progress = ProgressFileReporter(
                progress_path, total=len(prepared.conversations)
            )
            progress.start(completed=len(successful))

        try:
            start_time = time.perf_counter()
            histogram = self._latency_histogram_online
            outcomes = self._infer_online_partial(
                prepared.remaining, inference_config, progress
            )
            histogram.record_value((time.perf_counter() - start_time) * 1e3)
            self._maybe_log_latency_histogram(histogram)
        finally:
            if progress:
                progress.finalize()

        if len(outcomes) != len(prepared.remaining):
            raise RuntimeError(
                f"_infer_online_partial returned {len(outcomes)} outcomes for "
                f"{len(prepared.remaining)} conversations."
            )

        failures: dict[int, FailureDetail] = {}
        for conversation, outcome in zip(prepared.remaining, outcomes):
            index = id_to_index[conversation.conversation_id]
            if isinstance(outcome, FailureDetail):
                failures[index] = outcome
            else:
                successful.append((index, outcome))

        result = InferenceResult(
            successful=sorted(successful, key=lambda pair: pair[0]),
            failures=failures,
        )

        # Keep the scratch file when there are failures so that re-invoking
        # with the same input and config resumes from completed conversations.
        if not result.has_failures:
            self._cleanup_scratch_file(output_path)

        if inference_config and inference_config.output_path:
            self._save_conversations(
                [conversation for _, conversation in result.successful],
                inference_config.output_path,
            )

        return result

    def _infer_online_partial(
        self,
        input: list[Conversation],
        inference_config: InferenceConfig | None = None,
        progress: ProgressFileReporter | None = None,
    ) -> list["Conversation | FailureDetail"]:
        """Runs online inference, capturing per-row failures.

        Returns a list aligned 1:1 with input: a Conversation for each row
        that succeeded, or a FailureDetail for each row that failed.

        Args:
            input: A list of conversations to run inference on.
            inference_config: Parameters for inference.
            progress: Optional progress reporter, ticked as rows complete.

        Returns:
            list[Conversation | FailureDetail]: Per-row outcomes, aligned
                with input.
        """
        if not input:
            return []
        output_path = inference_config.output_path if inference_config else None
        try:
            results = self._infer_online(input, inference_config)
        except Exception as e:
            completed_by_id = {
                conversation.conversation_id: conversation
                for conversation in self._load_from_scratch(output_path)
                if conversation.conversation_id is not None
            }
            failure = FailureDetail(
                error_message=str(e),
                status_code=getattr(e, "status_code", None),
                is_retryable=True,
                error_type=InferenceErrorType.ENGINE_FAILURE,
            )
            outcomes: list[Conversation | FailureDetail] = []
            num_completed = 0
            for conversation in input:
                conversation_id = conversation.conversation_id
                checkpointed = (
                    completed_by_id.get(conversation_id) if conversation_id else None
                )
                if checkpointed is not None:
                    outcomes.append(checkpointed)
                    num_completed += 1
                else:
                    outcomes.append(failure)
            if progress:
                if num_completed:
                    progress.record_completed(num_completed)
                progress.record_failed(len(input) - num_completed)
            return outcomes

        # Map results by conversation id to guard against engines returning
        # results in a different order than the input.
        results_by_id = {
            conversation.conversation_id: conversation
            for conversation in results
            if conversation.conversation_id is not None
        }
        missing = FailureDetail(
            error_message="Engine returned no result for this conversation.",
            is_retryable=True,
            error_type=InferenceErrorType.ENGINE_FAILURE,
        )
        outcomes = []
        num_completed = 0
        for conversation in input:
            conversation_id = conversation.conversation_id
            match = results_by_id.get(conversation_id) if conversation_id else None
            if match is not None:
                outcomes.append(match)
                num_completed += 1
            else:
                outcomes.append(missing)
        if progress:
            if num_completed:
                progress.record_completed(num_completed)
            if num_completed != len(input):
                progress.record_failed(len(input) - num_completed)
        return outcomes

    def _maybe_log_latency_histogram(self, histogram: HdrHistogram | None) -> None:
        """Logs the histogram if it is not None.

        Args:
            histogram: The histogram to log.
        """
        if histogram is None:
            return
        total_count = histogram.get_total_count()
        # TODO: Define a better way to enable/configure this logging.
        if not (
            isinstance(total_count, int)
            and total_count >= 2
            and is_power_of_two(total_count)
        ):
            return

        p50 = histogram.get_value_at_percentile(50)
        p90 = histogram.get_value_at_percentile(90)
        p99 = histogram.get_value_at_percentile(99)
        logger.debug(
            f"{self.__class__.__name__}: "
            f"Latency Histogram: {total_count} samples recorded:"
            f"\tp50: {p50:.1f}ms\tp90: {p90:.1f}ms\tp99: {p99:.1f}ms"
        )

    def _read_conversations(self, input_filepath: str) -> list[Conversation]:
        """Reads conversations from a file in Oumi chat format.

        Args:
            input_filepath: The path to the file containing the conversations.

        Returns:
            List[Conversation]: A list of conversations read from the file.
        """
        conversations = []
        with open(input_filepath, encoding="utf-8") as f:
            for line in f:
                # Only parse non-empty lines.
                if line.strip():
                    conversation = Conversation.from_json(line)
                    conversations.append(conversation)
        return conversations

    def _load_from_scratch(self, output_filepath: str | None) -> list[Conversation]:
        """Loads conversations from a scratch file.

        Args:
            output_filepath: The path to the output file. This is used to determine the
                location of the scratch file.

        Returns:
            list[Conversation]: A list of conversations loaded from the scratch file,
                or an empty list if the scratch file does not exist or is empty.
        """
        scratch_filepath = self._get_scratch_filepath(output_filepath)
        if not Path(scratch_filepath).exists():
            return []

        conversations = []
        with jsonlines.open(scratch_filepath, mode="r") as reader:
            for line in reader:
                conversations.append(Conversation.from_dict(line))
        return conversations

    def _filter_incomplete_conversations(
        self,
        input_conversations: list[Conversation],
        completed_conversations: list[Conversation],
    ) -> list[Conversation]:
        """Filters out conversations that have already been completed.

        Args:
            input_conversations: List of conversations to run inference on
            completed_conversations: List of conversations already completed

        Returns:
            list[Conversation]: List of conversations that still need inference results
        """
        completed_ids = {
            conv.conversation_id
            for conv in completed_conversations
            if conv.conversation_id is not None
        }
        return [
            conv
            for conv in input_conversations
            if conv.conversation_id not in completed_ids
        ]

    def _get_scratch_filepath(self, output_filepath: str | None) -> str:
        """Returns a scratch filepath for the given output filepath.

        The scratch filepath always includes a hash of the model parameters, generation
        parameters, and dataset to ensure cache consistency when configurations change.

        For example, if the output filepath is "/foo/bar/output.json", the scratch
        filepath will be "/foo/bar/scratch/output_<hash>.json"

        If no output filepath is provided, a temporary file is used and placed in
        "~/.cache/oumi/tmp/temp_inference_output_<hash>.jsonl".

        Args:
            output_filepath: The output filepath.

        Returns:
            str: The scratch filepath.
        """
        # Always compute the inference hash to ensure cache consistency
        model_params = self._model_params
        model_params_str = json.dumps(dataclasses.asdict(model_params))
        generation_params_str = _generation_params_json_var.get()
        inference_hash = hashlib.sha256(
            f"{model_params_str}_{generation_params_str}_{self._dataset_hash}".encode()
        ).hexdigest()

        if output_filepath is not None:
            original_filepath = Path(output_filepath)
            # Include hash in filename to ensure cache consistency
            stem = original_filepath.stem
            suffix = original_filepath.suffix
            hashed_filename = f"{stem}_{inference_hash}{suffix}"
            return str(original_filepath.parent / "scratch" / hashed_filename)

        path_prefix = Path.home() / ".cache" / "oumi" / "tmp"
        return str(path_prefix / f"temp_inference_output_{inference_hash}.jsonl")

    def _save_conversation_to_scratch(
        self, conversation: Conversation, output_filepath: str | None
    ) -> None:
        """Appends a conversation to a file in Oumi chat format.

        Args:
            conversation: The conversation to save.
            output_filepath: The path to the file where the conversation should be
                saved.
        """
        # Make the directory if it doesn't exist.
        scratch_filepath = self._get_scratch_filepath(output_filepath)
        Path(scratch_filepath).parent.mkdir(parents=True, exist_ok=True)
        with jsonlines.open(scratch_filepath, mode="a") as writer:
            json_obj = conversation.to_dict()
            writer.write(json_obj)

    def _cleanup_scratch_file(self, output_filepath: str | None) -> None:
        """Delete the scratch file from the file system if it exists.

        Args:
            output_filepath: The path to the output file. This is used to determine the
                location of the scratch file.
        """
        # missing_ok: a concurrent run with an identical dataset shares the path
        # and may have removed it already.
        Path(self._get_scratch_filepath(output_filepath)).unlink(missing_ok=True)

    def _save_conversations(
        self, conversations: list[Conversation], output_filepath: str
    ) -> None:
        """Saves conversations to a file in Oumi chat format.

        Args:
            conversations: A list of conversations to save.
            output_filepath: The path to the file where the conversations should be
                saved.
        """
        # Make the directory if it doesn't exist.
        Path(output_filepath).parent.mkdir(parents=True, exist_ok=True)
        with jsonlines.open(output_filepath, mode="w") as writer:
            for conversation in tqdm(conversations, desc="Saving conversations"):
                json_obj = conversation.to_dict()
                writer.write(json_obj)

    def _check_unsupported_params(self, generation_params: GenerationParams):
        """Checks for unsupported parameters and logs warnings.

        If a parameter is not supported, and a non-default value is provided,
        a warning is logged.
        """
        supported_params = self.get_supported_params()
        default_generation_params = GenerationParams()

        for param_name, value in generation_params:
            if param_name not in supported_params:
                is_non_default_value = (
                    getattr(default_generation_params, param_name) != value
                )

                if is_non_default_value:
                    logger.warning(
                        f"{self.__class__.__name__} does not support {param_name}. "
                        f"Received value: {param_name}={value}. "
                        "This parameter will be ignored."
                    )

    def list_models(self, chat_only: bool = True) -> list[str]:
        """Returns a list of model IDs supported by this engine.

        Override this method in derived classes to query the provider's API
        for available models. The default implementation returns the model
        name this engine was initialized with.

        Args:
            chat_only: If True (default), only return models that support
                chat completions. If False, return all models.

        Returns:
            list[str]: A list of supported model ID strings.
        """
        return [self._model_params.model_name]

    @abstractmethod
    def get_supported_params(self) -> set[str]:
        """Returns a set of supported generation parameters for this engine.

        Override this method in derived classes to specify which parameters
        are supported.

        Returns:
            Set[str]: A set of supported parameter names.
        """
        raise NotImplementedError

    @abstractmethod
    def _infer_online(
        self,
        input: list[Conversation],
        inference_config: InferenceConfig | None = None,
    ) -> list[Conversation]:
        """Runs model inference online.

        Args:
            input: A list of conversations to run inference on.
            inference_config: Parameters for inference.

        Returns:
            List[Conversation]: Inference output.
        """
        raise NotImplementedError

    def get_batch_results_partial(
        self,
        batch_id: str,
        conversations: list[Conversation],
    ) -> BatchResult:
        """Gets partial results of a completed batch job.

        Engines that support batch inference should override this method.

        Args:
            batch_id: The batch job ID.
            conversations: Original conversations used to create the batch.

        Returns:
            BatchResult with successful conversations and failure details.

        Raises:
            NotImplementedError: If the engine does not support batch.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support partial batch results."
        )

    def apply_chat_template(
        self, conversation: Conversation, **tokenizer_kwargs
    ) -> str:
        """Applies the chat template to the conversation.

        Args:
            conversation: The conversation to apply the chat template to.
            tokenizer_kwargs: Additional keyword arguments to pass to the tokenizer.

        Returns:
            str: The conversation with the chat template applied.
        """
        tokenizer = getattr(self, "_tokenizer", None)

        if tokenizer is None:
            raise ValueError("Tokenizer is not initialized.")

        if tokenizer.chat_template is None:
            raise ValueError("Tokenizer does not have a chat template.")

        if "tokenize" not in tokenizer_kwargs:
            tokenizer_kwargs["tokenize"] = False

        return tokenizer.apply_chat_template(conversation, **tokenizer_kwargs)
