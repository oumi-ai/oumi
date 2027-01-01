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

import copy
import json
import logging
import re
from dataclasses import dataclass, field

import aiohttp
import pydantic
from typing_extensions import Self

from oumi.core.configs.inference_config import InferenceConfig
from oumi.core.configs.inference_engine_type import InferenceEngineType
from oumi.core.configs.params.guided_decoding_params import GuidedDecodingParams
from oumi.core.configs.params.judge_params import (
    JudgeOutputType,
    JudgeResponseFormat,
)
from oumi.core.inference import BaseInferenceEngine
from oumi.core.inference.base_inference_engine import (
    BatchResult,
    FailureDetail,
    InferenceErrorType,
)
from oumi.core.types.conversation import Conversation, Message, Role
from oumi.inference.remote_inference_engine import RemoteInferenceEngine
from oumi.utils.placeholders import resolve_placeholders

logger = logging.getLogger(__name__)


class JudgeOutputField(pydantic.BaseModel):
    """Represents a single output field that a judge can produce.

    Attributes:
        field_key: The key/name for this field in the judge's output
        field_type: The data type expected for this field's value
        field_scores: Optional mapping from categorical values to numeric scores.
            A value may map to None to mean "carries no score" (e.g. N/A)
    """

    field_key: str
    field_type: JudgeOutputType
    field_scores: dict[str, float | None] | None

    def get_typed_value(self, raw_value: str) -> float | int | str | bool | None:
        """Convert the field's raw string value to the appropriate type.

        Args:
            raw_value: The raw string value from the judge's output

        Returns:
            The typed value, or None if conversion fails

        Raises:
            ValueError: If the field_type is not supported
        """
        if self.field_type == JudgeOutputType.BOOL:
            from oumi.utils.str_utils import try_str_to_bool

            return try_str_to_bool(raw_value)

        elif self.field_type == JudgeOutputType.INT:
            try:
                return int(raw_value)
            except ValueError:
                return None

        elif self.field_type == JudgeOutputType.FLOAT:
            try:
                return float(raw_value)
            except ValueError:
                return None

        elif self.field_type == JudgeOutputType.ENUM:
            if not self.field_scores or not isinstance(self.field_scores, dict):
                raise ValueError(
                    "ENUM type requires field_scores to map values to scores."
                )
            # Only return the raw value if it exists in the scores mapping
            return raw_value if raw_value in self.field_scores else None

        elif self.field_type == JudgeOutputType.TEXT:
            return raw_value

        else:
            raise ValueError(
                f"Unsupported field type: {self.field_type}. "
                "Supported types are: BOOL, INT, FLOAT, ENUM, TEXT."
            )


class JudgeOutput(pydantic.BaseModel):
    """Represents the output from a judge evaluation.

    Attributes:
        raw_output: The original unprocessed output from the judge
        parsed_output: Structured data (fields & their values) extracted from raw output
        output_fields: List of expected output fields for this judge
        field_values: Typed values for each expected output field
        field_scores: Numeric scores for each expected output field (if applicable)
        response_format: Format used for generating output (XML, JSON, or RAW)
        aggregate_score: Single overall score for rubric judges.
    """

    raw_output: str
    parsed_output: dict[str, str] = {}
    output_fields: list[JudgeOutputField] | None = None
    field_values: dict[str, float | int | str | bool | None] = {}
    field_scores: dict[str, float | None] = {}
    response_format: JudgeResponseFormat | None = None
    aggregate_score: float | None = None

    @classmethod
    def from_raw_output(
        cls,
        raw_output: str,
        response_format: JudgeResponseFormat,
        output_fields: list[JudgeOutputField],
    ) -> Self:
        """Generate a structured judge output from a raw model output."""
        field_values = {}
        field_scores = {}

        # Strip thinking tags produced by reasoning models before parsing
        output_without_blocks = cls._strip_thinking_blocks(raw_output)
        stripped_output = cls._strip_unopened_thinking(output_without_blocks)

        # Parse the judge's response based on the expected format
        parsed_output = cls._parse_output(stripped_output, response_format)

        # The lone closing tag may have been quoted in the answer, in which case
        # stripping cut the answer itself. Keep the parse with more expected fields.
        if stripped_output != output_without_blocks:
            field_keys = {field.field_key for field in output_fields}
            unstripped = cls._parse_output(output_without_blocks, response_format)
            if len(field_keys & unstripped.keys()) > len(
                field_keys & parsed_output.keys()
            ):
                parsed_output = unstripped

        # Process each expected output field
        for output_field in output_fields:
            if output_field.field_key not in parsed_output:
                field_values[output_field.field_key] = None
                field_scores[output_field.field_key] = None
                continue

            # Extract and clean the raw value
            raw_value = parsed_output[output_field.field_key].strip()

            # Convert to the appropriate type
            typed_value = output_field.get_typed_value(raw_value)
            field_values[output_field.field_key] = typed_value

            # Extract numeric score if field has score mapping
            if output_field.field_scores:
                field_scores[output_field.field_key] = output_field.field_scores.get(
                    raw_value
                )
            elif output_field.field_type == JudgeOutputType.BOOL:
                # For boolean fields, scores can be inferred. A value that isn't a
                # recognized boolean has no score, rather than counting as False.
                field_scores[output_field.field_key] = (
                    None if typed_value is None else (1.0 if typed_value else 0.0)
                )
            else:
                field_scores[output_field.field_key] = None

        return cls(
            raw_output=raw_output,
            parsed_output=parsed_output,
            field_values=field_values,
            field_scores=field_scores,
            response_format=response_format,
            output_fields=output_fields,
        )

    @staticmethod
    def _strip_thinking_blocks(text: str) -> str:
        """Remove thinking blocks by reasoning models."""
        return re.sub(
            r"<think(?:ing)?>.*?</think(?:ing)?>",
            "",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    @staticmethod
    def _strip_unopened_thinking(text: str) -> str:
        """Remove reasoning that ends in a closing tag with no opening tag.

        Some chat templates (e.g. DeepSeek-R1, Qwen3 Thinking) put the opening tag in
        the prompt, so the output holds the reasoning and only a closing tag.
        """
        # An output that already starts with the answer has no reasoning in front of
        # it, so a closing tag further on is part of the answer (e.g. quoted in an
        # explanation).
        if text.startswith(("{", "<", "```")):
            return text

        return re.sub(
            r"^.*?</think(?:ing)?>",
            "",
            text,
            count=1,
            flags=re.DOTALL | re.IGNORECASE,
        ).strip()

    @classmethod
    def _strip_thinking_tags(cls, text: str) -> str:
        """Remove all reasoning in front of the answer."""
        return cls._strip_unopened_thinking(cls._strip_thinking_blocks(text))

    @classmethod
    def _parse_output(
        cls, text: str, response_format: JudgeResponseFormat
    ) -> dict[str, str]:
        """Parse the judge's response based on the expected format."""
        if response_format == JudgeResponseFormat.XML:
            return cls._parse_xml_output(text)
        if response_format == JudgeResponseFormat.JSON:
            return cls._parse_json_output(text)
        return {}  # JudgeResponseFormat.RAW

    @classmethod
    def _parse_xml_output(cls, xml_output: str | None) -> dict[str, str]:
        """Parses an XML judge output."""
        if not xml_output:
            return {}

        # Regex pattern to match XML-like tags and their content
        # Captures the tag name in group 1 and the content between tags in group 2
        # For example, "<label>True</label>" would match as ("label", "True")
        pattern = r"<(\w+)>(.*?)</\1>"
        matches = re.findall(pattern, xml_output, re.DOTALL)

        return {field_name: field_value.strip() for field_name, field_value in matches}

    # TODO: Consider leveraging structured-outputs for better JSON parsing
    # https://oumi.ai/docs/en/latest/user_guides/infer/common_workflows.html#structured-outputs
    @classmethod
    def _parse_json_output(cls, json_output: str | None) -> dict[str, str]:
        """Parse judgment data from JSON format.

        Args:
            json_output: Raw JSON string from the judge

        Returns:
            Dictionary of field names to values, empty dict if parsing fails
        """

        def _loads_json_object(text: str) -> dict | None:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return None
            return parsed if isinstance(parsed, dict) else None

        if not json_output:
            return {}

        # Remove any API formatting
        if json_output.startswith("```json"):
            json_output = json_output[len("```json") :].lstrip()
        if json_output.endswith("```"):
            json_output = json_output[:-3].rstrip()

        parsed = _loads_json_object(json_output)
        if parsed is None:
            # Models that are not schema-constrained often wrap the object in
            # prose; retry on the outermost {...} span before giving up.
            start, end = json_output.find("{"), json_output.rfind("}")
            if start == -1 or end <= start:
                return {}
            parsed = _loads_json_object(json_output[start : end + 1])
            if parsed is None:
                return {}

        # Ensure all values are strings for consistent processing
        return {k: str(v) for k, v in parsed.items()}

    def generate_raw_output(self, field_values: dict[str, str]) -> str:
        """Generate raw output string from field values in the specified format.

        Args:
            field_values: Dictionary mapping field keys to their string values.
                            Must contain values for all required output fields.

        Returns:
            Formatted raw output string ready for use as assistant response.

        Raises:
            ValueError: If required output fields are missing from field_values,
                            if response_format/output_fields are not set, or if
                            response_format is not supported.
        """
        if not self.response_format:
            raise ValueError("response_format must be set before generating output")
        if not self.output_fields:
            raise ValueError("output_fields must be set before generating output")

        # Extract required field keys from output_fields
        required_field_keys = {f.field_key for f in self.output_fields}

        # Validate that all required fields are provided
        provided_keys = set(field_values.keys())
        if missing_keys := required_field_keys - provided_keys:
            raise ValueError(
                f"Missing values for required output fields: {sorted(missing_keys)}. "
                f"Required: {sorted(required_field_keys)}, "
                f"Provided: {sorted(provided_keys)}"
            )

        # Filter field_values to only include required output fields
        filtered_field_values = {
            key: value
            for key, value in field_values.items()
            if key in required_field_keys
        }

        if self.response_format == JudgeResponseFormat.XML:
            return self._generate_xml_output(filtered_field_values)
        elif self.response_format == JudgeResponseFormat.JSON:
            return self._generate_json_output(filtered_field_values)
        elif self.response_format == JudgeResponseFormat.RAW:
            # For RAW format, concatenate values in the order of output_fields
            ordered_values = [
                filtered_field_values[f.field_key] for f in self.output_fields
            ]
            return "\n".join(ordered_values)
        else:
            raise ValueError(f"Unsupported response format: {self.response_format}")

    @classmethod
    def _generate_xml_output(cls, field_values: dict[str, str]) -> str:
        """Generate XML formatted output from field values.

        Args:
            field_values: Dictionary mapping field keys to their string values.

        Returns:
            XML formatted string with each field as a tag.
        """
        xml_parts = [f"<{key}>{value}</{key}>" for key, value in field_values.items()]
        return "\n".join(xml_parts)

    @classmethod
    def _generate_json_output(cls, field_values: dict[str, str]) -> str:
        """Generate JSON formatted output from field values.

        Args:
            field_values: Dictionary mapping field keys to their string values.

        Returns:
            JSON formatted string.
        """
        return json.dumps(field_values, indent=2)

    def to_json(self) -> str:
        """Convert the JudgeOutput to a JSON string.

        Returns:
            JSON string representation of the JudgeOutput data.
        """
        return json.dumps(self.model_dump())


@dataclass
class JudgeBatchResult:
    """Result from partial batch judging, separating successes from failures."""

    successful: list[tuple[int, JudgeOutput]]
    """List of (original_index, JudgeOutput) for successfully judged items."""

    failed_indices: list[int]
    """Indices of items that failed judging."""

    error_messages: dict[int, str] = field(default_factory=dict)
    """Mapping of failed index to error message."""

    @property
    def has_failures(self) -> bool:
        """Return True if any items in the batch failed judgment."""
        return len(self.failed_indices) > 0


@dataclass
class JudgePartialResult:
    """Result from partial online judging, separating successes from failures.

    Returned by :meth:`BaseJudge.judge_partial`. Unlike judge(), which raises
    if inference fails, this pairs each successful JudgeOutput with its
    original input index and reports inference and parse failures separately.
    """

    successful: list[tuple[int, JudgeOutput]]
    """List of (original_index, JudgeOutput) for successfully judged items."""

    failures: dict[int, FailureDetail]
    """Mapping of failed index to structured failure info."""

    @property
    def failed_indices(self) -> list[int]:
        """Sorted indices of items that failed judging."""
        return sorted(self.failures)

    @property
    def error_messages(self) -> dict[int, str]:
        """Mapping of failed index to error message."""
        return {idx: detail.error_message for idx, detail in self.failures.items()}

    @property
    def has_failures(self) -> bool:
        """Return True if any items failed judgment."""
        return len(self.failures) > 0


class BaseJudge:
    """Base class for implementing judges that evaluate model outputs.

    A judge takes structured inputs, formats them using a prompt template,
    runs inference to get judgments, and parses the results into structured outputs.
    """

    def __init__(
        self,
        prompt_template: str,
        prompt_template_placeholders: set[str] | None,
        system_instruction: str | None,
        example_field_values: list[dict[str, str]],
        response_format: JudgeResponseFormat,
        output_fields: list[JudgeOutputField],
        inference_engine: BaseInferenceEngine | None = None,
    ):
        """Initialize the judge.

        Args:
            prompt_template: Template string with placeholders for input data
            prompt_template_placeholders: Set of expected placeholders in template
            system_instruction: Optional system message to guide judge behavior
            example_field_values: List of field value dicts for few-shot learning
            response_format: Expected format of judge responses (XML, JSON, or RAW)
            output_fields: List of fields expected in judge outputs
            inference_engine: Engine for running model inference
        """
        self.prompt_template = prompt_template
        self.prompt_template_placeholders = prompt_template_placeholders
        self.system_instruction = system_instruction
        self.example_field_values = example_field_values
        self.response_format = response_format
        self.output_fields = output_fields
        self.inference_engine = inference_engine

        # Token usage tracking
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0
        self._total_cached_tokens: int = 0

        # Validate the configuration
        if prompt_template is None or not prompt_template.strip():
            raise ValueError("Prompt template cannot be empty or None")
        self._validate_output_fields(output_fields)

    def judge(
        self,
        inputs: list[Conversation] | list[dict[str, str]],
    ) -> list[JudgeOutput]:
        """Evaluate a batch of inputs and return structured judgments.

        Args:
            inputs: Either a list of pre-built Conversation objects, or a list of
                    dictionaries containing input data for evaluation. When dicts are
                    provided, each must contain values for all prompt_template
                    placeholders.

        Returns:
            List of structured judge outputs with parsed results

        Raises:
            ValueError: If inference returns unexpected number of conversations
        """
        conversations = self._prepare_judge_inputs(inputs)
        completed_conversations = self._infer(conversations)
        return self.parse_judge_outputs(completed_conversations)

    async def judge_async(
        self,
        inputs: list[Conversation] | list[dict[str, str]],
    ) -> list[JudgeOutput]:
        """Evaluate a batch of inputs asynchronously and return structured judgments.

        Async counterpart to `judge()` with identical semantics. Runs on the caller's
        event loop, so cancelling the awaiting task cancels the in-flight requests.

        Args:
            inputs: Either a list of pre-built Conversation objects, or a list of
                    dictionaries containing input data for evaluation. When dicts are
                    provided, each must contain values for all prompt_template
                    placeholders.

        Returns:
            List of structured judge outputs with parsed results

        Raises:
            ValueError: If the inference engine is not a RemoteInferenceEngine, or if
                inference returns an unexpected number of conversations.
        """
        conversations = self._prepare_judge_inputs(inputs)
        completed_conversations = await self._infer_async(conversations)
        return self.parse_judge_outputs(completed_conversations)

    async def judge_one_async(
        self,
        judge_input: Conversation | dict[str, str],
    ) -> JudgeOutput:
        """Evaluate one input asynchronously and return its structured judgment.

        Args:
            judge_input: Either a pre-built Conversation, or a dictionary containing
                         input data for evaluation.

        Returns:
            The structured judge output with parsed results
        """
        outputs = await self.judge_async([judge_input])  # type: ignore[list-item]
        return outputs[0]

    def _prepare_judge_inputs(
        self,
        inputs: list[Conversation] | list[dict[str, str]],
    ) -> list[Conversation]:
        """Builds judge conversations from dicts, passing Conversations through."""
        if inputs and isinstance(inputs[0], dict):
            return self.build_conversations(inputs)  # type: ignore[arg-type]
        return inputs  # type: ignore[return-value]

    def judge_partial(
        self,
        inputs: list[Conversation] | list[dict[str, str]],
        *,
        progress_path: str | None = None,
    ) -> JudgePartialResult:
        """Evaluate a batch of inputs online, tolerating per-row failures.

        Unlike judge(), which raises if any row's inference fails, this
        returns a JudgePartialResult pairing each successful JudgeOutput with
        its original input index and reporting inference failures and parse
        failures separately, so callers can keep successes and decide which
        rows to resubmit.

        Args:
            inputs: Either a list of pre-built Conversation objects, or a list
                    of dictionaries containing input data for evaluation. When
                    dicts are provided, each must contain values for all
                    prompt_template placeholders.
            progress_path: Path to a JSON file where inference progress
                counters are periodically written for external pollers.

        Returns:
            JudgePartialResult with successful outputs and failure info.

        Raises:
            ValueError: If inference_engine is None.
        """
        conversations: list[Conversation] = (
            self.build_conversations(inputs)  # type: ignore[arg-type]
            if inputs and isinstance(inputs[0], dict)
            else inputs
        )
        if not conversations:
            return JudgePartialResult(successful=[], failures={})

        if self.inference_engine is None:
            raise ValueError(
                "Cannot run inference: inference_engine is None. "
                "Subclasses that don't use inference should override the "
                "judge() method."
            )

        # Preserve original metadata from input conversations
        original_metadata = [conv.metadata for conv in conversations]

        result = self.inference_engine.infer_partial(
            input=conversations, progress_path=progress_path
        )

        successful_outputs: list[tuple[int, JudgeOutput]] = []
        failures = dict(result.failures)
        parse_failures = 0

        for idx, conv in result.successful:
            # Restore original metadata by original index: partial results may
            # be out of order or have gaps, so a positional zip would misalign.
            conv.metadata.update(original_metadata[idx])

            usage = conv.metadata.get("usage", {})
            self._total_input_tokens += usage.get("prompt_tokens", 0)
            self._total_output_tokens += usage.get("completion_tokens", 0)
            self._total_cached_tokens += usage.get("cached_tokens", 0)

            try:
                self._validate_completed_conversation(conv)
                raw_output = str(conv.messages[-1].content)
                judge_output = self._transform_judge_output(raw_output)
                successful_outputs.append((idx, judge_output))
            except Exception as e:
                parse_failures += 1
                failures[idx] = FailureDetail(
                    error_message=f"Failed to parse judge output: {e}",
                    is_retryable=True,
                    error_type=InferenceErrorType.PARSE_ERROR,
                )
                logger.warning(f"Request {idx}: failed to parse judge output: {e}")

        logger.info(
            f"Online judge results: "
            f"{len(successful_outputs)} parsed successfully, "
            f"{len(result.failed_indices)} inference failures, "
            f"{parse_failures} parse failures"
        )

        return JudgePartialResult(
            successful=successful_outputs,
            failures=failures,
        )

    def judge_batch_submit(
        self, inputs: list[Conversation] | list[dict[str, str]]
    ) -> tuple[str, list[Conversation]]:
        """Submit a batch judging job.

        Builds conversations from inputs (if not already built) and submits them
        as a batch job via the inference engine's batch API.

        Args:
            inputs: Either a list of pre-built Conversation objects, or a list of
                    dictionaries containing input data for evaluation.

        Returns:
            Tuple of (batch_id, conversations) — the batch_id for polling,
            and the conversations needed to retrieve results later.

        Raises:
            ValueError: If inference_engine is None or not a RemoteInferenceEngine.
        """
        conversations: list[Conversation] = (
            self.build_conversations(inputs)  # type: ignore[arg-type]
            if inputs and isinstance(inputs[0], dict)
            else inputs
        )
        if not isinstance(self.inference_engine, RemoteInferenceEngine):
            raise ValueError("Batch judging requires a RemoteInferenceEngine")
        batch_id = self.inference_engine.infer_batch(conversations)
        return batch_id, conversations

    def judge_batch_result(
        self, batch_id: str, conversations: list[Conversation]
    ) -> list[JudgeOutput]:
        """Retrieve and parse results from a completed batch judging job.

        Args:
            batch_id: The batch job ID from judge_batch_submit.
            conversations: The conversations returned by judge_batch_submit.

        Returns:
            List of structured judge outputs with parsed results.

        Raises:
            ValueError: If inference_engine is None or not a RemoteInferenceEngine.
            RuntimeError: If any items failed judging.
        """
        result = self.judge_batch_result_partial(batch_id, conversations)
        if result.has_failures:
            first_idx = result.failed_indices[0]
            raise RuntimeError(
                f"Judge batch {batch_id} failed for "
                f"{len(result.failed_indices)} items. "
                f"First error (index {first_idx}): "
                f"{result.error_messages.get(first_idx, 'unknown')}"
            )
        return [output for _, output in sorted(result.successful)]

    def judge_batch_result_partial(
        self, batch_id: str, conversations: list[Conversation]
    ) -> JudgeBatchResult:
        """Retrieve and parse partial results from a completed batch judging job.

        Args:
            batch_id: The batch job ID from judge_batch_submit.
            conversations: The conversations returned by judge_batch_submit.

        Returns:
            JudgeBatchResult with successful outputs and failure info.

        Raises:
            ValueError: If inference_engine is None or not a RemoteInferenceEngine.
        """
        if not isinstance(self.inference_engine, RemoteInferenceEngine):
            raise ValueError("Batch judging requires a RemoteInferenceEngine")

        logger.info(
            f"Retrieving partial judge results for batch {batch_id} "
            f"({len(conversations)} conversations)"
        )
        batch_result: BatchResult = self.inference_engine.get_batch_results_partial(
            batch_id, conversations
        )

        successful_outputs: list[tuple[int, JudgeOutput]] = []
        failed_indices = list(batch_result.failed_indices)
        error_messages = dict(batch_result.error_messages)
        inference_failures = len(failed_indices)
        parse_failures = 0

        for idx, conv in batch_result.successful:
            # Accumulate token usage from batch results (not covered by
            # _infer(), which only runs for non-batch / retry paths).
            usage = conv.metadata.get("usage", {})
            self._total_input_tokens += usage.get("prompt_tokens", 0)
            self._total_output_tokens += usage.get("completion_tokens", 0)
            self._total_cached_tokens += usage.get("cached_tokens", 0)

            try:
                self._validate_completed_conversation(conv)
                raw_output = str(conv.messages[-1].content)
                judge_output = self._transform_judge_output(raw_output)
                successful_outputs.append((idx, judge_output))
            except Exception as e:
                parse_failures += 1
                failed_indices.append(idx)
                error_messages[idx] = f"Failed to parse judge output: {e}"
                logger.warning(
                    f"Batch {batch_id} request {idx}: failed to parse judge output: {e}"
                )

        logger.info(
            f"Batch {batch_id} judge results: "
            f"{len(successful_outputs)} parsed successfully, "
            f"{inference_failures} inference failures, "
            f"{parse_failures} parse failures"
        )

        return JudgeBatchResult(
            successful=successful_outputs,
            failed_indices=failed_indices,
            error_messages=error_messages,
        )

    def build_conversations(
        self,
        inputs: list[dict[str, str]],
    ) -> list[Conversation]:
        """Build judge conversations from inputs without running inference.

        Validates inputs, builds few-shot examples, creates judgment prompts,
        and assembles full conversations ready for inference.

        Args:
            inputs: List of dictionaries containing input data for evaluation.
                    Each dict must contain values for all prompt_template placeholders.

        Returns:
            List of Conversation objects ready for inference.
        """
        # Fast fail if the dataset is invalid
        self.validate_dataset(inputs)

        # Build few-shot examples: convert field values to prompts and responses
        example_user_prompts = [
            self._build_judgment_prompt(example_fields)
            for example_fields in self.example_field_values
        ]
        example_assistant_responses = [
            self._build_assistant_response(example_fields)
            for example_fields in self.example_field_values
        ]

        # Build a judgment prompt for each dataset input
        judgment_prompts = [
            self._build_judgment_prompt(input_data) for input_data in inputs
        ]

        # Create a conversation for each judgment prompt
        return [
            self._build_judge_conversation(
                system_instruction=self.system_instruction,
                example_user_prompts=example_user_prompts,
                example_assistant_responses=example_assistant_responses,
                judgment_prompt=judgment_prompt,
            )
            for judgment_prompt in judgment_prompts
        ]

    def parse_judge_outputs(
        self,
        completed_conversations: list[Conversation],
    ) -> list[JudgeOutput]:
        """Parse completed conversations into structured judge outputs.

        Validates each conversation has the expected structure (correct message
        count, ends with assistant message) and parses the raw output.

        Args:
            completed_conversations: List of conversations with model responses.

        Returns:
            List of structured judge outputs with parsed results.

        Raises:
            ValueError: If any conversation has unexpected structure.
        """
        judge_outputs = []
        for conversation in completed_conversations:
            self._validate_completed_conversation(conversation)

            raw_output = str(conversation.messages[-1].content)
            judge_output = self._transform_judge_output(raw_output)
            judge_outputs.append(judge_output)

        return judge_outputs

    def validate_dataset(
        self, inputs: list[dict[str, str]], raise_on_error: bool = True
    ) -> bool:
        """Validate that all inputs contain the required placeholder keys."""
        if self.prompt_template_placeholders is None:
            return True  # No validation needed if no placeholders are specified

        for index, input in enumerate(inputs):
            if missing_keys := self.prompt_template_placeholders - set(input.keys()):
                if raise_on_error:
                    raise ValueError(
                        f"Input {index} is missing keys: {sorted(missing_keys)}. "
                        f"Required: {sorted(self.prompt_template_placeholders)}, "
                        f"Found: {sorted(set(input.keys()))}."
                    )
                return False
        return True

    def _validate_output_fields(self, output_fields: list[JudgeOutputField]) -> None:
        """Ensure all output fields are properly defined."""
        if not output_fields:
            raise ValueError("Output fields cannot be empty")

        for output_field in self.output_fields:
            if output_field.field_key is None or not output_field.field_key.strip():
                raise ValueError(
                    f"Output field `field_key` cannot be None or empty: {output_field}"
                )
            if (
                output_field.field_type == JudgeOutputType.ENUM
                and not output_field.field_scores
            ):
                raise ValueError(
                    "ENUM field type requires `field_scores` to be defined: "
                    f"{output_field}"
                )

    def _build_judgment_prompt(self, judge_input: dict[str, str]) -> str:
        """Generate a judge prompt by filling the template with input data.

        Args:
            judge_input: Dictionary mapping placeholder names to values

        Returns:
            Formatted prompt string ready for inference

        Raises:
            ValueError: If required placeholders are missing from judge_input
        """
        return resolve_placeholders(self.prompt_template, judge_input)

    def _build_assistant_response(self, field_values: dict[str, str]) -> str:
        """Generate the expected assistant response for few-shot examples.

        Args:
            field_values: Dictionary mapping field keys to their expected values.

        Returns:
            Formatted response string in the judge's expected output format.
        """
        # Create JudgeOutput instance with format configuration
        judge_output = JudgeOutput(
            raw_output="",
            response_format=self.response_format,
            output_fields=self.output_fields,
        )
        return judge_output.generate_raw_output(field_values=field_values)

    @classmethod
    def _build_judge_conversation(
        cls,
        system_instruction: str | None,
        example_user_prompts: list[str],
        example_assistant_responses: list[str],
        judgment_prompt: str,
    ) -> Conversation:
        """Create a conversation object.

        The conversation structure is:
            1. System instruction (if provided)
            2. Few-shot examples: alternating user prompts and assistant responses
            3. Final user prompt for the actual judgment

        Args:
            system_instruction: Optional system message to guide judge behavior
            example_user_prompts: List of example user prompts for few-shot learning
            example_assistant_responses: List of corresponding assistant responses
            judgment_prompt: The final user prompt for the actual judgment task

        Returns:
            Conversation object ready for inference

        Raises:
            ValueError: If number of example prompts doesn't match number of responses
        """
        # Validate that examples are properly paired
        if len(example_user_prompts) != len(example_assistant_responses):
            raise ValueError(
                f"Number of prompts ({len(example_user_prompts)}) must match "
                f"number of responses ({len(example_assistant_responses)})"
            )

        messages = []

        # Add system instruction, if provided
        if system_instruction:
            messages.append(Message(content=system_instruction, role=Role.SYSTEM))

        # Add few-shot examples as alternating user/assistant pairs
        for prompt, response in zip(example_user_prompts, example_assistant_responses):
            messages.extend(
                [
                    Message(content=prompt, role=Role.USER),
                    Message(content=response, role=Role.ASSISTANT),
                ]
            )

        # Add the actual judgment prompt
        messages.append(Message(content=judgment_prompt, role=Role.USER))

        return Conversation(messages=messages)

    def _validate_completed_conversation(self, conversation: Conversation) -> None:
        """Validate that completed conversation has the expected structure."""
        # Calculate expected message count
        expected_messages = 2  # Judgment user prompt + assistant response
        if self.system_instruction:
            expected_messages += 1
        expected_messages += 2 * len(self.example_field_values)

        if len(conversation.messages) != expected_messages:
            raise ValueError(
                f"Expected {expected_messages} messages, "
                f"got {len(conversation.messages)}"
            )

        # Validate that the last message is from the assistant
        if conversation.messages[-1].role != Role.ASSISTANT:
            raise ValueError(
                f"Expected last message from assistant, "
                f"got {conversation.messages[-1].role}"
            )

    def _infer(self, conversations: list[Conversation]) -> list[Conversation]:
        """Run inference on judge conversations and preserve metadata.

        Args:
            conversations: List of conversations to run inference on

        Returns:
            List of conversations with model responses added
        """
        # Preserve original metadata from input conversations
        original_metadata = [conv.metadata for conv in conversations]

        # Run batch inference
        if self.inference_engine is None:
            raise ValueError(
                "Cannot run inference: inference_engine is None. "
                "Subclasses that don't use inference should override the "
                "judge() method."
            )
        response_conversations = self.inference_engine.infer(input=conversations)

        return self._process_inference_results(
            response_conversations, original_metadata
        )

    async def _infer_async(
        self, conversations: list[Conversation]
    ) -> list[Conversation]:
        """Run async inference on judge conversations and preserve metadata.

        Args:
            conversations: List of conversations to run inference on

        Returns:
            List of conversations with model responses added
        """
        # Preserve original metadata from input conversations
        original_metadata = [conv.metadata for conv in conversations]

        # Run batch inference
        if not isinstance(self.inference_engine, RemoteInferenceEngine):
            raise ValueError(
                "Cannot run async inference: judge_async() requires a "
                "RemoteInferenceEngine. Subclasses that don't run remote inference "
                "should override the judge_async() method."
            )
        response_conversations = await self.inference_engine.generate(conversations)

        return self._process_inference_results(
            response_conversations, original_metadata
        )

    def _process_inference_results(
        self,
        response_conversations: list[Conversation],
        original_metadata: list[dict],
    ) -> list[Conversation]:
        """Restore input metadata onto responses and accumulate token usage.

        Args:
            response_conversations: Conversations returned by the inference engine
            original_metadata: Metadata of the corresponding input conversations

        Returns:
            The response conversations, with metadata restored
        """
        if len(response_conversations) != len(original_metadata):
            raise ValueError(
                f"Inference engine returned {len(response_conversations)} responses "
                f"but expected {len(original_metadata)}"
            )

        # Restore original metadata to response conversations
        for response_conv, metadata in zip(response_conversations, original_metadata):
            response_conv.metadata.update(metadata)

        # Accumulate token usage from inference responses
        for response_conv in response_conversations:
            usage = response_conv.metadata.get("usage", {})
            self._total_input_tokens += usage.get("prompt_tokens", 0)
            self._total_output_tokens += usage.get("completion_tokens", 0)
            self._total_cached_tokens += usage.get("cached_tokens", 0)

        return response_conversations

    @property
    def total_input_tokens(self) -> int:
        """Total input/prompt tokens accumulated across all judge() calls."""
        return self._total_input_tokens

    @property
    def total_output_tokens(self) -> int:
        """Total output/completion tokens accumulated across all judge() calls."""
        return self._total_output_tokens

    @property
    def total_cached_tokens(self) -> int:
        """Total cached tokens accumulated across all judge() calls."""
        return self._total_cached_tokens

    @staticmethod
    def _create_inference_engine(
        inference_config: InferenceConfig,
        response_schema: dict | None = None,
        http_session: aiohttp.ClientSession | None = None,
    ) -> BaseInferenceEngine:
        """Build the inference engine backing a judge.

        Subclasses call this from their own `__init__`, before `super().__init__()`,
        and decide for themselves whether their response format warrants a schema.

        Args:
            inference_config: The judge's inference configuration.
            response_schema: JSON schema the judge's response must conform to, which
                enables guided decoding so the output is structurally guaranteed to
                match. None leaves guided decoding untouched.
            http_session: A caller-owned aiohttp session for a remote engine to share
                across requests. See `RemoteInferenceEngine`.

        Returns:
            An inference engine built from the configuration.

        Raises:
            ValueError: If the engine is unspecified, or input/output paths are set.
        """
        from oumi.builders.inference_engines import build_inference_engine

        if response_schema is not None:
            inference_config = copy.deepcopy(inference_config)

            # Bedrock uses a different request shape and doesn't accept `strict`.
            strict_supported = inference_config.engine != InferenceEngineType.BEDROCK

            inference_config.generation.guided_decoding = GuidedDecodingParams(
                json=response_schema,
                strict=strict_supported,
            )

        if inference_config.engine is None:
            raise ValueError("Inference engine not specified in the configuration.")
        elif inference_config.input_path or inference_config.output_path:
            raise ValueError(
                "Input and output paths are not supported in inference_config, when "
                "instantiating an LLM judge. Please set both to None."
            )

        return build_inference_engine(
            engine_type=inference_config.engine,
            model_params=inference_config.model,
            remote_params=inference_config.remote_params,
            generation_params=inference_config.generation,
            http_session=http_session,
        )

    def _transform_judge_output(self, raw_output: str) -> JudgeOutput:
        """Parse raw model output into structured judge output.

        Args:
            raw_output: The raw string output from the judge model

        Returns:
            Structured judge output with parsed fields and values
        """
        return JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=self.response_format,
            output_fields=self.output_fields,
        )
