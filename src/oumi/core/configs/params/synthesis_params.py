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

"""Synthesis parameters for data generation."""

import math
import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from oumi.core.configs.params.base_params import BaseParams
from oumi.core.types.conversation import Conversation, Message, Role
from oumi.exceptions import OumiConfigError

_SUPPORTED_DATASET_FILE_TYPES = {".jsonl", ".json", ".csv", ".parquet", ".tsv", ".xlsx"}


@dataclass
class TextMessage:
    """Text-only message to make it usable in omegaconf."""

    role: Role
    content: str

    def to_message(self) -> Message:
        """Convert to a Message."""
        return Message(role=self.role, content=self.content)


@dataclass
class TextConversation:
    """Text-only conversation to make it usable in omegaconf."""

    messages: list[TextMessage]

    conversation_id: str | None = None

    metadata: dict[str, Any] = field(default_factory=dict)

    def to_conversation(self) -> Conversation:
        """Convert to a Conversation."""
        return Conversation(
            messages=[message.to_message() for message in self.messages],
            conversation_id=self.conversation_id,
            metadata=self.metadata,
        )


@dataclass
class DatasetSource:
    """Load data from files or HuggingFace (hf:org/dataset).

    Supported file types: .jsonl, .csv, .parquet, .tsv, .xlsx

    Modes same as ExampleSource:
      - num_shots=None/1: Round-robin, reference as {field}
      - num_shots>1: Random N-shot, reference as {id[i].field}
    """

    path: str
    """Path to dataset file or hf:org/dataset."""

    hf_split: str | None = None
    """HuggingFace dataset split."""

    hf_revision: str | None = None
    """HuggingFace dataset revision."""

    attribute_map: dict[str, str] | None = None
    """Rename columns: {"old_name": "new_name"}."""

    id: str | None = None
    """Required when num_shots > 1."""

    num_shots: int | None = None
    """None/1: round-robin. >1: random N-shot."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.path:
            raise OumiConfigError("DatasetSource.path cannot be empty.")

        prefix = self.path.split(":")[0]
        if prefix not in ("hf", "oumi"):
            file_path = Path(self.path)
            if file_path.suffix.lower() not in _SUPPORTED_DATASET_FILE_TYPES:
                raise OumiConfigError(
                    f"Unsupported dataset file type: {self.path}\n"
                    f"Supported file types: {_SUPPORTED_DATASET_FILE_TYPES}"
                )

        # Validate dynamic sampling configuration
        if self.num_shots is not None and self.num_shots > 1:
            if not self.id:
                raise OumiConfigError(
                    "DatasetSource.id must be set when num_shots > 1 "
                    "for dynamic sampling."
                )


class SegmentationStrategy(str, Enum):
    """Segmentation strategies."""

    TOKENS = "tokens"
    """Segment the document via tokens."""


@dataclass
class DocumentSegmentationParams:
    """Segmentation parameters to be used when segmenting the document."""

    id: str
    """ID to be used when referencing the document segment during synthesis."""

    segmentation_strategy: SegmentationStrategy = SegmentationStrategy.TOKENS
    """Type of segmentation to be used."""

    tokenizer: str = "openai-community/gpt2"
    """Tokenizer to be used for segmentation.

    Tokenizers can be specified by their HuggingFace Hub ID or by direct file path.
    If not specified, will use the GPT-2 tokenizer from the HuggingFace Hub."""

    segment_length: int = 2048
    """Length of each segment, dependent on the segmentation strategy."""

    segment_overlap: int = 0
    """Overlap between segments. Must be less than segment_length."""

    keep_original_text: bool = False
    """Whether to keep the original text of the document."""

    def __post_init__(self):
        """Verifies/populates params."""
        if self.segment_length <= 0:
            raise OumiConfigError("Segment length must be positive.")
        if self.segment_overlap < 0:
            raise OumiConfigError("Segment overlap must be non-negative.")
        if self.segment_overlap >= self.segment_length:
            raise OumiConfigError("Segment overlap must be less than segment length.")
        if self.segmentation_strategy == SegmentationStrategy.TOKENS:
            if not self.tokenizer:
                raise OumiConfigError(
                    "DocumentSegmentationParams.tokenizer cannot be empty when "
                    "segmentation_strategy is TOKENS."
                )


@dataclass
class DocumentSource:
    """Documents for synthesis.

    Modes:
      - num_shots=None/1: Round-robin, reference as {id}
      - num_shots>1: Random N-shot, reference as {id[i]}

    Example (dynamic): id="context", num_shots=2 → {context[0]}, {context[1]}
    Supports file/directory paths. Use segmentation_params to chunk documents.
    """

    path: str
    """Path to document source (file or directory)."""

    id: str
    """ID for referencing in templates. Required."""

    segmentation_params: DocumentSegmentationParams | None = None
    """Segmentation config. None = use whole document."""

    num_shots: int | None = None
    """None/1: round-robin. >1: random N-shot."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.path:
            raise OumiConfigError("DocumentSource.path cannot be empty.")
        if not self.id:
            raise OumiConfigError("DocumentSource.id cannot be empty.")


@dataclass
class ExampleSource:
    """Inline examples for synthesis.

    Modes:
      - num_shots=None/1: Round-robin, reference as {field}
      - num_shots>1: Random N-shot, reference as {id[i].field}

    Example (dynamic): id="examples", num_shots=2 → {examples[0].field}
    """

    examples: list[dict[str, Any]]
    """List of example dicts. All must have same keys."""

    id: str | None = None
    """Required when num_shots > 1 for dynamic sampling."""

    num_shots: int | None = None
    """None/1: round-robin. >1: random N-shot sampling."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.examples:
            raise OumiConfigError("ExampleSource.examples cannot be empty.")

        keys = self.examples[0].keys()
        for example in self.examples:
            if example.keys() != keys:
                raise OumiConfigError("All examples must have the same keys.")

        # Validate dynamic sampling configuration
        if self.num_shots is not None and self.num_shots > 1:
            if not self.id:
                raise OumiConfigError(
                    "ExampleSource.id must be set when num_shots > 1 "
                    "for dynamic sampling."
                )


@dataclass
class SampledAttributeValue:
    """Value to be sampled for the attribute."""

    id: str
    """ID to be used when referencing the attribute value during synthesis."""

    name: str
    """Plaintext name of the attribute value.
    Referenced as {attribute_id}"""

    description: str
    """Description of the attribute value.
    Referenced as {attribute_id.description}"""

    sample_rate: float | None = None
    """Sample rate for the attribute value. If not specified, will assume uniform
    sampling among possible values."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError("SampledAttributeValue.id cannot be empty.")
        if not self.name:
            raise OumiConfigError("SampledAttributeValue.name cannot be empty.")
        if not self.description:
            raise OumiConfigError("SampledAttributeValue.description cannot be empty.")
        if self.sample_rate is not None and (
            self.sample_rate < 0 or self.sample_rate > 1
        ):
            raise OumiConfigError(
                "SampledAttributeValue.sample_rate must be between 0 and 1."
            )


@dataclass
class SampledAttribute:
    """Attributes to be sampled across the dataset."""

    id: str
    """ID to be used when referencing the attribute during synthesis."""

    name: str
    """Plaintext name of the attribute. Referenced as {id.parent}"""

    description: str
    """Description of the attribute. Referenced as {id.parent.description}"""

    possible_values: list[SampledAttributeValue]
    """Values to be sampled for the attribute."""

    def get_value_distribution(self) -> dict[str, float]:
        """Get the distribution of attribute values."""
        value_distribution = {}
        for value in self.possible_values:
            value_distribution[value.id] = value.sample_rate
        return value_distribution

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError("SampledAttribute.id cannot be empty.")
        if not self.name:
            raise OumiConfigError("SampledAttribute.name cannot be empty.")
        if not self.description:
            raise OumiConfigError("SampledAttribute.description cannot be empty.")
        if not self.possible_values:
            raise OumiConfigError("SampledAttribute.possible_values cannot be empty.")

        value_ids = []
        sample_rates = []
        for value in self.possible_values:
            value_ids.append(value.id)
            sample_rates.append(value.sample_rate)

        value_ids_set = set(value_ids)
        if len(value_ids) != len(value_ids_set):
            raise OumiConfigError(
                "SampledAttribute.possible_values must have unique IDs."
            )

        # Normalize sample rates
        normalized_sample_rates = []
        undefined_sample_rate_count = 0
        defined_sample_rate = 0.0

        for sample_rate in sample_rates:
            if sample_rate is not None:
                defined_sample_rate += sample_rate
            else:
                undefined_sample_rate_count += 1

        if defined_sample_rate > 1.0 and not math.isclose(defined_sample_rate, 1.0):
            raise OumiConfigError(
                "SampledAttribute.possible_values must sum to at most 1.0."
            )

        # Assign remaining sample rate to undefined sample rates
        remaining_sample_rate = max(0.0, 1.0 - defined_sample_rate)
        for sample_rate in sample_rates:
            if sample_rate is None:
                normalized_sample_rates.append(
                    remaining_sample_rate / undefined_sample_rate_count
                )
            else:
                normalized_sample_rates.append(sample_rate)

        # Update sample rates
        for i, sample_rate in enumerate(normalized_sample_rates):
            self.possible_values[i].sample_rate = sample_rate


@dataclass
class AttributeCombination:
    """Sampling rates for combinations of attributes."""

    combination: dict[str, str]
    """Combination of attribute values to be used."""

    sample_rate: float
    """Sample rate for the combination."""

    def __post_init__(self):
        """Verifies/populates params."""
        if self.sample_rate < 0 or self.sample_rate > 1:
            raise OumiConfigError(
                "AttributeCombination.sample_rate must be between 0 and 1."
            )
        if not self.combination:
            raise OumiConfigError("AttributeCombination.combination cannot be empty.")

        for key, value in self.combination.items():
            if not key:
                raise OumiConfigError(
                    "AttributeCombination.combination key cannot be empty."
                )
            if not value:
                raise OumiConfigError(
                    "AttributeCombination.combination value cannot be empty."
                )

        if len(self.combination.keys()) <= 1:
            raise OumiConfigError(
                "AttributeCombination.combination must have at least two keys."
            )


@dataclass
class GeneratedAttributePostprocessingParams:
    """Postprocessing parameters for generated attributes."""

    id: str
    """ID to be used when referencing the postprocessing parameters during synthesis."""

    keep_original_text_attribute: bool = True
    """Whether to keep the original text of the generated attribute.
    If True, the original text will be returned as an attribute.
    If False, the original text will be discarded."""

    cut_prefix: str | None = None
    """Cut off value before and including prefix."""

    cut_suffix: str | None = None
    """Cut off value after and including suffix."""

    regex: str | None = None
    """Regex to be used to pull out the value from the generated text."""

    strip_whitespace: bool = True
    """Whether to strip whitespace from the value."""

    added_prefix: str | None = None
    """Prefix to be added to the value."""

    added_suffix: str | None = None
    """Suffix to be added to the value."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError(
                "GeneratedAttributePostprocessingParams.id cannot be empty."
            )

        if self.regex:
            try:
                re.compile(self.regex)
            except Exception as e:
                raise OumiConfigError(
                    f"Error compiling GeneratedAttributePostprocessingParams.regex: {e}"
                )


@dataclass
class GeneratedAttribute:
    """Attributes to be generated."""

    id: str
    """ID to be used when referencing the attribute during synthesis."""

    instruction_messages: list[TextMessage]
    """List of messages providing instructions for generating this attribute."""

    postprocessing_params: GeneratedAttributePostprocessingParams | None = None
    """Postprocessing parameters for the generated attribute."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError("GeneratedAttribute.id cannot be empty.")
        if not self.instruction_messages:
            raise OumiConfigError(
                "GeneratedAttribute.instruction_messages cannot be empty."
            )
        if self.postprocessing_params:
            if self.id == self.postprocessing_params.id:
                raise OumiConfigError(
                    "GeneratedAttribute.id and "
                    "GeneratedAttributePostprocessingParams.id "
                    "cannot be the same."
                )


@dataclass
class MultiTurnAttribute:
    """Attributes that enable multi-turn interactions."""

    id: str
    """Unique identifier for the attribute."""

    min_turns: int
    """Minimum number of turns (rounds) -- one round is a user message plus an
    assistant reply."""

    max_turns: int
    """Maximum number of turns (rounds) -- one round is a user message plus an
    assistant reply."""

    role_instruction_messages: dict[Role, str]
    """Per-role instruction template for generating a turn."""

    output_system_prompt: str | None = None
    """System prompt prepended to the final output conversation."""

    conversation_planner: str | None = None
    """Optional planner for generating a conversation plan before turn generation.

    Allows user to specify custom instructions for the planner while planning
    out the conversation."""

    available_environments: list[str] = field(default_factory=list)
    """List of environment ids availabe in this conversation."""

    available_tools: list[str] = field(default_factory=list)
    """List of tool ids available in this conversation."""

    max_consecutive_tool_turns: int = 50
    """Circuit breaker on consecutive tool-using assistant turns.

    A parallel batch of tool calls counts as one turn.
    """

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError("MultiTurnAttribute.id cannot be empty.")
        if self.role_instruction_messages:
            normalized_role_messages: dict[Role, str] = {}
            for role_key, persona in self.role_instruction_messages.items():
                if isinstance(role_key, Role):
                    normalized_role = role_key
                elif isinstance(role_key, str):
                    try:
                        normalized_role = Role[role_key.upper()]
                    except KeyError:
                        try:
                            normalized_role = Role(role_key)
                        except ValueError as exc:
                            raise OumiConfigError(
                                "MultiTurnAttribute.role_instruction_messages contains "
                                f"unknown role: {role_key}"
                            ) from exc
                else:
                    raise OumiConfigError(
                        "MultiTurnAttribute.role_instruction_messages keys must be "
                        "Role or str values."
                    )

                if not isinstance(persona, str):
                    raise OumiConfigError(
                        "MultiTurnAttribute.role_instruction_messages values must "
                        "be strings."
                    )

                normalized_role_messages[normalized_role] = persona

            self.role_instruction_messages = normalized_role_messages
        if self.min_turns < 1:
            raise OumiConfigError("MultiTurnAttribute.min_turns must be at least 1.")
        if self.max_turns is not None and self.max_turns < self.min_turns:
            raise OumiConfigError(
                "MultiTurnAttribute.max_turns must be greater than or equal to "
                "min_turns."
            )
        if not self.role_instruction_messages:
            raise OumiConfigError(
                "MultiTurnAttribute.role_instruction_messages cannot be empty."
            )

        required_roles = [Role.USER, Role.ASSISTANT]
        for role in required_roles:
            if role not in self.role_instruction_messages:
                raise OumiConfigError(
                    "MultiTurnAttribute.role_instruction_messages must define "
                    f"instructions for role: {role}"
                )
            if not self.role_instruction_messages[role]:
                raise OumiConfigError(
                    "MultiTurnAttribute.role_instruction_messages must include "
                    f"a non-empty persona for role: {role}"
                )
        if self.output_system_prompt is not None:
            if (
                not isinstance(self.output_system_prompt, str)
                or not self.output_system_prompt
            ):
                raise OumiConfigError(
                    "MultiTurnAttribute.output_system_prompt must be a non-empty "
                    "string."
                )

        if self.available_tools is not None:
            if not isinstance(self.available_tools, list):
                raise ValueError(
                    "MultiTurnAttribute.available_tools must be a list of tool names."
                )
            for tool in self.available_tools:
                if not isinstance(tool, str):
                    raise ValueError(
                        "MultiTurnAttribute.available_tools must be a list of strings."
                    )
        if self.available_environments is not None:
            if not isinstance(self.available_environments, list):
                raise ValueError(
                    "MultiTurnAttribute.available_environments must be a list of "
                    "environment ids."
                )
            for environment in self.available_environments:
                if not isinstance(environment, str):
                    raise ValueError(
                        "MultiTurnAttribute.available_environments must be a list "
                        "of strings."
                    )


class TransformationType(str, Enum):
    """Types of transformation strategies."""

    STRING = "string"
    LIST = "list"
    DICT = "dict"
    CHAT = "chat"


@dataclass
class TransformationStrategy:
    """Discriminated union for transformation strategies that works with OmegaConf."""

    type: TransformationType
    """The type of transformation strategy."""

    # For string transformations
    string_transform: str | None = None
    """String transformation template (used when type=STRING)."""

    # For list transformations
    list_transform: list[str] | None = None
    """List of transforms for each element (used when type=LIST)."""

    # For dict transformations
    dict_transform: dict[str, str] | None = None
    """Mapping of dictionary keys to their transforms (used when type=DICT)."""

    # For chat transformations
    chat_transform: TextConversation | None = None
    """Chat transform for chat messages (used when type=CHAT)."""

    def __post_init__(self):
        """Verifies/populates params based on the type."""
        if self.type == TransformationType.STRING:
            if self.string_transform is None or self.string_transform == "":
                raise OumiConfigError(
                    "string_transform cannot be empty when type=STRING"
                )
            # Clear other fields
            self.list_transform = None
            self.dict_transform = None
            self.chat_transform = None

        elif self.type == TransformationType.LIST:
            if not self.list_transform or len(self.list_transform) == 0:
                raise OumiConfigError("list_transform cannot be empty when type=LIST")
            # Clear other fields
            self.string_transform = None
            self.dict_transform = None
            self.chat_transform = None

        elif self.type == TransformationType.DICT:
            if not self.dict_transform or len(self.dict_transform) == 0:
                raise OumiConfigError("dict_transform cannot be empty when type=DICT")
            # Clear other fields
            self.string_transform = None
            self.list_transform = None
            self.chat_transform = None

        elif self.type == TransformationType.CHAT:
            if not self.chat_transform or len(self.chat_transform.messages) == 0:
                raise OumiConfigError("chat_transform cannot be empty when type=CHAT")

            messages = self.chat_transform.messages
            for message in messages:
                content = message.content
                if not isinstance(content, str):
                    raise OumiConfigError(
                        "chat_transform message content must be a string"
                    )
                if not content:
                    raise OumiConfigError(
                        "chat_transform message content cannot be empty"
                    )

            # Clear other fields
            self.string_transform = None
            self.list_transform = None
            self.dict_transform = None


@dataclass
class TransformedAttribute:
    """Transformation of existing attributes."""

    id: str
    """ID to be used when referencing the transformed attribute during synthesis."""

    transformation_strategy: TransformationStrategy
    """Strategy to be used for the transformation."""

    def __post_init__(self):
        """Verifies/populates params."""
        if not self.id:
            raise OumiConfigError("TransformedAttribute.id cannot be empty.")

        if not isinstance(self.transformation_strategy, TransformationStrategy):
            raise OumiConfigError(
                "TransformedAttribute.transformation_strategy must be a "
                f"TransformationStrategy, got {type(self.transformation_strategy)}"
            )

    def get_strategy(self) -> TransformationStrategy:
        """Get the strategy for the transformation."""
        return self.transformation_strategy


@dataclass
class GeneralSynthesisParams(BaseParams):
    """General synthesis parameters.

    Template Placeholders for Attribute References:
        In instruction messages and transformation templates, you can reference
        attributes using the following syntax:

        Simple field access:
            {field} - Value from a dataset, document, or example source

        Sampled attributes (from sampled_attributes):
            {attr_id} or {attr_id.name} - Sampled attribute value name
            {attr_id.description} - Sampled attribute value description
            {attr_id.parent} or {attr_id.parent.name} - Sampled attribute name
            {attr_id.parent.description} - Sampled attribute description

        Dynamic sampling (when num_shots > 1):
            {source_id[0].field} - Access specific item from dynamically sampled
                                   source (dataset, document, or example)
    """

    input_data: list[DatasetSource] | None = None
    """Datasets whose rows and columns will be used in synthesis.

    Rows will be enumerated during sampling, and columns can be referenced as attributes
    when generating new attributes."""

    input_documents: list[DocumentSource] | None = None
    """Documents to be used in synthesis.

    Documents will be enumerated during sampling, and both documents and document
    segments can be referenced as attributes when generating new attributes."""

    input_examples: list[ExampleSource] | None = None
    """In-line examples to be used in synthesis.

    Examples will be enumerated during sampling, and attributes can be referenced as
    attributes when generating new attributes."""

    sampled_attributes: list[SampledAttribute] | None = None
    """Attributes to be varied across the dataset.

    Attributes each have a set of possible values which will be randomly sampled
    according to their sample rate. If no sample rate is specified, a uniform
    distribution is used. Sample rates must sum to <= 1.0. Any attributes that do not
    have a sample rate will be given a uniform sample rate equal to whatever remains.

    For example, if there are 3 attributes with sample rates of 0.5, 0.3, and 0.2,
    the total sample rate is 1.0. The first attribute will be sampled 50% of the time,
    the second attribute will be sampled 30% of the time, and the third attribute will
    be sampled 20% of the time. If the last two attributes have no sample rate, they
    will be sampled 25% of the time each as (1.0 - 0.5) / 2 = 0.25."""

    combination_sampling: list[AttributeCombination] | None = None
    """Sampling rates for combinations of attributes.

    Each combination is a dictionary of attribute IDs to their values. The sample rate
    is the probability of sampling this combination. The sample rate of all combinations
    must sum to <= 1.0."""

    generated_attributes: list[GeneratedAttribute] | None = None
    """Attributes to be generated.

    Generated attributes are created by running a chat with the model. The chat is
    specified by a list of messages. The messages will be populated with attribute
    values specific to that data point. The output of the chat is the generated
    attribute.

    For example, if one of the previous attributes is "name", and you use the following
    instruction messages::

        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "How do you pronounce the name {name}?"}
        ]

    Then assuming your data point has a value of "Oumi" for the "name" attribute, the
    chat will be run with the following messages::

        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "How do you pronounce the name Oumi?"}
        ]

    The model's response to these messages will be the value of the "name" attribute
    for that data point."""

    multiturn_attributes: list[MultiTurnAttribute] | None = None
    """Multi-turn conversations to be generated.

    Unlike generated_attributes which produce scalar values and process all samples
    per attribute (batch-first), multiturn_attributes generate variable-length
    conversations and process each sample completely before moving to the next
    (sample-first). This enables natural conversation flow with proper context
    threading.

    Multi-turn attributes can reference any previously defined attributes
    (sampled, generated, or from input sources) using {placeholder} syntax
    in their persona prompts.

    For example, if you have a sampled attribute "customer_type" and a generated
    attribute "issue", you can define a multiturn_attribute with personas
    that reference them::

        user_persona:
            role: USER
            system_prompt: "You are a {customer_type} customer. Your issue: {issue}."

        assistant_persona:
            role: ASSISTANT
            system_prompt: "You are a helpful support agent."

    The conversation length is controlled by min_turns and max_turns, which count
    rounds (user+assistant exchanges). The output is a list of message
    dictionaries::

        [
            {"role": "user", "content": "I need help with my order."},
            {"role": "assistant",
            "content": "I'd be happy to help. What's your order number?"},
            {"role": "user", "content": "It's 12345."},
            {"role": "assistant", "content": "I found it. How can I assist you?"}
        ]
    """

    transformed_attributes: list[TransformedAttribute] | None = None
    """Transformation of existing attributes.

    Transformed attributes involve no model interaction and instead are for the
    convenience of transforming parts of your data into a new form.

    For example, if you have "prompt" and "response" attributes, you can create a
    "chat" attribute by transforming the "prompt" and "response" attributes into a
    chat message::

        [
            {"role": "user", "content": "{prompt}"},
            {"role": "assistant", "content": "{response}"}
        ]

    """

    passthrough_attributes: list[str] | None = None
    """When specified, will ONLY pass through these attributes in final output.
    If left unspecified, all attributes are saved. If an attribute is specified in
    passthrough_attributes but doesn't exist, it will be ignored."""

    def _get_reserved_attribute_ids(self) -> set[str]:
        """Get the set of attribute IDs reserved for multiturn synthesis."""
        reserved = {"target_turns", "current_turn"}
        if self.multiturn_attributes:
            for multiturn_attribute in self.multiturn_attributes:
                reserved.add(f"{multiturn_attribute.id}_plan")
        return reserved

    def _check_attribute_ids(self, attribute_ids: set[str], id: str):
        """Check if the attribute ID is already in the set."""
        if id in self._reserved_attribute_ids:
            raise OumiConfigError(
                f"Attribute ID '{id}' is reserved for multiturn synthesis "
                "and cannot be used. Please choose a different attribute ID."
            )
        if id in attribute_ids:
            raise OumiConfigError(
                f"Attribute ID '{id}' is used more than once. "
                "Each attribute ID must be unique across all sources "
                "(datasets, documents, examples, sampled, generated, "
                "and transformed attributes)."
            )
        attribute_ids.add(id)

    def _check_dataset_source_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from dataset sources for uniqueness."""
        if not self.input_data:
            self.input_data = None
            return

        for dataset_source in self.input_data:
            if dataset_source.attribute_map:
                for new_key in dataset_source.attribute_map.values():
                    self._check_attribute_ids(all_attribute_ids, new_key)

    def _check_document_source_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from document sources for uniqueness."""
        if not self.input_documents:
            self.input_documents = None
            return

        for document_source in self.input_documents:
            if not document_source.segmentation_params:
                continue

            seg_key = document_source.segmentation_params.id
            self._check_attribute_ids(all_attribute_ids, seg_key)

    def _check_example_source_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from example sources for uniqueness."""
        if not self.input_examples:
            self.input_examples = None
            return

        for example_source in self.input_examples:
            if example_source.num_shots is not None and example_source.num_shots > 1:
                if example_source.id is not None:
                    self._check_attribute_ids(all_attribute_ids, example_source.id)
            else:
                example_keys = example_source.examples[0].keys()
                for new_key in example_keys:
                    self._check_attribute_ids(all_attribute_ids, new_key)

    def _check_sampled_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from sampled attributes for uniqueness."""
        if not self.sampled_attributes:
            self.sampled_attributes = None
            return

        for sampled_attribute in self.sampled_attributes:
            attribute_id = sampled_attribute.id
            self._check_attribute_ids(all_attribute_ids, attribute_id)

    def _check_generated_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from generated attributes for uniqueness."""
        if not self.generated_attributes:
            self.generated_attributes = None
            return

        for generated_attribute in self.generated_attributes:
            attribute_id = generated_attribute.id
            self._check_attribute_ids(all_attribute_ids, attribute_id)
            if generated_attribute.postprocessing_params:
                postprocessing_id = generated_attribute.postprocessing_params.id
                self._check_attribute_ids(all_attribute_ids, postprocessing_id)

    def _check_transformed_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from transformed attributes for uniqueness."""
        if not self.transformed_attributes:
            self.transformed_attributes = None
            return

        for transformed_attribute in self.transformed_attributes:
            attribute_id = transformed_attribute.id
            self._check_attribute_ids(all_attribute_ids, attribute_id)

    def _check_multiturn_attribute_ids(self, all_attribute_ids: set[str]) -> None:
        """Check attribute IDs from multiturn attributes for uniqueness."""
        if not self.multiturn_attributes:
            self.multiturn_attributes = None
            return

        for multiturn_attribute in self.multiturn_attributes:
            attribute_id = multiturn_attribute.id
            self._check_attribute_ids(all_attribute_ids, attribute_id)

    def _check_combination_sampling_sample_rates(self) -> None:
        """Validate that the combination sample rates are <= 1.0."""
        if not self.combination_sampling:
            self.combination_sampling = None
            return

        sample_rates = [
            combination.sample_rate for combination in self.combination_sampling
        ]
        total_sample_rate = sum(sample_rates)
        if total_sample_rate > 1.0 and not math.isclose(total_sample_rate, 1.0):
            raise OumiConfigError(
                "Combination sampling rates must sum to 1.0 or less, "
                f"but the current total is {total_sample_rate:.2f}. "
                "Please reduce the sample rates."
            )

    def _check_passthrough_attribute_ids(self) -> None:
        """Validate that passthrough attributes are non-empty when defined."""
        if not self.passthrough_attributes:
            self.passthrough_attributes = None
            return

    def __post_init__(self):
        """Verifies/populates params."""
        self._reserved_attribute_ids = self._get_reserved_attribute_ids()
        all_attribute_ids = set()
        self._check_dataset_source_attribute_ids(all_attribute_ids)
        self._check_document_source_attribute_ids(all_attribute_ids)
        self._check_example_source_attribute_ids(all_attribute_ids)
        self._check_sampled_attribute_ids(all_attribute_ids)
        self._check_generated_attribute_ids(all_attribute_ids)
        self._check_multiturn_attribute_ids(all_attribute_ids)
        self._check_transformed_attribute_ids(all_attribute_ids)
        self._check_passthrough_attribute_ids()
        self._check_combination_sampling_sample_rates()
