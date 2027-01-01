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

from unittest.mock import Mock

import pytest

from oumi.core.configs.params.synthesis_params import (
    AttributeCombination,
    DatasetSource,
    DocumentSegmentationParams,
    DocumentSource,
    ExampleSource,
    GeneralSynthesisParams,
    GeneratedAttribute,
    MultiTurnAttribute,
    SampledAttribute,
    SampledAttributeValue,
    SegmentationStrategy,
    TextConversation,
    TextMessage,
    TransformationStrategy,
    TransformationType,
    TransformedAttribute,
)
from oumi.core.types.conversation import Role
from oumi.exceptions import OumiConfigError


def test_dataset_source_valid():
    # Test valid file types
    valid_paths = [
        "data.jsonl",
        "data.json",
        "data.csv",
        "data.parquet",
        "data.tsv",
    ]
    for path in valid_paths:
        ds = DatasetSource(path=path)
        assert ds.path == path

    # Test HuggingFace paths
    ds = DatasetSource(path="hf:repo/dataset")
    assert ds.path == "hf:repo/dataset"

    # Test Oumi paths
    ds = DatasetSource(path="oumi:dataset_id")
    assert ds.path == "oumi:dataset_id"

    ds = DatasetSource(path="data.jsonl", attribute_map={"original_name": "new_name"})
    assert ds.attribute_map == {"original_name": "new_name"}


def test_dataset_source_invalid():
    with pytest.raises(OumiConfigError, match="DatasetSource.path cannot be empty."):
        DatasetSource(path="")

    with pytest.raises(OumiConfigError, match="Unsupported dataset file type:"):
        DatasetSource(path="data.txt")

    with pytest.raises(
        OumiConfigError, match="DatasetSource.id must be set when num_shots > 1"
    ):
        DatasetSource(path="hf:repo/dataset", num_shots=3)

    with pytest.raises(
        OumiConfigError, match="DatasetSource.id must be set when num_shots > 1"
    ):
        DatasetSource(path="oumi:dataset_id", num_shots=3)

    ds = DatasetSource(path="hf:repo/dataset", id="my_hf_ds", num_shots=3)
    assert ds.id == "my_hf_ds"
    assert ds.num_shots == 3


def test_document_segmentation_params_valid():
    # Test default values
    params = DocumentSegmentationParams(id="test")
    assert params.id == "test"
    assert params.segmentation_strategy == SegmentationStrategy.TOKENS
    assert params.segment_length == 2048
    assert params.segment_overlap == 0
    assert params.keep_original_text is False

    # Test custom values
    params = DocumentSegmentationParams(
        id="test",
        segmentation_strategy=SegmentationStrategy.TOKENS,
        segment_length=1024,
        segment_overlap=256,
        keep_original_text=True,
    )
    assert params.segment_length == 1024
    assert params.segment_overlap == 256
    assert params.keep_original_text is True


def test_document_segmentation_params_invalid():
    # Test overlap >= length
    with pytest.raises(
        OumiConfigError, match="Segment overlap must be less than segment length"
    ):
        DocumentSegmentationParams(id="test", segment_length=100, segment_overlap=100)

    # Test negative overlap
    with pytest.raises(OumiConfigError, match="Segment overlap must be non-negative"):
        DocumentSegmentationParams(id="test", segment_overlap=-1)

    # Test non-positive length
    with pytest.raises(OumiConfigError, match="Segment length must be positive"):
        DocumentSegmentationParams(id="test", segment_length=0)


def test_document_source_valid():
    # Test minimal valid case
    doc = DocumentSource(path="doc.txt", id="test")
    assert doc.path == "doc.txt"
    assert doc.id == "test"
    assert doc.segmentation_params is None

    # Test with segmentation params
    seg_params = DocumentSegmentationParams(id="seg_test")
    doc = DocumentSource(path="doc.txt", id="test", segmentation_params=seg_params)
    assert doc.segmentation_params == seg_params


def test_document_source_invalid():
    # Test empty path
    with pytest.raises(OumiConfigError, match="DocumentSource.path cannot be empty"):
        DocumentSource(path="", id="test")

    # Test empty id
    with pytest.raises(OumiConfigError, match="DocumentSource.id cannot be empty"):
        DocumentSource(path="doc.txt", id="")


def test_example_source_valid():
    # Test valid examples
    examples = [
        {"field1": "value1", "field2": "value2"},
        {"field1": "value3", "field2": "value4"},
    ]
    es = ExampleSource(examples=examples)
    assert es.examples == examples


def test_example_source_invalid():
    # Test empty examples
    with pytest.raises(OumiConfigError, match="ExampleSource.examples cannot be empty"):
        ExampleSource(examples=[])

    # Test inconsistent keys
    with pytest.raises(OumiConfigError, match="All examples must have the same keys"):
        ExampleSource(
            examples=[
                {"field1": "value1", "field2": "value2"},
                {"field1": "value3", "field3": "value4"},
            ]
        )


def test_permutable_attribute_value_valid():
    # Test minimal valid case
    value = SampledAttributeValue(
        id="test", name="test_value", description="test description"
    )
    assert value.id == "test"
    assert value.name == "test_value"
    assert value.description == "test description"
    assert value.sample_rate is None

    # Test with sample rate
    value = SampledAttributeValue(
        id="test", name="test_value", description="test description", sample_rate=0.5
    )
    assert value.sample_rate == 0.5


def test_permutable_attribute_value_invalid():
    # Test empty id
    with pytest.raises(
        OumiConfigError,
        match="SampledAttributeValue.id cannot be empty",
    ):
        SampledAttributeValue(id="", name="test", description="test")

    # Test empty value
    with pytest.raises(
        OumiConfigError,
        match="SampledAttributeValue.name cannot be empty",
    ):
        SampledAttributeValue(id="test", name="", description="test")

    # Test empty description
    with pytest.raises(
        OumiConfigError, match="SampledAttributeValue.description cannot be empty"
    ):
        SampledAttributeValue(id="test", name="test", description="")

    # Test invalid sample rate
    with pytest.raises(
        OumiConfigError,
        match="SampledAttributeValue.sample_rate must be between 0 and 1",
    ):
        SampledAttributeValue(
            id="test", name="test", description="test", sample_rate=1.5
        )


def test_permutable_attribute_valid():
    # Test valid case with uniform sampling
    values = [
        SampledAttributeValue(id="v1", name="value1", description="desc1"),
        SampledAttributeValue(id="v2", name="value2", description="desc2"),
    ]
    attr = SampledAttribute(
        id="test",
        name="test_attr",
        description="test description",
        possible_values=values,
    )
    assert attr.id == "test"
    assert attr.name == "test_attr"
    assert attr.description == "test description"
    assert len(attr.possible_values) == 2
    # Check that sample rates were normalized
    assert all(v.sample_rate == 0.5 for v in attr.possible_values)

    # Test with explicit sample rates
    values = [
        SampledAttributeValue(
            id="v1", name="value1", description="desc1", sample_rate=0.3
        ),
        SampledAttributeValue(
            id="v2", name="value2", description="desc2", sample_rate=0.7
        ),
    ]
    attr = SampledAttribute(
        id="test",
        name="test_attr",
        description="test description",
        possible_values=values,
    )
    assert attr.possible_values[0].sample_rate == 0.3
    assert attr.possible_values[1].sample_rate == 0.7


def test_permutable_attribute_invalid():
    # Test empty id
    with pytest.raises(OumiConfigError, match="SampledAttribute.id cannot be empty"):
        SampledAttribute(
            id="",
            name="test",
            description="test",
            possible_values=[
                SampledAttributeValue(id="v1", name="value1", description="desc1")
            ],
        )

    # Test empty attribute
    with pytest.raises(OumiConfigError, match="SampledAttribute.name cannot be empty"):
        SampledAttribute(
            id="test",
            name="",
            description="test",
            possible_values=[
                SampledAttributeValue(id="v1", name="value1", description="desc1")
            ],
        )

    # Test empty description
    with pytest.raises(
        OumiConfigError, match="SampledAttribute.description cannot be empty"
    ):
        SampledAttribute(
            id="test",
            name="test",
            description="",
            possible_values=[
                SampledAttributeValue(id="v1", name="value1", description="desc1")
            ],
        )

    # Test empty possible values
    with pytest.raises(
        OumiConfigError, match="SampledAttribute.possible_values cannot be empty"
    ):
        SampledAttribute(id="test", name="test", description="test", possible_values=[])

    # Test duplicate value ids
    with pytest.raises(
        OumiConfigError, match="SampledAttribute.possible_values must have unique IDs"
    ):
        SampledAttribute(
            id="test",
            name="test",
            description="test",
            possible_values=[
                SampledAttributeValue(id="v1", name="value1", description="desc1"),
                SampledAttributeValue(id="v1", name="value2", description="desc2"),
            ],
        )

    # Test sample rates sum > 1
    with pytest.raises(
        OumiConfigError,
        match="SampledAttribute.possible_values must sum to at most 1.0",
    ):
        SampledAttribute(
            id="test",
            name="test",
            description="test",
            possible_values=[
                SampledAttributeValue(
                    id="v1", name="value1", description="desc1", sample_rate=0.6
                ),
                SampledAttributeValue(
                    id="v2", name="value2", description="desc2", sample_rate=0.6
                ),
            ],
        )


def test_sampled_attribute_valid_floating_point_precision():
    # Test floating point precision - values that sum to 1.0 but might have tiny errors
    # This should not raise an error due to epsilon tolerance (1e-6)
    # Using 0.1 which has a known floating point representation error
    # When added directly: 0.1 + 0.1 + ... (10 times) != 1.0 exactly
    # The error is ~1.1e-16, which is well within the 1e-6 epsilon tolerance
    values = [
        SampledAttributeValue(
            id="v1", name="value1", description="desc1", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v2", name="value2", description="desc2", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v3", name="value3", description="desc3", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v4", name="value4", description="desc4", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v5", name="value5", description="desc5", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v6", name="value6", description="desc6", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v7", name="value7", description="desc7", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v8", name="value8", description="desc8", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v9", name="value9", description="desc9", sample_rate=0.1
        ),
        SampledAttributeValue(
            id="v10", name="value10", description="desc10", sample_rate=0.1
        ),
    ]
    attr = SampledAttribute(
        id="test",
        name="test",
        description="test",
        possible_values=values,
    )
    # Should succeed without raising an error
    assert len(attr.possible_values) == 10


def test_attribute_combination_valid():
    # Test valid case with two keys
    combo = AttributeCombination(
        combination={"attr1": "value1", "attr2": "value2"}, sample_rate=0.5
    )
    assert combo.combination == {"attr1": "value1", "attr2": "value2"}
    assert combo.sample_rate == 0.5

    # Test valid case with more than two keys
    combo = AttributeCombination(
        combination={"attr1": "value1", "attr2": "value2", "attr3": "value3"},
        sample_rate=0.5,
    )
    assert combo.combination == {
        "attr1": "value1",
        "attr2": "value2",
        "attr3": "value3",
    }
    assert combo.sample_rate == 0.5


def test_attribute_combination_invalid():
    # Test invalid sample rate
    with pytest.raises(
        OumiConfigError,
        match="AttributeCombination.sample_rate must be between 0 and 1",
    ):
        AttributeCombination(combination={"attr1": "value1"}, sample_rate=1.5)

    # Test single key combination
    with pytest.raises(
        OumiConfigError,
        match="AttributeCombination.combination must have at least two keys",
    ):
        AttributeCombination(combination={"attr1": "value1"}, sample_rate=0.5)

    # Test empty combination
    with pytest.raises(
        OumiConfigError, match="AttributeCombination.combination cannot be empty"
    ):
        AttributeCombination(combination={}, sample_rate=0.5)

    # Test empty key
    with pytest.raises(
        OumiConfigError, match="AttributeCombination.combination key cannot be empty"
    ):
        AttributeCombination(combination={"": "value1"}, sample_rate=0.5)

    # Test empty value
    with pytest.raises(
        OumiConfigError, match="AttributeCombination.combination value cannot be empty"
    ):
        AttributeCombination(combination={"attr1": ""}, sample_rate=0.5)


def test_generated_attribute_valid():
    # Test valid case
    messages = [
        TextMessage(role=Role.SYSTEM, content="System message"),
        TextMessage(role=Role.USER, content="User message"),
    ]
    attr = GeneratedAttribute(id="test", instruction_messages=messages)
    assert attr.id == "test"
    assert attr.instruction_messages == messages
    assert attr.postprocessing_params is None


def test_generated_attribute_invalid():
    # Test empty id
    messages = [TextMessage(role=Role.SYSTEM, content="System message")]

    with pytest.raises(OumiConfigError, match="GeneratedAttribute.id cannot be empty"):
        GeneratedAttribute(id="", instruction_messages=messages)

    # Test None instruction messages
    with pytest.raises(
        OumiConfigError, match="GeneratedAttribute.instruction_messages cannot be empty"
    ):
        GeneratedAttribute(
            id="test",
            instruction_messages=None,  # type: ignore
        )


def test_multiturn_attribute_invalid_min_turns():
    with pytest.raises(
        OumiConfigError, match="MultiTurnAttribute.min_turns must be at least 1."
    ):
        MultiTurnAttribute(
            id="conversation",
            min_turns=0,
            max_turns=2,
            role_instruction_messages={
                Role.USER: "You are a user.",
                Role.ASSISTANT: "You are an assistant.",
            },
        )


def test_multiturn_attribute_invalid_max_turns():
    with pytest.raises(
        OumiConfigError,
        match=(
            "MultiTurnAttribute.max_turns must be greater than or equal to min_turns."
        ),
    ):
        MultiTurnAttribute(
            id="conversation",
            min_turns=2,
            max_turns=1,
            role_instruction_messages={
                Role.USER: "You are a user.",
                Role.ASSISTANT: "You are an assistant.",
            },
        )


def test_multiturn_attribute_invalid_output_system_prompt():
    with pytest.raises(
        OumiConfigError,
        match="MultiTurnAttribute.output_system_prompt must be a non-empty string.",
    ):
        MultiTurnAttribute(
            id="conversation",
            min_turns=1,
            max_turns=2,
            role_instruction_messages={
                Role.USER: "You are a user.",
                Role.ASSISTANT: "You are an assistant.",
            },
            output_system_prompt="",
        )


def test_multiturn_attribute_missing_role_instructions():
    with pytest.raises(
        OumiConfigError,
        match="MultiTurnAttribute.role_instruction_messages must define instructions",
    ):
        MultiTurnAttribute(
            id="conversation",
            min_turns=1,
            max_turns=2,
            role_instruction_messages={
                Role.USER: "You are a user.",
            },
        )


def test_multiturn_attribute_empty_role_instructions():
    with pytest.raises(
        OumiConfigError,
        match=(
            "MultiTurnAttribute.role_instruction_messages must include a "
            "non-empty persona"
        ),
    ):
        MultiTurnAttribute(
            id="conversation",
            min_turns=1,
            max_turns=2,
            role_instruction_messages={
                Role.USER: "",
                Role.ASSISTANT: "You are an assistant.",
            },
        )


def test_list_transform_valid():
    # Test valid case
    transform = TransformationStrategy(
        type=TransformationType.LIST,
        list_transform=["transform1", "transform2"],
    )
    assert transform.list_transform == ["transform1", "transform2"]


def test_list_transform_invalid():
    # Test empty transforms
    with pytest.raises(
        OumiConfigError, match="list_transform cannot be empty when type=LIST"
    ):
        TransformationStrategy(type=TransformationType.LIST, list_transform=[])


def test_dict_transform_valid():
    # Test valid case
    transform = TransformationStrategy(
        type=TransformationType.DICT,
        dict_transform={"key1": "transform1", "key2": "transform2"},
    )
    assert transform.dict_transform == {"key1": "transform1", "key2": "transform2"}


def test_dict_transform_invalid():
    # Test empty transforms
    with pytest.raises(
        OumiConfigError, match="dict_transform cannot be empty when type=DICT"
    ):
        TransformationStrategy(type=TransformationType.DICT, dict_transform={})


def test_chat_transform_valid():
    # Test valid case
    messages = [
        TextMessage(role=Role.SYSTEM, content="System message"),
        TextMessage(role=Role.USER, content="User message"),
    ]
    conversation = TextConversation(messages=messages)

    transform = TransformationStrategy(
        type=TransformationType.CHAT, chat_transform=conversation
    )
    assert transform.chat_transform == conversation


def test_chat_transform_invalid():
    # Test empty messages list
    empty_conversation = TextConversation(messages=[])
    with pytest.raises(
        OumiConfigError,
        match="chat_transform cannot be empty when type=CHAT",
    ):
        TransformationStrategy(
            type=TransformationType.CHAT, chat_transform=empty_conversation
        )

    # Test non-string message content
    mock_message = Mock(spec=TextMessage)
    mock_message.content = 123
    mock_message.role = Role.SYSTEM
    conversation = TextConversation(messages=[mock_message])
    with pytest.raises(
        OumiConfigError,
        match="chat_transform message content must be a string",
    ):
        TransformationStrategy(
            type=TransformationType.CHAT, chat_transform=conversation
        )

    # Test empty message content
    conversation = TextConversation(
        messages=[TextMessage(role=Role.SYSTEM, content="")]
    )
    with pytest.raises(
        OumiConfigError,
        match="chat_transform message content cannot be empty",
    ):
        TransformationStrategy(
            type=TransformationType.CHAT, chat_transform=conversation
        )


def test_transformed_attribute_valid():
    # Test valid case
    attr = TransformedAttribute(
        id="test",
        transformation_strategy=TransformationStrategy(
            type=TransformationType.LIST, list_transform=["transform1"]
        ),
    )
    assert attr.id == "test"
    assert isinstance(attr.transformation_strategy, TransformationStrategy)


def test_transformed_attribute_invalid():
    # Test empty id
    with pytest.raises(
        OumiConfigError,
        match="TransformedAttribute.id cannot be empty",
    ):
        TransformedAttribute(
            id="",
            transformation_strategy=TransformationStrategy(
                type=TransformationType.LIST, list_transform=["transform1"]
            ),
        )


def test_general_synthesis_params_valid():
    # Test minimal valid case
    params = GeneralSynthesisParams()
    assert params.input_data is None
    assert params.input_documents is None
    assert params.input_examples is None
    assert params.sampled_attributes is None
    assert params.combination_sampling is None
    assert params.generated_attributes is None
    assert params.transformed_attributes is None
    assert params.passthrough_attributes is None

    # Test with all optional fields
    params = GeneralSynthesisParams(
        input_data=[
            DatasetSource(path="data.jsonl", attribute_map={"attr1": "new_attr1"})
        ],
        input_documents=[DocumentSource(path="doc.txt", id="doc1")],
        input_examples=[ExampleSource(examples=[{"field1": "value1"}])],
        sampled_attributes=[
            SampledAttribute(
                id="attr1",
                name="test_attr",
                description="test desc",
                possible_values=[
                    SampledAttributeValue(
                        id="v1", name="value1", description="desc1", sample_rate=0.5
                    )
                ],
            )
        ],
        combination_sampling=[
            AttributeCombination(
                combination={"attr1": "value1", "attr2": "value2"}, sample_rate=0.5
            )
        ],
        generated_attributes=[
            GeneratedAttribute(
                id="gen1",
                instruction_messages=[
                    TextMessage(role=Role.SYSTEM, content="System message")
                ],
            )
        ],
        multiturn_attributes=[
            MultiTurnAttribute(
                id="conversation",
                min_turns=1,
                max_turns=2,
                role_instruction_messages={
                    Role.USER: "You are a user. Turn {current_turn}",
                    Role.ASSISTANT: "You are an assistant. Turn {current_turn}",
                },
                conversation_planner="Plan a {target_turns}-turn conversation.",
            )
        ],
        transformed_attributes=[
            TransformedAttribute(
                id="trans1",
                transformation_strategy=TransformationStrategy(
                    type=TransformationType.LIST, list_transform=["transform1"]
                ),
            )
        ],
        passthrough_attributes=["attr1", "attr2"],
    )
    assert params.combination_sampling is not None
    assert len(params.combination_sampling) == 1
    assert sum(c.sample_rate for c in params.combination_sampling) <= 1.0

    # Test valid combination sampling rates sum <= 1.0
    params = GeneralSynthesisParams(
        combination_sampling=[
            AttributeCombination(
                combination={"attr1": "val1", "attr2": "val2"}, sample_rate=0.5
            ),
            AttributeCombination(
                combination={"attr1": "val3", "attr2": "val4"}, sample_rate=0.4
            ),
        ]
    )
    assert params.combination_sampling is not None
    assert len(params.combination_sampling) == 2
    assert sum(c.sample_rate for c in params.combination_sampling) <= 1.0


def test_general_synthesis_params_empty_lists_normalized_to_none():
    """Empty lists should be treated as if the attribute was not provided (None)."""
    params = GeneralSynthesisParams(input_data=[])
    assert params.input_data is None

    params = GeneralSynthesisParams(input_documents=[])
    assert params.input_documents is None

    params = GeneralSynthesisParams(input_examples=[])
    assert params.input_examples is None

    params = GeneralSynthesisParams(sampled_attributes=[])
    assert params.sampled_attributes is None

    params = GeneralSynthesisParams(combination_sampling=[])
    assert params.combination_sampling is None

    params = GeneralSynthesisParams(generated_attributes=[])
    assert params.generated_attributes is None

    params = GeneralSynthesisParams(transformed_attributes=[])
    assert params.transformed_attributes is None

    params = GeneralSynthesisParams(multiturn_attributes=[])
    assert params.multiturn_attributes is None

    params = GeneralSynthesisParams(passthrough_attributes=[])
    assert params.passthrough_attributes is None


def test_general_synthesis_params_invalid():
    # Test duplicate attribute IDs
    with pytest.raises(
        OumiConfigError, match="Attribute ID 'new_attr1' is used more than once"
    ):
        GeneralSynthesisParams(
            input_data=[
                DatasetSource(path="data1.jsonl", attribute_map={"attr1": "new_attr1"}),
                DatasetSource(path="data2.jsonl", attribute_map={"attr1": "new_attr1"}),
            ]
        )

    reserved_ids = ["target_turns", "current_turn"]
    for reserved_id in reserved_ids:
        with pytest.raises(
            OumiConfigError,
            match=f"Attribute ID '{reserved_id}' is reserved for multiturn synthesis",
        ):
            GeneralSynthesisParams(
                generated_attributes=[
                    GeneratedAttribute(
                        id=reserved_id,
                        instruction_messages=[
                            TextMessage(role=Role.SYSTEM, content="System message"),
                        ],
                    )
                ]
            )

    with pytest.raises(
        OumiConfigError,
        match="Attribute ID 'conversation_plan' is reserved for multiturn synthesis",
    ):
        GeneralSynthesisParams(
            generated_attributes=[
                GeneratedAttribute(
                    id="conversation_plan",
                    instruction_messages=[
                        TextMessage(role=Role.SYSTEM, content="System message"),
                    ],
                )
            ],
            multiturn_attributes=[
                MultiTurnAttribute(
                    id="conversation",
                    min_turns=1,
                    max_turns=2,
                    role_instruction_messages={
                        Role.USER: "You are a user.",
                        Role.ASSISTANT: "You are an assistant.",
                    },
                )
            ],
        )

    with pytest.raises(
        OumiConfigError,
        match="Combination sampling rates must sum to 1.0 or less",
    ):
        GeneralSynthesisParams(
            combination_sampling=[
                AttributeCombination(
                    combination={"attr1": "val1", "attr2": "val2"}, sample_rate=0.6
                ),
                AttributeCombination(
                    combination={"attr1": "val3", "attr2": "val4"}, sample_rate=0.5
                ),
            ]
        )


def test_general_synthesis_params_dynamic_example_source_id_collision():
    sampled_attr = SampledAttribute(
        id="topic",
        name="Topic",
        description="Topic description",
        possible_values=[
            SampledAttributeValue(
                id="science", name="Science", description="Science topics"
            )
        ],
    )

    with pytest.raises(
        OumiConfigError, match="Attribute ID 'topic' is used more than once"
    ):
        GeneralSynthesisParams(
            input_examples=[
                ExampleSource(
                    id="topic",
                    num_shots=2,
                    examples=[{"question": "What is gravity?"}],
                )
            ],
            sampled_attributes=[sampled_attr],
        )

    with pytest.raises(
        OumiConfigError, match="Attribute ID 'examples' is used more than once"
    ):
        GeneralSynthesisParams(
            input_examples=[
                ExampleSource(
                    id="examples",
                    num_shots=2,
                    examples=[{"question": "Q1"}],
                ),
                ExampleSource(
                    id="examples",
                    num_shots=2,
                    examples=[{"prompt": "P1"}],
                ),
            ]
        )

    # Dynamic example source injects under its id, not its inner dict keys.
    params = GeneralSynthesisParams(
        input_examples=[
            ExampleSource(
                id="few_shot_examples",
                num_shots=2,
                examples=[{"topic": "What is gravity?"}],
            )
        ],
        sampled_attributes=[sampled_attr],
    )
    assert params.input_examples is not None
    assert params.sampled_attributes is not None


def test_general_synthesis_params_combination_sampling_float_precision():
    # 0.29 + 0.27 + 0.33 + 0.11 == 1.0000000000000002 in IEEE 754 float arithmetic.
    params = GeneralSynthesisParams(
        combination_sampling=[
            AttributeCombination(
                combination={"attr1": "v1", "attr2": "v2"}, sample_rate=0.29
            ),
            AttributeCombination(
                combination={"attr1": "v1", "attr2": "v3"}, sample_rate=0.27
            ),
            AttributeCombination(
                combination={"attr1": "v4", "attr2": "v2"}, sample_rate=0.33
            ),
            AttributeCombination(
                combination={"attr1": "v4", "attr2": "v3"}, sample_rate=0.11
            ),
        ]
    )
    assert params.combination_sampling is not None
    assert len(params.combination_sampling) == 4
