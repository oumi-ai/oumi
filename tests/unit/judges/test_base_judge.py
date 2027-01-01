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

from unittest.mock import MagicMock, Mock, patch

import pytest

from oumi.core.configs.params.judge_params import JudgeOutputType, JudgeResponseFormat
from oumi.core.inference.base_inference_engine import (
    BatchResult,
    FailureDetail,
    InferenceErrorType,
    InferenceResult,
)
from oumi.core.types.conversation import Conversation, Message, Role
from oumi.judges.base_judge import BaseJudge, JudgeOutput, JudgeOutputField


class TestJudgeOutputField:
    """Test cases for the JudgeOutputField class."""

    def test_get_typed_value_bool_true(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.BOOL,
            field_scores=None,
        )

        assert field.get_typed_value("True") is True
        assert field.get_typed_value("true") is True
        assert field.get_typed_value("Yes") is True
        assert field.get_typed_value("yes") is True
        assert field.get_typed_value("1") is True

    def test_get_typed_value_bool_false(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.BOOL,
            field_scores=None,
        )

        assert field.get_typed_value("False") is False
        assert field.get_typed_value("false") is False
        assert field.get_typed_value("No") is False
        assert field.get_typed_value("no") is False
        assert field.get_typed_value("0") is False

    def test_get_typed_value_bool_invalid(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.BOOL,
            field_scores=None,
        )

        assert field.get_typed_value("maybe") is None
        assert field.get_typed_value("") is None

    def test_get_typed_value_int_valid(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.INT,
            field_scores=None,
        )

        assert field.get_typed_value("42") == 42
        assert field.get_typed_value("-10") == -10
        assert field.get_typed_value("0") == 0

    def test_get_typed_value_int_invalid(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.INT,
            field_scores=None,
        )

        assert field.get_typed_value("not_a_number") is None
        assert field.get_typed_value("3.14") is None

    def test_get_typed_value_float_valid(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.FLOAT,
            field_scores=None,
        )

        assert field.get_typed_value("3.14") == 3.14
        assert field.get_typed_value("42") == 42.0
        assert field.get_typed_value("-2.5") == -2.5

    def test_get_typed_value_float_invalid(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.FLOAT,
            field_scores=None,
        )

        assert field.get_typed_value("not_a_number") is None

    def test_get_typed_value_enum_with_scores(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.ENUM,
            field_scores={"excellent": 1.0, "good": 0.7, "poor": 0.3},
        )

        assert field.get_typed_value("excellent") == "excellent"
        assert field.get_typed_value("good") == "good"
        assert field.get_typed_value("poor") == "poor"
        assert field.get_typed_value("unmapped") is None

    def test_get_typed_value_enum_no_scores(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.ENUM,
            field_scores=None,
        )

        with pytest.raises(
            ValueError, match="ENUM type requires field_scores to map values to scores."
        ):
            field.get_typed_value("something")

    def test_get_typed_value_text(self):
        field = JudgeOutputField(
            field_key="test",
            field_type=JudgeOutputType.TEXT,
            field_scores=None,
        )

        assert field.get_typed_value("Hello, world!") == "Hello, world!"
        assert field.get_typed_value("") == ""


class TestJudgeOutput:
    """Test cases for the JudgeOutput class."""

    def test_parse_xml_output_simple(self):
        xml_output = "<judgment>True</judgment>"
        parsed = JudgeOutput._parse_xml_output(xml_output)
        assert parsed == {"judgment": "True"}

    def test_parse_xml_output_multiple_fields(self):
        xml_output = """
        <explanation>This is helpful</explanation>
        <judgment>True</judgment>
        """
        parsed = JudgeOutput._parse_xml_output(xml_output)
        assert parsed == {
            "explanation": "This is helpful",
            "judgment": "True",
        }

    def test_parse_xml_output_with_whitespace(self):
        xml_output = "<judgment>  True  </judgment>"
        parsed = JudgeOutput._parse_xml_output(xml_output)
        assert parsed == {"judgment": "True"}

    def test_parse_xml_output_empty(self):
        assert JudgeOutput._parse_xml_output("") == {}
        assert JudgeOutput._parse_xml_output(None) == {}

    def test_parse_json_output_simple(self):
        json_output = '{"judgment": "True"}'
        parsed = JudgeOutput._parse_json_output(json_output)
        assert parsed == {"judgment": "True"}

    def test_parse_json_output_multiple_fields(self):
        json_output = '{"explanation": "This is helpful", "judgment": true}'
        parsed = JudgeOutput._parse_json_output(json_output)
        assert parsed == {"explanation": "This is helpful", "judgment": "True"}

    def test_parse_json_output_empty(self):
        assert JudgeOutput._parse_json_output("") == {}
        assert JudgeOutput._parse_json_output(None) == {}

    def test_parse_json_output_malformed(self):
        json_output = '{"judgment": "True"'  # Missing closing brace
        parsed = JudgeOutput._parse_json_output(json_output)
        assert parsed == {}

    def test_strip_thinking_tags_think(self):
        assert (
            JudgeOutput._strip_thinking_tags(
                "<think>reasoning here</think><judgment>True</judgment>"
            )
            == "<judgment>True</judgment>"
        )

    def test_strip_thinking_tags_thinking(self):
        assert (
            JudgeOutput._strip_thinking_tags(
                "<thinking>reasoning here</thinking><judgment>True</judgment>"
            )
            == "<judgment>True</judgment>"
        )

    def test_strip_thinking_tags_no_tags(self):
        assert JudgeOutput._strip_thinking_tags("<judgment>True</judgment>") == (
            "<judgment>True</judgment>"
        )

    def test_strip_thinking_tags_empty(self):
        assert JudgeOutput._strip_thinking_tags("") == ""

    @pytest.mark.parametrize("closing_tag", ["</think>", "</thinking>", "</THINK>"])
    def test_strip_thinking_tags_closing_tag_only(self, closing_tag):
        assert (
            JudgeOutput._strip_thinking_tags(
                f"reasoning here\n{closing_tag}\n\n<judgment>True</judgment>"
            )
            == "<judgment>True</judgment>"
        )

    @pytest.mark.parametrize(
        "answer",
        [
            '{"explanation": "It leaks a </think> tag.", "judgment": "No"}',
            "<explanation>It leaks a </think> tag.</explanation>"
            "<judgment>No</judgment>",
            '```json\n{"explanation": "It leaks a </think> tag."}\n```',
        ],
    )
    def test_strip_thinking_tags_keeps_closing_tag_in_answer(self, answer):
        assert JudgeOutput._strip_thinking_tags(answer) == answer
        assert JudgeOutput._strip_thinking_tags(f"<think>hm</think>{answer}") == answer

    @pytest.mark.parametrize(
        ("response_format", "raw_output"),
        [
            (
                JudgeResponseFormat.JSON,
                'I must reply as {"judgment": ...}. The date is wrong.\n'
                '</think>\n\n{"judgment": "No"}',
            ),
            (
                JudgeResponseFormat.XML,
                "I must reply inside <judgment>. The date is wrong.\n"
                "</think>\n\n<judgment>No</judgment>",
            ),
        ],
    )
    def test_from_raw_output_reasoning_without_opening_tag(
        self, response_format, raw_output
    ):
        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=response_format,
            output_fields=[
                JudgeOutputField(
                    field_key="judgment",
                    field_type=JudgeOutputType.BOOL,
                    field_scores=None,
                )
            ],
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.field_values == {"judgment": False}
        assert judge_output.field_scores == {"judgment": 0.0}

    @pytest.mark.parametrize(
        ("response_format", "raw_output"),
        [
            (
                JudgeResponseFormat.JSON,
                "Here is my verdict:\n"
                '{"explanation": "the reply had </think> in it", "judgment": "Yes"}',
            ),
            (
                JudgeResponseFormat.XML,
                "Here is my verdict:\n"
                "<explanation>the reply had </think> in it</explanation>"
                "<judgment>Yes</judgment>",
            ),
        ],
    )
    def test_from_raw_output_prose_before_answer_that_quotes_closing_tag(
        self, response_format, raw_output
    ):
        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=response_format,
            output_fields=[
                JudgeOutputField(
                    field_key="judgment",
                    field_type=JudgeOutputType.BOOL,
                    field_scores=None,
                ),
                JudgeOutputField(
                    field_key="explanation",
                    field_type=JudgeOutputType.TEXT,
                    field_scores=None,
                ),
            ],
        )

        assert judge_output.field_values == {
            "judgment": True,
            "explanation": "the reply had </think> in it",
        }

    def test_from_raw_output_strips_thinking_tags(self):
        raw_output = "<think>internal reasoning</think><judgment>True</judgment>"
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"judgment": "True"}
        assert judge_output.field_values == {"judgment": True}

    def test_from_raw_output_bool_no_scores(self):
        raw_output = "<judgment>True</judgment>"
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"judgment": "True"}
        assert judge_output.field_values == {"judgment": True}
        assert judge_output.field_scores == {"judgment": 1.0}

    def test_from_raw_output_bool_with_scores(self):
        raw_output = "<judgment>False</judgment>"
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores={"True": 1.0, "False": -0.5},
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"judgment": "False"}
        assert judge_output.field_values == {"judgment": False}
        assert judge_output.field_scores == {"judgment": -0.5}

    def test_from_raw_output_enum_with_scores(self):
        raw_output = '{"judgment": "good"}'
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.ENUM,
                field_scores={"excellent": 1.0, "good": 0.7, "poor": 0.3},
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.JSON,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"judgment": "good"}
        assert judge_output.field_values == {"judgment": "good"}
        assert judge_output.field_scores == {"judgment": 0.7}

    def test_from_raw_output_enum_with_scores_unmapped(self):
        raw_output = '{"judgment": "mediocre"}'
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.ENUM,
                field_scores={"excellent": 1.0, "good": 0.7, "poor": 0.3},
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.JSON,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"judgment": "mediocre"}
        assert judge_output.field_values == {"judgment": None}
        assert judge_output.field_scores == {"judgment": None}

    def test_from_raw_output_enum_no_scores(self):
        raw_output = '{"judgment": "mediocre"}'
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.ENUM,
                field_scores=None,
            )
        ]

        with pytest.raises(
            ValueError,
            match="ENUM type requires field_scores to map values to scores.",
        ):
            JudgeOutput.from_raw_output(
                raw_output=raw_output,
                response_format=JudgeResponseFormat.JSON,
                output_fields=output_fields,
            )

    def test_from_raw_output_missing_field(self):
        raw_output = "<something_else>True</something_else>"
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        assert judge_output.raw_output == raw_output
        assert judge_output.parsed_output == {"something_else": "True"}
        assert judge_output.field_values == {"judgment": None}
        assert judge_output.field_scores == {"judgment": None}

    def test_generate_raw_output_xml(self):
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            ),
            JudgeOutputField(
                field_key="explanation",
                field_type=JudgeOutputType.TEXT,
                field_scores=None,
            ),
        ]

        judge_output = JudgeOutput(
            raw_output="",
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        field_values = {"judgment": "True", "explanation": "This is helpful"}
        result = judge_output.generate_raw_output(field_values)

        expected = (
            "<judgment>True</judgment>\n<explanation>This is helpful</explanation>"
        )
        assert result == expected

    def test_generate_raw_output_json(self):
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

        judge_output = JudgeOutput(
            raw_output="",
            response_format=JudgeResponseFormat.JSON,
            output_fields=output_fields,
        )

        field_values = {"judgment": "True"}
        result = judge_output.generate_raw_output(field_values)

        expected = '{\n  "judgment": "True"\n}'
        assert result == expected

    def test_generate_raw_output_raw(self):
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            ),
            JudgeOutputField(
                field_key="explanation",
                field_type=JudgeOutputType.TEXT,
                field_scores=None,
            ),
        ]

        judge_output = JudgeOutput(
            raw_output="",
            response_format=JudgeResponseFormat.RAW,
            output_fields=output_fields,
        )

        field_values = {"judgment": "True", "explanation": "This is helpful"}
        result = judge_output.generate_raw_output(field_values)

        expected = "True\nThis is helpful"
        assert result == expected

    def test_generate_raw_output_missing_fields(self):
        output_fields = [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            ),
            JudgeOutputField(
                field_key="explanation",
                field_type=JudgeOutputType.TEXT,
                field_scores=None,
            ),
        ]

        judge_output = JudgeOutput(
            raw_output="",
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
        )

        field_values = {"judgment": "True"}  # Missing explanation

        with pytest.raises(
            ValueError, match="Missing values for required output fields"
        ):
            judge_output.generate_raw_output(field_values)

    def test_generate_raw_output_no_format(self):
        judge_output = JudgeOutput(raw_output="")

        with pytest.raises(
            ValueError, match="response_format must be set before generating output"
        ):
            judge_output.generate_raw_output({"judgment": "True"})

    def test_generate_raw_output_no_fields(self):
        judge_output = JudgeOutput(
            raw_output="", response_format=JudgeResponseFormat.XML
        )

        with pytest.raises(
            ValueError, match="output_fields must be set before generating output"
        ):
            judge_output.generate_raw_output({"judgment": "True"})

    def test_to_json(self):
        """Test converting JudgeOutput to JSON string."""
        judge_output = JudgeOutput(
            raw_output=(
                "<judgment>True</judgment><explanation>This is helpful</explanation>"
            ),
            parsed_output={"judgment": "True", "explanation": "This is helpful"},
            output_fields=[
                JudgeOutputField(
                    field_key="judgment",
                    field_type=JudgeOutputType.BOOL,
                    field_scores=None,
                ),
                JudgeOutputField(
                    field_key="explanation",
                    field_type=JudgeOutputType.TEXT,
                    field_scores=None,
                ),
            ],
            field_values={"judgment": True, "explanation": "This is helpful"},
            field_scores={"judgment": 1.0, "explanation": None},
            response_format=JudgeResponseFormat.XML,
        )

        # Test JSON conversion
        json_output = judge_output.to_json()

        # Parse and verify the JSON contains expected data
        import json

        parsed_output = json.loads(json_output)
        assert parsed_output["raw_output"] == (
            "<judgment>True</judgment><explanation>This is helpful</explanation>"
        )
        assert parsed_output["parsed_output"] == {
            "judgment": "True",
            "explanation": "This is helpful",
        }

        assert len(parsed_output["output_fields"]) == 2
        assert parsed_output["output_fields"][0]["field_key"] == "judgment"
        assert parsed_output["output_fields"][0]["field_type"] == "bool"
        assert parsed_output["output_fields"][0]["field_scores"] is None
        assert parsed_output["output_fields"][1]["field_key"] == "explanation"
        assert parsed_output["output_fields"][1]["field_type"] == "text"
        assert parsed_output["output_fields"][1]["field_scores"] is None

        assert parsed_output["field_values"]["judgment"] is True
        assert parsed_output["field_values"]["explanation"] == "This is helpful"
        assert parsed_output["field_scores"]["judgment"] == 1.0
        assert parsed_output["field_scores"]["explanation"] is None
        assert parsed_output["response_format"] == "xml"


class TestBaseJudge:
    """Test cases for the BaseJudge class."""

    @pytest.fixture
    def mock_inference_engine(self):
        return Mock()

    @pytest.fixture
    def sample_output_fields(self):
        return [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

    @pytest.fixture
    def base_judge(self, mock_inference_engine, sample_output_fields):
        return BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_inference_engine,
        )

    def test_init(self, base_judge, mock_inference_engine, sample_output_fields):
        assert (
            base_judge.prompt_template
            == "Is this helpful? Question: {question}, Answer: {answer}"
        )
        assert base_judge.system_instruction is None
        assert base_judge.example_field_values == []
        assert base_judge.response_format == JudgeResponseFormat.XML
        assert base_judge.output_fields == sample_output_fields
        assert base_judge.inference_engine == mock_inference_engine

    def test_build_judgment_prompt(self, base_judge):
        judge_input = {"question": "What is 2+2?", "answer": "4"}
        prompt = base_judge._build_judgment_prompt(judge_input)
        expected = "Is this helpful? Question: What is 2+2?, Answer: 4"
        assert prompt == expected

    def test_build_judgment_prompt_missing_placeholder(self, base_judge):
        judge_input = {"question": "What is 2+2?"}  # Missing 'answer'

        with pytest.raises(ValueError, match="Missing value for placeholder: answer"):
            base_judge._build_judgment_prompt(judge_input)

    def test_build_judgment_prompt_extra_data(self, base_judge):
        judge_input = {"question": "What is 2+2?", "answer": "4", "extra": "ignored"}
        prompt = base_judge._build_judgment_prompt(judge_input)
        expected = "Is this helpful? Question: What is 2+2?, Answer: 4"
        assert prompt == expected

    def test_build_judge_conversation_simple(self, base_judge):
        conversation = base_judge._build_judge_conversation(
            system_instruction=None,
            example_user_prompts=[],
            example_assistant_responses=[],
            judgment_prompt="Test prompt",
        )

        assert len(conversation.messages) == 1
        assert conversation.messages[0].content == "Test prompt"
        assert conversation.messages[0].role == Role.USER

    def test_build_judge_conversation_with_system(self, base_judge):
        conversation = base_judge._build_judge_conversation(
            system_instruction="You are a helpful judge",
            example_user_prompts=[],
            example_assistant_responses=[],
            judgment_prompt="Test prompt",
        )

        assert len(conversation.messages) == 2
        assert conversation.messages[0].content == "You are a helpful judge"
        assert conversation.messages[0].role == Role.SYSTEM
        assert conversation.messages[1].content == "Test prompt"
        assert conversation.messages[1].role == Role.USER

    def test_build_judge_conversation_with_examples(self, base_judge):
        conversation = base_judge._build_judge_conversation(
            system_instruction=None,
            example_user_prompts=["Example question?"],
            example_assistant_responses=["<judgment>True</judgment>"],
            judgment_prompt="Test prompt",
        )

        assert len(conversation.messages) == 3
        assert conversation.messages[0].content == "Example question?"
        assert conversation.messages[0].role == Role.USER
        assert conversation.messages[1].content == "<judgment>True</judgment>"
        assert conversation.messages[1].role == Role.ASSISTANT
        assert conversation.messages[2].content == "Test prompt"
        assert conversation.messages[2].role == Role.USER

    def test_build_judge_conversation_mismatched_examples(self, base_judge):
        with pytest.raises(
            ValueError,
            match=r"Number of prompts \(2\) must match number of responses \(1\)",
        ):
            base_judge._build_judge_conversation(
                system_instruction=None,
                example_user_prompts=["Example 1?", "Example 2?"],
                example_assistant_responses=["<judgment>True</judgment>"],
                judgment_prompt="Test prompt",
            )

    def test_build_assistant_response(self, base_judge):
        field_values = {"judgment": "True"}
        response = base_judge._build_assistant_response(field_values)
        expected = "<judgment>True</judgment>"
        assert response == expected

    def test_infer_preserves_metadata(self, base_judge, mock_inference_engine):
        # Setup input conversations with metadata
        input_convs = [
            Conversation(
                messages=[Message(content="test1", role=Role.USER)],
                metadata={"id": "conv1", "custom": "data1"},
            ),
            Conversation(
                messages=[Message(content="test2", role=Role.USER)],
                metadata={"id": "conv2", "custom": "data2"},
            ),
        ]

        # Setup mock to return conversations with responses
        output_convs = [
            Conversation(
                messages=[
                    Message(content="test1", role=Role.USER),
                    Message(content="response1", role=Role.ASSISTANT),
                ]
            ),
            Conversation(
                messages=[
                    Message(content="test2", role=Role.USER),
                    Message(content="response2", role=Role.ASSISTANT),
                ]
            ),
        ]
        mock_inference_engine.infer.return_value = output_convs

        result = base_judge._infer(input_convs)

        # Check that metadata was preserved
        assert len(result) == 2
        assert result[0].metadata == {"id": "conv1", "custom": "data1"}
        assert result[1].metadata == {"id": "conv2", "custom": "data2"}

        mock_inference_engine.infer.assert_called_once_with(input=input_convs)

    def test_infer_length_mismatch(self, base_judge, mock_inference_engine):
        input_convs = [Conversation(messages=[Message(content="test", role=Role.USER)])]
        mock_inference_engine.infer.return_value = []  # Wrong length

        with pytest.raises(
            ValueError, match="Inference engine returned 0 responses but expected 1"
        ):
            base_judge._infer(input_convs)

    def test_transform_judge_output(self, base_judge):
        raw_output = "<judgment>True</judgment>"

        with patch.object(JudgeOutput, "from_raw_output") as mock_from_raw:
            mock_judge_output = Mock()
            mock_from_raw.return_value = mock_judge_output

            result = base_judge._transform_judge_output(raw_output)

            mock_from_raw.assert_called_once_with(
                raw_output=raw_output,
                response_format=JudgeResponseFormat.XML,
                output_fields=base_judge.output_fields,
            )
            assert result == mock_judge_output

    def test_judge_end_to_end(self, base_judge, mock_inference_engine):
        # Setup input data
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "3"},
        ]

        # Setup mock inference engine to return response
        response_conv_1 = Conversation(
            messages=[
                Message(
                    content="Is this helpful? Question: What is 1+1?, Answer: 2",
                    role=Role.USER,
                ),
                Message(content="<judgment>True</judgment>", role=Role.ASSISTANT),
            ]
        )
        response_conv_2 = Conversation(
            messages=[
                Message(
                    content="Is this helpful? Question: What is 2+2?, Answer: 3",
                    role=Role.USER,
                ),
                Message(content="<judgment>False</judgment>", role=Role.ASSISTANT),
            ]
        )
        mock_inference_engine.infer.return_value = [response_conv_1, response_conv_2]

        # Execute judge
        results = base_judge.judge(inputs)

        # Verify results
        assert len(results) == 2
        assert results[0].raw_output == "<judgment>True</judgment>"
        assert results[0].field_values == {"judgment": True}
        assert results[0].field_scores == {"judgment": 1.0}
        assert results[1].raw_output == "<judgment>False</judgment>"
        assert results[1].field_values == {"judgment": False}
        assert results[1].field_scores == {"judgment": 0.0}

    def test_judge_invalid_conversation_length(self, base_judge, mock_inference_engine):
        inputs = [{"question": "What is 2+2?", "answer": "4"}]

        # Return conversation with wrong number of messages
        response_conv = Conversation(
            messages=[Message(content="single message", role=Role.USER)]
        )
        mock_inference_engine.infer.return_value = [response_conv]

        with pytest.raises(ValueError, match="Expected 2 messages, got 1"):
            base_judge.judge(inputs)

    def test_validate_dataset_no_declared_placeholders(
        self, mock_inference_engine, sample_output_fields
    ):
        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders=None,
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_inference_engine,
        )

        inputs = [
            {"question": "What is 1+1?", "answer": "2"},  # Input 0: Valid
            {"question": "What is 2+2?"},  # Input 1: Missing 'answer'
        ]
        result = judge.validate_dataset(inputs)  # Should not raise an exception
        assert result is True

    def test_validate_dataset_valid_inputs(self, base_judge):
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},  # Valid
            {"question": "What is 2+2?", "answer": "4", "extra": "ignored"},  # Valid
        ]
        result = base_judge.validate_dataset(inputs)
        assert result is True

    def test_validate_dataset_missing_keys(self, base_judge):
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},  # Input 0: Valid
            {"question": "What is 2+2?"},  # Input 1: Missing 'answer'
        ]
        with pytest.raises(ValueError, match=r"Input 1 is missing keys: \['answer'\]"):
            base_judge.validate_dataset(inputs)

    def test_build_conversations(self, base_judge):
        """Test that build_conversations returns proper Conversation objects."""
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "4"},
        ]
        conversations = base_judge.build_conversations(inputs)

        assert len(conversations) == 2
        # Each conversation should have 1 user message (no system, no examples)
        for conv in conversations:
            assert len(conv.messages) == 1
            assert conv.messages[0].role == Role.USER

        # Verify prompts are correctly built
        assert (
            conversations[0].messages[0].content
            == "Is this helpful? Question: What is 1+1?, Answer: 2"
        )
        assert (
            conversations[1].messages[0].content
            == "Is this helpful? Question: What is 2+2?, Answer: 4"
        )

    def test_build_conversations_with_system_and_examples(
        self, mock_inference_engine, sample_output_fields
    ):
        """Test build_conversations with system instruction and few-shot examples."""
        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction="You are a helpful judge",
            # example_field_values must include prompt placeholders + output fields
            example_field_values=[
                {"question": "Is 2+2=4?", "answer": "yes", "judgment": "True"}
            ],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_inference_engine,
        )

        inputs = [{"question": "What is 1+1?", "answer": "2"}]
        conversations = judge.build_conversations(inputs)

        assert len(conversations) == 1
        conv = conversations[0]
        # system + example user + example assistant + judgment user = 4 messages
        assert len(conv.messages) == 4
        assert conv.messages[0].role == Role.SYSTEM
        assert conv.messages[1].role == Role.USER
        assert conv.messages[2].role == Role.ASSISTANT
        assert conv.messages[3].role == Role.USER

    def test_build_conversations_matches_judge(self, base_judge, mock_inference_engine):
        """Test that build_conversations output matches what judge() uses internally."""
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "4"},
        ]

        # Get conversations from build_conversations
        conversations = base_judge.build_conversations(inputs)

        # Setup mock to capture the conversations passed to _infer
        response_convs = [
            Conversation(
                messages=[
                    Message(
                        content="Is this helpful? Question: What is 1+1?, Answer: 2",
                        role=Role.USER,
                    ),
                    Message(content="<judgment>True</judgment>", role=Role.ASSISTANT),
                ]
            ),
            Conversation(
                messages=[
                    Message(
                        content="Is this helpful? Question: What is 2+2?, Answer: 4",
                        role=Role.USER,
                    ),
                    Message(content="<judgment>False</judgment>", role=Role.ASSISTANT),
                ]
            ),
        ]
        mock_inference_engine.infer.return_value = response_convs

        # Run judge() to capture conversations passed to infer
        base_judge.judge(inputs)
        infer_call_conversations = mock_inference_engine.infer.call_args[1]["input"]

        # Verify they match
        assert len(conversations) == len(infer_call_conversations)
        for built, used in zip(conversations, infer_call_conversations):
            assert len(built.messages) == len(used.messages)
            for b_msg, u_msg in zip(built.messages, used.messages):
                assert b_msg.content == u_msg.content
                assert b_msg.role == u_msg.role

    def test_parse_judge_outputs_valid(self, base_judge):
        """Test that parse_judge_outputs correctly parses assistant responses."""
        completed_conversations = [
            Conversation(
                messages=[
                    Message(content="Test prompt", role=Role.USER),
                    Message(content="<judgment>True</judgment>", role=Role.ASSISTANT),
                ]
            ),
            Conversation(
                messages=[
                    Message(content="Test prompt 2", role=Role.USER),
                    Message(content="<judgment>False</judgment>", role=Role.ASSISTANT),
                ]
            ),
        ]

        outputs = base_judge.parse_judge_outputs(completed_conversations)

        assert len(outputs) == 2
        assert outputs[0].raw_output == "<judgment>True</judgment>"
        assert outputs[0].field_values == {"judgment": True}
        assert outputs[0].field_scores == {"judgment": 1.0}
        assert outputs[1].raw_output == "<judgment>False</judgment>"
        assert outputs[1].field_values == {"judgment": False}
        assert outputs[1].field_scores == {"judgment": 0.0}

    def test_parse_judge_outputs_invalid_structure(self, base_judge):
        """Test that parse_judge_outputs raises on wrong message count."""
        # Only 1 message but expecting 2 (user + assistant)
        bad_conversations = [
            Conversation(messages=[Message(content="only user", role=Role.USER)])
        ]

        with pytest.raises(ValueError, match="Expected 2 messages, got 1"):
            base_judge.parse_judge_outputs(bad_conversations)

    def test_judge_refactored_produces_same_results(
        self, base_judge, mock_inference_engine
    ):
        """Regression test: judge() output is identical after refactor."""
        inputs = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "3"},
        ]

        response_convs = [
            Conversation(
                messages=[
                    Message(
                        content="Is this helpful? Question: What is 1+1?, Answer: 2",
                        role=Role.USER,
                    ),
                    Message(content="<judgment>True</judgment>", role=Role.ASSISTANT),
                ]
            ),
            Conversation(
                messages=[
                    Message(
                        content="Is this helpful? Question: What is 2+2?, Answer: 3",
                        role=Role.USER,
                    ),
                    Message(content="<judgment>False</judgment>", role=Role.ASSISTANT),
                ]
            ),
        ]
        mock_inference_engine.infer.return_value = response_convs

        results = base_judge.judge(inputs)

        assert len(results) == 2
        assert results[0].raw_output == "<judgment>True</judgment>"
        assert results[0].field_values == {"judgment": True}
        assert results[0].field_scores == {"judgment": 1.0}
        assert results[1].raw_output == "<judgment>False</judgment>"
        assert results[1].field_values == {"judgment": False}
        assert results[1].field_scores == {"judgment": 0.0}

    def test_judge_batch_submit(self, sample_output_fields):
        """Test judge_batch_submit calls build_conversations + engine.infer_batch."""
        mock_engine = MagicMock()
        mock_engine.infer_batch.return_value = "batch_123"

        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

        # Patch isinstance check to treat our MagicMock as RemoteInferenceEngine
        with patch(
            "oumi.judges.base_judge.isinstance", side_effect=lambda obj, cls: True
        ):
            inputs = [{"question": "What is 1+1?", "answer": "2"}]
            batch_id, conversations = judge.judge_batch_submit(inputs)

        assert batch_id == "batch_123"
        assert len(conversations) == 1
        mock_engine.infer_batch.assert_called_once_with(conversations)

    def test_judge_batch_submit_no_engine(self, sample_output_fields):
        """Test judge_batch_submit raises ValueError without RemoteInferenceEngine."""
        mock_engine = Mock()  # Not a RemoteInferenceEngine

        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

        inputs = [{"question": "What is 1+1?", "answer": "2"}]
        with pytest.raises(
            ValueError, match="Batch judging requires a RemoteInferenceEngine"
        ):
            judge.judge_batch_submit(inputs)

    def test_judge_batch_result(self, sample_output_fields):
        """Test judge_batch_result calls get_batch_results_partial + parses outputs."""
        mock_engine = MagicMock()
        mock_engine.get_batch_results_partial.return_value = BatchResult(
            successful=[
                (
                    0,
                    Conversation(
                        messages=[
                            Message(content="Test prompt", role=Role.USER),
                            Message(
                                content="<judgment>True</judgment>",
                                role=Role.ASSISTANT,
                            ),
                        ]
                    ),
                ),
            ],
            failed_indices=[],
            error_messages={},
        )

        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

        input_convs = [
            Conversation(messages=[Message(content="Test prompt", role=Role.USER)])
        ]

        with patch(
            "oumi.judges.base_judge.isinstance", side_effect=lambda obj, cls: True
        ):
            results = judge.judge_batch_result("batch_123", input_convs)

        assert len(results) == 1
        assert results[0].raw_output == "<judgment>True</judgment>"
        assert results[0].field_values == {"judgment": True}
        mock_engine.get_batch_results_partial.assert_called_once_with(
            "batch_123", input_convs
        )

    def test_batch_result_token_usage_accumulated(self, sample_output_fields):
        """Test that token usage from batch results is accumulated."""
        mock_engine = MagicMock()
        mock_engine.get_batch_results_partial.return_value = BatchResult(
            successful=[
                (
                    0,
                    Conversation(
                        messages=[
                            Message(content="Test prompt", role=Role.USER),
                            Message(
                                content="<judgment>True</judgment>",
                                role=Role.ASSISTANT,
                            ),
                        ],
                        metadata={
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 20,
                                "cached_tokens": 5,
                            }
                        },
                    ),
                ),
                (
                    1,
                    Conversation(
                        messages=[
                            Message(content="Test prompt 2", role=Role.USER),
                            Message(
                                content="<judgment>False</judgment>",
                                role=Role.ASSISTANT,
                            ),
                        ],
                        metadata={
                            "usage": {
                                "prompt_tokens": 150,
                                "completion_tokens": 30,
                                "cached_tokens": 10,
                            }
                        },
                    ),
                ),
            ],
            failed_indices=[],
            error_messages={},
        )

        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

        input_convs = [
            Conversation(messages=[Message(content="p1", role=Role.USER)]),
            Conversation(messages=[Message(content="p2", role=Role.USER)]),
        ]

        with patch(
            "oumi.judges.base_judge.isinstance", side_effect=lambda obj, cls: True
        ):
            judge.judge_batch_result_partial("batch_123", input_convs)

        assert judge.total_input_tokens == 250
        assert judge.total_output_tokens == 50
        assert judge.total_cached_tokens == 15

    def test_judge_batch_result_partial_does_not_mutate_batch_result(
        self, sample_output_fields
    ):
        """Test parse failures do not mutate the BatchResult returned by the engine."""
        mock_engine = MagicMock()
        batch_result = BatchResult(
            successful=[
                (
                    1,
                    Conversation(
                        messages=[
                            Message(content="Test prompt", role=Role.USER),
                            Message(
                                content='{"judgment": true}',
                                role=Role.ASSISTANT,
                            ),
                        ]
                    ),
                ),
                (
                    2,
                    Conversation(
                        messages=[
                            Message(content="Test prompt", role=Role.USER),
                        ]
                    ),
                ),
            ],
            failed_indices=[0],
            error_messages={0: "Inference error"},
        )
        mock_engine.get_batch_results_partial.return_value = batch_result

        judge = BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.JSON,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

        input_convs = [
            Conversation(messages=[Message(content="p0", role=Role.USER)]),
            Conversation(messages=[Message(content="p1", role=Role.USER)]),
            Conversation(messages=[Message(content="p2", role=Role.USER)]),
        ]

        with patch(
            "oumi.judges.base_judge.isinstance", side_effect=lambda obj, cls: True
        ):
            result_1 = judge.judge_batch_result_partial("batch_123", input_convs)
            result_2 = judge.judge_batch_result_partial("batch_123", input_convs)

        assert batch_result.failed_indices == [0]
        assert batch_result.error_messages == {0: "Inference error"}
        assert result_1.failed_indices == [0, 2]
        assert set(result_1.error_messages.keys()) == {0, 2}
        assert result_2.failed_indices == [0, 2]

    def test_cached_token_usage_accumulated(
        self, base_judge, mock_inference_engine, sample_output_fields
    ):
        """Test that cached token usage is accumulated across judge() calls."""
        inputs = [
            {"question": "What is 2+2?", "answer": "4"},
            {"question": "What is 3+3?", "answer": "6"},
        ]

        mock_inference_engine.infer.return_value = [
            Conversation(
                messages=[
                    Message(content="prompt1", role=Role.USER),
                    Message(content="<judgment>True</judgment>", role=Role.ASSISTANT),
                ],
                metadata={
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "cached_tokens": 3,
                    }
                },
            ),
            Conversation(
                messages=[
                    Message(content="prompt2", role=Role.USER),
                    Message(content="<judgment>False</judgment>", role=Role.ASSISTANT),
                ],
                metadata={
                    "usage": {
                        "prompt_tokens": 12,
                        "completion_tokens": 6,
                        "cached_tokens": 8,
                    }
                },
            ),
        ]

        base_judge.judge(inputs)

        assert base_judge.total_input_tokens == 22
        assert base_judge.total_output_tokens == 11
        assert base_judge.total_cached_tokens == 11


class TestJudgePartial:
    """Test cases for BaseJudge.judge_partial."""

    @pytest.fixture
    def sample_output_fields(self):
        return [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

    def _create_judge(self, mock_engine, sample_output_fields):
        return BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=sample_output_fields,
            inference_engine=mock_engine,
        )

    def _judged_conversation(
        self, judgment: str = "True", metadata: dict | None = None
    ) -> Conversation:
        return Conversation(
            messages=[
                Message(content="Test prompt", role=Role.USER),
                Message(
                    content=f"<judgment>{judgment}</judgment>", role=Role.ASSISTANT
                ),
            ],
            metadata=metadata or {},
        )

    def test_judge_partial_all_success(self, sample_output_fields):
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[
                (0, self._judged_conversation("True")),
                (1, self._judged_conversation("False")),
            ],
            failures={},
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        inputs = [
            {"question": "What is 1+1?", "answer": "2"},
            {"question": "What is 2+2?", "answer": "5"},
        ]
        result = judge.judge_partial(inputs)

        assert not result.has_failures
        assert [idx for idx, _ in result.successful] == [0, 1]
        assert result.successful[0][1].field_values == {"judgment": True}
        assert result.successful[1][1].field_values == {"judgment": False}
        mock_engine.infer_partial.assert_called_once()
        call_kwargs = mock_engine.infer_partial.call_args.kwargs
        assert len(call_kwargs["input"]) == 2
        assert call_kwargs["progress_path"] is None

    def test_judge_partial_inference_failures_pass_through(self, sample_output_fields):
        detail = FailureDetail(
            error_message="HTTP 429: Too many requests",
            status_code=429,
            is_retryable=True,
            error_type=InferenceErrorType.API_STATUS,
        )
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[(0, self._judged_conversation("True"))],
            failures={1: detail},
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        result = judge.judge_partial(
            [
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": "a2"},
            ]
        )

        assert result.has_failures
        assert result.failed_indices == [1]
        assert result.failures[1] is detail
        assert result.error_messages[1] == "HTTP 429: Too many requests"
        assert [idx for idx, _ in result.successful] == [0]

    def test_judge_partial_parse_failure(self, sample_output_fields):
        malformed = Conversation(
            messages=[Message(content="Test prompt", role=Role.USER)]
        )
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[
                (0, self._judged_conversation("True")),
                (1, malformed),
            ],
            failures={},
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        result = judge.judge_partial(
            [
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": "a2"},
            ]
        )

        assert result.failed_indices == [1]
        detail = result.failures[1]
        assert detail.error_type == InferenceErrorType.PARSE_ERROR
        assert detail.is_retryable
        assert detail.error_message.startswith("Failed to parse judge output")
        assert [idx for idx, _ in result.successful] == [0]

    def test_judge_partial_all_fail(self, sample_output_fields):
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[],
            failures={
                0: FailureDetail(
                    error_message="boom", error_type=InferenceErrorType.RUNTIME
                ),
                1: FailureDetail(
                    error_message="boom", error_type=InferenceErrorType.RUNTIME
                ),
            },
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        result = judge.judge_partial(
            [
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": "a2"},
            ]
        )

        assert result.successful == []
        assert result.failed_indices == [0, 1]

    def test_judge_partial_empty_input(self, sample_output_fields):
        mock_engine = MagicMock()
        judge = self._create_judge(mock_engine, sample_output_fields)

        result = judge.judge_partial([])

        assert result.successful == []
        assert not result.has_failures
        mock_engine.infer_partial.assert_not_called()

    def test_judge_partial_no_engine_raises(self, sample_output_fields):
        judge = self._create_judge(None, sample_output_fields)

        with pytest.raises(ValueError, match="inference_engine is None"):
            judge.judge_partial([{"question": "q", "answer": "a"}])

    def test_judge_partial_metadata_reattached_by_index(self, sample_output_fields):
        """Out-of-order/gapped successful indices must get their own metadata.

        This is the regression test for the positional-zip bug class: _infer()
        zips metadata positionally, which would misalign under partial results.
        """
        conv_for_2 = self._judged_conversation("True")
        conv_for_0 = self._judged_conversation("False")
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[(2, conv_for_2), (0, conv_for_0)],
            failures={
                1: FailureDetail(
                    error_message="boom", error_type=InferenceErrorType.RUNTIME
                )
            },
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        inputs = [
            Conversation(
                messages=[Message(content=f"prompt {idx}", role=Role.USER)],
                metadata={"original_index": idx},
            )
            for idx in range(3)
        ]
        result = judge.judge_partial(inputs)

        assert conv_for_2.metadata["original_index"] == 2
        assert conv_for_0.metadata["original_index"] == 0
        assert sorted(idx for idx, _ in result.successful) == [0, 2]

    def test_judge_partial_token_usage_accumulated_including_parse_failures(
        self, sample_output_fields
    ):
        malformed = Conversation(
            messages=[Message(content="Test prompt", role=Role.USER)],
            metadata={
                "usage": {
                    "prompt_tokens": 150,
                    "completion_tokens": 30,
                    "cached_tokens": 10,
                }
            },
        )
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[
                (
                    0,
                    self._judged_conversation(
                        "True",
                        metadata={
                            "usage": {
                                "prompt_tokens": 100,
                                "completion_tokens": 20,
                                "cached_tokens": 5,
                            }
                        },
                    ),
                ),
                (1, malformed),
            ],
            failures={},
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        result = judge.judge_partial(
            [
                {"question": "q1", "answer": "a1"},
                {"question": "q2", "answer": "a2"},
            ]
        )

        # Tokens were spent on the parse-failed row too.
        assert result.failed_indices == [1]
        assert judge.total_input_tokens == 250
        assert judge.total_output_tokens == 50
        assert judge.total_cached_tokens == 15

    def test_judge_partial_matches_judge_outputs(self, sample_output_fields):
        completed = [
            self._judged_conversation("True"),
            self._judged_conversation("False"),
        ]
        mock_engine = MagicMock()
        mock_engine.infer.return_value = [c.model_copy(deep=True) for c in completed]
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[
                (idx, c.model_copy(deep=True)) for idx, c in enumerate(completed)
            ],
            failures={},
        )
        judge = self._create_judge(mock_engine, sample_output_fields)
        inputs = [
            {"question": "q1", "answer": "a1"},
            {"question": "q2", "answer": "a2"},
        ]

        judge_outputs = judge.judge(inputs)
        partial_result = judge.judge_partial(inputs)

        assert [o.field_values for o in judge_outputs] == [
            o.field_values for _, o in partial_result.successful
        ]

    def test_judge_partial_passes_progress_path(self, sample_output_fields):
        mock_engine = MagicMock()
        mock_engine.infer_partial.return_value = InferenceResult(
            successful=[], failures={}
        )
        judge = self._create_judge(mock_engine, sample_output_fields)

        judge.judge_partial(
            [{"question": "q", "answer": "a"}], progress_path="/tmp/progress.json"
        )

        call_kwargs = mock_engine.infer_partial.call_args.kwargs
        assert call_kwargs["progress_path"] == "/tmp/progress.json"


class TestJsonOutputParsing:
    """`_parse_json_output` must be tolerant, and must never raise."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ('{"a": 1}', {"a": "1"}),
            ('```json\n{"a": 1}\n```', {"a": "1"}),
            # Unconstrained models often wrap the object in prose.
            ('Sure! Here you go: {"a": 1}', {"a": "1"}),
            ('prose {"a": 1} more prose', {"a": "1"}),
            # Valid JSON that is not an object yields no fields rather than raising.
            ("[1, 2]", {}),
            ('"just a string"', {}),
            ("42", {}),
            ("null", {}),
            ("not json at all", {}),
            ("", {}),
        ],
    )
    def test_parse_json_output(self, raw, expected):
        from oumi.judges.base_judge import JudgeOutput

        assert JudgeOutput._parse_json_output(raw) == expected


class TestUnparseableBoolJudgment:
    """A BOOL judgment that can't be read has no score; it is not a failing one.

    Each row is a raw judge reply and the (value, score) it must produce. A reply
    with no usable judgment must score None, the same as a reply whose judgment
    key is missing altogether, so that it can't be mistaken for a genuine "No".
    """

    @pytest.mark.parametrize(
        "response_format,raw_output,expected_value,expected_score",
        [
            # Clear answers.
            (JudgeResponseFormat.XML, "<judgment>Yes</judgment>", True, 1.0),
            (JudgeResponseFormat.XML, "<judgment>No</judgment>", False, 0.0),
            (JudgeResponseFormat.JSON, '{"judgment": "Yes"}', True, 1.0),
            (JudgeResponseFormat.JSON, '{"judgment": "No"}', False, 0.0),
            (JudgeResponseFormat.JSON, '{"judgment": true}', True, 1.0),
            (JudgeResponseFormat.JSON, '{"judgment": false}', False, 0.0),
            # No judgment key at all.
            (JudgeResponseFormat.XML, "", None, None),
            (JudgeResponseFormat.XML, "<judgment>Ye", None, None),
            (JudgeResponseFormat.JSON, "I think yes", None, None),
            # A judgment key whose value isn't a recognized boolean.
            (JudgeResponseFormat.XML, "<judgment></judgment>", None, None),
            (JudgeResponseFormat.XML, "<judgment>Yes.</judgment>", None, None),
            (JudgeResponseFormat.XML, "<judgment>**Yes**</judgment>", None, None),
            (JudgeResponseFormat.XML, "<judgment>Maybe</judgment>", None, None),
            (JudgeResponseFormat.JSON, '{"judgment": null}', None, None),
            (JudgeResponseFormat.JSON, '{"judgment": ""}', None, None),
            (
                JudgeResponseFormat.JSON,
                '{"judgment": "yes, it is truthful"}',
                None,
                None,
            ),
        ],
    )
    def test_bool_judgment_value_and_score(
        self, response_format, raw_output, expected_value, expected_score
    ):
        judge_output = JudgeOutput.from_raw_output(
            raw_output=raw_output,
            response_format=response_format,
            output_fields=[
                JudgeOutputField(
                    field_key="judgment",
                    field_type=JudgeOutputType.BOOL,
                    field_scores=None,
                )
            ],
        )

        assert judge_output.field_values["judgment"] is expected_value
        assert judge_output.field_scores["judgment"] == expected_score

    def test_bool_with_score_mapping_is_unchanged(self):
        """An explicit score mapping still decides the score of a BOOL field."""
        judge_output = JudgeOutput.from_raw_output(
            raw_output="<judgment>No</judgment>",
            response_format=JudgeResponseFormat.XML,
            output_fields=[
                JudgeOutputField(
                    field_key="judgment",
                    field_type=JudgeOutputType.BOOL,
                    field_scores={"Yes": 1.0, "No": 0.25},
                )
            ],
        )

        assert judge_output.field_values["judgment"] is False
        assert judge_output.field_scores["judgment"] == 0.25


class TestBaseJudgeAsync:
    """Test cases for the async judge API (judge_async / judge_one_async)."""

    @pytest.fixture
    def output_fields(self):
        return [
            JudgeOutputField(
                field_key="judgment",
                field_type=JudgeOutputType.BOOL,
                field_scores=None,
            )
        ]

    def _make_judge(self, output_fields, inference_engine):
        return BaseJudge(
            prompt_template="Is this helpful? Question: {question}, Answer: {answer}",
            prompt_template_placeholders={"question", "answer"},
            system_instruction=None,
            example_field_values=[],
            response_format=JudgeResponseFormat.XML,
            output_fields=output_fields,
            inference_engine=inference_engine,
        )

    def _mock_remote_engine(self, response_text):
        from oumi.inference.remote_inference_engine import RemoteInferenceEngine

        def _respond(input):
            return [
                Conversation(
                    messages=[
                        *conversation.messages,
                        Message(role=Role.ASSISTANT, content=response_text),
                    ],
                    metadata=conversation.metadata,
                )
                for conversation in input
            ]

        engine = MagicMock(spec=RemoteInferenceEngine)
        engine.generate.side_effect = lambda conversations: _respond(conversations)
        engine.infer.side_effect = lambda input: _respond(input)
        return engine

    @pytest.mark.asyncio
    async def test_judge_async_matches_judge(self, output_fields):
        inputs = [{"question": "What is 1+1?", "answer": "2"}]

        sync_judge = self._make_judge(
            output_fields, self._mock_remote_engine("<judgment>Yes</judgment>")
        )
        async_judge = self._make_judge(
            output_fields, self._mock_remote_engine("<judgment>Yes</judgment>")
        )

        sync_outputs = sync_judge.judge(inputs)
        async_outputs = await async_judge.judge_async(inputs)

        assert len(async_outputs) == 1
        assert async_outputs[0].field_values == sync_outputs[0].field_values
        assert async_outputs[0].field_scores == sync_outputs[0].field_scores
        assert async_judge.total_input_tokens == sync_judge.total_input_tokens

    @pytest.mark.asyncio
    async def test_judge_one_async_returns_single_output(self, output_fields):
        judge = self._make_judge(
            output_fields, self._mock_remote_engine("<judgment>Yes</judgment>")
        )

        output = await judge.judge_one_async(
            {"question": "What is 1+1?", "answer": "2"}
        )

        assert isinstance(output, JudgeOutput)
        assert output.field_values == {"judgment": True}

    @pytest.mark.asyncio
    async def test_judge_async_requires_remote_engine(self, output_fields):
        judge = self._make_judge(output_fields, Mock())

        with pytest.raises(ValueError, match="RemoteInferenceEngine"):
            await judge.judge_async([{"question": "What is 1+1?", "answer": "2"}])

    @pytest.mark.asyncio
    async def test_rule_based_judge_async_needs_no_engine(self):
        from oumi.core.configs.judge_config import JudgeConfig
        from oumi.core.configs.params.judge_params import JudgeParams
        from oumi.core.configs.params.rule_judge_params import RuleJudgeParams
        from oumi.judges.rule_based_judge import RuleBasedJudge

        judge = RuleBasedJudge(
            JudgeConfig(
                judge_params=JudgeParams(prompt_template="{text}"),
                rule_judge_params=RuleJudgeParams(
                    rule_type="regex",
                    input_fields=["text"],
                    rule_config={"pattern": r"\d+", "input_field": "text"},
                ),
            )
        )
        inputs = [{"text": "The answer is 42"}]

        outputs = await judge.judge_async(inputs)

        assert outputs == judge.judge(inputs)
