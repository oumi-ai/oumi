import json
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Final
from unittest.mock import ANY, MagicMock, Mock, patch

import jsonlines
import PIL.Image
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from oumi.core.configs import GenerationParams, InferenceConfig, ModelParams
from oumi.core.configs.params.guided_decoding_params import GuidedDecodingParams
from oumi.core.inference import BaseInferenceEngine
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    FinishReason,
    Message,
    Role,
    Type,
)
from oumi.core.types.tool_call import ToolCall, ToolDefinition
from oumi.inference import VLLMInferenceEngine
from oumi.inference.vllm_inference_engine import _build_parser_request_tools
from oumi.utils.conversation_utils import base64encode_content_item_image_bytes
from oumi.utils.image_utils import (
    create_png_bytes_from_image,
)
from oumi.utils.packaging import is_vllm_v0_12_or_later
from oumi.utils.vllm_utils.gemma4_compat import ACTIVATION_ENV_VAR

try:
    vllm_import_failed = False
    from vllm.lora.request import LoRARequest  # type: ignore
    from vllm.outputs import (  # pyright: ignore[reportMissingImports]
        CompletionOutput,
        RequestOutput,
    )

    def _create_vllm_output(
        responses: list[str],
        output_id: str,
        prompt_token_ids: list[int] | None = None,
        output_token_ids: list[list[int]] | None = None,
    ) -> RequestOutput:
        outputs = []
        for ind, response in enumerate(responses):
            outputs.append(
                CompletionOutput(
                    text=response,
                    index=ind,
                    token_ids=output_token_ids[ind] if output_token_ids else [],
                    cumulative_logprob=None,
                    logprobs=None,
                )
            )
        return RequestOutput(
            request_id=output_id,
            outputs=outputs,
            prompt=None,
            prompt_token_ids=prompt_token_ids or [],
            prompt_logprobs=None,
            finished=True,
        )
except ModuleNotFoundError:
    vllm_import_failed = True


@pytest.fixture
def mock_sampling_params():
    with patch("oumi.inference.vllm_inference_engine.SamplingParams") as mock:
        yield mock


#
# Fixtures
#
@pytest.fixture
def mock_vllm():
    with patch("oumi.inference.vllm_inference_engine.vllm") as mvllm:
        yield mvllm


@pytest.fixture
def mock_lora_request():
    with patch("oumi.inference.vllm_inference_engine.LoRARequest") as mlo:
        yield mlo


def _get_default_model_params(use_lora: bool = False) -> ModelParams:
    return ModelParams(
        model_name="MlpEncoder",
        adapter_model="/path/to/adapter" if use_lora else None,
        trust_remote_code=True,
        tokenizer_pad_token="<pad>",
        tokenizer_name="openai-community/gpt2",
    )


def _get_default_inference_config() -> InferenceConfig:
    return InferenceConfig(generation=GenerationParams(max_new_tokens=5))


def _setup_input_conversations(filepath: str, conversations: list[Conversation]):
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    Path(filepath).touch()
    with jsonlines.open(filepath, mode="w") as writer:
        for conversation in conversations:
            json_obj = conversation.to_dict()
            writer.write(json_obj)
    # Add some empty lines into the file
    with open(filepath, "a") as f:
        f.write("\n\n\n")


def _create_test_pil_image() -> PIL.Image.Image:
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    return pil_image


def _create_test_png_image_bytes() -> bytes:
    return create_png_bytes_from_image(_create_test_pil_image())


def _create_test_png_image_base64_str() -> str:
    return base64encode_content_item_image_bytes(
        ContentItem(binary=_create_test_png_image_bytes(), type=Type.IMAGE_BINARY),
        add_mime_prefix=True,
    )


#
# Tests
#
@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]

    engine = VLLMInferenceEngine(_get_default_model_params())
    conversation = Conversation(
        messages=[
            Message(
                content="You're a good assistant!",
                role=Role.SYSTEM,
            ),
            Message(
                content="Hi there",
                role=Role.USER,
            ),
            Message(
                content="Hello again!",
                role=Role.USER,
            ),
        ],
        metadata={"foo": "bar"},
        conversation_id="123",
    )
    expected_result = [
        Conversation(
            messages=[
                *conversation.messages,
                Message(
                    content="The first time I saw",
                    role=Role.ASSISTANT,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
    ]
    result = engine.infer([conversation], _get_default_inference_config())
    assert expected_result == result
    mock_vllm_instance.chat.assert_called_once()
    assert isinstance(mock_vllm_instance.chat.call_args_list[0][0][0], list)
    assert mock_vllm_instance.chat.call_args_list[0][0][0] == [
        [
            {
                "content": "You're a good assistant!",
                "role": "system",
            },
            {
                "content": [
                    {
                        "text": "Hi there",
                        "type": "text",
                    },
                    {
                        "text": "Hello again!",
                        "type": "text",
                    },
                ],
                "role": "user",
            },
        ]
    ]


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_gemma4_compat_is_activated_during_llm_construction(monkeypatch, mock_vllm):
    monkeypatch.delenv(ACTIVATION_ENV_VAR, raising=False)
    mock_vllm_instance = Mock()

    def create_llm(**kwargs):
        del kwargs
        assert os.environ[ACTIVATION_ENV_VAR] == "1"
        return mock_vllm_instance

    mock_vllm.LLM.side_effect = create_llm

    VLLMInferenceEngine(_get_default_model_params())

    assert ACTIVATION_ENV_VAR not in os.environ


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_multimodal(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]

    engine = VLLMInferenceEngine(_get_default_model_params())
    conversation = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentItem(
                        type=Type.IMAGE_BINARY, binary=_create_test_png_image_bytes()
                    ),
                    ContentItem(type=Type.TEXT, content="Describe this image!"),
                ],
            ),
        ],
        metadata={"foo": "bar"},
        conversation_id="123",
    )
    expected_result = [
        Conversation(
            messages=[
                *conversation.messages,
                Message(
                    content="The first time I saw",
                    role=Role.ASSISTANT,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
    ]
    result = engine.infer([conversation], _get_default_inference_config())
    assert expected_result == result
    mock_vllm_instance.chat.assert_called_once()
    assert isinstance(mock_vllm_instance.chat.call_args_list[0][0][0], list)
    assert mock_vllm_instance.chat.call_args_list[0][0][0] == [
        [
            {
                "content": [
                    {
                        "image_url": {"url": _create_test_png_image_base64_str()},
                        "type": "image_url",
                    },
                    {
                        "text": "Describe this image!",
                        "type": "text",
                    },
                ],
                "role": "user",
            }
        ]
    ]


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_lora(mock_vllm, mock_lora_request):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]

    lora_request = LoRARequest(
        lora_name="oumi_lora_adapter",
        lora_int_id=1,
        lora_path="/path/to/adapter",
    )
    mock_lora_request.return_value = lora_request

    with patch("oumi.inference.vllm_inference_engine.get_lora_rank", return_value=32):
        engine = VLLMInferenceEngine(_get_default_model_params(use_lora=True))
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
            Message(
                content="Hello again!",
                role=Role.USER,
            ),
        ],
        metadata={"foo": "bar"},
        conversation_id="123",
    )
    expected_result = [
        Conversation(
            messages=[
                *conversation.messages,
                Message(
                    content="The first time I saw",
                    role=Role.ASSISTANT,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
    ]
    result = engine.infer([conversation], _get_default_inference_config())
    assert expected_result == result

    mock_lora_request.assert_called_once_with(
        lora_name="oumi_lora_adapter",
        lora_int_id=1,
        lora_path="/path/to/adapter",
    )
    mock_vllm_instance.chat.assert_called_once_with(
        ANY,
        sampling_params=ANY,
        lora_request=lora_request,
        use_tqdm=False,
        chat_template=None,
        chat_template_content_format="auto",
        chat_template_kwargs=None,
    )


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_empty(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    engine = VLLMInferenceEngine(_get_default_model_params())
    result = engine.infer([], _get_default_inference_config())
    assert [] == result
    mock_vllm_instance.chat.assert_not_called()


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_to_file(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.side_effect = [
        [
            _create_vllm_output(["The first time I saw"], "123"),
            _create_vllm_output(["The U.S."], "123"),
        ]
    ]
    with tempfile.TemporaryDirectory() as output_temp_dir:
        engine = VLLMInferenceEngine(_get_default_model_params())
        conversation_1 = Conversation(
            messages=[
                Message(
                    content="Hello world!",
                    role=Role.USER,
                ),
                Message(
                    content="Hello again!",
                    role=Role.USER,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
        conversation_2 = Conversation(
            messages=[
                Message(
                    content="Touche!",
                    role=Role.USER,
                ),
            ],
            metadata={"umi": "bar"},
            conversation_id="133",
        )
        expected_result = [
            Conversation(
                messages=[
                    *conversation_1.messages,
                    Message(
                        content="The first time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"foo": "bar"},
                conversation_id="123",
            ),
            Conversation(
                messages=[
                    *conversation_2.messages,
                    Message(
                        content="The U.S.",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"umi": "bar"},
                conversation_id="133",
            ),
        ]

        output_path = Path(output_temp_dir) / "b" / "output.jsonl"
        inference_config = _get_default_inference_config()
        inference_config.output_path = str(output_path)
        result = engine.infer(
            [conversation_1, conversation_2],
            inference_config,
        )
        assert result == expected_result
        with open(output_path) as f:
            parsed_conversations = []
            for line in f:
                parsed_conversations.append(Conversation.from_json(line))
            assert expected_result == parsed_conversations


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_from_file(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]
    with tempfile.TemporaryDirectory() as output_temp_dir:
        engine = VLLMInferenceEngine(_get_default_model_params())
        conversation = Conversation(
            messages=[
                Message(
                    content="Hello world!",
                    role=Role.USER,
                ),
                Message(
                    content="Hello again!",
                    role=Role.USER,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"
        _setup_input_conversations(str(input_path), [conversation])
        expected_result = [
            Conversation(
                messages=[
                    *conversation.messages,
                    Message(
                        content="The first time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"foo": "bar"},
                conversation_id="123",
            )
        ]
        inference_config = _get_default_inference_config()
        inference_config.input_path = str(input_path)
        infer_result = engine.infer(
            inference_config=inference_config,
        )
        assert expected_result == infer_result


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_from_file_empty(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    with tempfile.TemporaryDirectory() as output_temp_dir:
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"
        _setup_input_conversations(str(input_path), [])
        engine = VLLMInferenceEngine(_get_default_model_params())
        inference_config = _get_default_inference_config()
        inference_config.input_path = str(input_path)
        result = engine.infer(inference_config=inference_config)
        assert [] == result
        mock_vllm_instance.chat.assert_not_called()


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_from_file_to_file(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.side_effect = [
        [
            _create_vllm_output(["The first time I saw"], "123"),
            _create_vllm_output(["The U.S."], "123"),
        ]
    ]
    with tempfile.TemporaryDirectory() as output_temp_dir:
        engine = VLLMInferenceEngine(_get_default_model_params())
        conversation_1 = Conversation(
            messages=[
                Message(
                    content="Hello world!",
                    role=Role.USER,
                ),
                Message(
                    content="Hello again!",
                    role=Role.USER,
                ),
            ],
            metadata={"foo": "bar"},
            conversation_id="123",
        )
        conversation_2 = Conversation(
            messages=[
                Message(
                    content="Touche!",
                    role=Role.USER,
                ),
            ],
            metadata={"umi": "bar"},
            conversation_id="133",
        )
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"
        _setup_input_conversations(str(input_path), [conversation_1, conversation_2])
        expected_result = [
            Conversation(
                messages=[
                    *conversation_1.messages,
                    Message(
                        content="The first time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"foo": "bar"},
                conversation_id="123",
            ),
            Conversation(
                messages=[
                    *conversation_2.messages,
                    Message(
                        content="The U.S.",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"umi": "bar"},
                conversation_id="133",
            ),
        ]

        output_path = Path(output_temp_dir) / "b" / "output.jsonl"
        inference_config = _get_default_inference_config()
        inference_config.output_path = str(output_path)
        result = engine.infer(
            [conversation_1, conversation_2],
            inference_config,
        )
        assert result == expected_result
        # Ensure the final output is in order.
        with open(output_path) as f:
            parsed_conversations = []
            for line in f:
                parsed_conversations.append(Conversation.from_json(line))
            assert expected_result == parsed_conversations


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_seed_is_forwarded_to_sampling_params(
    mock_vllm, single_turn_conversation, mock_sampling_params
):
    """Without this, a seeded config still samples differently on every run."""
    config = InferenceConfig(
        model=ModelParams(
            model_name="MlpEncoder",
            tokenizer_name="openai-community/gpt2",
            tokenizer_pad_token="<eos>",
        ),
        generation=GenerationParams(seed=1234),
    )

    mock_vllm.LLM.return_value = Mock()
    engine = VLLMInferenceEngine(config.model)
    engine._llm.chat = MagicMock()
    engine._llm.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]
    engine._infer([single_turn_conversation], config)

    mock_sampling_params.assert_called_once()
    assert mock_sampling_params.call_args[1]["seed"] == 1234
    assert "seed" in engine.get_supported_params()


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_guided_decoding_json(
    mock_vllm, single_turn_conversation, mock_sampling_params
):
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "number"}},
    }
    config = InferenceConfig(
        model=ModelParams(
            model_name="MlpEncoder",
            tokenizer_name="openai-community/gpt2",
            tokenizer_pad_token="<eos>",
        ),
        generation=GenerationParams(guided_decoding=GuidedDecodingParams(json=schema)),
    )

    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    engine = VLLMInferenceEngine(config.model)
    engine._llm.chat = MagicMock()
    engine._llm.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]
    result = engine._infer([single_turn_conversation], config)

    # Verify SamplingParams was called with guided_decoding/structured_outputs
    assert result is not None
    mock_sampling_params.assert_called_once()
    call_kwargs = mock_sampling_params.call_args[1]
    guided_key = "structured_outputs" if is_vllm_v0_12_or_later() else "guided_decoding"
    assert guided_key in call_kwargs
    assert call_kwargs[guided_key].json == schema


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_guided_decoding_regex(mock_vllm, mock_sampling_params):
    pattern = r"\d{3}-\d{2}-\d{4}"

    config = InferenceConfig(
        model=ModelParams(
            model_name="MlpEncoder",
            tokenizer_name="openai-community/gpt2",
            tokenizer_pad_token="<eos>",
        ),
        generation=GenerationParams(
            guided_decoding=GuidedDecodingParams(regex=pattern)
        ),
    )

    conversation = Conversation(
        messages=[Message(content="Is this a SSN?", role=Role.USER)]
    )

    # Mock the VLLM response
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    engine = VLLMInferenceEngine(config.model)

    engine._llm = MagicMock()
    engine._llm.chat.return_value = [MagicMock(outputs=[MagicMock(text="123-45-6789")])]

    result = engine._infer([conversation], config)

    # Verify SamplingParams was called with guided_decoding/structured_outputs
    assert result is not None
    mock_sampling_params.assert_called_once()
    call_kwargs = mock_sampling_params.call_args[1]
    guided_key = "structured_outputs" if is_vllm_v0_12_or_later() else "guided_decoding"
    assert guided_key in call_kwargs
    assert call_kwargs[guided_key].regex == pattern


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_guided_decoding_choice(mock_vllm, mock_sampling_params):
    choices = ["option1", "option2"]
    config = InferenceConfig(
        model=ModelParams(
            model_name="MlpEncoder",
            tokenizer_name="openai-community/gpt2",
            tokenizer_pad_token="<eos>",
        ),
        generation=GenerationParams(
            guided_decoding=GuidedDecodingParams(choice=choices)
        ),
    )

    conversation = Conversation(
        messages=[Message(content="What is your favorite color?", role=Role.USER)]
    )

    # Mock the VLLM response
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    engine = VLLMInferenceEngine(config.model)

    engine._llm = MagicMock()
    engine._llm.chat.return_value = [MagicMock(outputs=[MagicMock(text="option1")])]

    result = engine._infer([conversation], config)

    # Verify SamplingParams was called with guided_decoding/structured_outputs
    assert result is not None
    mock_sampling_params.assert_called_once()
    call_kwargs = mock_sampling_params.call_args[1]
    guided_key = "structured_outputs" if is_vllm_v0_12_or_later() else "guided_decoding"
    assert guided_key in call_kwargs
    assert call_kwargs[guided_key].choice == choices


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_chat_template_kwargs_enable_thinking_false(mock_vllm):
    convo = Conversation(messages=[Message(content="hi", role=Role.USER)])
    model_params = _get_default_model_params()
    model_params.chat_template_kwargs = {"enable_thinking": False}

    engine = VLLMInferenceEngine(model_params)
    engine._llm = MagicMock()
    engine._llm.chat.return_value = [MagicMock(outputs=[MagicMock(text="response")])]

    inference_config = _get_default_inference_config()
    inference_config.model = model_params

    engine._infer([convo], inference_config=inference_config)

    # Assert the parameter was passed
    call_kwargs = engine._llm.chat.call_args.kwargs
    assert "chat_template_kwargs" in call_kwargs
    assert call_kwargs["chat_template_kwargs"].get("enable_thinking") is False


#
# Tests for vLLM passthrough kwargs
#
@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_language_model_only_passed_to_vllm(mock_vllm):
    """Verify language_model_only from model_kwargs is passed to vllm.LLM."""
    mock_vllm.LLM.return_value = Mock()

    params = _get_default_model_params()
    params.model_kwargs = {"language_model_only": True}
    VLLMInferenceEngine(params)

    call_kwargs = mock_vllm.LLM.call_args[1]
    assert call_kwargs.get("language_model_only") is True


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_hf_config_path_passed_to_vllm(mock_vllm):
    """Verify hf_config_path from model_kwargs is passed to vllm.LLM."""
    mock_vllm.LLM.return_value = Mock()

    params = _get_default_model_params()
    params.model_kwargs = {
        "language_model_only": True,
        "hf_config_path": "Qwen/Qwen3.5-0.8B",
    }
    VLLMInferenceEngine(params)

    call_kwargs = mock_vllm.LLM.call_args[1]
    assert call_kwargs.get("hf_config_path") == "Qwen/Qwen3.5-0.8B"
    assert call_kwargs.get("language_model_only") is True


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_speculative_config_passed_to_vllm(mock_vllm):
    speculative_config = {"method": "ngram", "num_speculative_tokens": 4}
    params = _get_default_model_params()
    params.model_kwargs = {"speculative_config": speculative_config}
    VLLMInferenceEngine(params)
    args = VLLMInferenceEngine.build_serve_args(params)

    call_kwargs = mock_vllm.LLM.call_args[1]
    assert call_kwargs.get("speculative_config") == speculative_config
    index = args.index("--speculative-config")
    assert json.loads(args[index + 1]) == speculative_config


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_no_passthrough_kwargs_by_default(mock_vllm):
    """Verify passthrough kwargs are not set when not in model_kwargs."""
    mock_vllm.LLM.return_value = Mock()

    VLLMInferenceEngine(_get_default_model_params())

    call_kwargs = mock_vllm.LLM.call_args[1]
    assert "language_model_only" not in call_kwargs
    assert "hf_config_path" not in call_kwargs


#
# Tool-calling tests
#
_WEATHER_TOOL_DICT: Final = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

_CALENDAR_TOOL_DICT: Final = {
    "type": "function",
    "function": {
        "name": "create_event",
        "description": "Create a calendar event.",
        "parameters": {
            "type": "object",
            "properties": {"title": {"type": "string"}},
            "required": ["title"],
        },
    },
}

_WEATHER_TOOL: Final = ToolDefinition.model_validate(_WEATHER_TOOL_DICT)
_CALENDAR_TOOL: Final = ToolDefinition.model_validate(_CALENDAR_TOOL_DICT)


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_forwards_tools_kwarg(mock_vllm):
    """Conversation.tools is forwarded to LLM.chat(tools=...)."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [_create_vllm_output(["ok"], "1")]

    engine = VLLMInferenceEngine(_get_default_model_params())
    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather in Tokyo?")],
        conversation_id="1",
    )
    engine.infer([conv], _get_default_inference_config())

    mock_vllm_instance.chat.assert_called_once()
    call_kwargs = mock_vllm_instance.chat.call_args.kwargs
    # Tools are dumped to OpenAI-format dicts before being handed to vLLM.
    assert call_kwargs["tools"] == [_WEATHER_TOOL_DICT]


def test_infer_preserves_tools_in_output_without_vllm():
    """Tool definitions survive in the conversation returned for the next turn."""
    engine = object.__new__(VLLMInferenceEngine)
    BaseInferenceEngine.__init__(
        engine,
        _get_default_model_params(),
        generation_params=GenerationParams(max_new_tokens=5),
    )
    engine._llm = Mock()
    engine._llm.chat.return_value = [
        SimpleNamespace(
            outputs=[SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop")],
            prompt_token_ids=[2],
        )
    ]
    engine._lora_request = None
    engine._tool_parser = None
    engine._save_conversation_to_scratch = Mock()
    engine._cleanup_scratch_file = Mock()
    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather in Tokyo?")],
        conversation_id="1",
    )

    with patch("oumi.inference.vllm_inference_engine.SamplingParams", create=True):
        result = engine.infer([conv], _get_default_inference_config())

    assert result[0].tools == conv.tools


def test_gemma4_replay_splits_narration_from_tool_call():
    """Gemma 4 receives narration before the call it introduced."""
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser_name = "gemma4"
    tool_call = ToolCall.model_validate(
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Tokyo"}',
            },
        }
    )
    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[
            Message(role=Role.USER, content="What's the weather in Tokyo?"),
            Message(
                role=Role.ASSISTANT,
                content="Let me check.",
                tool_calls=[tool_call],
            ),
            Message(role=Role.TOOL, content="22C, sunny", tool_call_id="call_abc"),
        ],
    )

    sent = engine._convert_conversation_to_vllm_input(conv)

    assert sent == [
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {"role": "assistant", "content": "Let me check."},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [tool_call.model_dump(mode="json")],
        },
        {"role": "tool", "content": "22C, sunny", "tool_call_id": "call_abc"},
    ]


def test_other_models_keep_narration_and_tool_call_fused():
    """Do not introduce adjacent assistant roles for unrelated templates."""
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser_name = "hermes"
    tool_call = ToolCall.model_validate(
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Tokyo"}',
            },
        }
    )
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="What's the weather in Tokyo?"),
            Message(
                role=Role.ASSISTANT,
                content="Let me check.",
                tool_calls=[tool_call],
            ),
        ]
    )

    sent = engine._convert_conversation_to_vllm_input(conv)

    assert sent == [
        {"role": "user", "content": "What's the weather in Tokyo?"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "tool_calls": [tool_call.model_dump(mode="json")],
        },
    ]


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_fast_path_when_no_tools(mock_vllm):
    """When no conversation has tools, chat() is called once without `tools`."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["a"], "1"),
        _create_vllm_output(["b"], "2"),
    ]

    engine = VLLMInferenceEngine(_get_default_model_params())
    convs = [
        Conversation(
            messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
        ),
        Conversation(
            messages=[Message(role=Role.USER, content="bye")], conversation_id="2"
        ),
    ]
    engine.infer(convs, _get_default_inference_config())

    assert mock_vllm_instance.chat.call_count == 1
    assert "tools" not in mock_vllm_instance.chat.call_args.kwargs


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_groups_conversations_by_tools(mock_vllm):
    """Heterogeneous tool sets dispatch as separate chat() calls in input order."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance

    # Two groups: T1 used by indices [0, 2], T2 used by [1]. Each group's
    # response is tagged so the stitched result can be verified to preserve
    # original (A, B, C) input order.
    def chat_side_effect(messages, **kwargs):
        tools = kwargs.get("tools")
        prefix = "weather" if tools == [_WEATHER_TOOL_DICT] else "calendar"
        return [_create_vllm_output([f"{prefix}-out"], f"{prefix}-id")] * len(messages)

    mock_vllm_instance.chat.side_effect = chat_side_effect

    engine = VLLMInferenceEngine(_get_default_model_params())
    convs = [
        Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="A")],
            conversation_id="A",
        ),
        Conversation(
            tools=[_CALENDAR_TOOL],
            messages=[Message(role=Role.USER, content="B")],
            conversation_id="B",
        ),
        Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="C")],
            conversation_id="C",
        ),
    ]
    results = engine.infer(convs, _get_default_inference_config())

    assert mock_vllm_instance.chat.call_count == 2
    tools_per_call = [
        call.kwargs.get("tools") for call in mock_vllm_instance.chat.call_args_list
    ]
    assert [_WEATHER_TOOL_DICT] in tools_per_call
    assert [_CALENDAR_TOOL_DICT] in tools_per_call

    # Original input order is preserved on the way out.
    assert [r.conversation_id for r in results] == ["A", "B", "C"]
    # And each conversation got the response for its own tool group.
    assert results[0].messages[-1].content == "weather-out"
    assert results[1].messages[-1].content == "calendar-out"
    assert results[2].messages[-1].content == "weather-out"


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_input_preserves_tool_calls_and_tool_call_id(mock_vllm):
    """Multi-turn tool-use messages round-trip into the chat() input."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [_create_vllm_output(["ok"], "1")]

    engine = VLLMInferenceEngine(_get_default_model_params())
    tool_call_dict = {
        "id": "call_abc",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
    }
    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[
            Message(role=Role.USER, content="What's the weather in Tokyo?"),
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[ToolCall.model_validate(tool_call_dict)],
            ),
            Message(role=Role.TOOL, content="22C, sunny", tool_call_id="call_abc"),
        ],
        conversation_id="1",
    )
    engine.infer([conv], _get_default_inference_config())

    sent = mock_vllm_instance.chat.call_args.args[0][0]
    # User message unchanged.
    assert sent[0]["role"] == "user"
    # Assistant tool-call message: content=None, tool_calls forwarded as dicts.
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"] is None
    assert sent[1]["tool_calls"] == [tool_call_dict]
    # Tool response: content + tool_call_id forwarded.
    assert sent[2]["role"] == "tool"
    assert sent[2]["content"] == "22C, sunny"
    assert sent[2]["tool_call_id"] == "call_abc"


@pytest.mark.parametrize("parsed_content", ["raw parser content", None])
def test_gemma4_parser_preserves_display_text_without_tool_calls(parsed_content):
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=False,
        tool_calls=[],
        content=parsed_content,
    )
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "gemma4"
    conv = Conversation(
        messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
    )
    chat_response = SimpleNamespace(outputs=[SimpleNamespace(text="raw protocol text")])
    messages, finish_reason_override = engine._build_response_messages(
        conv, chat_response
    )

    assistant = messages[-1]
    assert assistant.tool_calls is None
    assert assistant.content == "raw protocol text"
    assert finish_reason_override is None


@pytest.mark.parametrize(
    ("parsed_content", "expected_content"),
    [("clean answer", "clean answer"), (None, "clean display text")],
)
def test_other_parser_uses_extracted_content_without_tool_calls(
    parsed_content, expected_content
):
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=False,
        tool_calls=[],
        content=parsed_content,
    )
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "hermes"
    engine._tokenizer = Mock()
    conv = Conversation(
        messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
    )
    chat_response = SimpleNamespace(
        outputs=[SimpleNamespace(text="clean display text")]
    )
    messages, finish_reason_override = engine._build_response_messages(
        conv, chat_response
    )

    engine._tokenizer.decode.assert_not_called()
    parser_instance.extract_tool_calls.assert_called_once_with(
        "clean display text",
        request=ANY,
    )
    assistant = messages[-1]
    assert assistant.tool_calls is None
    assert assistant.content == expected_content
    assert finish_reason_override is None


def test_openai_parser_reads_gpt_oss_channels_from_token_ids():
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=False,
        tool_calls=[],
        content="no",
    )
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "openai"
    conv = Conversation(
        messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
    )
    completion = SimpleNamespace(
        text="analysisThe user greets me.assistantfinalno",
        token_ids=[200005, 35644, 200008],
    )

    messages, finish_reason_override = engine._build_response_messages(
        conv, SimpleNamespace(outputs=[completion])
    )

    parser_instance.extract_tool_calls.assert_called_once_with(
        completion.text,
        request=ANY,
        token_ids=[200005, 35644, 200008],
    )
    assert messages[-1].content == "no"
    assert finish_reason_override is None


def test_openai_parser_keeps_reasoning_out_of_an_unfinished_answer():
    """Without a final channel, `vllm serve` returns no content, not the reasoning."""
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=False, tool_calls=[], content=None
    )
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "openai"
    conv = Conversation(messages=[Message(role=Role.USER, content="hi")])
    completion = SimpleNamespace(
        text="analysisThe user greets me and", token_ids=[200005, 35644]
    )

    messages, _ = engine._build_response_messages(
        conv, SimpleNamespace(outputs=[completion])
    )

    assert messages[-1].content == ""


def _gpt_oss_engine(
    model_type: str = "gpt_oss",
) -> tuple[VLLMInferenceEngine, Mock]:
    engine = object.__new__(VLLMInferenceEngine)
    BaseInferenceEngine.__init__(
        engine,
        _get_default_model_params(),
        generation_params=GenerationParams(max_new_tokens=5),
    )
    engine._llm = Mock()
    engine._llm.model_config.hf_config.model_type = model_type
    engine._llm.generate.side_effect = lambda prompts, **_: [
        SimpleNamespace(
            outputs=[SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop")],
            prompt_token_ids=prompt["prompt_token_ids"],
        )
        for prompt in prompts
    ]
    engine._lora_request = None
    engine._tool_parser = None
    engine._save_conversation_to_scratch = Mock()
    engine._cleanup_scratch_file = Mock()
    return engine, engine._llm


class _FakeChatCompletionRequest(SimpleNamespace):
    """Stands in for vLLM's `ChatCompletionRequest`."""

    @classmethod
    def model_validate(cls, data: dict) -> "_FakeChatCompletionRequest":
        return cls(**{"tools": None, **data})


def test_gpt_oss_prompts_come_from_the_servers_harmony_builder():
    """Batch renders gpt-oss with the builder `vllm serve` uses, not LLM.chat."""
    calls = []

    def harmony_builder(server, request, should_include_tools):
        calls.append((server, request, should_include_tools))
        return [], [{"prompt_token_ids": [len(calls)]}]

    engine, llm = _gpt_oss_engine()
    with_tools = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather in Tokyo?")],
    )
    without_tools = Conversation(messages=[Message(role=Role.USER, content="hi")])
    module = "oumi.inference.vllm_inference_engine"
    with (
        patch(f"{module}.SamplingParams", create=True),
        patch(f"{module}.ChatCompletionRequest", _FakeChatCompletionRequest),
        patch(f"{module}._harmony_request_builder", return_value=harmony_builder),
    ):
        engine.infer([with_tools, without_tools], _get_default_inference_config())

    llm.chat.assert_not_called()
    sent_prompts = llm.generate.call_args.args[0]
    assert sent_prompts == [{"prompt_token_ids": [1]}, {"prompt_token_ids": [2]}]
    [(server, tool_request, tool_flag), (_, plain_request, plain_flag)] = calls
    assert not server.supports_browsing and not server.supports_code_interpreter
    assert tool_request.messages == [{"role": "user", "content": "weather in Tokyo?"}]
    assert tool_request.tools == [_WEATHER_TOOL_DICT]
    assert tool_flag is True
    assert plain_request.tools is None
    assert plain_flag is False


def test_other_models_keep_the_chat_template():
    engine, llm = _gpt_oss_engine(model_type="qwen3")
    llm.chat.return_value = [
        SimpleNamespace(
            outputs=[SimpleNamespace(text="ok", token_ids=[1], finish_reason="stop")],
            prompt_token_ids=[2],
        )
    ]
    conv = Conversation(messages=[Message(role=Role.USER, content="hi")])

    with patch("oumi.inference.vllm_inference_engine.SamplingParams", create=True):
        engine.infer([conv], _get_default_inference_config())

    llm.generate.assert_not_called()
    llm.chat.assert_called_once()


class _FakeToolsParam:
    """Stands in for vLLM's typed `ChatCompletionToolsParam`."""

    def __init__(self, data: dict):
        self.data = data

    @classmethod
    def model_validate(cls, data: dict) -> "_FakeToolsParam":
        return cls(data)


_FAILING_TOOLS_PARAM = Mock(model_validate=Mock(side_effect=ValueError("bad")))


@pytest.mark.parametrize(
    ("param_cls", "expect_typed"),
    [
        (_FakeToolsParam, True),
        (None, False),  # vLLM without `ChatCompletionToolsParam`
        (_FAILING_TOOLS_PARAM, False),
    ],
)
def test_build_parser_request_tools(param_cls, expect_typed):
    """Every parser gets the typed tools `vllm serve` gives it, when vLLM has them."""
    with patch(
        "oumi.inference.vllm_inference_engine.ChatCompletionToolsParam", param_cls
    ):
        tools = _build_parser_request_tools(Mock(), [_WEATHER_TOOL, _CALENDAR_TOOL])

    expected = [_WEATHER_TOOL_DICT, _CALENDAR_TOOL_DICT]
    if expect_typed:
        assert [type(t) for t in tools] == [_FakeToolsParam] * 2
        assert [t.data for t in tools] == expected
    else:
        assert tools == expected


def test_tool_call_parser_decodes_raw_tokens_with_special_tokens():
    """Parser input retains native control tokens while display text stays clean."""
    fake_call = Mock()
    fake_call.model_dump.return_value = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
    }
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=True,
        tool_calls=[fake_call],
        content=None,
    )
    tokenizer = Mock()
    raw_parser_text = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    tokenizer.decode.return_value = raw_parser_text

    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "gemma4"
    engine._tokenizer = tokenizer
    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather?")],
        conversation_id="1",
    )
    completion = SimpleNamespace(
        text='call:get_weather{city:<|"|>Tokyo<|"|>}',
        token_ids=[101, 102, 103],
    )

    messages, finish_reason_override = engine._build_response_messages(
        conv, SimpleNamespace(outputs=[completion])
    )

    tokenizer.decode.assert_called_once_with(
        [101, 102, 103],
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    parser_instance.extract_tool_calls.assert_called_once_with(
        raw_parser_text,
        request=ANY,
    )
    assert messages[-1].content is None
    assert messages[-1].tool_calls is not None
    assert messages[-1].tool_calls[0].function.name == "get_weather"
    assert finish_reason_override == FinishReason.TOOL_CALLS


@pytest.mark.parametrize("decode_result", [ValueError("bad token sequence"), ["text"]])
def test_tool_call_parser_falls_back_when_raw_token_decode_fails(decode_result):
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=False,
        tool_calls=[],
        content=None,
    )
    tokenizer = Mock()
    tokenizer.decode.side_effect = [decode_result]

    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser = parser_instance
    engine._tool_parser_name = "gemma4"
    engine._tokenizer = tokenizer
    conv = Conversation(
        messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
    )
    completion = SimpleNamespace(text="clean display text", token_ids=[101])

    messages, finish_reason_override = engine._build_response_messages(
        conv, SimpleNamespace(outputs=[completion])
    )

    parser_instance.extract_tool_calls.assert_called_once_with(
        "clean display text",
        request=ANY,
    )
    assert messages[-1].content == "clean display text"
    assert messages[-1].tool_calls is None
    assert finish_reason_override is None


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_tool_call_parser_populates_message_tool_calls(mock_vllm):
    """When tool_call_parser is set, parsed tool calls land on Message.tool_calls."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["<tool_call>...</tool_call>"], "1")
    ]

    # Stub tool call object exposing `.model_dump()`.
    fake_call = Mock()
    fake_call.model_dump.return_value = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
    }
    fake_extracted = SimpleNamespace(
        tools_called=True,
        tool_calls=[fake_call],
        content=None,
    )
    parser_instance = Mock()
    parser_instance.extract_tool_calls.return_value = fake_extracted
    parser_cls = Mock(return_value=parser_instance)
    manager = Mock()
    manager.get_tool_parser.return_value = parser_cls

    with (
        patch("oumi.inference.vllm_inference_engine.ToolParserManager", manager),
        patch(
            "oumi.inference.vllm_inference_engine._VLLM_TOOL_PARSERS_AVAILABLE", True
        ),
    ):
        engine = VLLMInferenceEngine(
            _get_default_model_params(), tool_call_parser="hermes"
        )

    conv = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather?")],
        conversation_id="1",
    )
    results = engine.infer([conv], _get_default_inference_config())

    assistant = results[0].messages[-1]
    # `Message.tool_calls` is `list[ToolCall]` after Pydantic validation;
    # round-trip through `model_dump` to compare against the OpenAI-format
    # dict produced by the (mocked) parser.
    assert assistant.tool_calls is not None
    assert [tc.model_dump(mode="json") for tc in assistant.tool_calls] == [
        fake_call.model_dump.return_value
    ]
    assert assistant.content is None
    assert results[0].metadata["finish_reason"] == "tool_calls"


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_tool_call_parser_error_falls_back_to_text(mock_vllm):
    """A parser exception leaves Message.tool_calls=None and keeps raw text."""
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [_create_vllm_output(["raw"], "1")]

    parser_instance = Mock()
    parser_instance.extract_tool_calls.side_effect = RuntimeError("boom")
    parser_cls = Mock(return_value=parser_instance)
    manager = Mock()
    manager.get_tool_parser.return_value = parser_cls

    with (
        patch("oumi.inference.vllm_inference_engine.ToolParserManager", manager),
        patch(
            "oumi.inference.vllm_inference_engine._VLLM_TOOL_PARSERS_AVAILABLE", True
        ),
    ):
        engine = VLLMInferenceEngine(
            _get_default_model_params(), tool_call_parser="hermes"
        )

    conv = Conversation(
        messages=[Message(role=Role.USER, content="hi")], conversation_id="1"
    )
    results = engine.infer([conv], _get_default_inference_config())

    assistant = results[0].messages[-1]
    assert assistant.tool_calls is None
    assert assistant.content == "raw"
    # Falls back to the raw vLLM finish reason (not overridden to "tool_calls").
    assert results[0].metadata.get("finish_reason") != "tool_calls"


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_tool_call_parser_unknown_name_raises(mock_vllm):
    """An unknown parser name raises a clear ValueError."""
    mock_vllm.LLM.return_value = Mock()

    manager = Mock()
    manager.get_tool_parser.side_effect = KeyError("not-a-parser")

    with (
        patch("oumi.inference.vllm_inference_engine.ToolParserManager", manager),
        patch(
            "oumi.inference.vllm_inference_engine._VLLM_TOOL_PARSERS_AVAILABLE", True
        ),
    ):
        with pytest.raises(ValueError, match="Unknown vLLM tool_call_parser"):
            VLLMInferenceEngine(
                _get_default_model_params(), tool_call_parser="not-a-parser"
            )


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_tool_call_parser_from_model_params(mock_vllm):
    """`model_params.tool_call_parser` is used when no kwarg is supplied."""
    mock_vllm.LLM.return_value = Mock()

    manager = Mock()
    parser_cls = Mock(return_value=Mock())
    manager.get_tool_parser.return_value = parser_cls

    params = _get_default_model_params()
    params.tool_call_parser = "hermes"

    with (
        patch("oumi.inference.vllm_inference_engine.ToolParserManager", manager),
        patch(
            "oumi.inference.vllm_inference_engine._VLLM_TOOL_PARSERS_AVAILABLE", True
        ),
    ):
        VLLMInferenceEngine(params)

    manager.get_tool_parser.assert_called_once_with("hermes")


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_extract_usage_counts_prompt_and_completion_tokens():
    usage = VLLMInferenceEngine._extract_usage_from_vllm_output(
        _create_vllm_output(
            ["a response"],
            "123",
            prompt_token_ids=[1, 2, 3, 4, 5],
            output_token_ids=[[10, 11, 12]],
        )
    )

    assert usage == {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "total_tokens": 8,
    }


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_extract_usage_sums_across_multiple_outputs():
    """Every sampled sequence is generated, so n>1 counts them all."""
    usage = VLLMInferenceEngine._extract_usage_from_vllm_output(
        _create_vllm_output(
            ["first", "second"],
            "123",
            prompt_token_ids=[1, 2],
            output_token_ids=[[10, 11], [20, 21, 22]],
        )
    )

    assert usage == {
        "prompt_tokens": 2,
        "completion_tokens": 5,
        "total_tokens": 7,
    }


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_extract_usage_returns_none_when_no_tokens_reported():
    """None keeps "not reported" distinguishable from a genuine zero."""
    assert (
        VLLMInferenceEngine._extract_usage_from_vllm_output(
            _create_vllm_output(["a response"], "123")
        )
        is None
    )


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_records_usage_metadata(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(
            ["The first time I saw"],
            "123",
            prompt_token_ids=[1, 2, 3, 4, 5],
            output_token_ids=[[10, 11, 12]],
        )
    ]

    engine = VLLMInferenceEngine(_get_default_model_params())
    conversation = Conversation(
        messages=[Message(content="Hi there", role=Role.USER)],
        metadata={"foo": "bar"},
        conversation_id="123",
    )

    result = engine.infer([conversation], _get_default_inference_config())

    assert result[0].metadata["usage"] == {
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "total_tokens": 8,
    }
    assert result[0].metadata["foo"] == "bar"


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_infer_online_omits_usage_when_no_tokens_reported(mock_vllm):
    mock_vllm_instance = Mock()
    mock_vllm.LLM.return_value = mock_vllm_instance
    mock_vllm_instance.chat.return_value = [
        _create_vllm_output(["The first time I saw"], "123")
    ]

    engine = VLLMInferenceEngine(_get_default_model_params())
    conversation = Conversation(
        messages=[Message(content="Hi there", role=Role.USER)],
        metadata={"foo": "bar"},
        conversation_id="123",
    )

    result = engine.infer([conversation], _get_default_inference_config())

    assert "usage" not in result[0].metadata


@pytest.mark.parametrize(
    ("parsed_content", "cleaned_content", "expected_content"),
    [
        ("<|channel>Checking.<channel|>", "Checking.", "Checking."),
        ("<|channel><channel|>", "", None),
        ("<|channel> <channel|>", " ", None),
        ("<|channel>Checking.", ["Checking."], None),
        ("<|channel>Checking.", ValueError("decode failed"), None),
    ],
)
def test_gemma4_tool_call_cleans_displayed_prefix(
    parsed_content, cleaned_content, expected_content
):
    engine = object.__new__(VLLMInferenceEngine)
    engine._tool_parser_name = "gemma4"
    engine._tool_parser = Mock()
    tool_call = ToolCall.model_validate(
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
        }
    )
    engine._tool_parser.extract_tool_calls.return_value = SimpleNamespace(
        tools_called=True, tool_calls=[tool_call], content=parsed_content
    )
    raw_text = parsed_content + "<|tool_call>call:get_weather{}<tool_call|>"
    engine._tokenizer = Mock()
    engine._tokenizer.decode.side_effect = [raw_text, cleaned_content]
    engine._tokenizer.encode.return_value = [201, 202]
    conversation = Conversation(messages=[Message(role=Role.USER, content="weather?")])
    completion = SimpleNamespace(text="Checking.call:get_weather{}", token_ids=[101])

    messages, finish_reason = engine._build_response_messages(
        conversation, SimpleNamespace(outputs=[completion])
    )

    engine._tokenizer.encode.assert_called_once_with(
        parsed_content, add_special_tokens=False
    )
    engine._tokenizer.decode.assert_called_with(
        [201, 202], skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    assert messages[-1].content == expected_content
    assert messages[-1].tool_calls == [tool_call]
    assert finish_reason == FinishReason.TOOL_CALLS


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [("<|channel>Checking<channel|>", "Checking"), ("<|channel><channel|>", None)],
)
def test_clean_tool_parser_content_with_real_tokenizer(prefix, expected):
    backend = Tokenizer(WordLevel({"[UNK]": 0, "Checking": 1}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token="[UNK]",
        additional_special_tokens=["<|channel>", "<channel|>"],
    )
    engine = object.__new__(VLLMInferenceEngine)
    engine._tokenizer = tokenizer

    assert engine._clean_tool_parser_content(prefix) == expected


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_build_serve_args_matches_engine_kwargs(mock_vllm):
    model_params = _get_default_model_params(use_lora=True)
    model_params.model_max_length = 4096
    model_params.tool_call_parser = "hermes"
    model_params.chat_template_kwargs = {"enable_thinking": False}

    with (
        patch("oumi.inference.vllm_inference_engine.get_lora_rank", return_value=32),
        patch("torch.cuda.device_count", return_value=1),
        patch(
            "oumi.inference.vllm_inference_engine._should_force_triton_gdn_backend",
            return_value=True,
        ),
    ):
        VLLMInferenceEngine(model_params)
        args = VLLMInferenceEngine.build_serve_args(model_params)

    engine_kwargs = mock_vllm.LLM.call_args.kwargs
    assert args[0] == engine_kwargs.pop("model") == "MlpEncoder"
    for key in engine_kwargs:
        assert f"--{key.replace('_', '-')}" in args
    assert args[1:] == [
        "--tokenizer",
        "openai-community/gpt2",
        "--trust-remote-code",
        "--dtype",
        "auto",
        "--tensor-parallel-size",
        "1",
        "--enable-prefix-caching",
        "--enable-lora",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.9",
        "--enforce-eager",
        "--max-lora-rank",
        "32",
        "--additional-config",
        '{"gdn_prefill_backend": "triton"}',
        "--lora-modules",
        "oumi_lora_adapter=/path/to/adapter",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--default-chat-template-kwargs",
        '{"enable_thinking": false}',
        "--generation-config",
        "vllm",
    ]


@pytest.mark.skipif(vllm_import_failed, reason="vLLM not available")
def test_build_serve_args_negates_false_flags():
    model_params = ModelParams(model_name="MlpEncoder", trust_remote_code=False)

    with patch("torch.cuda.device_count", return_value=1):
        args = VLLMInferenceEngine.build_serve_args(model_params)

    assert "--no-trust-remote-code" in args
    assert "--no-enable-lora" in args
    assert "--tokenizer" not in args
    assert "--max-model-len" not in args
    assert "--lora-modules" not in args
    assert "--tool-call-parser" not in args
    assert "--default-chat-template-kwargs" not in args
