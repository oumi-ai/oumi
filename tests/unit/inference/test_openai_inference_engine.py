import pytest

from oumi.core.configs import GenerationParams, ModelParams, RemoteParams
from oumi.core.types.conversation import Conversation, Message, Role
from oumi.core.types.tool_call import ToolDefinition
from oumi.inference.openai_inference_engine import (
    OpenAIInferenceEngine,
    _is_reasoning_model,
)

_WEATHER_TOOL = ToolDefinition.model_validate(
    {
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
)


@pytest.fixture
def openai_engine():
    return OpenAIInferenceEngine(
        model_params=ModelParams(model_name="gpt-4"),
        remote_params=RemoteParams(api_key="test_api_key", api_url="<placeholder>"),
    )


def test_convert_conversation_includes_user_id():
    engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name="gpt-4"),
        remote_params=RemoteParams(
            api_key="test_api_key", api_url="<placeholder>", user_id="ORG-7"
        ),
    )
    conversation = Conversation(messages=[Message(content="hi", role=Role.USER)])

    api_input = engine._convert_conversation_to_api_input(
        conversation, engine._generation_params, engine._model_params
    )

    assert api_input["user"] == "ORG-7"


def test_convert_conversation_omits_user_without_user_id(openai_engine):
    conversation = Conversation(messages=[Message(content="hi", role=Role.USER)])

    api_input = openai_engine._convert_conversation_to_api_input(
        conversation, openai_engine._generation_params, openai_engine._model_params
    )

    assert "user" not in api_input


def test_convert_conversation_omits_n():
    # GPT 6.2 models reject `n`, even at its default of 1.
    engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name="gpt-6.2-astra"),
        remote_params=RemoteParams(api_key="test_api_key", api_url="<placeholder>"),
    )
    conversation = Conversation(messages=[Message(content="hi", role=Role.USER)])

    api_input = engine._convert_conversation_to_api_input(
        conversation, engine._generation_params, engine._model_params
    )

    assert "n" not in api_input


def test_openai_init_with_custom_params():
    """Test initialization with custom parameters."""
    model_params = ModelParams(model_name="gpt-4")
    remote_params = RemoteParams(
        api_url="custom-url",
        api_key="custom-key",
    )
    engine = OpenAIInferenceEngine(
        model_params=model_params, remote_params=remote_params
    )
    assert engine._model_params.model_name == "gpt-4"
    assert engine._remote_params.api_url == "custom-url"
    assert engine._remote_params.api_key == "custom-key"


def test_openai_init_default_params():
    """Test initialization with default parameters."""
    model_params = ModelParams(model_name="gpt-4")
    engine = OpenAIInferenceEngine(model_params)
    assert engine._model_params.model_name == "gpt-4"
    assert engine._remote_params.api_url == "https://api.openai.com/v1/chat/completions"
    assert engine._remote_params.api_key_env_varname == "OPENAI_API_KEY"


@pytest.mark.parametrize(
    ("model_name,logit_bias,temperature,expected_logit_bias,expected_temperature,"),
    [
        ("some_model", {"token": 0.0}, 0.0, {"token": 0.0}, 0.0),
        ("gpt-4", {"token": 0.5}, 0.7, {"token": 0.5}, 0.7),
        # Reasoning models should have temperature omitted and logit_bias cleared
        ("o1-preview", {"token": 0.0}, 0.0, {}, None),
        ("o1", {"token": 0.5}, 0.8, {}, None),
        ("o1-2024-12-17", {"token": 0.5}, 0.5, {}, None),
        ("o1-mini", {"token": 0.5}, 0.5, {}, None),
        ("o3-mini", {"token": 0.5}, 0.5, {}, None),
        ("o4-mini", {"token": 0.5}, 0.5, {}, None),
        ("gpt-5", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5-2025-08-07", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5-mini", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5-mini-2025-08-07", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5-nano", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5-nano-2025-08-07", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5.5", {"token": 0.5}, 0.8, {}, None),
        ("gpt-5.6-sol", {"token": 0.5}, 0.8, {}, None),
        ("gpt-6-astra", {"token": 0.5}, 0.7, {}, None),
        ("gpt-6.1-sol", {"token": 0.5}, 0.7, {}, None),
        # Reasoning models that don't reason by default keep their temperature
        ("gpt-5.1", {"token": 0.5}, 0.7, {}, 0.7),
        ("gpt-5.2-2025-12-11", {"token": 0.5}, 0.7, {}, 0.7),
        ("gpt-5.4", {"token": 0.5}, 0.7, {}, 0.7),
        ("gpt-5.4-mini-2026-03-17", {"token": 0.5}, 0.7, {}, 0.7),
    ],
    ids=[
        "standard_model",
        "gpt4_standard",
        "o1_preview",
        "o1",
        "o1_dated",
        "o1_mini",
        "o3_mini",
        "o4_mini",
        "gpt5",
        "gpt5_dated",
        "gpt5_mini",
        "gpt5_mini_dated",
        "gpt5_nano",
        "gpt5_nano_dated",
        "gpt5_5",
        "gpt5_6",
        "gpt6",
        "gpt6_1",
        "gpt5_1_no_reasoning_default",
        "gpt5_2_no_reasoning_default",
        "gpt5_4_no_reasoning_default",
        "gpt5_4_mini_no_reasoning_default",
    ],
)
def test_default_params(
    model_name, logit_bias, temperature, expected_logit_bias, expected_temperature
):
    openai_engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name=model_name),
        generation_params=GenerationParams(
            temperature=temperature,
            logit_bias=logit_bias,
        ),
    )
    assert openai_engine._remote_params.num_workers == 50
    assert openai_engine._remote_params.politeness_policy == 60.0

    conversation = Conversation(
        messages=[
            Message(content="Hello", role=Role.USER),
        ]
    )

    api_input = openai_engine._convert_conversation_to_api_input(
        conversation, openai_engine._generation_params, openai_engine._model_params
    )

    assert api_input["model"] == model_name
    if expected_temperature is None:
        assert "temperature" not in api_input
    else:
        assert api_input["temperature"] == expected_temperature
    if expected_logit_bias:
        assert api_input["logit_bias"] == expected_logit_bias
    else:
        assert "logit_bias" not in api_input


@pytest.mark.parametrize(
    ("model_name", "expected"),
    [
        # Reasoning models (should return True)
        ("o1", True),
        ("o1-preview", True),
        ("o1-mini", True),
        ("o1-2024-12-17", True),
        ("o3-mini", True),
        ("o4-mini", True),
        ("gpt-5", True),
        ("gpt-5-mini", True),
        ("gpt-5-nano", True),
        ("gpt-5-2025-08-07", True),
        ("gpt-5-mini-2025-08-07", True),
        ("gpt-5-nano-2025-08-07", True),
        ("gpt-5.4", True),
        ("gpt-6-astra", True),
        # Non-reasoning models (should return False)
        ("gpt-4", False),
        ("gpt-4-turbo", False),
        ("gpt-4.1", False),
        ("gpt-4.1-mini", False),
        ("gpt-3.5-turbo", False),
        ("claude-3-opus", False),
        ("some-random-model", False),
        ("", False),
    ],
)
def test_is_reasoning_model(model_name: str, expected: bool):
    """Test _is_reasoning_model correctly identifies reasoning models."""
    assert _is_reasoning_model(model_name) == expected


@pytest.mark.parametrize(
    ("model_name", "expected_top_p"),
    [
        ("o3-mini", None),
        ("gpt-5", None),
        ("gpt-6-astra", None),
        # These don't reason by default, so they accept top_p
        ("gpt-5.4", 0.9),
        ("gpt-4.1", 0.9),
    ],
)
def test_top_p_is_omitted_for_models_that_reject_it(
    model_name: str, expected_top_p: float | None
):
    engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name=model_name),
        generation_params=GenerationParams(top_p=0.9),
    )
    conversation = Conversation(messages=[Message(role=Role.USER, content="Hello")])

    api_input = engine._convert_conversation_to_api_input(
        conversation, engine._generation_params, engine._model_params
    )

    assert api_input.get("top_p") == expected_top_p


def test_reasoning_model_does_not_drop_tool_fields():
    """Reasoning-model overrides (temperature, logit_bias) preserve tool fields."""
    engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name="o1"),
        remote_params=RemoteParams(api_key="x", api_url="<placeholder>"),
        generation_params=GenerationParams(
            max_new_tokens=64,
            tool_choice="auto",
            parallel_tool_calls=False,
        ),
    )
    conversation = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather?")],
    )

    api_input = engine._convert_conversation_to_api_input(
        conversation, engine._generation_params, engine._model_params
    )
    # Reasoning-model overrides apply.
    assert "temperature" not in api_input
    assert "logit_bias" not in api_input
    # Tool fields are not dropped.
    assert api_input["tools"] == [
        _WEATHER_TOOL.model_dump(mode="json", exclude_none=True)
    ]
    assert api_input["tool_choice"] == "auto"
    assert api_input["parallel_tool_calls"] is False


@pytest.mark.parametrize(
    ("model_name", "with_tools", "expected_effort"),
    [
        ("gpt-6.1-terra", True, "none"),
        ("gpt-5.6-sol", True, "none"),
        ("gpt-6.1-terra", False, None),
        ("gpt-5.5", True, None),
        ("gpt-4.1", True, None),
    ],
)
def test_reasoning_is_turned_off_only_for_models_that_reject_tools(
    model_name: str, with_tools: bool, expected_effort: str | None
):
    """gpt-5.6 and gpt-6 models only accept tools with reasoning_effort "none"."""
    engine = OpenAIInferenceEngine(
        model_params=ModelParams(model_name=model_name),
        remote_params=RemoteParams(api_key="x", api_url="<placeholder>"),
    )
    conversation = Conversation(
        tools=[_WEATHER_TOOL] if with_tools else None,
        messages=[Message(role=Role.USER, content="weather?")],
    )

    api_input = engine._convert_conversation_to_api_input(
        conversation, engine._generation_params, engine._model_params
    )

    assert api_input.get("reasoning_effort") == expected_effort
