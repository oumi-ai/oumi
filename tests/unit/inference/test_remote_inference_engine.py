import asyncio
import inspect
import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Any, Final, cast
from unittest.mock import AsyncMock, patch

import aiohttp
import jsonlines
import PIL.Image
import pytest
from aioresponses import CallbackResult, aioresponses
from pydantic import BaseModel

from oumi.core.configs import (
    GenerationParams,
    InferenceConfig,
    ModelParams,
    RemoteParams,
)
from oumi.core.configs.params.guided_decoding_params import GuidedDecodingParams
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    FinishReason,
    Message,
    Role,
    Type,
)
from oumi.core.types.tool_call import ToolCall, ToolDefinition
from oumi.inference import RemoteInferenceEngine
from oumi.inference.remote_inference_engine import BatchStatus
from oumi.utils.conversation_utils import (
    base64encode_content_item_image_bytes,
)
from oumi.utils.http import APIStatusError
from oumi.utils.image_utils import (
    create_png_bytes_from_image,
)
from tests import get_testdata_dir

_TARGET_SERVER_BASE: Final[str] = "http://fakeurl"
_TARGET_SERVER: Final[str] = "http://fakeurl/somepath"
_TEST_IMAGE_DIR: Final[Path] = get_testdata_dir() / "images"


#
# Fixtures
#
@pytest.fixture
def mock_aioresponse():
    with aioresponses() as m:
        yield m


@pytest.fixture(autouse=False)
def mock_polite_adaptive_semaphore():
    with patch(
        "oumi.inference.remote_inference_engine.PoliteAdaptiveSemaphore",
        return_value=AsyncMock(),
    ) as mock_polite_adaptive_semaphore:
        yield mock_polite_adaptive_semaphore


@pytest.fixture
def mock_asyncio_sleep():
    async def mock_sleep(delay):
        pass

    with patch("asyncio.sleep", side_effect=mock_sleep) as asyncio_sleep:
        yield asyncio_sleep


def _get_default_model_params() -> ModelParams:
    return ModelParams(
        model_name="MlpEncoder",
        trust_remote_code=True,
        tokenizer_name="openai-community/gpt2",
    )


def _get_default_inference_config() -> InferenceConfig:
    return InferenceConfig(
        generation=GenerationParams(max_new_tokens=5),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )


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


def create_test_text_only_conversation():
    return Conversation(
        messages=[
            Message(content="You are an assistant!", role=Role.SYSTEM),
            Message(content="Hello", role=Role.USER),
            Message(content="Hi there!", role=Role.ASSISTANT),
            Message(content="How are you?", role=Role.USER),
        ]
    )


def create_test_png_image_bytes() -> bytes:
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    return create_png_bytes_from_image(pil_image)


def create_test_png_image_base64_str() -> str:
    return base64encode_content_item_image_bytes(
        ContentItem(binary=create_test_png_image_bytes(), type=Type.IMAGE_BINARY),
        add_mime_prefix=True,
    )


def create_test_multimodal_text_image_conversation():
    png_bytes = create_test_png_image_bytes()
    return Conversation(
        messages=[
            Message(content="You are an assistant!", role=Role.SYSTEM),
            Message(
                role=Role.USER,
                content=[
                    ContentItem(binary=png_bytes, type=Type.IMAGE_BINARY),
                    ContentItem(content="Hello", type=Type.TEXT),
                    ContentItem(content="there", type=Type.TEXT),
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content=[
                    ContentItem(content="Greetings!", type=Type.TEXT),
                    ContentItem(
                        content="http://oumi.ai/test.png",
                        type=Type.IMAGE_URL,
                    ),
                ],
            ),
            Message(
                role=Role.USER,
                content=[
                    ContentItem(content="Describe this image", type=Type.TEXT),
                    ContentItem(
                        content=str(
                            _TEST_IMAGE_DIR / "the_great_wave_off_kanagawa.jpg"
                        ),
                        type=Type.IMAGE_PATH,
                    ),
                ],
            ),
        ]
    )


def _make_batch_result_line(custom_id: str, content: str) -> str:
    """Build a single JSONL line for a batch output file."""
    return json.dumps(
        {
            "custom_id": custom_id,
            "response": {
                "body": {
                    "choices": [{"message": {"role": "assistant", "content": content}}]
                }
            },
        }
    )


def _make_batch_status_payload(
    total: int,
    completed: int,
    failed: int,
    output_file_id: str | None = "file-output-123",
    error_file_id: str | None = None,
    status: str = "completed",
    error: str | None = None,
) -> dict:
    """Build the batch status API response payload."""
    payload: dict[str, Any] = {
        "id": "batch-123",
        "status": status,
        "request_counts": {"total": total, "completed": completed, "failed": failed},
    }
    if output_file_id:
        payload["output_file_id"] = output_file_id
    if error_file_id:
        payload["error_file_id"] = error_file_id
    if error:
        payload["error"] = error
    return payload


def _make_conversations(*contents: str) -> list[Conversation]:
    """Build conversations from user message content strings."""
    return [
        Conversation(messages=[Message(content=c, role=Role.USER)]) for c in contents
    ]


def _make_engine() -> RemoteInferenceEngine:
    """Create a RemoteInferenceEngine with default test params."""
    return RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )


class AsyncContextManagerMock:
    """Mock for async context manager."""

    def __init__(self):
        self.record_success = AsyncMock()
        self.record_error = AsyncMock()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def read(self):
        return b"test data"


#
# Tests
#
def test_infer_online():
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            content="Hello world!",
                            type=Type.TEXT,
                        ),
                        ContentItem(
                            content="/tmp/hello/again.png",
                            binary=b"a binary image",
                            type=Type.IMAGE_PATH,
                        ),
                        ContentItem(
                            content="a url for our image",
                            type=Type.IMAGE_URL,
                        ),
                        ContentItem(
                            binary=b"a binary image",
                            type=Type.IMAGE_BINARY,
                        ),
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
        result = engine.infer(
            [conversation],
            _get_default_inference_config(),
        )
        assert expected_result == result


def test_infer_online_no_base_api():
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            content="Hello world!",
                            type=Type.TEXT,
                        ),
                        ContentItem(
                            content="/tmp/hello/again.png",
                            binary=b"a binary image",
                            type=Type.IMAGE_PATH,
                        ),
                        ContentItem(
                            content="a url for our image",
                            type=Type.IMAGE_URL,
                        ),
                        ContentItem(
                            binary=b"a binary image",
                            type=Type.IMAGE_BINARY,
                        ),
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
        result = engine.infer(
            [conversation],
            _get_default_inference_config(),
        )
        assert expected_result == result


def test_infer_online_falls_back_to_default_url():
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            content="Hello world!",
                            type=Type.TEXT,
                        ),
                        ContentItem(
                            content="/tmp/hello/again.png",
                            binary=b"a binary image",
                            type=Type.IMAGE_PATH,
                        ),
                        ContentItem(
                            content="a url for our image",
                            type=Type.IMAGE_URL,
                        ),
                        ContentItem(
                            binary=b"a binary image",
                            type=Type.IMAGE_BINARY,
                        ),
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
        inference_config = _get_default_inference_config()
        inference_config.remote_params = None
        result = engine.infer(
            [conversation],
            inference_config,
        )
        assert expected_result == result


def test_infer_online_falls_back_to_default_api_key():
    def callback(url, **kwargs):
        # Verify our headers
        assert kwargs["headers"]["Authorization"] == "Bearer 1234"

    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
            callback=callback,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, api_key="1234"),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            content="Hello world!",
                            type=Type.TEXT,
                        ),
                        ContentItem(
                            content="/tmp/hello/again.png",
                            binary=b"a binary image",
                            type=Type.IMAGE_PATH,
                        ),
                        ContentItem(
                            content="a url for our image",
                            type=Type.IMAGE_URL,
                        ),
                        ContentItem(
                            binary=b"a binary image",
                            type=Type.IMAGE_BINARY,
                        ),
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
        inference_config = _get_default_inference_config()
        inference_config.remote_params = None
        result = engine.infer(
            [conversation],
            inference_config,
        )
        assert expected_result == result


def test_infer_online_falls_back_to_default_api_key_env_varname(monkeypatch):
    def callback(url, **kwargs):
        # Verify our headers
        assert kwargs["headers"]["Authorization"] == "Bearer 4321"

    monkeypatch.setenv("NEW_API_KEY_VAR", "4321")
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
            callback=callback,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER, api_key_env_varname="NEW_API_KEY_VAR"
            ),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            content="Hello world!",
                            type=Type.TEXT,
                        ),
                        ContentItem(
                            content="/tmp/hello/again.png",
                            binary=b"a binary image",
                            type=Type.IMAGE_PATH,
                        ),
                        ContentItem(
                            content="a url for our image",
                            type=Type.IMAGE_URL,
                        ),
                        ContentItem(
                            binary=b"a binary image",
                            type=Type.IMAGE_BINARY,
                        ),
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
        inference_config = _get_default_inference_config()
        inference_config.remote_params = None
        result = engine.infer(
            [conversation],
            inference_config,
        )
        assert expected_result == result


def test_infer_no_remote_params_api_url():
    with pytest.raises(ValueError, match="API URL is required for remote inference."):
        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
        )
        engine.infer(
            input=[Conversation(messages=[])],
        )


def test_infer_no_api_key():
    with pytest.raises(
        ValueError,
        match=(
            r"An API key is required for remote inference with the "
            r"`RemoteInferenceEngine` inference engine. Please set the environment "
            r"variable `MY_API_KEY`."
        ),
    ):
        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                api_key_env_varname="MY_API_KEY",  # Indicates that API key is required.
            ),
        )
        engine.infer(
            input=[Conversation(messages=[])],
        )


def test_infer_online_empty():
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    expected_result = []
    result = engine.infer(
        [],
        _get_default_inference_config(),
    )
    assert expected_result == result


def test_infer_online_fast_fail_nonretriable(mock_asyncio_sleep):
    with aioresponses() as m:
        # Only set up one response since it should fail immediately
        m.post(
            _TARGET_SERVER, status=401, payload={"error": {"message": "Unauthorized"}}
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=3,  # Even with retries configured, should fail immediately
            ),
        )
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
        with pytest.raises(RuntimeError, match="Non-retriable error: Unauthorized"):
            _ = engine.infer(
                [conversation],
                _get_default_inference_config(),
            )
        # Should not retry on 401
        assert mock_asyncio_sleep.call_count == 0


def test_infer_online_fails_with_message(mock_asyncio_sleep):
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=504,
            payload={"error": {"message": "Gateway timeout"}},
        )
        m.post(
            _TARGET_SERVER,
            status=429,
            payload={"error": {"message": "Too many requests"}},
        )
        m.post(
            _TARGET_SERVER,
            status=503,
            payload={"error": {"message": "Service unavailable"}},
        )
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
        )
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
        config = _get_default_inference_config()
        if config.remote_params is not None:
            config.remote_params.max_retries = 0

        with pytest.raises(APIStatusError) as exc_info:
            _ = engine.infer(
                [conversation],
                config,
            )
        assert "Failed to query API after 1 attempts. Reason: Gateway timeout" in str(
            exc_info.value
        )
        assert exc_info.value.status_code == 504
        assert exc_info.value.api_input is not None
        with pytest.raises(APIStatusError) as exc_info:
            _ = engine.infer(
                [conversation],
                config,
            )
        assert "Failed to query API after 1 attempts. Reason: Too many requests" in str(
            exc_info.value
        )
        assert exc_info.value.status_code == 429
        assert exc_info.value.api_input is not None
        with pytest.raises(APIStatusError) as exc_info:
            _ = engine.infer(
                [conversation],
                config,
            )
        assert (
            "Failed to query API after 1 attempts. Reason: Service unavailable"
            in str(exc_info.value)
        )
        assert exc_info.value.status_code == 503
        assert exc_info.value.api_input is not None
        with pytest.raises(APIStatusError) as exc_info:
            _ = engine.infer(
                [conversation],
                config,
            )
        assert (
            "Failed to query API after 1 attempts. Reason: Internal server error"
            in str(exc_info.value)
        )
        assert exc_info.value.status_code == 500
        assert exc_info.value.api_input is not None

        # No retries
        assert mock_asyncio_sleep.call_count == 0


def test_infer_online_fails_with_message_and_retries(mock_asyncio_sleep):
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )

        config = _get_default_inference_config()
        # _query_api uses config.remote_params over the engine's, so pin it here.
        if config.remote_params is not None:
            config.remote_params.max_retries = 3
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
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
        with pytest.raises(
            APIStatusError,
            match="Failed to query API after 4 attempts. Reason: Internal server error",
        ) as exc_info:
            _ = engine.infer(
                [conversation],
                config,
            )
        assert exc_info.value.api_input is not None
        # 3 retries
        assert mock_asyncio_sleep.call_count == 3


def test_infer_online_fallback_backoff_curve(mock_asyncio_sleep):
    with patch("random.uniform", return_value=1.0):
        with aioresponses() as m:
            for _ in range(6):  # max_retries=5 -> 6 attempts
                m.post(
                    _TARGET_SERVER,
                    status=500,
                    payload={"error": {"message": "Internal server error"}},
                )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            with pytest.raises(APIStatusError):
                _ = engine.infer([conversation], config)
            delays = [call.args[0] for call in mock_asyncio_sleep.call_args_list]
            assert delays == [1.0, 10.0, 30.0, 30.0, 30.0]


def test_infer_online_honors_retry_after_delta(mock_asyncio_sleep):
    with patch("random.uniform", return_value=1.0):
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=429,
                headers={"Retry-After": "45"},
                payload={"error": {"message": "Rate limited"}},
            )
            m.post(
                _TARGET_SERVER,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                },
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            result = engine.infer([conversation], config)
            assert result[0].messages[-1].content == "ok"
            delays = [call.args[0] for call in mock_asyncio_sleep.call_args_list]
            assert delays == [45.0]  # honored header, not the 1s backoff


def test_infer_online_retry_after_honored_in_full(mock_asyncio_sleep):
    # Retry-After takes precedence over our backoff and is NOT capped; only the
    # exponential fallback is bounded by retry_backoff_max.
    with patch("random.uniform", return_value=1.0):
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=429,
                headers={"Retry-After": "600"},
                payload={"error": {"message": "Rate limited"}},
            )
            m.post(
                _TARGET_SERVER,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                },
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            engine.infer([conversation], config)
            delays = [call.args[0] for call in mock_asyncio_sleep.call_args_list]
            assert delays == [600.0]  # honored in full, not truncated


def test_infer_online_short_retry_after_does_not_shorten_backoff(
    mock_asyncio_sleep,
):
    with patch("random.uniform", return_value=1.0):
        with aioresponses() as m:
            for _ in range(3):
                m.post(
                    _TARGET_SERVER,
                    status=429,
                    headers={"Retry-After": "1"},
                    payload={"error": {"message": "Rate limited"}},
                )
            m.post(
                _TARGET_SERVER,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                },
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            engine.infer([conversation], config)
            delays = [call.args[0] for call in mock_asyncio_sleep.call_args_list]
            assert delays == [1.0, 10.0, 30.0]


def test_infer_online_retry_after_jitter_applied(mock_asyncio_sleep):
    with patch("random.uniform", return_value=1.2):
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=429,
                headers={"Retry-After": "10"},
                payload={"error": {"message": "Rate limited"}},
            )
            m.post(
                _TARGET_SERVER,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                },
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            engine.infer([conversation], config)
            delays = [call.args[0] for call in mock_asyncio_sleep.call_args_list]
            assert delays == [12.0]  # 10 * 1.2 jitter factor


def test_infer_online_retry_jitter_widens_with_num_workers(mock_asyncio_sleep):
    # The jitter window scales with num_workers (capped) so a large batch spreads
    # its retries instead of waking in a tight cluster.
    with patch("random.uniform", return_value=1.0) as mock_uniform:
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=429,
                headers={"Retry-After": "10"},
                payload={"error": {"message": "Rate limited"}},
            )
            m.post(
                _TARGET_SERVER,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                },
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER),
            )
            config = _get_default_inference_config()
            assert config.remote_params is not None
            config.remote_params.num_workers = 10  # 0.25 * 10 = 2.5 -> capped at 1.0
            conversation = Conversation(
                messages=[Message(content="Hello world!", role=Role.USER)],
                conversation_id="123",
            )
            engine.infer([conversation], config)
            # jitter_fraction capped at _MAX_RETRY_JITTER_FRACTION -> uniform(1.0, 2.0)
            mock_uniform.assert_called_with(1.0, 2.0)


def test_infer_online_rate_limiter_repaces_each_retry(mock_asyncio_sleep):
    # Every attempt (not just the first) re-paces through the rate limiter, so a
    # burst of retries still respects the configured RPM/TPM window.
    with patch("random.uniform", return_value=1.0):
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                requests_per_minute=1000,
                use_adaptive_concurrency=False,
            ),
        )
        assert engine._rate_limiter is not None
        mock_wait = AsyncMock()
        with patch.object(engine._rate_limiter, "wait_if_needed", mock_wait):
            with aioresponses() as m:
                m.post(
                    _TARGET_SERVER,
                    status=500,
                    payload={"error": {"message": "server error"}},
                )
                m.post(
                    _TARGET_SERVER,
                    payload={
                        "choices": [{"message": {"role": "assistant", "content": "ok"}}]
                    },
                )
                result = engine.infer(
                    [Conversation(messages=[Message(content="hi", role=Role.USER)])]
                )
        assert result[0].messages[-1].content == "ok"
        assert mock_wait.call_count == 2  # one per attempt (500 then 200)


def test_infer_online_recovers_from_retries():
    with aioresponses() as m:
        m.post(_TARGET_SERVER, status=500)
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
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
        result = engine.infer(
            [conversation],
            _get_default_inference_config(),
        )
        assert expected_result == result


def test_infer_online_multiple_requests():
    # Note: We use the first message's content as the key to avoid
    # stringifying the message object.
    response_by_conversation_id = {
        "Hello world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            },
        },
        "Goodbye world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The second time I saw",
                        }
                    }
                ]
            },
        },
    }

    def response_callback(url: str, **kwargs: Any) -> CallbackResult:
        """Callback for mocked API responses."""
        request = kwargs.get("json", {})
        messages = request.get("messages", [])
        if not messages:
            raise ValueError("No messages in request")
        content = messages[0].get("content", "")
        if not content:
            raise ValueError("No content in message")
        conversation_id = (
            content if isinstance(content, str) else content[0].get("text")
        )

        if response := response_by_conversation_id.get(conversation_id):
            # Extract status and payload from the response dict
            return CallbackResult(
                status=response["status"], payload=response["payload"]
            )

        raise ValueError(
            "Test error: Static response not found for "
            f"conversation_id: {conversation_id}"
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=response_callback, repeat=True)

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation1 = Conversation(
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
        conversation2 = Conversation(
            messages=[
                Message(
                    content="Goodbye world!",
                    role=Role.USER,
                ),
                Message(
                    content="Goodbye again!",
                    role=Role.USER,
                ),
            ],
            metadata={"bar": "foo"},
            conversation_id="321",
        )
        expected_result = [
            Conversation(
                messages=[
                    *conversation1.messages,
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
                    *conversation2.messages,
                    Message(
                        content="The second time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="321",
            ),
        ]
        result = engine.infer(
            [conversation1, conversation2],
            _get_default_inference_config(),
        )
        assert expected_result == result


def test_infer_online_multiple_requests_politeness():
    # Note: We use the first message's content as the key to avoid
    # stringifying the message object.
    response_by_conversation_id = {
        "Hello world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            },
        },
        "Goodbye world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The second time I saw",
                        }
                    }
                ]
            },
        },
    }

    def response_callback(url: str, **kwargs: Any) -> CallbackResult:
        """Callback for mocked API responses."""
        request = kwargs.get("json", {})
        messages = request.get("messages", [])
        if not messages:
            raise ValueError("No messages in request")
        content = messages[0].get("content", "")
        if not content:
            raise ValueError("No content in message")
        conversation_id = (
            content if isinstance(content, str) else content[0].get("text")
        )

        if response := response_by_conversation_id.get(conversation_id):
            # Extract status and payload from the response dict
            return CallbackResult(
                status=response["status"], payload=response["payload"]
            )

        raise ValueError(
            "Test error: Static response not found for "
            f"conversation_id: {conversation_id}"
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=response_callback, repeat=True)

        remote_params = RemoteParams(api_url=_TARGET_SERVER, politeness_policy=0.5)
        engine = RemoteInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        )
        conversation1 = Conversation(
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
        conversation2 = Conversation(
            messages=[
                Message(
                    content="Goodbye world!",
                    role=Role.USER,
                ),
                Message(
                    content="Goodbye again!",
                    role=Role.USER,
                ),
            ],
            metadata={"bar": "foo"},
            conversation_id="321",
        )
        expected_result = [
            Conversation(
                messages=[
                    *conversation1.messages,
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
                    *conversation2.messages,
                    Message(
                        content="The second time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="321",
            ),
        ]
        start = time.time()
        inference_config = InferenceConfig(
            generation=GenerationParams(
                max_new_tokens=5,
            ),
            remote_params=remote_params,
        )
        result = engine.infer(
            [conversation1, conversation2],
            inference_config,
        )
        total_time = time.time() - start
        assert 0.5 < total_time < 1.0
        assert expected_result == result


def test_infer_online_multiple_requests_politeness_multiple_workers():
    # Note: We use the first message's content as the key to avoid
    # stringifying the message object.
    response_by_conversation_id = {
        "Hello world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The first time I saw",
                        }
                    }
                ]
            },
        },
        "Goodbye world!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The second time I saw",
                        }
                    }
                ]
            },
        },
        "Goodbye twice!": {
            "status": 200,
            "payload": {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "The third time I saw",
                        }
                    }
                ]
            },
        },
    }

    def response_callback(url: str, **kwargs: Any) -> CallbackResult:
        """Callback for mocked API responses."""
        request = kwargs.get("json", {})
        messages = request.get("messages", [])
        if not messages:
            raise ValueError("No messages in request")
        content = messages[0].get("content", "")
        if not content:
            raise ValueError("No content in message")
        conversation_id = (
            content if isinstance(content, str) else content[0].get("text")
        )

        if response := response_by_conversation_id.get(conversation_id):
            # Extract status and payload from the response dict
            return CallbackResult(
                status=response["status"], payload=response["payload"]
            )

        raise ValueError(
            "Test error: Static response not found "
            f"for conversation_id: {conversation_id}"
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=response_callback, repeat=True)

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            politeness_policy=0.5,
            num_workers=2,
            use_adaptive_concurrency=False,
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        )

        conversation1 = Conversation(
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
        conversation2 = Conversation(
            messages=[
                Message(
                    content="Goodbye world!",
                    role=Role.USER,
                ),
                Message(
                    content="Goodbye again!",
                    role=Role.USER,
                ),
            ],
            metadata={"bar": "foo"},
            conversation_id="321",
        )
        conversation3 = Conversation(
            messages=[
                Message(
                    content="Goodbye twice!",
                    role=Role.USER,
                ),
                Message(
                    content="Goodbye again!",
                    role=Role.USER,
                ),
            ],
            metadata={"bar": "foo"},
            conversation_id="3210",
        )
        expected_result = [
            Conversation(
                messages=[
                    *conversation1.messages,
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
                    *conversation2.messages,
                    Message(
                        content="The second time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="321",
            ),
            Conversation(
                messages=[
                    *conversation3.messages,
                    Message(
                        content="The third time I saw",
                        role=Role.ASSISTANT,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="3210",
            ),
        ]
        start = time.time()
        inference_config = InferenceConfig(
            generation=GenerationParams(
                max_new_tokens=5,
            ),
            remote_params=remote_params,
        )
        result = engine.infer(
            [conversation1, conversation2, conversation3],
            inference_config,
        )
        assert expected_result == result
        total_time = time.time() - start
        assert 0.5 < total_time < 1.0


def test_infer_from_file_empty():
    with tempfile.TemporaryDirectory() as output_temp_dir:
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"
        _setup_input_conversations(str(input_path), [])
        remote_params = RemoteParams(api_url=_TARGET_SERVER, num_workers=2)
        engine = RemoteInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        )
        output_path = Path(output_temp_dir) / "b" / "output.jsonl"
        inference_config = InferenceConfig(
            input_path=str(input_path),
            output_path=str(output_path),
            generation=GenerationParams(
                max_new_tokens=5,
            ),
            remote_params=remote_params,
        )
        infer_result = engine.infer(inference_config=inference_config)
        assert [] == infer_result


def test_infer_from_file_to_file():
    with tempfile.TemporaryDirectory() as output_temp_dir:
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"

        # Note: We use the first message's content as the key to avoid
        # stringifying the message object.
        response_by_conversation_id = {
            "Hello world!": {
                "status": 200,
                "payload": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The first time I saw",
                            }
                        }
                    ]
                },
            },
            "Goodbye world!": {
                "status": 200,
                "payload": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The second time I saw",
                            }
                        }
                    ]
                },
            },
        }

        def response_callback(url: str, **kwargs: Any) -> CallbackResult:
            """Callback for mocked API responses."""
            request = kwargs.get("json", {})
            messages = request.get("messages", [])
            if not messages:
                raise ValueError("No messages in request")
            content = messages[0].get("content", "")
            if not content:
                raise ValueError("No content in message")
            conversation_id = (
                content if isinstance(content, str) else content[0].get("text")
            )

            if response := response_by_conversation_id.get(conversation_id):
                # Extract status and payload from the response dict
                return CallbackResult(
                    status=response["status"], payload=response["payload"]
                )

            raise ValueError(
                "Test error: Static response not found for "
                f"conversation_id: {conversation_id}"
            )

        with aioresponses() as m:
            m.post(_TARGET_SERVER, callback=response_callback, repeat=True)
            remote_params = RemoteParams(api_url=_TARGET_SERVER, num_workers=2)
            engine = RemoteInferenceEngine(
                _get_default_model_params(), remote_params=remote_params
            )
            conversation1 = Conversation(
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
            conversation2 = Conversation(
                messages=[
                    Message(
                        content="Goodbye world!",
                        role=Role.USER,
                    ),
                    Message(
                        content="Goodbye again!",
                        role=Role.USER,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="321",
            )
            _setup_input_conversations(str(input_path), [conversation1, conversation2])
            expected_result = [
                Conversation(
                    messages=[
                        *conversation1.messages,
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
                        *conversation2.messages,
                        Message(
                            content="The second time I saw",
                            role=Role.ASSISTANT,
                        ),
                    ],
                    metadata={"bar": "foo"},
                    conversation_id="321",
                ),
            ]
            output_path = Path(output_temp_dir) / "b" / "output.jsonl"
            inference_config = InferenceConfig(
                output_path=str(output_path),
                generation=GenerationParams(
                    max_new_tokens=5,
                ),
                remote_params=remote_params,
            )
            result = engine.infer(
                [conversation1, conversation2],
                inference_config,
            )
            assert expected_result == result
            # Ensure that intermediary results are cleaned up after inference.
            scratch_path = Path(engine._get_scratch_filepath(str(output_path)))
            assert not scratch_path.exists(), f"Scratch file {scratch_path} exists"
            # Ensure the final output is in order.
            with open(output_path) as f:
                parsed_conversations = []
                for line in f:
                    parsed_conversations.append(Conversation.from_json(line))
                assert expected_result == parsed_conversations


def test_infer_from_file_to_file_failure_midway():
    with tempfile.TemporaryDirectory() as output_temp_dir:
        input_path = Path(output_temp_dir) / "foo" / "input.jsonl"

        # Note: We use the first message's content as the key to avoid
        # stringifying the message object.
        response_by_conversation_id = {
            "Hello world!": {
                "status": 200,
                "payload": {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The first time I saw",
                            }
                        }
                    ]
                },
            },
            "Goodbye world!": {
                "status": 500,  # Fail the second conversation
                "payload": {"error": {"message": "Internal server error"}},
            },
        }

        def response_callback(url: str, **kwargs: Any) -> CallbackResult:
            """Callback for mocked API responses."""
            request = kwargs.get("json", {})
            messages = request.get("messages", [])
            if not messages:
                raise ValueError("No messages in request")
            content = messages[0].get("content", "")
            if not content:
                raise ValueError("No content in message")
            conversation_id = (
                content if isinstance(content, str) else content[0].get("text")
            )

            if response := response_by_conversation_id.get(conversation_id):
                # Extract status and payload from the response dict
                return CallbackResult(
                    status=response["status"], payload=response["payload"]
                )

            raise ValueError(
                "Test error: Static response not found for "
                f"conversation_id: {conversation_id}"
            )

        with aioresponses() as m:
            m.post(_TARGET_SERVER, callback=response_callback, repeat=True)
            remote_params = RemoteParams(api_url=_TARGET_SERVER, num_workers=2)
            engine = RemoteInferenceEngine(
                _get_default_model_params(), remote_params=remote_params
            )
            conversation1 = Conversation(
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
            conversation2 = Conversation(
                messages=[
                    Message(
                        content="Goodbye world!",
                        role=Role.USER,
                    ),
                    Message(
                        content="Goodbye again!",
                        role=Role.USER,
                    ),
                ],
                metadata={"bar": "foo"},
                conversation_id="321",
            )
            _setup_input_conversations(str(input_path), [conversation1, conversation2])
            expected_result = [
                Conversation(
                    messages=[
                        *conversation1.messages,
                        Message(
                            content="The first time I saw",
                            role=Role.ASSISTANT,
                        ),
                    ],
                    metadata={"foo": "bar"},
                    conversation_id="123",
                )
            ]
            output_path = Path(output_temp_dir) / "b" / "output.jsonl"
            inference_config = InferenceConfig(
                output_path=str(output_path),
                generation=GenerationParams(
                    max_new_tokens=5,
                ),
                remote_params=remote_params,
            )

            with pytest.raises(RuntimeError, match="Internal server error"):
                _ = engine.infer(
                    [conversation1, conversation2],
                    inference_config,
                )

            # Verify scratch file exists and contains only first conversation
            scratch_path = Path(engine._get_scratch_filepath(str(output_path)))
            assert scratch_path.exists(), f"Scratch file {scratch_path} does not exist"

            # Read scratch file and verify contents
            with open(scratch_path) as f:
                parsed_conversations = []
                for line in f:
                    parsed_conversations.append(Conversation.from_json(line))
                assert expected_result == parsed_conversations

            # Ensure the final output is in order and matches scratch file
            assert not output_path.exists(), f"Output file {output_path} exists"


def test_get_list_of_message_json_dicts_multimodal_with_grouping():
    conversation = create_test_multimodal_text_image_conversation()
    assert len(conversation.messages) == 4
    expected_base64_str = create_test_png_image_base64_str()
    assert expected_base64_str.startswith("data:image/png;base64,")

    result = RemoteInferenceEngine._get_list_of_message_json_dicts(
        conversation.messages, group_adjacent_same_role_turns=True
    )

    assert len(result) == 4
    assert [m["role"] for m in result] == ["system", "user", "assistant", "user"]

    assert result[0] == {"role": "system", "content": "You are an assistant!"}

    assert result[1]["role"] == "user"
    assert isinstance(result[1]["content"], list) and len(result[1]["content"]) == 3
    assert all([isinstance(item, dict) for item in result[1]["content"]])
    assert result[1]["content"][0] == {
        "type": "image_url",
        "image_url": {"url": expected_base64_str},
    }
    assert result[1]["content"][1] == {"type": "text", "text": "Hello"}
    assert result[1]["content"][2] == {"type": "text", "text": "there"}

    assert result[2]["role"] == "assistant"
    assert isinstance(result[2]["content"], list) and len(result[2]["content"]) == 2
    assert all([isinstance(item, dict) for item in result[2]["content"]])
    assert result[2]["content"][0] == {"type": "text", "text": "Greetings!"}
    assert result[2]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "http://oumi.ai/test.png"},
    }

    assert result[3]["role"] == "user"
    assert isinstance(result[3]["content"], list) and len(result[3]["content"]) == 2
    assert all([isinstance(item, dict) for item in result[3]["content"]])
    assert result[3]["content"][0] == {"type": "text", "text": "Describe this image"}
    content = result[3]["content"][1]
    assert isinstance(content, dict)
    assert "image_url" in content
    image_url = content["image_url"]
    assert isinstance(image_url, dict)
    assert "url" in image_url
    tsunami_base64_image_str = image_url["url"]

    assert isinstance(tsunami_base64_image_str, str)
    assert tsunami_base64_image_str.startswith("data:image/png;base64,")
    assert content == {
        "type": "image_url",
        "image_url": {"url": tsunami_base64_image_str},
    }


@pytest.mark.parametrize(
    "conversation,group_adjacent_same_role_turns",
    [
        (create_test_multimodal_text_image_conversation(), False),
        (create_test_text_only_conversation(), False),
        (create_test_text_only_conversation(), True),
    ],
)
def test_get_list_of_message_json_dicts_multimodal_no_grouping(
    conversation: Conversation, group_adjacent_same_role_turns: bool
):
    result = RemoteInferenceEngine._get_list_of_message_json_dicts(
        conversation.messages,
        group_adjacent_same_role_turns=group_adjacent_same_role_turns,
    )

    assert len(result) == len(conversation.messages)
    assert [m["role"] for m in result] == [m.role for m in conversation.messages]

    for i in range(len(result)):
        json_dict = result[i]
        message = conversation.messages[i]
        debug_info = f"Index: {i} JSON: {json_dict} Message: {message}"
        if len(debug_info) > 1024:
            debug_info = debug_info[:1024] + " ..."

        assert "role" in json_dict, debug_info
        assert message.role == json_dict["role"], debug_info
        if isinstance(message.content, str):
            assert isinstance(json_dict["content"], str), debug_info
            assert message.content == json_dict["content"], debug_info
        else:
            assert isinstance(message.content, list), debug_info
            assert "content" in json_dict, debug_info
            assert isinstance(json_dict["content"], list), debug_info
            assert len(message.content) == len(json_dict["content"]), debug_info

            assert message.contains_images(), debug_info

            for idx, item in enumerate(message.content):
                json_item = json_dict["content"][idx]
                assert isinstance(json_item, dict)
                assert "type" in json_item, debug_info

                if item.is_text():
                    assert json_item["type"] == "text", debug_info
                    assert json_item["text"] == item.content, debug_info
                elif item.is_image():
                    assert json_item["type"] == "image_url", debug_info
                    assert "image_url" in json_item, debug_info
                    assert isinstance(json_item["image_url"], dict), debug_info
                    assert "url" in json_item["image_url"], debug_info
                    assert isinstance(json_item["image_url"]["url"], str), debug_info
                    if item.type == Type.IMAGE_BINARY:
                        assert "image_url" in json_item
                        image_url = json_item["image_url"]
                        assert isinstance(image_url, dict)
                        assert "url" in image_url
                        expected_base64_bytes_str = (
                            base64encode_content_item_image_bytes(
                                message.image_content_items[-1], add_mime_prefix=True
                            )
                        )
                        assert len(expected_base64_bytes_str) == len(image_url["url"])
                        assert image_url == {"url": expected_base64_bytes_str}, (
                            debug_info
                        )
                    elif item.type == Type.IMAGE_URL:
                        assert json_item["image_url"] == {"url": item.content}, (
                            debug_info
                        )
                    elif item.type == Type.IMAGE_PATH:
                        assert json_item["image_url"]["url"].startswith(
                            "data:image/png;base64,"
                        ), debug_info


def test_convert_conversation_to_api_input_with_json_schema():
    """Test conversion with JSON schema guided decoding."""

    class ResponseSchema(BaseModel):
        answer: str
        confidence: float

    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=ResponseSchema),
    )

    result = engine._convert_conversation_to_api_input(
        conversation, generation_params, _get_default_model_params()
    )

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "ResponseSchema",
            "schema": ResponseSchema.model_json_schema(),
        },
    }


def test_convert_conversation_to_api_input_without_guided_decoding():
    """Test conversion without guided decoding."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    generation_params = GenerationParams(max_new_tokens=5)
    result = engine._convert_conversation_to_api_input(
        conversation, generation_params, _get_default_model_params()
    )

    assert "response_format" not in result


def test_convert_conversation_to_api_input_with_invalid_guided_decoding():
    """Test conversion with invalid guided decoding raises error."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=None),
    )

    with pytest.raises(
        ValueError, match="Only JSON schema guided decoding is supported"
    ):
        engine._convert_conversation_to_api_input(
            conversation, generation_params, _get_default_model_params()
        )


def test_convert_conversation_to_api_input_with_dict_schema():
    """Test conversion with JSON schema provided as a dictionary."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    schema_dict = {
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"},
        },
        "required": ["answer", "confidence"],
    }

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=schema_dict),
    )

    result = engine._convert_conversation_to_api_input(
        conversation, generation_params, _get_default_model_params()
    )

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "Response",  # Generic name for dict schema
            "schema": schema_dict,
        },
    }


def test_convert_conversation_to_api_input_with_json_string_schema():
    """Test conversion with JSON schema provided as a JSON string."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    schema_str = """{
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "confidence": {"type": "number"}
        },
        "required": ["answer", "confidence"]
    }"""

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=schema_str),
    )

    result = engine._convert_conversation_to_api_input(
        conversation, generation_params, _get_default_model_params()
    )

    assert result["response_format"] == {
        "type": "json_schema",
        "json_schema": {
            "name": "Response",  # Generic name for string schema
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["answer", "confidence"],
            },
        },
    }


def test_convert_conversation_to_api_input_with_invalid_json_string():
    """Test conversion with invalid JSON string raises error."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    invalid_schema_str = "{invalid json string}"

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=invalid_schema_str),
    )

    with pytest.raises(json.JSONDecodeError):
        engine._convert_conversation_to_api_input(
            conversation, generation_params, _get_default_model_params()
        )


def test_convert_conversation_to_api_input_with_unsupported_schema_type():
    """Test conversion with unsupported schema type raises error."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    conversation = Conversation(
        messages=[
            Message(
                content="Hello world!",
                role=Role.USER,
            ),
        ],
        metadata={},
        conversation_id="123",
    )

    # Using an integer as an invalid schema type
    invalid_schema = 42

    generation_params = GenerationParams(
        max_new_tokens=5,
        guided_decoding=GuidedDecodingParams(json=invalid_schema),
    )

    with pytest.raises(
        ValueError,
        match="Got unsupported JSON schema type",
    ):
        engine._convert_conversation_to_api_input(
            conversation, generation_params, _get_default_model_params()
        )


def test_get_request_headers_no_remote_params():
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=RemoteParams(api_url=_TARGET_SERVER)
    )
    headers = engine._get_request_headers(None)
    assert headers == {"Accept-Encoding": "gzip, deflate"}


def test_get_request_headers_with_api_key():
    remote_params = RemoteParams(api_url=_TARGET_SERVER, api_key="test-key")
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=remote_params
    )
    headers = engine._get_request_headers(remote_params)
    assert headers == {
        "Accept-Encoding": "gzip, deflate",
        "Authorization": "Bearer test-key",
    }


def test_get_request_headers_without_api_key():
    remote_params = RemoteParams(api_url=_TARGET_SERVER)
    engine = RemoteInferenceEngine(
        _get_default_model_params(), remote_params=remote_params
    )
    headers = engine._get_request_headers(remote_params)
    assert headers == {"Accept-Encoding": "gzip, deflate"}


def test_get_request_headers_with_env_var():
    with patch.dict(os.environ, {"OPENAI_API_KEY": "env-test-key"}):
        remote_params = RemoteParams(
            api_url=_TARGET_SERVER, api_key_env_varname="OPENAI_API_KEY"
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=remote_params,
        )
        headers = engine._get_request_headers(remote_params)
        assert headers == {
            "Accept-Encoding": "gzip, deflate",
            "Authorization": "Bearer env-test-key",
        }


def test_get_request_headers_missing_env_var():
    with patch.dict(os.environ, {}, clear=True):
        remote_params = RemoteParams(
            api_url=_TARGET_SERVER, api_key_env_varname="NONEXISTENT_API_KEY"
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=remote_params,
        )
        headers = engine._get_request_headers(remote_params)
        assert headers == {"Accept-Encoding": "gzip, deflate"}


@pytest.mark.parametrize(
    "response_usage,expected_usage",
    [
        # Full usage with all fields
        (
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        ),
        # total_tokens computed when missing
        (
            {"prompt_tokens": 10, "completion_tokens": 5},
            {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        ),
        # With cached tokens from prompt_tokens_details
        (
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "prompt_tokens_details": {"cached_tokens": 7},
            },
            {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
                "cached_tokens": 7,
            },
        ),
    ],
)
def test_convert_api_output_captures_usage(response_usage, expected_usage):
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    original = Conversation(
        messages=[Message(content="Hello", role=Role.USER)],
        metadata={"key": "value"},
    )
    response = {
        "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
        "usage": response_usage,
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.metadata["usage"] == expected_usage
    assert result.metadata["key"] == "value"


def test_convert_api_output_no_usage():
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    original = Conversation(
        messages=[Message(content="Hello", role=Role.USER)],
        metadata={"key": "value"},
    )
    response = {
        "choices": [{"message": {"role": "assistant", "content": "Hi"}}],
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert "usage" not in result.metadata
    assert result.metadata["key"] == "value"


def test_convert_api_output_null_response_raises_runtime_error():
    """A 2xx response whose JSON body is `null` must raise a clear RuntimeError."""
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    original = Conversation(
        messages=[Message(content="Hello", role=Role.USER)],
    )
    null_body = cast(dict, None)
    with pytest.raises(RuntimeError, match="Expected a JSON object"):
        engine._convert_api_output_to_conversation(null_body, original)


def test_convert_api_output_content_null_returns_empty_string():
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    original = Conversation(
        messages=[Message(content="Hello", role=Role.USER)],
    )
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                }
            }
        ],
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].content == ""
    assert result.messages[-1].role == Role.ASSISTANT


@pytest.mark.asyncio
async def test_upload_batch_file():
    """Test uploading a batch file."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/files",
            status=200,
            payload={"id": "file-123"},
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )

        batch_requests = [
            {
                "custom_id": "request-1",
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": {"messages": [{"role": "user", "content": "Hello"}]},
            }
        ]

        # Patch aiofiles.open to return our async context manager
        with patch("aiofiles.open", return_value=AsyncContextManagerMock()):
            file_id = await engine._upload_batch_file(batch_requests)
            assert file_id == "file-123"


@pytest.mark.asyncio
async def test_create_batch():
    """Test creating a batch job."""
    with aioresponses() as m:
        # Mock file upload
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/files",
            status=200,
            payload={"id": "file-123"},
        )
        # Mock batch creation
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches",
            status=200,
            payload={"id": "batch-456"},
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )

        conversation = Conversation(
            messages=[
                Message(content="Hello", role=Role.USER),
            ]
        )

        with patch("aiofiles.open", return_value=AsyncContextManagerMock()):
            batch_id = await engine._create_batch(
                [conversation],
                _get_default_inference_config().generation,
                _get_default_model_params(),
            )
            assert batch_id == "batch-456"


@pytest.mark.asyncio
async def test_get_batch_status():
    """Test getting batch status."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload={
                "id": "batch-123",
                "status": "completed",
                "request_counts": {
                    "total": 10,
                    "completed": 8,
                    "failed": 1,
                },
            },
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )

        status = await engine._get_batch_status("batch-123")
        assert status.id == "batch-123"
        assert status.status == BatchStatus.COMPLETED
        assert status.total_requests == 10
        assert status.completed_requests == 8
        assert status.failed_requests == 1


@pytest.mark.asyncio
async def test_get_batch_results():
    """Test getting batch results."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(total=1, completed=1, failed=0),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Hello there!"),
        )

        engine = _make_engine()
        results = await engine._get_batch_results_with_mapping(
            "batch-123", _make_conversations("Hello")
        )

        assert len(results) == 1
        assert results[0].messages[-1].content == "Hello there!"
        assert results[0].messages[-1].role == Role.ASSISTANT


def test_infer_batch():
    """Test the public infer_batch method."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/files",
            status=200,
            payload={"id": "file-123"},
        )
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches",
            status=200,
            payload={"id": "batch-456"},
        )

        engine = _make_engine()
        with patch("aiofiles.open", return_value=AsyncContextManagerMock()):
            batch_id = engine.infer_batch(
                _make_conversations("Hello"), _get_default_inference_config()
            )
            assert batch_id == "batch-456"


def test_get_batch_status_public():
    """Test the public get_batch_status method."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=10,
                completed=5,
                failed=0,
                status="in_progress",
                output_file_id=None,
            ),
        )

        engine = _make_engine()
        status = engine.get_batch_status("batch-123")
        assert status.id == "batch-123"
        assert status.status == BatchStatus.IN_PROGRESS
        assert status.total_requests == 10
        assert status.completed_requests == 5
        assert status.failed_requests == 0


def test_get_batch_results_public():
    """Test the public get_batch_results method."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(total=1, completed=1, failed=0),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Hello there!"),
        )

        engine = _make_engine()
        results = engine.get_batch_results("batch-123", _make_conversations("Hello"))

        assert len(results) == 1
        assert results[0].messages[-1].content == "Hello there!"
        assert results[0].messages[-1].role == Role.ASSISTANT


@pytest.mark.asyncio
async def test_get_batch_results_maps_by_custom_id_not_position():
    """Test that batch results are mapped by custom_id, not positional order."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(total=3, completed=3, failed=0),
        )
        # Results returned out of order (2, 0, 1)
        results_content = "\n".join(
            [
                _make_batch_result_line("request-2", "Response for conversation 2"),
                _make_batch_result_line("request-0", "Response for conversation 0"),
                _make_batch_result_line("request-1", "Response for conversation 1"),
            ]
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=results_content,
        )

        engine = _make_engine()
        conversations = _make_conversations("Question 0", "Question 1", "Question 2")
        results = await engine._get_batch_results_with_mapping(
            "batch-123", conversations
        )

        assert len(results) == 3
        assert results[0].messages[-1].content == "Response for conversation 0"
        assert results[1].messages[-1].content == "Response for conversation 1"
        assert results[2].messages[-1].content == "Response for conversation 2"


@pytest.mark.asyncio
async def test_batch_results_partial_failure_retries():
    """Test that missing results are retried via online inference."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=3, completed=2, failed=1, error_file_id="file-error-123"
            ),
        )
        # Output file has results for request-0 and request-2 only
        results_content = "\n".join(
            [
                _make_batch_result_line("request-0", "Response 0"),
                _make_batch_result_line("request-2", "Response 2"),
            ]
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=results_content,
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-error-123/content",
            status=200,
            body='{"custom_id": "request-1", "error": {"message": "rate limited"}}',
        )

        engine = _make_engine()
        conversations = _make_conversations("Q0", "Q1", "Q2")

        retry_result = Conversation(
            messages=[
                Message(content="Q1", role=Role.USER),
                Message(content="Retry Response 1", role=Role.ASSISTANT),
            ]
        )
        with patch.object(
            engine, "generate", new_callable=AsyncMock, return_value=[retry_result]
        ) as mock_generate:
            results = await engine._get_batch_results_with_mapping(
                "batch-123", conversations
            )

        assert len(results) == 3
        assert results[0].messages[-1].content == "Response 0"
        assert results[1].messages[-1].content == "Retry Response 1"
        assert results[2].messages[-1].content == "Response 2"
        mock_generate.assert_called_once()
        failed_convs = mock_generate.call_args[0][0]
        assert len(failed_convs) == 1
        assert failed_convs[0].messages[0].content == "Q1"


@pytest.mark.parametrize("status", ["expired", "cancelled"])
def test_batch_results_partial_keeps_results_of_unfinished_batch(status):
    """Requests that finished before the batch expired or was cancelled are kept."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=3,
                completed=1,
                failed=1,
                error_file_id="file-error-123",
                status=status,
            ),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Response 0"),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-error-123/content",
            status=200,
            body='{"custom_id": "request-1", "error": {"message": "not run in time"}}',
        )

        result = _make_engine().get_batch_results_partial(
            "batch-123", _make_conversations("Q0", "Q1", "Q2")
        )

    assert [(i, c.messages[-1].content) for i, c in result.successful] == [
        (0, "Response 0")
    ]
    assert result.failed_indices == [1, 2]
    assert result.error_messages[1] == "not run in time"


@pytest.mark.parametrize(
    ("status", "output_file_id"),
    [("expired", None), ("cancelled", None), ("failed", "file-output-123")],
)
def test_batch_results_partial_raises_without_usable_results(status, output_file_id):
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=1,
                completed=0,
                failed=1,
                output_file_id=output_file_id,
                status=status,
            ),
        )
        with pytest.raises(RuntimeError, match=f"unrecoverably {status}"):
            _make_engine().get_batch_results_partial(
                "batch-123", _make_conversations("Q0")
            )


@pytest.mark.parametrize("status", ["expired", "cancelled"])
def test_get_batch_results_does_not_retry_unfinished_batch_online(status):
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=2, completed=1, failed=0, status=status
            ),
        )
        engine = _make_engine()
        with patch.object(engine, "generate", new_callable=AsyncMock) as mock_generate:
            with pytest.raises(RuntimeError, match=f"unrecoverably {status}"):
                engine.get_batch_results("batch-123", _make_conversations("Q0", "Q1"))
        mock_generate.assert_not_called()


@pytest.mark.asyncio
async def test_batch_results_error_in_response_body():
    """Test error parsing when top-level error null and detail is in response.body."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=2, completed=1, failed=1, error_file_id="file-error-123"
            ),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Response 0"),
        )
        # OpenAI-style error: top-level "error" is null, detail in response.body.error
        error_line = json.dumps(
            {
                "custom_id": "request-1",
                "error": None,
                "response": {
                    "body": {
                        "error": {
                            "message": "The model produced invalid content.",
                            "type": "model_error",
                            "code": "model_error",
                        }
                    }
                },
            }
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-error-123/content",
            status=200,
            body=error_line,
        )

        engine = _make_engine()
        conversations = _make_conversations("Q0", "Q1")

        retry_result = Conversation(
            messages=[
                Message(content="Q1", role=Role.USER),
                Message(content="Retry Response 1", role=Role.ASSISTANT),
            ]
        )
        with patch.object(
            engine, "generate", new_callable=AsyncMock, return_value=[retry_result]
        ):
            results = await engine._get_batch_results_with_mapping(
                "batch-123", conversations
            )

        assert len(results) == 2
        assert results[0].messages[-1].content == "Response 0"
        assert results[1].messages[-1].content == "Retry Response 1"


@pytest.mark.asyncio
async def test_batch_results_error_null_no_body_error():
    """Test error parsing falls back to 'unknown error' when no error detail exists."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=2, completed=1, failed=1, error_file_id="file-error-123"
            ),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Response 0"),
        )
        # Error is null with no response.body.error either
        error_line = json.dumps(
            {
                "custom_id": "request-1",
                "error": None,
            }
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-error-123/content",
            status=200,
            body=error_line,
        )

        engine = _make_engine()
        conversations = _make_conversations("Q0", "Q1")

        retry_result = Conversation(
            messages=[
                Message(content="Q1", role=Role.USER),
                Message(content="Retry Response 1", role=Role.ASSISTANT),
            ]
        )
        with patch.object(
            engine, "generate", new_callable=AsyncMock, return_value=[retry_result]
        ):
            results = await engine._get_batch_results_with_mapping(
                "batch-123", conversations
            )

        assert len(results) == 2
        assert results[0].messages[-1].content == "Response 0"
        assert results[1].messages[-1].content == "Retry Response 1"


@pytest.mark.asyncio
async def test_batch_results_error_null_response_null():
    """Test no AttributeError when both error and response are null."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(
                total=2, completed=1, failed=1, error_file_id="file-error-123"
            ),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Response 0"),
        )
        # Both error and response are null
        error_line = json.dumps(
            {
                "custom_id": "request-1",
                "error": None,
                "response": None,
            }
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-error-123/content",
            status=200,
            body=error_line,
        )

        engine = _make_engine()
        conversations = _make_conversations("Q0", "Q1")

        retry_result = Conversation(
            messages=[
                Message(content="Q1", role=Role.USER),
                Message(content="Retry Response 1", role=Role.ASSISTANT),
            ]
        )
        with patch.object(
            engine, "generate", new_callable=AsyncMock, return_value=[retry_result]
        ):
            results = await engine._get_batch_results_with_mapping(
                "batch-123", conversations
            )

        assert len(results) == 2
        assert results[0].messages[-1].content == "Response 0"
        assert results[1].messages[-1].content == "Retry Response 1"


@pytest.mark.asyncio
async def test_batch_results_retry_failure_propagates():
    """Test that exceptions from generate during retry propagate up."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123",
            status=200,
            payload=_make_batch_status_payload(total=2, completed=1, failed=1),
        )
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/files/file-output-123/content",
            status=200,
            body=_make_batch_result_line("request-0", "Response 0"),
        )

        engine = _make_engine()
        conversations = _make_conversations("Q0", "Q1")

        with patch.object(
            engine,
            "generate",
            new_callable=AsyncMock,
            side_effect=RuntimeError("API error during retry"),
        ):
            with pytest.raises(RuntimeError, match="API error during retry"):
                await engine._get_batch_results_with_mapping("batch-123", conversations)


@pytest.mark.asyncio
async def test_list_batches():
    """Test listing batch jobs."""
    with aioresponses() as m:
        # Mock with exact URL including query parameters
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches?limit=1",  # Include query params in URL
            status=200,
            payload={
                "object": "list",
                "data": [
                    {
                        "id": "batch_abc123",
                        "object": "batch",
                        "endpoint": "/v1/chat/completions",
                        "input_file_id": "file-abc123",
                        "batch_completion_window": "24h",
                        "status": "completed",
                        "output_file_id": "file-cvaTdG",
                        "error_file_id": "file-HOWS94",
                        "created_at": 1711471533,
                        "request_counts": {"total": 100, "completed": 95, "failed": 5},
                        "metadata": {"batch_description": "Test batch"},
                    }
                ],
                "first_id": "batch_abc123",
                "last_id": "batch_abc123",
                "has_more": False,
            },
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )

        response = await engine._list_batches(limit=1)

        assert len(response.batches) == 1
        batch = response.batches[0]
        assert batch.id == "batch_abc123"
        assert batch.status == BatchStatus.COMPLETED
        assert batch.total_requests == 100
        assert batch.completed_requests == 95
        assert batch.failed_requests == 5
        assert batch.metadata == {"batch_description": "Test batch"}
        assert response.first_id == "batch_abc123"
        assert response.last_id == "batch_abc123"
        assert not response.has_more


def test_list_batches_public():
    """Test the public list_batches method."""
    with aioresponses() as m:
        m.get(
            f"{_TARGET_SERVER_BASE}/v1/batches?limit=2",  # Include query params in URL
            status=200,
            payload={
                "object": "list",
                "data": [
                    {
                        "id": "batch_1",
                        "endpoint": "/v1/chat/completions",
                        "status": "completed",
                        "input_file_id": "file-1",
                        "batch_completion_window": "24h",
                    },
                    {
                        "id": "batch_2",
                        "endpoint": "/v1/chat/completions",
                        "status": "in_progress",
                        "input_file_id": "file-2",
                        "batch_completion_window": "24h",
                    },
                ],
                "first_id": "batch_1",
                "last_id": "batch_2",
                "has_more": True,
            },
        )

        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )

        response = engine.list_batches(limit=2)

        assert len(response.batches) == 2
        assert response.first_id == "batch_1"
        assert response.last_id == "batch_2"
        assert response.has_more


def test_infer_online_handles_content_type_text_plain():
    """Test that the engine can handle text/plain responses and parse them as JSON."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            body=json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "The first time I saw",
                            }
                        }
                    ]
                }
            ),
            content_type="text/plain",
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content="Hello world!",
                ),
            ],
        )
        inference_config = _get_default_inference_config()
        inference_config.remote_params = engine._remote_params
        result = engine.infer(
            [conversation],
            inference_config,
        )
        assert len(result) == 1
        assert result[0].messages[-1].content == "The first time I saw"
        assert result[0].messages[-1].role == Role.ASSISTANT


def test_infer_online_handles_invalid_content():
    """Test that the engine properly handles invalid content responses."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            body=json.dumps({"error": {"message": "Invalid JSON content"}}),
            content_type="application/json",
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            body=json.dumps({"error": {"message": "Invalid JSON content"}}),
            content_type="application/json",
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            body=json.dumps({"error": {"message": "Invalid JSON content"}}),
            content_type="application/json",
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            body=json.dumps({"error": {"message": "Invalid JSON content"}}),
            content_type="application/json",
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=2,
                retry_backoff_base=0.1,  # Small value for testing
                retry_backoff_max=0.3,
            ),
        )
        conversation = Conversation(
            messages=[
                Message(
                    role=Role.USER,
                    content="Hello world!",
                ),
            ],
        )

        inference_config = _get_default_inference_config()
        inference_config.remote_params = engine._remote_params

        async def mock_sleep(delay):
            pass

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with pytest.raises(
                RuntimeError, match="Failed to process successful response"
            ):
                engine.infer(
                    [conversation],
                    inference_config,
                )


@pytest.mark.asyncio
async def test_infer_online_exponential_backoff(mock_polite_adaptive_semaphore):
    """Test that the engine implements exponential backoff correctly."""
    sleep_calls = []

    async def mock_sleep(delay):
        sleep_calls.append(delay)

    def callback(url, **kwargs):
        # Fail until the last attempt
        if len(sleep_calls) < 3:
            return CallbackResult(
                status=500,  # Use 500 instead of 401 since 401 is non-retriable
                body=json.dumps({"error": {"message": "Server Error"}}),
                content_type="application/json",
            )
        return CallbackResult(
            status=200,
            body=json.dumps(
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Success after retries",
                            }
                        }
                    ]
                }
            ),
            content_type="application/json",
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback, repeat=True)

        with patch("asyncio.sleep", side_effect=mock_sleep):
            with patch("random.uniform", return_value=1.0):
                engine = RemoteInferenceEngine(
                    model_params=_get_default_model_params(),
                    remote_params=RemoteParams(
                        api_url=_TARGET_SERVER,
                        max_retries=3,
                        retry_backoff_base=0.2,  # Small values for testing
                        retry_backoff_max=1.0,
                    ),
                )
                conversation = Conversation(
                    messages=[Message(role=Role.USER, content="Hello")],
                )

                remote_params = RemoteParams(
                    api_url=_TARGET_SERVER,
                    max_retries=3,
                    retry_backoff_base=0.2,
                    retry_backoff_max=1.0,
                )
                inference_config = _get_default_inference_config()
                inference_config.remote_params = remote_params

                result = engine.infer([conversation], inference_config)

                assert len(result) == 1
                assert result[0].messages[-1].content == "Success after retries"

                # base=0.2, multiplier=10, max=1.0: 0.2, then 1.0 (capped).
                backoff_sleeps = [s for s in sleep_calls if s > 0]
                assert backoff_sleeps[0] == pytest.approx(0.2)
                assert backoff_sleeps[1] == pytest.approx(1.0)


def test_non_retriable_errors(mock_asyncio_sleep):
    """Test that certain HTTP status codes are not retried."""
    non_retriable_codes = [400, 401, 403, 404, 422]
    error_messages = {
        400: "Bad request error",
        401: "Unauthorized error",
        403: "Forbidden error",
        404: "Not found error",
        422: "Validation error",
    }

    for status_code in non_retriable_codes:
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=status_code,
                payload={"error": {"message": error_messages[status_code]}},
            )

            engine = RemoteInferenceEngine(
                model_params=_get_default_model_params(),
                remote_params=RemoteParams(
                    api_url=_TARGET_SERVER,
                    max_retries=3,
                ),
            )
            conversation = create_test_text_only_conversation()

            with pytest.raises(APIStatusError) as exc_info:
                engine.infer([conversation])

            assert f"Non-retriable error: {error_messages[status_code]}" in str(
                exc_info.value
            )
            assert exc_info.value.status_code == status_code
            assert exc_info.value.api_input is not None
            # Verify no retries were attempted
            assert mock_asyncio_sleep.call_count == 0
            mock_asyncio_sleep.reset_mock()


def test_non_retriable_error_not_recorded_in_adaptive_concurrency():
    """A non-retriable 4xx fails fast without notifying the adaptive controller."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=403,
            payload={"error": {"message": "forbidden"}},
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                use_adaptive_concurrency=True,
                num_workers=10,
                max_retries=3,
            ),
        )
        conversation = create_test_text_only_conversation()

        mock_controller = AsyncContextManagerMock()
        with patch.object(engine, "_adaptive_concurrency_controller", mock_controller):
            with pytest.raises(APIStatusError) as exc_info:
                engine._infer_online([conversation])

        assert exc_info.value.status_code == 403
        mock_controller.record_error.assert_not_called()
        mock_controller.record_success.assert_not_called()


def test_retriable_error_recorded_in_adaptive_concurrency(mock_asyncio_sleep):
    """A retriable status (429) still drives the controller so backoff engages."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=429,
            payload={"error": {"message": "rate limit"}},
            repeat=True,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                use_adaptive_concurrency=True,
                num_workers=10,
                max_retries=2,
            ),
        )
        conversation = create_test_text_only_conversation()

        mock_controller = AsyncContextManagerMock()
        with patch.object(engine, "_adaptive_concurrency_controller", mock_controller):
            with pytest.raises((APIStatusError, RuntimeError)):
                engine._infer_online([conversation])

        mock_controller.record_error.assert_called()
        mock_controller.record_success.assert_not_called()


def test_response_processing_error(mock_polite_adaptive_semaphore, mock_asyncio_sleep):
    """Test handling of errors during response processing."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload={"choices": [{"invalid": "response"}]},  # Missing required fields
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            payload={"choices": [{"invalid": "response"}]},  # Missing required fields
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            payload={"choices": [{"invalid": "response"}]},  # Missing required fields
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            payload={"choices": [{"invalid": "response"}]},  # Missing required fields
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=2,
            ),
        )
        conversation = create_test_text_only_conversation()

        with pytest.raises(RuntimeError) as exc_info:
            engine.infer([conversation])

        assert "Failed to process successful response" in str(exc_info.value)
        # Verify 2 retries were attempted
        assert mock_asyncio_sleep.call_count == 2


@pytest.mark.asyncio
async def test_malformed_json_response(
    mock_polite_adaptive_semaphore, mock_asyncio_sleep
):
    """Test handling of malformed JSON responses."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            body="Invalid JSON {",
            content_type="application/json",
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            body="Invalid JSON {",
            content_type="application/json",
        )
        m.post(
            _TARGET_SERVER,
            status=200,
            body="Invalid JSON {",
            content_type="application/json",
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=2,
            ),
        )
        conversation = create_test_text_only_conversation()

        with pytest.raises(RuntimeError) as exc_info:
            engine.infer([conversation])

        assert "Failed to parse response" in str(exc_info.value)
        assert "Content type: application/json" in str(exc_info.value)
        # Verify 2 retries were attempted
        assert mock_asyncio_sleep.call_count == 2


@pytest.mark.asyncio
async def test_unexpected_error_handling(
    mock_polite_adaptive_semaphore, mock_asyncio_sleep
):
    """Test handling of unexpected errors during API calls."""

    def raise_unexpected(*args, **kwargs):
        raise ValueError("Unexpected internal error")

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=raise_unexpected)

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=2,
            ),
        )
        conversation = create_test_text_only_conversation()

        with pytest.raises(RuntimeError) as exc_info:
            engine.infer([conversation])

        assert (
            "Failed to query API after 3 attempts due to unexpected error: Unexpected "
            "internal error" in str(exc_info.value)
        )
        # Verify 2 retries were attempted
        assert mock_asyncio_sleep.call_count == 2


def test_list_response_error_handling():
    """Test handling of list-type error responses."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=500,
            payload=[{"error": {"message": "Internal server error"}}],
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=0,
            ),
        )
        conversation = create_test_text_only_conversation()

        with pytest.raises(RuntimeError) as exc_info:
            engine.infer([conversation])

        assert "Internal server error" in str(exc_info.value)


def test_retry_with_different_errors():
    """Test retry behavior with different types of errors on each attempt."""
    attempt = 0

    def get_response(*args, **kwargs):
        nonlocal attempt
        attempt += 1

        if attempt == 1:
            raise aiohttp.ClientError("Network error")
        elif attempt == 2:
            return CallbackResult(status=200, body="Invalid JSON {")
        elif attempt == 3:
            return CallbackResult(
                status=500, payload={"error": {"message": "Server error"}}
            )
        else:
            return CallbackResult(
                status=200,
                payload={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Success after retries",
                            }
                        }
                    ]
                },
            )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=get_response)
        m.post(_TARGET_SERVER, callback=get_response)
        m.post(_TARGET_SERVER, callback=get_response)
        m.post(_TARGET_SERVER, callback=get_response)

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER,
                max_retries=3,
            ),
        )
        conversation = create_test_text_only_conversation()

        result = engine.infer([conversation])

        assert len(result) == 1
        assert result[0].messages[-1].content == "Success after retries"
        assert attempt == 4  # Verify all attempts were made


def test_adaptive_concurrency_initialization_enabled():
    """Test that adaptive concurrency controller is initialized when enabled."""
    remote_params = RemoteParams(
        api_url=_TARGET_SERVER,
        use_adaptive_concurrency=True,
        num_workers=20,
        politeness_policy=30.0,
    )

    engine = RemoteInferenceEngine(
        model_params=_get_default_model_params(),
        remote_params=remote_params,
    )

    # Should have adaptive concurrency controller
    assert hasattr(engine, "_adaptive_concurrency_controller")
    assert engine._adaptive_concurrency_controller is not None

    # Verify controller parameters are calculated correctly
    controller = engine._adaptive_concurrency_controller
    expected_min_concurrency = 1
    expected_max_concurrency = 20
    expected_initial_concurrency = 10
    expected_step = 2
    expected_min_update_time = 29.0

    assert controller._config.min_concurrency == expected_min_concurrency
    assert controller._config.max_concurrency == expected_max_concurrency
    assert controller._current_concurrency == expected_initial_concurrency
    assert controller._config.concurrency_step == expected_step
    assert controller._config.min_update_time == expected_min_update_time


def test_adaptive_concurrency_initialization_disabled():
    """Test that adaptive concurrency controller is not initialized when disabled."""
    remote_params = RemoteParams(
        api_url=_TARGET_SERVER,
        use_adaptive_concurrency=False,
        num_workers=20,
    )

    engine = RemoteInferenceEngine(
        model_params=_get_default_model_params(),
        remote_params=remote_params,
    )

    # Should not have adaptive concurrency controller
    assert not hasattr(engine, "_adaptive_concurrency_controller")


def test_adaptive_concurrency_parameter_edge_cases():
    """Test adaptive concurrency parameter calculations with edge cases."""
    # Test with very small num_workers
    remote_params = RemoteParams(
        api_url=_TARGET_SERVER,
        use_adaptive_concurrency=True,
        num_workers=2,
        politeness_policy=1.0,
    )

    engine = RemoteInferenceEngine(
        model_params=_get_default_model_params(),
        remote_params=remote_params,
    )

    controller = engine._adaptive_concurrency_controller
    assert controller._config.min_concurrency == 1
    assert controller._current_concurrency == 1
    assert controller._config.max_concurrency == 2
    assert controller._config.concurrency_step == 1
    assert controller._config.min_update_time == 1


def test_adaptive_concurrency_used_in_query_api():
    """Test that adaptive concurrency controller is used instead of semaphore."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Test response",
                        }
                    }
                ]
            ),
        )

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=10,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        conversation = create_test_text_only_conversation()

        # Mock the adaptive concurrency controller
        mock_controller = AsyncContextManagerMock()
        mock_controller.record_success = AsyncMock()

        with patch.object(engine, "_adaptive_concurrency_controller", mock_controller):
            # This should use the adaptive concurrency controller instead of semaphore
            result = engine._infer_online([conversation])

            # Verify the conversation was processed
            assert len(result) == 1
            assert len(result[0].messages) == 5  # Original 4 + 1 response
            mock_controller.record_success.assert_called_once()
            mock_controller.record_error.assert_not_called()


def test_semaphore_used_when_adaptive_concurrency_disabled():
    """Test that semaphore is used when adaptive concurrency is disabled."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Test response",
                        }
                    }
                ]
            ),
        )

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=False,
            num_workers=10,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        conversation = create_test_text_only_conversation()

        # Should not have adaptive concurrency controller
        assert not hasattr(engine, "_adaptive_concurrency_controller")

        # This should use the regular semaphore
        result = engine._infer_online([conversation])

        # Verify the conversation was processed
        assert len(result) == 1
        assert len(result[0].messages) == 5  # Original 4 + 1 response


def test_adaptive_concurrency_success_recorded_on_successful_response():
    """Test that success is recorded when request succeeds with adaptive concurrency."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Test response",
                        }
                    }
                ]
            ),
        )

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=10,
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        conversation = create_test_text_only_conversation()

        with patch.object(engine, "_try_record_success") as mock_record_success:
            engine._infer_online([conversation])
            mock_record_success.assert_called_once()


def test_adaptive_concurrency_error_recorded_on_http_error():
    """Test that error is recorded when a request fails with HTTP error."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=500,
            payload={"error": {"message": "Internal server error"}},
        )

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=10,
            max_retries=0,  # Don't retry so we fail quickly
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        conversation = create_test_text_only_conversation()

        with patch.object(engine, "_try_record_error") as mock_record_error:
            with pytest.raises(RuntimeError):
                engine._infer_online([conversation])
            # Should record error for each retry attempt
            assert mock_record_error.call_count >= 1


def test_adaptive_concurrency_error_recorded_on_json_parse_error():
    """Test that error is recorded when response JSON parsing fails."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            body="Invalid JSON response",
            content_type="application/json",
        )

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=10,
            max_retries=0,  # Don't retry so we fail quickly
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        conversation = create_test_text_only_conversation()

        with patch.object(engine, "_try_record_error") as mock_record_error:
            with pytest.raises(RuntimeError):
                engine._infer_online([conversation])
            mock_record_error.assert_called()


@pytest.mark.asyncio
async def test_adaptive_concurrency_full_adjustment_cycle():
    """Test the complete adaptive concurrency cycle: warmup, backoff, and recovery."""
    attempt_count = 0
    time_progression = 0.0
    asserts_passed = True
    async_lock = asyncio.Lock()

    async def get_response(*args, **kwargs):
        async with async_lock:
            nonlocal attempt_count
            nonlocal time_progression
            nonlocal mock_time
            time_progression += 1.0
            mock_time.return_value = time_progression
            attempt_count += 1
            nonlocal controller
            nonlocal initial_concurrency
            nonlocal min_concurrency
            nonlocal max_concurrency
            nonlocal warmup_concurrency
            nonlocal backoff_concurrency
            nonlocal asserts_passed

            window_size = controller._config.min_window_size  # 10
            backoff_step = window_size * 2 + 1  # 21
            recovery_step = backoff_step + window_size * 2  # 41

            current_concurrency = controller._current_concurrency
            step_size = controller._config.concurrency_step

            # Steps 1-10: Concurrency should be 10
            # Step 11: Concurrency should be 12, window size 1
            # Step 12-20: Concurrency should be 12, window size 10
            # Step 21: Backoff to 10, window size 1
            # Step 22-30: Concurrency should be 10, window size 10
            # Step 31: Concurrency should stay 10, first good window
            # Step 32-40: Concurrency should stay 10, window size 10
            # Step 41: 2nd good window, exit backoff, warmup to 12, window size 1
            # Step 42-50: Concurrency should be 12, window size 10, finish before warmup

            try:
                # Phase 1: First window_size requests succeed with no warmup
                if attempt_count <= window_size:
                    assert current_concurrency == initial_concurrency
                    return CallbackResult(
                        status=200,
                        payload={
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Success response {attempt_count}",
                                    }
                                }
                            ]
                        },
                    )
                elif attempt_count <= window_size * 2:
                    # Warmup happens once per window_size
                    assert current_concurrency == initial_concurrency + step_size
                    warmup_concurrency = current_concurrency
                    if attempt_count == window_size * 2:
                        warmup_concurrency = current_concurrency
                        backoff_concurrency = max(
                            math.floor(current_concurrency * 0.8), min_concurrency
                        )
                        return CallbackResult(
                            status=500,
                            payload={"error": {"message": "Server error"}},
                        )

                    return CallbackResult(
                        status=200,
                        payload={
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Success response {attempt_count}",
                                    }
                                }
                            ]
                        },
                    )
                elif attempt_count < recovery_step:
                    # Concurrency should not change as we're waiting for 2 good windows
                    assert current_concurrency == backoff_concurrency
                    return CallbackResult(
                        status=200,
                        payload={
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Good window {attempt_count}",
                                    }
                                }
                            ]
                        },
                    )
                elif attempt_count >= recovery_step:
                    # Two good windows have passed, so we should warmup again
                    assert not controller._in_backoff
                    assert current_concurrency >= backoff_concurrency + step_size
                    return CallbackResult(
                        status=200,
                        payload={
                            "choices": [
                                {
                                    "message": {
                                        "role": "assistant",
                                        "content": f"Recovery response {attempt_count}",
                                    }
                                }
                            ]
                        },
                    )

            except AssertionError as e:
                print(f"AssertionError: {e}")
                asserts_passed = False
                raise

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=get_response, repeat=True)

        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=20,
            max_retries=1,  # 1 retry to avoid complexity
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )

        controller = engine._adaptive_concurrency_controller
        assert controller._current_concurrency == 10
        min_concurrency = controller._config.min_concurrency
        max_concurrency = controller._config.max_concurrency
        initial_concurrency = controller._current_concurrency
        warmup_concurrency = -1
        backoff_concurrency = -1

        conversations = [
            Conversation(
                messages=[Message(content=f"Test message {i}", role=Role.USER)],
                conversation_id=f"conv-{i}",
            )
            for i in range(50)
        ]

        with patch(
            "oumi.inference.adaptive_concurrency_controller.time.time",
        ) as mock_time:
            result = engine.infer(conversations)
            assert len(result) == 50

        assert asserts_passed


@pytest.mark.asyncio
async def test_retriable_failure_reacquires_controller_each_attempt():
    """A retriable failure re-acquires the controller slot on each attempt.

    Each retry is re-paced at the controller's current concurrency instead of
    retrying inside one held slot, and the request still succeeds.
    """
    statuses = [500, 200]

    def get_response(*args, **kwargs):
        status = statuses.pop(0)
        if status != 200:
            return CallbackResult(
                status=status, payload={"error": {"message": "rate limited"}}
            )
        return CallbackResult(
            status=200,
            payload={"choices": [{"message": {"role": "assistant", "content": "ok"}}]},
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=get_response, repeat=True)
        remote_params = RemoteParams(
            api_url=_TARGET_SERVER,
            use_adaptive_concurrency=True,
            num_workers=20,
            max_retries=1,
            retry_backoff_base=0.001,
        )
        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=remote_params,
        )
        controller = engine._adaptive_concurrency_controller
        acquisitions = 0
        original_acquire = controller.acquire

        async def counting_acquire():
            nonlocal acquisitions
            acquisitions += 1
            await original_acquire()

        controller.acquire = counting_acquire

        result = engine.infer(
            [Conversation(messages=[Message(content="hi", role=Role.USER)])]
        )

    assert len(result) == 1
    # Two attempts (500 then 200) -> two acquisitions. Holding the slot around
    # the whole retry loop would acquire once.
    assert acquisitions == 2


# FinishReason extraction tests
class TestNormalizeFinishReason:
    """Tests for RemoteInferenceEngine._normalize_finish_reason."""

    def test_normalize_finish_reason_stop(self):
        result = RemoteInferenceEngine._normalize_finish_reason("stop")
        assert result == FinishReason.STOP

    def test_normalize_finish_reason_length(self):
        result = RemoteInferenceEngine._normalize_finish_reason("length")
        assert result == FinishReason.LENGTH

    def test_normalize_finish_reason_tool_calls(self):
        result = RemoteInferenceEngine._normalize_finish_reason("tool_calls")
        assert result == FinishReason.TOOL_CALLS

    def test_normalize_finish_reason_content_filter(self):
        result = RemoteInferenceEngine._normalize_finish_reason("content_filter")
        assert result == FinishReason.CONTENT_FILTER

    def test_normalize_finish_reason_unknown_value(self):
        result = RemoteInferenceEngine._normalize_finish_reason("some_other_reason")
        assert result == FinishReason.UNKNOWN

    def test_normalize_finish_reason_none(self):
        result = RemoteInferenceEngine._normalize_finish_reason(None)
        assert result is None

    def test_normalize_finish_reason_case_insensitive(self):
        assert (
            RemoteInferenceEngine._normalize_finish_reason("STOP") == FinishReason.STOP
        )
        assert (
            RemoteInferenceEngine._normalize_finish_reason("Length")
            == FinishReason.LENGTH
        )


class TestExtractFinishReasonFromResponse:
    """Tests for RemoteInferenceEngine._extract_finish_reason_from_response."""

    def test_extract_finish_reason_stop(self):
        response = {"choices": [{"finish_reason": "stop"}]}
        result = RemoteInferenceEngine._extract_finish_reason_from_response(response)
        assert result == FinishReason.STOP

    def test_extract_finish_reason_length(self):
        response = {"choices": [{"finish_reason": "length"}]}
        result = RemoteInferenceEngine._extract_finish_reason_from_response(response)
        assert result == FinishReason.LENGTH

    def test_extract_finish_reason_empty_choices(self):
        response = {"choices": []}
        result = RemoteInferenceEngine._extract_finish_reason_from_response(response)
        assert result is None

    def test_extract_finish_reason_no_choices(self):
        response = {}
        result = RemoteInferenceEngine._extract_finish_reason_from_response(response)
        assert result is None

    def test_extract_finish_reason_none_value(self):
        response = {"choices": [{"finish_reason": None}]}
        result = RemoteInferenceEngine._extract_finish_reason_from_response(response)
        assert result is None


def test_infer_online_extracts_finish_reason():
    """Test that finish_reason is extracted and added to conversation metadata."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Hello!",
                        },
                        "finish_reason": "stop",
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[Message(role=Role.USER, content="Hi")],
        )
        result = engine.infer([conversation], _get_default_inference_config())

        assert len(result) == 1
        assert result[0].metadata.get("finish_reason") == "stop"


def test_infer_online_extracts_length_finish_reason():
    """Test that length finish_reason is extracted correctly."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Truncated response",
                        },
                        "finish_reason": "length",
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[Message(role=Role.USER, content="Tell me a long story")],
        )
        result = engine.infer([conversation], _get_default_inference_config())

        assert len(result) == 1
        assert result[0].metadata.get("finish_reason") == "length"


def test_infer_online_preserves_existing_metadata_with_finish_reason():
    """Test that finish_reason is added while preserving existing metadata."""
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload=dict(
                choices=[
                    {
                        "message": {
                            "role": "assistant",
                            "content": "Response",
                        },
                        "finish_reason": "stop",
                    }
                ]
            ),
        )

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            messages=[Message(role=Role.USER, content="Hi")],
            metadata={"custom_key": "custom_value"},
        )
        result = engine.infer([conversation], _get_default_inference_config())

        assert len(result) == 1
        assert result[0].metadata.get("finish_reason") == "stop"
        assert result[0].metadata.get("custom_key") == "custom_value"


@pytest.mark.asyncio
async def test_cancel_batch():
    """Test cancelling a batch job."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123/cancel",
            status=200,
            payload={
                "id": "batch-123",
                "status": "cancelling",
                "request_counts": {
                    "total": 10,
                    "completed": 3,
                    "failed": 0,
                },
            },
        )

        engine = _make_engine()
        status = await engine._cancel_batch("batch-123")
        assert status.id == "batch-123"
        assert status.status == BatchStatus.CANCELLING
        assert status.total_requests == 10
        assert status.completed_requests == 3


@pytest.mark.asyncio
async def test_cancel_batch_http_400_error():
    """Test cancel_batch raises RuntimeError on 400 (batch already terminal)."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123/cancel",
            status=400,
            body="Batch already completed",
        )

        engine = _make_engine()
        with pytest.raises(RuntimeError, match="Failed to cancel batch"):
            await engine._cancel_batch("batch-123")


@pytest.mark.asyncio
async def test_cancel_batch_http_404_error():
    """Test cancel_batch raises RuntimeError on 404 (batch not found)."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123/cancel",
            status=404,
            body="Batch not found",
        )

        engine = _make_engine()
        with pytest.raises(RuntimeError, match="Failed to cancel batch"):
            await engine._cancel_batch("batch-123")


def test_cancel_batch_public():
    """Test the public cancel_batch method."""
    with aioresponses() as m:
        m.post(
            f"{_TARGET_SERVER_BASE}/v1/batches/batch-123/cancel",
            status=200,
            payload={
                "id": "batch-123",
                "status": "cancelling",
                "request_counts": {
                    "total": 10,
                    "completed": 3,
                    "failed": 0,
                },
            },
        )

        engine = _make_engine()
        status = engine.cancel_batch("batch-123")
        assert status.id == "batch-123"
        assert status.status == BatchStatus.CANCELLING


def test_rate_limiter_not_instantiated_when_no_limits():
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    assert engine._rate_limiter is None


def test_rate_limiter_wait_if_needed_called_before_request():
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(
            api_url=_TARGET_SERVER,
            requests_per_minute=60,
        ),
    )
    assert engine._rate_limiter is not None

    mock_wait = AsyncMock()
    with patch.object(engine._rate_limiter, "wait_if_needed", mock_wait):
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=200,
                payload={
                    "choices": [{"message": {"role": "assistant", "content": "Hello!"}}]
                },
            )
            engine.infer(
                [create_test_text_only_conversation()],
                _get_default_inference_config(),
            )

    mock_wait.assert_called_once()


def test_rate_limiter_record_usage_called_after_response():
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(
            api_url=_TARGET_SERVER,
            requests_per_minute=60,
        ),
    )
    assert engine._rate_limiter is not None

    mock_record = AsyncMock()
    with patch.object(engine._rate_limiter, "record_usage", mock_record):
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER,
                status=200,
                payload={
                    "choices": [
                        {"message": {"role": "assistant", "content": "Hello!"}}
                    ],
                    "usage": {
                        "prompt_tokens": 25,
                        "completion_tokens": 10,
                        "total_tokens": 35,
                    },
                },
            )
            engine.infer(
                [create_test_text_only_conversation()],
                _get_default_inference_config(),
            )

    mock_record.assert_called_once_with(input_tokens=25, output_tokens=10)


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

_WEATHER_TOOL: Final = ToolDefinition.model_validate(_WEATHER_TOOL_DICT)


def _capture_request_body() -> tuple[Any, Any]:
    """Returns (callback, captured) where captured["body"] receives the JSON body."""
    captured: dict[str, Any] = {}

    def callback(url: str, **kwargs: Any) -> CallbackResult:
        captured["body"] = kwargs.get("json", {})
        return CallbackResult(
            status=200,
            payload={
                "choices": [
                    {
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ]
            },
        )

    return callback, captured


def test_request_body_includes_tools():
    """Conversation.tools is dumped to the OpenAI wire shape on the request."""
    callback, captured = _capture_request_body()
    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="weather in Tokyo?")],
        )
        engine.infer([conversation], _get_default_inference_config())

    assert captured["body"]["tools"] == [_WEATHER_TOOL_DICT]


def test_request_body_includes_tool_choice():
    """tool_choice lands on the request when set; absent when None."""
    callback, captured = _capture_request_body()
    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback, repeat=True)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="hi")],
        )
        # Default: not present.
        engine.infer([conversation], _get_default_inference_config())
        assert "tool_choice" not in captured["body"]

        # Explicit value lands as-is.
        config = _get_default_inference_config()
        config.generation.tool_choice = "auto"
        engine.infer([conversation], config)
        assert captured["body"]["tool_choice"] == "auto"


def test_request_body_includes_parallel_tool_calls():
    """parallel_tool_calls=False is forwarded; True (default) is omitted."""
    callback, captured = _capture_request_body()
    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback, repeat=True)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="hi")],
        )
        engine.infer([conversation], _get_default_inference_config())
        assert "parallel_tool_calls" not in captured["body"]

        config = _get_default_inference_config()
        config.generation.parallel_tool_calls = False
        engine.infer([conversation], config)
        assert captured["body"]["parallel_tool_calls"] is False


def test_request_forwards_tool_calls_and_tool_call_id():
    """Multi-turn tool messages survive the round-trip into the request body."""
    callback, captured = _capture_request_body()
    tool_call_dict = {
        "id": "call_abc",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Tokyo"}'},
    }
    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            tools=[_WEATHER_TOOL],
            messages=[
                Message(role=Role.USER, content="weather in Tokyo?"),
                Message(
                    role=Role.ASSISTANT,
                    content=None,
                    tool_calls=[ToolCall.model_validate(tool_call_dict)],
                ),
                Message(role=Role.TOOL, content="22C, sunny", tool_call_id="call_abc"),
            ],
        )
        engine.infer([conversation], _get_default_inference_config())

    sent = captured["body"]["messages"]
    assert sent[0]["role"] == "user"
    assert sent[1]["role"] == "assistant"
    assert sent[1]["content"] is None
    assert sent[1]["tool_calls"] == [tool_call_dict]
    assert sent[2]["role"] == "tool"
    assert sent[2]["content"] == "22C, sunny"
    assert sent[2]["tool_call_id"] == "call_abc"


def test_response_populates_tool_calls():
    """An API response with tool_calls produces typed Message.tool_calls."""
    tool_call_payload = {
        "id": "call_xyz",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
    }
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=200,
            payload={
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [tool_call_payload],
                        },
                        "finish_reason": "tool_calls",
                    }
                ]
            },
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        conversation = Conversation(
            tools=[_WEATHER_TOOL],
            messages=[Message(role=Role.USER, content="weather in Paris?")],
        )
        results = engine.infer([conversation], _get_default_inference_config())

    assistant = results[0].messages[-1]
    assert assistant.role == Role.ASSISTANT
    assert assistant.content is None
    assert assistant.tool_calls is not None
    assert [tc.model_dump(mode="json") for tc in assistant.tool_calls] == [
        tool_call_payload
    ]
    assert results[0].metadata["finish_reason"] == "tool_calls"
    # Tools propagate through to the result so downstream callers can inspect.
    assert results[0].tools == [_WEATHER_TOOL]


# -----------------------------------------------------------------------------
# reasoning_content parsing (Fireworks / Together)
# -----------------------------------------------------------------------------


def _reasoning_engine_and_original() -> tuple[RemoteInferenceEngine, Conversation]:
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )
    original = Conversation(messages=[Message(role=Role.USER, content="Hi")])
    return engine, original


def test_response_populates_reasoning_content_fireworks_style():
    """Fireworks exposes reasoning as `reasoning_content`."""
    engine, original = _reasoning_engine_and_original()
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "final answer",
                    "reasoning_content": "let me think...",
                }
            }
        ]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].content == "final answer"
    assert result.messages[-1].reasoning_content == "let me think..."


def test_response_populates_reasoning_content_together_style():
    """Together exposes reasoning as `reasoning`."""
    engine, original = _reasoning_engine_and_original()
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "final answer",
                    "reasoning": "let me think...",
                }
            }
        ]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].content == "final answer"
    assert result.messages[-1].reasoning_content == "let me think..."


def test_response_reasoning_field_takes_precedence_over_reasoning_content():
    """When both keys are present, `reasoning` wins (Together-style first)."""
    engine, original = _reasoning_engine_and_original()
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "final answer",
                    "reasoning": "from reasoning",
                    "reasoning_content": "from reasoning_content",
                }
            }
        ]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].reasoning_content == "from reasoning"


def test_response_leaves_think_tags_in_content_untouched():
    """`<think>` tags are not auto-extracted; content is preserved verbatim."""
    engine, original = _reasoning_engine_and_original()
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "<think>let me think...</think>final answer",
                }
            }
        ]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].content == "<think>let me think...</think>final answer"
    assert result.messages[-1].reasoning_content is None


def test_response_no_reasoning_leaves_field_none():
    """Plain responses (no reasoning anywhere) have reasoning_content=None."""
    engine, original = _reasoning_engine_and_original()
    response = {
        "choices": [{"message": {"role": "assistant", "content": "final answer"}}]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assert result.messages[-1].content == "final answer"
    assert result.messages[-1].reasoning_content is None


def test_response_combines_reasoning_with_tool_calls():
    """Reasoning + tool_calls coexist on the same assistant message."""
    engine, original = _reasoning_engine_and_original()
    tool_call_payload = {
        "id": "call_xyz",
        "type": "function",
        "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
    }
    response = {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "i should call the tool",
                    "tool_calls": [tool_call_payload],
                }
            }
        ]
    }
    result = engine._convert_api_output_to_conversation(response, original)
    assistant = result.messages[-1]
    assert assistant.content is None
    assert assistant.reasoning_content == "i should call the tool"
    assert assistant.tool_calls is not None
    assert assistant.tool_calls[0].function.name == "get_weather"


def _openai_shape_engines() -> list[RemoteInferenceEngine]:
    """OpenAI-compatible engines whose request builder must forward tools.

    SGLang is intentionally excluded: its native ``/generate`` API takes a
    rendered prompt plus ``sampling_params`` rather than an OpenAI ``tools``
    array, so ``conversation.tools`` has no place in its request body.
    """
    from oumi.inference.gcp_inference_engine import GoogleVertexInferenceEngine
    from oumi.inference.gemini_inference_engine import GoogleGeminiInferenceEngine
    from oumi.inference.remote_vllm_inference_engine import (
        RemoteVLLMInferenceEngine,
    )

    remote_params = RemoteParams(api_url=_TARGET_SERVER, api_key="dummy")
    return [
        RemoteInferenceEngine(_get_default_model_params(), remote_params=remote_params),
        RemoteVLLMInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        ),
        GoogleGeminiInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        ),
        GoogleVertexInferenceEngine(
            _get_default_model_params(), remote_params=remote_params
        ),
    ]


@pytest.mark.parametrize(
    "engine",
    _openai_shape_engines(),
    ids=lambda e: type(e).__name__,
)
def test_openai_shape_engines_forward_tools(engine):
    """Every OpenAI-format engine forwards conversation.tools in its request body.

    Guards against future ``_convert_conversation_to_api_input`` overrides that
    silently drop tools by omitting the base class's tool-forwarding block.
    """
    conversation = Conversation(
        tools=[_WEATHER_TOOL],
        messages=[Message(role=Role.USER, content="weather in Tokyo?")],
    )
    api_input = engine._convert_conversation_to_api_input(
        conversation, GenerationParams(max_new_tokens=5), engine._model_params
    )
    assert api_input["tools"] == [_WEATHER_TOOL_DICT]


#
# infer_partial
#
def _simple_conversation(content: str, conversation_id: str) -> Conversation:
    return Conversation(
        messages=[Message(content=content, role=Role.USER)],
        conversation_id=conversation_id,
    )


def _content_keyed_callback(responses_by_content: dict):
    """Returns an aioresponses callback that routes by first-message content."""

    def callback(url: str, **kwargs: Any) -> CallbackResult:
        request = kwargs.get("json", {})
        content = request.get("messages", [{}])[0].get("content", "")
        key = content if isinstance(content, str) else content[0].get("text")
        response = responses_by_content[key]
        return CallbackResult(status=response["status"], payload=response["payload"])

    return callback


def _success_payload(text: str) -> dict:
    return {"choices": [{"message": {"role": "assistant", "content": text}}]}


def test_infer_partial_mixed_success_and_failure(mock_asyncio_sleep):
    responses = {
        "ok": {"status": 200, "payload": _success_payload("fine")},
        "boom": {
            "status": 500,
            "payload": {"error": {"message": "Internal server error"}},
        },
        "ok2": {"status": 200, "payload": _success_payload("also fine")},
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        output_path = str(Path(temp_dir) / "output.jsonl")
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER, callback=_content_keyed_callback(responses), repeat=True
            )

            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
            )
            conversations = [
                _simple_conversation("ok", "c0"),
                _simple_conversation("boom", "c1"),
                _simple_conversation("ok2", "c2"),
            ]
            inference_config = InferenceConfig(
                generation=GenerationParams(max_new_tokens=5),
                output_path=output_path,
                remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
            )

            result = engine.infer_partial(conversations, inference_config)

        assert [idx for idx, _ in result.successful] == [0, 2]
        assert result.failed_indices == [1]
        assert result.has_failures
        detail = result.failures[1]
        assert detail.status_code == 500
        assert detail.is_retryable
        assert detail.error_type == "api_status"
        assert "Internal server error" in detail.error_message
        assert result.error_messages[1] == detail.error_message

        successful_by_index = dict(result.successful)
        assert str(successful_by_index[0].messages[-1].content) == "fine"
        assert str(successful_by_index[2].messages[-1].content) == "also fine"

        # Scratch retained on failure; output contains only successes.
        scratch_path = Path(engine._get_scratch_filepath(output_path))
        assert scratch_path.exists()
        with jsonlines.open(output_path) as reader:
            saved = [Conversation.from_dict(line) for line in reader]
        assert [c.conversation_id for c in saved] == ["c0", "c2"]


def test_infer_partial_all_success_matches_infer():
    responses = {
        "one": {"status": 200, "payload": _success_payload("first")},
        "two": {"status": 200, "payload": _success_payload("second")},
    }
    conversations = [
        _simple_conversation("one", "c0"),
        _simple_conversation("two", "c1"),
    ]
    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=_content_keyed_callback(responses), repeat=True)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
        )
        infer_results = engine.infer(
            [c.model_copy(deep=True) for c in conversations],
            _get_default_inference_config(),
        )
        partial_result = engine.infer_partial(
            [c.model_copy(deep=True) for c in conversations],
            _get_default_inference_config(),
        )

    assert not partial_result.has_failures
    assert [idx for idx, _ in partial_result.successful] == [0, 1]
    assert [c for c in infer_results] == [conv for _, conv in partial_result.successful]


def test_infer_partial_non_retriable_fails_fast(mock_asyncio_sleep):
    request_count = 0

    def callback(url: str, **kwargs: Any) -> CallbackResult:
        nonlocal request_count
        request_count += 1
        return CallbackResult(
            status=401, payload={"error": {"message": "Unauthorized"}}
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback, repeat=True)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=3),
        )
        result = engine.infer_partial(
            [_simple_conversation("hello", "c0")],
            _get_default_inference_config(),
        )

    assert result.failed_indices == [0]
    detail = result.failures[0]
    assert detail.status_code == 401
    assert not detail.is_retryable
    assert detail.error_type == "api_status"
    # 401 fails fast: no retries despite max_retries=3.
    assert request_count == 1
    assert mock_asyncio_sleep.call_count == 0


def test_infer_partial_all_fail_does_not_raise(mock_asyncio_sleep):
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            status=503,
            payload={"error": {"message": "Service unavailable"}},
            repeat=True,
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
        )
        conversations = [
            _simple_conversation("a", "c0"),
            _simple_conversation("b", "c1"),
        ]
        inference_config = InferenceConfig(
            generation=GenerationParams(max_new_tokens=5),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
        )

        result = engine.infer_partial(conversations, inference_config)

    assert result.successful == []
    assert result.failed_indices == [0, 1]
    for detail in result.failures.values():
        assert detail.status_code == 503
        assert detail.is_retryable


def test_infer_partial_connection_error(mock_asyncio_sleep):
    with aioresponses() as m:
        m.post(
            _TARGET_SERVER,
            exception=aiohttp.ClientConnectionError("Connection refused"),
            repeat=True,
        )
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
        )
        inference_config = InferenceConfig(
            generation=GenerationParams(max_new_tokens=5),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
        )

        result = engine.infer_partial(
            [_simple_conversation("hello", "c0")], inference_config
        )

    assert result.failed_indices == [0]
    detail = result.failures[0]
    assert detail.status_code is None
    assert detail.is_retryable
    assert detail.error_type == "runtime"
    assert "Connection refused" in detail.error_message


def test_infer_partial_missing_api_key_is_config_failure(monkeypatch):
    monkeypatch.delenv("OUMI_TEST_NONEXISTENT_API_KEY", raising=False)
    engine = RemoteInferenceEngine(
        _get_default_model_params(),
        remote_params=RemoteParams(
            api_url=_TARGET_SERVER,
            api_key_env_varname="OUMI_TEST_NONEXISTENT_API_KEY",
        ),
    )
    conversations = [
        _simple_conversation("a", "c0"),
        _simple_conversation("b", "c1"),
    ]

    result = engine.infer_partial(conversations)

    assert result.successful == []
    assert result.failed_indices == [0, 1]
    for detail in result.failures.values():
        assert not detail.is_retryable
        assert detail.error_type == "config"
        assert "API key" in detail.error_message


def test_infer_partial_writes_progress_file(mock_asyncio_sleep):
    responses = {
        "ok": {"status": 200, "payload": _success_payload("fine")},
        "boom": {
            "status": 500,
            "payload": {"error": {"message": "Internal server error"}},
        },
    }
    with tempfile.TemporaryDirectory() as temp_dir:
        progress_path = str(Path(temp_dir) / "progress.json")
        with aioresponses() as m:
            m.post(
                _TARGET_SERVER, callback=_content_keyed_callback(responses), repeat=True
            )
            engine = RemoteInferenceEngine(
                _get_default_model_params(),
                remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
            )
            inference_config = InferenceConfig(
                generation=GenerationParams(max_new_tokens=5),
                remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=0),
            )
            conversations = [
                _simple_conversation("ok", "c0"),
                _simple_conversation("boom", "c1"),
            ]

            result = engine.infer_partial(
                conversations, inference_config, progress_path=progress_path
            )

        assert result.failed_indices == [1]
        with open(progress_path) as f:
            snapshot = json.load(f)
        assert snapshot["total"] == 2
        assert snapshot["completed"] == 1
        assert snapshot["failed"] == 1


def test_infer_partial_retriable_400_pattern_retried_and_retryable(mock_asyncio_sleep):
    request_count = 0

    def callback(url: str, **kwargs: Any) -> CallbackResult:
        nonlocal request_count
        request_count += 1
        return CallbackResult(
            status=400,
            payload={"error": {"message": "Could not parse the JSON body"}},
        )

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=callback, repeat=True)
        engine = RemoteInferenceEngine(
            _get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=1),
        )
        inference_config = InferenceConfig(
            generation=GenerationParams(max_new_tokens=5),
            remote_params=RemoteParams(api_url=_TARGET_SERVER, max_retries=1),
        )

        result = engine.infer_partial(
            [_simple_conversation("hello", "c0")], inference_config
        )

    # The known-transient 400 pattern is retried, and reported retryable
    # after retries are exhausted.
    assert request_count == 2
    assert result.failed_indices == [0]
    detail = result.failures[0]
    assert detail.status_code == 400
    assert detail.is_retryable


def _all_remote_engine_subclasses() -> list[type]:
    """Every RemoteInferenceEngine subclass, at any depth."""
    import oumi.inference  # noqa: F401  (registers every engine subclass)

    found: list[type] = []
    pending = [RemoteInferenceEngine]
    while pending:
        for subclass in pending.pop().__subclasses__():
            found.append(subclass)
            pending.append(subclass)
    return found


def test_no_engine_overrides_get_request_headers():
    """`_get_request_headers` is @final; engines override `_get_auth_headers`.

    A subclass that overrides `_get_request_headers` returns a fresh dict and
    silently drops `Accept-Encoding`, which makes aiohttp advertise whatever
    codecs happen to be importable in the runtime environment. @final is only a
    type-checker hint, so this test is the enforcement.
    """
    offenders = [
        subclass.__name__
        for subclass in _all_remote_engine_subclasses()
        if "_get_request_headers" in subclass.__dict__
    ]
    assert offenders == [], (
        f"{offenders} override _get_request_headers. Override "
        "_get_auth_headers instead so the transport headers survive."
    )


def test_get_request_headers_excludes_optional_codecs():
    engine = RemoteInferenceEngine(_get_default_model_params())

    headers = engine._get_request_headers(RemoteParams(api_key="key"))

    assert headers["Accept-Encoding"] == "gzip, deflate"
    assert headers["Authorization"] == "Bearer key"


def test_get_request_headers_merges_subclass_auth_headers():
    """A subclass's own headers and the transport headers both survive."""
    from oumi.inference import AnthropicInferenceEngine

    engine = AnthropicInferenceEngine(ModelParams(model_name="some_model"))

    headers = engine._get_request_headers(RemoteParams(api_key="key"))

    assert headers["Accept-Encoding"] == "gzip, deflate"
    assert headers["X-API-Key"] == "key"
    assert headers["Content-Type"] == "application/json"


def _generate_test_engine() -> RemoteInferenceEngine:
    return RemoteInferenceEngine(
        model_params=_get_default_model_params(),
        remote_params=RemoteParams(api_url=_TARGET_SERVER),
    )


def _assistant_payload(content: str) -> dict:
    return dict(choices=[{"message": {"role": "assistant", "content": content}}])


@pytest.mark.asyncio
async def test_generate_preserves_input_order():
    with aioresponses() as m:
        m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("first"))
        m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("second"))

        conversations = [
            Conversation(
                messages=[Message(role=Role.USER, content="a")], conversation_id="1"
            ),
            Conversation(
                messages=[Message(role=Role.USER, content="b")], conversation_id="2"
            ),
        ]
        results = await _generate_test_engine().generate(conversations)

        assert [c.conversation_id for c in results] == ["1", "2"]
        assert all(c.messages[-1].role == Role.ASSISTANT for c in results)


@pytest.mark.asyncio
async def test_generate_one_returns_single_conversation():
    with aioresponses() as m:
        m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("a response"))

        conversation = Conversation(
            messages=[Message(role=Role.USER, content="Hello world!")],
            conversation_id="123",
        )
        result = await _generate_test_engine().generate_one(conversation)

        assert isinstance(result, Conversation)
        assert result.conversation_id == "123"
        assert result.messages[-1].content == "a response"


@pytest.mark.asyncio
async def test_generate_does_not_write_scratch():
    with aioresponses() as m:
        m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("a response"))

        engine = _generate_test_engine()
        conversation = Conversation(messages=[Message(role=Role.USER, content="hi")])
        with patch.object(engine, "_save_conversation_to_scratch") as mock_scratch:
            await engine.generate([conversation])

        mock_scratch.assert_not_called()


def test_infer_still_writes_scratch():
    with aioresponses() as m:
        m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("a response"))

        engine = _generate_test_engine()
        conversation = Conversation(messages=[Message(role=Role.USER, content="hi")])
        with patch.object(engine, "_save_conversation_to_scratch") as mock_scratch:
            engine.infer([conversation], _get_default_inference_config())

        mock_scratch.assert_called_once()


@pytest.mark.asyncio
async def test_generate_cancellation_reaches_the_request():
    request_started = asyncio.Event()
    request_cancelled = asyncio.Event()

    async def _never_responds(url, **kwargs):
        request_started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            request_cancelled.set()
            raise

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=_never_responds)

        engine = _generate_test_engine()
        conversation = Conversation(messages=[Message(role=Role.USER, content="hi")])
        task = asyncio.create_task(engine.generate([conversation]))
        await asyncio.wait_for(request_started.wait(), timeout=5)
        task.cancel()
        await asyncio.wait([task])

        # The retry loop catches Exception, which must not swallow CancelledError.
        # A swallowed one would leave the task finished with a result instead.
        assert task.cancelled()
        # The request itself was cancelled, not left running in its own task.
        assert request_cancelled.is_set()


@pytest.mark.asyncio
async def test_generate_failure_cancels_the_other_requests():
    other_started = asyncio.Event()
    other_cancelled = asyncio.Event()

    async def _respond(url, **kwargs):
        if kwargs["json"]["messages"][0]["content"] == "fail":
            return CallbackResult(
                status=400, payload={"error": {"message": "bad request"}}
            )
        other_started.set()
        try:
            await asyncio.sleep(60)
        except asyncio.CancelledError:
            other_cancelled.set()
            raise

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=_respond, repeat=True)

        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(
                api_url=_TARGET_SERVER, num_workers=2, use_adaptive_concurrency=False
            ),
        )
        slow = Conversation(messages=[Message(role=Role.USER, content="slow")])
        failing = Conversation(messages=[Message(role=Role.USER, content="fail")])
        task = asyncio.create_task(engine.generate([slow, failing]))
        await asyncio.wait_for(other_started.wait(), timeout=5)
        with pytest.raises(APIStatusError):
            await asyncio.wait_for(task, timeout=5)

        # The failure ended generate(); the slow request was cancelled with it.
        assert other_cancelled.is_set()


def _polite_one_worker_engine() -> RemoteInferenceEngine:
    # Adaptive concurrency is on by default, so its semaphore outlives generate().
    return RemoteInferenceEngine(
        model_params=_get_default_model_params(),
        remote_params=RemoteParams(
            api_url=_TARGET_SERVER, num_workers=1, politeness_policy=1.0
        ),
    )


@pytest.mark.asyncio
async def test_a_failed_generate_leaves_the_engine_usable():
    async def _respond(url, **kwargs):
        if kwargs["json"]["messages"][0]["content"] == "fail":
            return CallbackResult(
                status=400, payload={"error": {"message": "bad request"}}
            )
        return CallbackResult(status=200, payload=_assistant_payload("ok"))

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=_respond, repeat=True)
        engine = _polite_one_worker_engine()
        failing = Conversation(messages=[Message(role=Role.USER, content="fail")])
        waiting = Conversation(messages=[Message(role=Role.USER, content="hi")])
        # The second request is cancelled while it waits out the politeness delay.
        with pytest.raises(APIStatusError):
            await asyncio.wait_for(engine.generate([failing, waiting]), timeout=10)

        result = await asyncio.wait_for(engine.generate([waiting]), timeout=10)

    assert result[0].messages[-1].content == "ok"


@pytest.mark.asyncio
async def test_a_cancelled_generate_leaves_the_engine_usable():
    first_answered = asyncio.Event()

    async def _respond(url, **kwargs):
        first_answered.set()
        return CallbackResult(status=200, payload=_assistant_payload("ok"))

    with aioresponses() as m:
        m.post(_TARGET_SERVER, callback=_respond, repeat=True)
        engine = _polite_one_worker_engine()
        first = Conversation(messages=[Message(role=Role.USER, content="a")])
        second = Conversation(messages=[Message(role=Role.USER, content="b")])
        task = asyncio.create_task(engine.generate([first, second]))
        await asyncio.wait_for(first_answered.wait(), timeout=5)
        # The second request now waits out the politeness delay; cancel it there.
        await asyncio.sleep(0.2)
        task.cancel()
        await asyncio.wait([task])
        assert task.cancelled()

        result = await asyncio.wait_for(engine.generate([first]), timeout=10)

    assert result[0].messages[-1].content == "ok"


@pytest.mark.asyncio
async def test_generate_runs_on_injected_session_and_leaves_it_open():
    async with aiohttp.ClientSession() as session:
        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
            http_session=session,
        )
        conversation = Conversation(messages=[Message(role=Role.USER, content="hi")])
        with (
            aioresponses() as m,
            patch(
                "aiohttp.ClientSession",
                side_effect=AssertionError("engine created its own session"),
            ),
        ):
            m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("first"))
            m.post(_TARGET_SERVER, status=200, payload=_assistant_payload("second"))
            first = await engine.generate_one(conversation)
            second = await engine.generate_one(conversation)

        assert first.messages[-1].content == "first"
        assert second.messages[-1].content == "second"
        assert not session.closed


@pytest.mark.asyncio
async def test_sync_methods_refuse_injected_session():
    async with aiohttp.ClientSession() as session:
        engine = RemoteInferenceEngine(
            model_params=_get_default_model_params(),
            remote_params=RemoteParams(api_url=_TARGET_SERVER),
            http_session=session,
        )
        with pytest.raises(RuntimeError, match="built with an http_session"):
            engine.list_batches()

        coro = engine._get_batch_status("batch-id")
        with pytest.raises(RuntimeError, match="built with an http_session"):
            engine._run_coroutine(coro)
        assert inspect.getcoroutinestate(coro) == inspect.CORO_CLOSED
