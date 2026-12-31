import io
from importlib.util import find_spec
from unittest.mock import patch

import PIL.Image
import pytest

from oumi.core.configs import (
    GenerationParams,
    InferenceConfig,
    ModelParams,
    RemoteParams,
)
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    Role,
    Type,
)
from oumi.inference.bedrock_inference_engine import BedrockInferenceEngine

boto3_import_failed = find_spec("boto3") is None


@pytest.fixture
def mock_boto3():
    """Mock boto3 client to avoid actual AWS calls."""
    with patch("oumi.inference.bedrock_inference_engine.boto3") as mock:
        yield mock


@pytest.fixture
def bedrock_engine(mock_boto3):
    """Create BedrockInferenceEngine with mocked boto3."""
    model_params = ModelParams(model_name="claude-3")
    remote_params = RemoteParams(api_key="test_api_key")
    return BedrockInferenceEngine(
        model_params=model_params,
        remote_params=remote_params,
    )


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_initialization(mock_boto3):
    model_params = ModelParams(
        model_name="claude-3",
        model_max_length=2048,
    )
    remote_params = RemoteParams(api_key="test-key")
    engine = BedrockInferenceEngine(
        model_params=model_params,
        remote_params=remote_params,
    )

    assert engine._model_params.model_name == "claude-3"
    assert engine._remote_params.api_key == "test-key"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_convert_conversation_to_api_input(bedrock_engine):
    conversation = Conversation(
        messages=[
            Message(content="System message", role=Role.SYSTEM),
            Message(content="User message", role=Role.USER),
            Message(content="Assistant message", role=Role.ASSISTANT),
        ]
    )
    generation_params = GenerationParams(max_new_tokens=100, top_p=1.0)

    result = bedrock_engine._convert_conversation_to_api_input(
        conversation, generation_params, bedrock_engine._model_params
    )

    print(result)

    assert result["inferenceConfig"]["maxTokens"] == 100
    assert result["inferenceConfig"]["temperature"] == 0.0
    assert result["inferenceConfig"]["topP"] == 1.0
    assert result["messages"][0]["content"][0]["text"] == "User message"
    assert result["messages"][0]["role"] == "user"
    assert result["messages"][1]["content"][0]["text"] == "Assistant message"
    assert result["messages"][1]["role"] == "assistant"
    assert result["system"][0]["text"] == "System message"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_convert_api_output_to_conversation(bedrock_engine):
    original_conversation = Conversation(
        messages=[
            Message(content="User message", role=Role.USER),
        ],
        metadata={"key": "value"},
        conversation_id="test_id",
    )
    api_response = {
        "output": {"message": {"content": [{"text": "Assistant response"}]}}
    }

    result = bedrock_engine._convert_api_output_to_conversation(
        api_response, original_conversation
    )

    assert len(result.messages) == 2
    assert result.messages[0].content == "User message"
    assert result.messages[1].content == "Assistant response"
    assert result.messages[1].role == Role.ASSISTANT
    assert result.metadata == {"key": "value"}
    assert result.conversation_id == "test_id"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_infer_online(bedrock_engine):
    with patch.object(bedrock_engine, "_infer") as mock_infer:
        mock_infer.return_value = [
            Conversation(
                conversation_id="1",
                messages=[Message(content="Response", role=Role.ASSISTANT)],
            )
        ]

        input_conversations = [
            Conversation(
                conversation_id="1",
                messages=[Message(content="Hello", role=Role.USER)],
            )
        ]
        inference_config = InferenceConfig(
            generation=GenerationParams(max_new_tokens=50),
        )

        result = bedrock_engine.infer(input_conversations, inference_config)

        mock_infer.assert_called_once_with(input_conversations, inference_config)
        assert result == mock_infer.return_value


def _image_bytes(image_format: str) -> bytes:
    buffer = io.BytesIO()
    PIL.Image.new("RGB", (4, 4), "red").save(buffer, format=image_format)
    return buffer.getvalue()


def _user_content_blocks(engine, items: list[ContentItem]) -> list[dict]:
    """Converts one user message and checks the request against the AWS schema."""
    import boto3
    from botocore.validate import validate_parameters

    body = engine._convert_conversation_to_api_input(
        Conversation(messages=[Message(role=Role.USER, content=items)]),
        GenerationParams(max_new_tokens=10),
        engine._model_params,
    )
    client = boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        aws_access_key_id="test",
        aws_secret_access_key="test",
    )
    converse = client.meta.service_model.operation_model("Converse")
    validate_parameters({"modelId": "test", **body}, converse.input_shape)
    return body["messages"][0]["content"]


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
@pytest.mark.parametrize("image_format", ["PNG", "JPEG", "GIF", "WEBP"])
def test_image_bytes_are_sent_with_their_format(bedrock_engine, image_format):
    data = _image_bytes(image_format)
    blocks = _user_content_blocks(
        bedrock_engine, [ContentItem(type=Type.IMAGE_BINARY, binary=data)]
    )
    assert blocks == [
        {"image": {"format": image_format.lower(), "source": {"bytes": data}}}
    ]


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_unsupported_image_format_is_converted_to_png(bedrock_engine):
    blocks = _user_content_blocks(
        bedrock_engine,
        [ContentItem(type=Type.IMAGE_BINARY, binary=_image_bytes("BMP"))],
    )
    assert blocks[0]["image"]["format"] == "png"
    sent = PIL.Image.open(io.BytesIO(blocks[0]["image"]["source"]["bytes"]))
    assert sent.format == "PNG"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_text_and_every_image_are_sent_in_order(bedrock_engine):
    first, second = _image_bytes("PNG"), _image_bytes("JPEG")
    blocks = _user_content_blocks(
        bedrock_engine,
        [
            ContentItem(type=Type.IMAGE_BINARY, binary=first),
            ContentItem(type=Type.IMAGE_BINARY, binary=second),
            ContentItem(type=Type.TEXT, content="What changed?"),
        ],
    )
    assert blocks == [
        {"image": {"format": "png", "source": {"bytes": first}}},
        {"image": {"format": "jpeg", "source": {"bytes": second}}},
        {"text": "What changed?"},
    ]


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_image_path_is_loaded(bedrock_engine, tmp_path):
    path = tmp_path / "image.jpg"
    path.write_bytes(_image_bytes("JPEG"))
    blocks = _user_content_blocks(
        bedrock_engine, [ContentItem(type=Type.IMAGE_PATH, content=str(path))]
    )
    assert blocks[0]["image"]["format"] == "png"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_image_url_is_downloaded(bedrock_engine):
    url = "https://example.com/image.jpg"
    with patch("oumi.utils.image_utils.requests.get") as mock_get:
        mock_get.return_value.content = _image_bytes("JPEG")
        blocks = _user_content_blocks(
            bedrock_engine, [ContentItem(type=Type.IMAGE_URL, content=url)]
        )
    assert mock_get.call_args.args == (url,)
    assert blocks[0]["image"]["format"] == "png"


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
@pytest.mark.parametrize(
    ("uri", "image_format"),
    [("s3://bucket/a.png", "png"), ("s3://bucket/dir.v1/b.JPG", "jpeg")],
)
def test_s3_image_is_sent_by_location(bedrock_engine, uri, image_format):
    blocks = _user_content_blocks(
        bedrock_engine, [ContentItem(type=Type.IMAGE_URL, content=uri)]
    )
    assert blocks == [
        {"image": {"format": image_format, "source": {"s3Location": {"uri": uri}}}}
    ]


@pytest.mark.skipif(boto3_import_failed, reason="boto3 not available")
def test_s3_image_without_a_known_extension_is_rejected(bedrock_engine):
    with pytest.raises(ValueError, match="s3://bucket/image"):
        _user_content_blocks(
            bedrock_engine,
            [ContentItem(type=Type.IMAGE_URL, content="s3://bucket/image")],
        )
