import copy
import tempfile
from pathlib import Path
from typing import Final

import PIL.Image
import pytest
import responses
from transformers.utils.chat_template_utils import render_jinja_template

from oumi.builders import build_tokenizer
from oumi.builders.models import build_chat_template
from oumi.core.configs import ModelParams
from oumi.core.tokenizers import BaseTokenizer
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    ProviderPayload,
    Role,
    Type,
)
from oumi.core.types.tool_call import (
    FunctionCall,
    ToolCall,
)
from oumi.utils.canonical_tool_conversations import (
    ARGUMENT_SENTINEL,
    FIRST_TOOL_CALL_INDEX,
    canonical_tool_conversation,
)
from oumi.utils.conversation_utils import (
    _restore_default_type,
    base64encode_content_item_image_bytes,
    convert_message_to_json_content,
    convert_message_to_json_content_list,
    create_chat_template_inputs,
    create_list_of_message_json_dicts,
    load_image_bytes_to_content_item,
    load_pil_image_from_content_item,
    remove_excessive_images,
    remove_excessive_images_from_conversation,
    split_assistant_content_and_tool_calls,
    truncate_text_in_content_items,
)
from oumi.utils.image_utils import (
    create_png_bytes_from_image,
)
from oumi.utils.io_utils import get_oumi_root_directory
from tests import get_testdata_dir

_TEST_IMAGE_DIR: Final[Path] = get_testdata_dir() / "images"


@pytest.fixture
def gpt2_tokenizer():
    tokenizer = build_tokenizer(
        ModelParams(
            model_name="openai-community/gpt2",
            torch_dtype_str="float16",
            trust_remote_code=False,
            chat_template="default",
            tokenizer_pad_token="<|endoftext|>",
        )
    )
    assert tokenizer.pad_token_id is not None
    assert isinstance(tokenizer.pad_token_id, int)
    return tokenizer


def create_test_text_only_conversation():
    return Conversation(
        conversation_id="text_convo",
        messages=[
            Message(content="You are an assistant!", role=Role.SYSTEM),
            Message(content="Hello", role=Role.USER),
            Message(content="Hi there!", role=Role.ASSISTANT),
            Message(content="How are you?", role=Role.USER),
        ],
        metadata={"foo": "bar_text"},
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
        conversation_id="mm_convo",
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
        ],
        metadata={"foo": "bar_mm"},
    )


def test_load_image_bytes_to_message_noop_text():
    input_item = ContentItem(type=Type.TEXT, content="hello")
    saved_input_item = copy.deepcopy(input_item)

    output_item = load_image_bytes_to_content_item(input_item)
    assert id(output_item) == id(input_item)
    assert output_item == saved_input_item


def test_load_image_bytes_to_message_noop_image_binary():
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    input_item = ContentItem(
        type=Type.IMAGE_BINARY,
        binary=create_png_bytes_from_image(pil_image),
    )
    saved_input_item = copy.deepcopy(input_item)

    output_item = load_image_bytes_to_content_item(input_item)
    assert id(output_item) == id(input_item)
    assert output_item == saved_input_item


def test_load_image_bytes_to_message_image_path():
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    png_bytes = create_png_bytes_from_image(pil_image)

    with tempfile.TemporaryDirectory() as output_temp_dir:
        png_filename: Path = Path(output_temp_dir) / "test.png"
        with png_filename.open(mode="wb") as f:
            f.write(png_bytes)

        input_item = ContentItem(type=Type.IMAGE_PATH, content=str(png_filename))

        output_item = load_image_bytes_to_content_item(input_item)
        assert id(output_item) != id(input_item)

        expected_output_item = ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes)
        assert output_item == expected_output_item


def test_load_image_bytes_to_message_image_url():
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    png_bytes = create_png_bytes_from_image(pil_image)

    with responses.RequestsMock() as m:
        m.add(responses.GET, "http://oumi.ai/logo.png", body=png_bytes, stream=True)

        input_item = ContentItem(type=Type.IMAGE_URL, content="http://oumi.ai/logo.png")

        output_item = load_image_bytes_to_content_item(input_item)
        assert id(output_item) != id(input_item)

        expected_output_item = ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes)
        assert output_item == expected_output_item


@pytest.mark.parametrize(
    "message_type",
    [Type.IMAGE_BINARY, Type.IMAGE_PATH, Type.IMAGE_URL],
)
def test_base64encode_image_bytes(message_type: Type):
    pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    png_bytes = create_png_bytes_from_image(pil_image)

    base64_str = base64encode_content_item_image_bytes(
        ContentItem(
            type=message_type,
            binary=png_bytes,
            content=(None if message_type == Type.IMAGE_BINARY else "foo"),
        )
    )
    assert base64_str
    assert base64_str.startswith("data:image/png;base64,iVBOR")
    assert len(base64_str) >= ((4 * len(png_bytes)) / 3) + len("data:image/png;base64,")
    assert len(base64_str) <= ((4 * len(png_bytes) + 2) / 3) + len(
        "data:image/png;base64,"
    )


def test_base64encode_image_bytes_invalid_arguments():
    with pytest.raises(ValueError, match="Message type is not an image"):
        base64encode_content_item_image_bytes(
            ContentItem(type=Type.TEXT, content="hello")
        )
    with pytest.raises(ValueError, match="No image bytes in message"):
        base64encode_content_item_image_bytes(
            ContentItem(type=Type.IMAGE_BINARY, content="hi")
        )
    with pytest.raises(ValueError, match="No image bytes in message"):
        base64encode_content_item_image_bytes(
            ContentItem(type=Type.IMAGE_PATH, content="hi")
        )
    with pytest.raises(ValueError, match="No image bytes in message"):
        base64encode_content_item_image_bytes(
            ContentItem(type=Type.IMAGE_URL, content="hi")
        )


def test_convert_message_to_json_content_or_list():
    test_message = Message(role=Role.ASSISTANT, content="")
    assert convert_message_to_json_content(test_message) == ""
    assert convert_message_to_json_content_list(test_message) == [
        {
            "type": "text",
            "text": "",
        }
    ]

    test_message = Message(role=Role.ASSISTANT, content="pear peach")
    assert convert_message_to_json_content(test_message) == "pear peach"
    assert convert_message_to_json_content_list(test_message) == [
        {
            "type": "text",
            "text": "pear peach",
        }
    ]

    assert (
        convert_message_to_json_content(Message(role=Role.ASSISTANT, content=[])) == []
    )
    assert (
        convert_message_to_json_content_list(Message(role=Role.ASSISTANT, content=[]))
        == []
    )

    test_message = Message(
        role=Role.ASSISTANT, content=[ContentItem(type=Type.TEXT, content="hi")]
    )
    assert convert_message_to_json_content(test_message) == [
        {
            "text": "hi",
            "type": "text",
        },
    ]
    assert convert_message_to_json_content(
        test_message
    ) == convert_message_to_json_content_list(test_message)

    test_message = Message(
        role=Role.ASSISTANT,
        content=[
            ContentItem(type=Type.TEXT, content="hi"),
            ContentItem(type=Type.TEXT, content="there"),
        ],
    )
    assert convert_message_to_json_content(test_message) == [
        {
            "type": "text",
            "text": "hi",
        },
        {
            "type": "text",
            "text": "there",
        },
    ]
    assert convert_message_to_json_content(
        test_message
    ) == convert_message_to_json_content_list(test_message)

    png_bytes = create_test_png_image_bytes()
    png_bytes_b64 = create_test_png_image_base64_str()
    test_message = Message(
        role=Role.ASSISTANT,
        content=[
            ContentItem(type=Type.TEXT, content="hi"),
            ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes),
        ],
    )
    assert convert_message_to_json_content(test_message) == [
        {
            "type": "text",
            "text": "hi",
        },
        {
            "type": "image_url",
            "image_url": {
                "url": png_bytes_b64,
            },
        },
    ]
    assert convert_message_to_json_content(
        test_message
    ) == convert_message_to_json_content_list(test_message)

    test_message = Message(
        role=Role.ASSISTANT,
        content=[
            ContentItem(
                content="http://oumi.ai/test.png",
                type=Type.IMAGE_URL,
            ),
            ContentItem(type=Type.TEXT, content="Describe this picture"),
        ],
    )
    assert convert_message_to_json_content(test_message) == [
        {
            "type": "image_url",
            "image_url": {"url": "http://oumi.ai/test.png"},
        },
        {
            "type": "text",
            "text": "Describe this picture",
        },
    ]
    assert convert_message_to_json_content(
        test_message
    ) == convert_message_to_json_content_list(test_message)

    with tempfile.TemporaryDirectory() as output_temp_dir:
        png_filename: Path = Path(output_temp_dir) / "test.png"
        with png_filename.open(mode="wb") as f:
            f.write(png_bytes)

        test_message = Message(
            role=Role.ASSISTANT,
            content=[
                ContentItem(
                    content=str(png_filename),
                    type=Type.IMAGE_PATH,
                ),
                ContentItem(type=Type.TEXT, content="Describe this picture"),
            ],
        )
        assert convert_message_to_json_content(test_message) == [
            {
                "type": "image_url",
                "image_url": {"url": png_bytes_b64},
            },
            {
                "type": "text",
                "text": "Describe this picture",
            },
        ]


def test_create_list_of_message_json_dicts_multimodal_with_grouping():
    conversation = create_test_multimodal_text_image_conversation()
    assert len(conversation.messages) == 4
    expected_base64_str = create_test_png_image_base64_str()
    assert expected_base64_str.startswith("data:image/png;base64,")

    result = create_list_of_message_json_dicts(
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
    result = create_list_of_message_json_dicts(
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


def test_load_pil_image_from_content_item():
    test_pil_image = PIL.Image.new(mode="RGB", size=(32, 48))
    test_png_bytes = create_png_bytes_from_image(test_pil_image)

    pil_image = load_pil_image_from_content_item(
        ContentItem(type=Type.IMAGE_BINARY, binary=test_png_bytes)
    )
    assert pil_image.mode == "RGB"
    assert pil_image.size == test_pil_image.size

    pil_image = load_pil_image_from_content_item(
        ContentItem(type=Type.IMAGE_BINARY, binary=test_png_bytes), mode="RGBA"
    )
    assert pil_image.mode == "RGBA"
    assert pil_image.size == test_pil_image.size

    with tempfile.TemporaryDirectory() as output_temp_dir:
        png_filename: Path = Path(output_temp_dir) / "test.png"
        with png_filename.open(mode="wb") as f:
            f.write(test_png_bytes)

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_PATH, content=str(png_filename))
        )
        assert pil_image.mode == "RGB"
        assert pil_image.size == test_pil_image.size

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_PATH, content=str(png_filename)), mode=""
        )
        assert pil_image.mode == "RGB"
        assert pil_image.size == test_pil_image.size

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_PATH, content=str(png_filename)), mode="RGBA"
        )
        assert pil_image.mode == "RGBA"
        assert pil_image.size == test_pil_image.size

    with responses.RequestsMock() as m:
        m.add(
            responses.GET, "http://oumi.ai/logo.png", body=test_png_bytes, stream=True
        )

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_URL, content="http://oumi.ai/logo.png")
        )
        assert pil_image.mode == "RGB"
        assert pil_image.size == test_pil_image.size

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_URL, content="http://oumi.ai/logo.png"), mode=""
        )
        assert pil_image.mode == "RGB"
        assert pil_image.size == test_pil_image.size

        pil_image = load_pil_image_from_content_item(
            ContentItem(type=Type.IMAGE_URL, content="http://oumi.ai/logo.png"),
            mode="RGBA",
        )
        assert pil_image.mode == "RGBA"
        assert pil_image.size == test_pil_image.size


def test_remove_excessive_images_from_conversation():
    png_bytes = create_test_png_image_bytes()

    input = create_test_multimodal_text_image_conversation()
    assert len(input.messages) == 4

    output = remove_excessive_images_from_conversation(input, max_images=-1)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=100)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=3)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=2)
    assert output == Conversation(
        conversation_id="mm_convo",
        metadata={"foo": "bar_mm"},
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
            Message(role=Role.USER, content="Describe this image"),
        ],
    )

    output = remove_excessive_images_from_conversation(input, max_images=1)
    assert output == Conversation(
        conversation_id="mm_convo",
        metadata={"foo": "bar_mm"},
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
            Message(role=Role.ASSISTANT, content="Greetings!"),
            Message(role=Role.USER, content="Describe this image"),
        ],
    )

    output = remove_excessive_images_from_conversation(input, max_images=0)
    assert output == Conversation(
        conversation_id="mm_convo",
        metadata={"foo": "bar_mm"},
        messages=[
            Message(content="You are an assistant!", role=Role.SYSTEM),
            Message(
                role=Role.USER,
                content=[
                    ContentItem(content="Hello", type=Type.TEXT),
                    ContentItem(content="there", type=Type.TEXT),
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content="Greetings!",
            ),
            Message(role=Role.USER, content="Describe this image"),
        ],
    )

    input = create_test_text_only_conversation()
    assert len(input.messages) == 4
    output = remove_excessive_images_from_conversation(input, max_images=-1)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=100)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=3)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=1)
    assert output == input
    output = remove_excessive_images_from_conversation(input, max_images=0)
    assert output == input


@pytest.mark.parametrize(
    "messages,max_tokens,truncation_side,expected_messages",
    [
        (
            [
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.USER, content="Wonderful World!"),
            ],
            100,
            "right",
            None,
        ),
        (
            [
                Message(
                    role=Role.USER,
                    content=[ContentItem(type=Type.TEXT, content="Hello")],
                ),
                Message(role=Role.USER, content="Wonderful World!"),
            ],
            100,
            "right",
            None,
        ),
        (
            [
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.USER, content="Wonderful World!"),
            ],
            2,
            "right",
            [
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.USER, content="Wonder"),
            ],
        ),
        (
            [
                Message(role=Role.USER, content="Hello"),
                Message(
                    role=Role.USER,
                    content=[ContentItem(type=Type.TEXT, content="Wonderful World!")],
                ),
            ],
            2,
            "right",
            [
                Message(role=Role.USER, content="Hello"),
                Message(
                    role=Role.USER,
                    content=[ContentItem(type=Type.TEXT, content="Wonder")],
                ),
            ],
        ),
        (
            [
                Message(role=Role.USER, content="Hello"),
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/z.png"
                        ),
                        ContentItem(type=Type.TEXT, content="Wonderful World!"),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/b.png"),
                    ],
                ),
            ],
            2,
            "right",
            [
                Message(role=Role.USER, content="Hello"),
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/z.png"
                        ),
                        ContentItem(type=Type.TEXT, content="Wonder"),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/b.png"),
                    ],
                ),
            ],
        ),
        (
            [
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.USER, content="Wonderful World!"),
            ],
            2,
            "left",
            [
                Message(role=Role.USER, content=""),
                Message(role=Role.USER, content=" World!"),
            ],
        ),
        (
            [
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(type=Type.TEXT, content=""),
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/x.png"
                        ),
                        ContentItem(type=Type.TEXT, content="Hello"),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/x.png"),
                        ContentItem(type=Type.TEXT, content=""),
                    ],
                ),
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/z.png"
                        ),
                        ContentItem(type=Type.TEXT, content="Wonderful World!"),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/b.png"),
                    ],
                ),
            ],
            2,
            "left",
            [
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(type=Type.TEXT, content=""),
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/x.png"
                        ),
                        ContentItem(type=Type.TEXT, content=""),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/x.png"),
                        ContentItem(type=Type.TEXT, content=""),
                    ],
                ),
                Message(
                    role=Role.USER,
                    content=[
                        ContentItem(
                            type=Type.IMAGE_URL, content="https://oumi.ai/z.png"
                        ),
                        ContentItem(type=Type.TEXT, content=" World!"),
                        ContentItem(type=Type.IMAGE_PATH, content="/a/b.png"),
                    ],
                ),
            ],
        ),
    ],
)
def test_truncate_text_in_content_items(
    messages: list[Message],
    max_tokens: int,
    truncation_side: str,
    expected_messages: list[Message] | None,
    gpt2_tokenizer: BaseTokenizer,
):
    truncated_messages = truncate_text_in_content_items(
        messages,
        tokenizer=gpt2_tokenizer,
        max_tokens=max_tokens,
        truncation_side=truncation_side,
    )
    if expected_messages is not None:
        assert truncated_messages == expected_messages
    else:
        assert truncated_messages == messages


#
# Tool-calling helper tests
#
def test_split_assistant_content_and_tool_calls():
    first_tool_call = ToolCall.model_validate(
        {
            "id": "call_abc",
            "type": "function",
            "function": {
                "name": "get_weather",
                "arguments": '{"city":"Tokyo"}',
            },
        }
    )
    second_tool_call = ToolCall.model_validate(
        {
            "id": "call_def",
            "type": "function",
            "function": {
                "name": "get_forecast",
                "arguments": '{"city":"Tokyo"}',
            },
        }
    )
    messages = [
        Message(role=Role.USER, content="weather?"),
        Message(
            id="message_abc",
            role=Role.ASSISTANT,
            content="Let me check.",
            tool_calls=[first_tool_call, second_tool_call],
            reasoning_content="I should check both current weather and the forecast.",
        ),
        Message(role=Role.TOOL, content="22C", tool_call_id="call_abc"),
        Message(role=Role.TOOL, content="Sunny", tool_call_id="call_def"),
    ]

    result = split_assistant_content_and_tool_calls(messages)

    assert [message.role for message in result] == [
        Role.USER,
        Role.ASSISTANT,
        Role.ASSISTANT,
        Role.TOOL,
        Role.TOOL,
    ]
    assert result[1].id == "message_abc"
    assert result[1].content == "Let me check."
    assert result[1].tool_calls is None
    assert (
        result[1].reasoning_content
        == "I should check both current weather and the forecast."
    )
    assert result[2].id is None
    assert result[2].content is None
    assert result[2].tool_calls == [first_tool_call, second_tool_call]
    assert result[2].reasoning_content is None
    assert result[3].tool_call_id == "call_abc"
    assert result[4].tool_call_id == "call_def"


def test_split_assistant_content_and_tool_calls_is_idempotent():
    tool_call = ToolCall.model_validate(
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": "{}"},
        }
    )
    messages = [
        Message(role=Role.ASSISTANT, content="Let me check."),
        Message(role=Role.ASSISTANT, content=None, tool_calls=[tool_call]),
    ]

    once = split_assistant_content_and_tool_calls(messages)
    twice = split_assistant_content_and_tool_calls(once)

    assert once == messages
    assert twice == once


def test_create_list_of_message_json_dicts_forwards_tool_calls():
    """Assistant tool_calls survive into the dict; content=None preserved."""
    tool_call_dict = {
        "id": "call_abc",
        "type": "function",
        "function": {"name": "get_weather", "arguments": "{}"},
    }
    messages = [
        Message(role=Role.USER, content="weather?"),
        Message(
            role=Role.ASSISTANT,
            content=None,
            tool_calls=[ToolCall.model_validate(tool_call_dict)],
        ),
    ]

    result = create_list_of_message_json_dicts(
        messages, group_adjacent_same_role_turns=True
    )

    assert len(result) == 2
    assert result[0] == {"role": "user", "content": "weather?"}
    assert result[1]["role"] == "assistant"
    assert result[1]["content"] is None
    assert result[1]["tool_calls"] == [tool_call_dict]


def test_create_list_of_message_json_dicts_forwards_tool_call_id():
    """Tool messages carry tool_call_id linking them to the prior call."""
    messages = [
        Message(role=Role.TOOL, content="22C, sunny", tool_call_id="call_abc"),
    ]

    result = create_list_of_message_json_dicts(
        messages, group_adjacent_same_role_turns=True
    )

    assert result == [
        {"role": "tool", "content": "22C, sunny", "tool_call_id": "call_abc"}
    ]


def test_create_list_of_message_json_dicts_does_not_group_tool_messages():
    """Adjacent tool messages stay 1:1 even with grouping enabled."""
    messages = [
        Message(role=Role.TOOL, content="r1", tool_call_id="a"),
        Message(role=Role.TOOL, content="r2", tool_call_id="b"),
    ]

    result = create_list_of_message_json_dicts(
        messages, group_adjacent_same_role_turns=True
    )

    assert len(result) == 2
    assert result[0] == {"role": "tool", "content": "r1", "tool_call_id": "a"}
    assert result[1] == {"role": "tool", "content": "r2", "tool_call_id": "b"}


def test_create_list_of_message_json_dicts_no_tool_keys_when_unset():
    """Plain conversations are unchanged: no tool_calls/tool_call_id keys."""
    messages = [
        Message(role=Role.USER, content="hi"),
        Message(role=Role.ASSISTANT, content="hello"),
    ]

    result = create_list_of_message_json_dicts(
        messages, group_adjacent_same_role_turns=True
    )

    for d in result:
        assert "tool_calls" not in d
        assert "tool_call_id" not in d


# -----------------------------------------------------------------------------
# create_chat_template_inputs
# -----------------------------------------------------------------------------


def test_create_chat_template_inputs_mapping_arguments():
    """tool_arguments_format='mapping' decodes arguments to a dict."""
    conv = canonical_tool_conversation()
    messages, tools = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )
    tc = messages[FIRST_TOOL_CALL_INDEX]["tool_calls"][0]
    assert tc["function"]["arguments"] == {"city": ARGUMENT_SENTINEL}
    assert isinstance(tc["function"]["arguments"], dict)


def test_create_chat_template_inputs_string_arguments():
    """tool_arguments_format='string' keeps arguments as a JSON string."""
    conv = canonical_tool_conversation()
    messages, tools = create_chat_template_inputs(
        conv, tool_arguments_format="string", content_format="null"
    )
    tc = messages[FIRST_TOOL_CALL_INDEX]["tool_calls"][0]
    assert tc["function"]["arguments"] == f'{{"city": "{ARGUMENT_SENTINEL}"}}'
    assert isinstance(tc["function"]["arguments"], str)


def test_create_chat_template_inputs_null_content():
    """content_format='null' preserves None content on tool-call messages."""
    conv = canonical_tool_conversation()
    messages, _ = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )
    assert messages[FIRST_TOOL_CALL_INDEX]["content"] is None


def test_create_chat_template_inputs_empty_content():
    """content_format='empty' coerces None content to empty string."""
    conv = canonical_tool_conversation()
    messages, _ = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="empty"
    )
    assert messages[FIRST_TOOL_CALL_INDEX]["content"] == ""


def test_create_chat_template_inputs_returns_tools():
    """The tools list is forwarded from the conversation."""
    conv = canonical_tool_conversation()
    _, tools = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )
    assert tools is not None
    assert len(tools) == 2
    assert tools[0]["function"]["name"] == "get_weather"


def test_create_chat_template_inputs_no_tools_returns_none():
    """Conversations without tools return tools=None."""
    conv = Conversation(messages=[Message(role=Role.USER, content="hi")])
    _, tools = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )
    assert tools is None


def test_create_chat_template_inputs_bad_json_names_message_index():
    """Malformed JSON arguments raise ValueError naming the message index."""
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="hi"),
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_bad",
                        function=FunctionCall(name="fn", arguments="{bad json"),
                    )
                ],
            ),
        ],
    )
    with pytest.raises(ValueError, match="Message 1"):
        create_chat_template_inputs(
            conv, tool_arguments_format="mapping", content_format="null"
        )


# -----------------------------------------------------------------------------
# create_chat_template_inputs: restoring a defaulted `type`
# -----------------------------------------------------------------------------


def test_create_chat_template_inputs_restores_tool_call_type():
    """`exclude_unset` drops a defaulted `type`; templates read it directly.

    The canonical conversation builds its tool calls without an explicit
    `type`, which is what a conversation built in code rather than parsed from
    OpenAI-format JSON looks like.
    """
    conv = canonical_tool_conversation()
    raw = conv.to_dict()["messages"][FIRST_TOOL_CALL_INDEX]["tool_calls"][0]
    assert "type" not in raw

    messages, _ = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )

    restored = messages[FIRST_TOOL_CALL_INDEX]["tool_calls"]
    assert [call["type"] for call in restored] == ["function", "function"]


def test_create_chat_template_inputs_restores_tool_definition_type():
    """Tool definitions lose a defaulted `type` by the same mechanism."""
    conv = canonical_tool_conversation()
    assert "type" not in conv.to_dict()["tools"][0]

    _, tools = create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="null"
    )

    assert tools is not None
    assert [tool["type"] for tool in tools] == ["function", "function"]


def test_restore_default_type_leaves_an_explicit_type_alone():
    """Only a missing key is filled; an explicit value passes through."""
    entry = {"type": "custom_tool", "function": {"name": "f"}}

    _restore_default_type(entry)

    assert entry["type"] == "custom_tool"


def test_restore_default_type_ignores_entries_without_a_function():
    """A future non-function tool type must not be mislabelled as one."""
    entry: dict = {"custom": {"name": "f"}}

    _restore_default_type(entry)

    assert "type" not in entry


def test_create_chat_template_inputs_does_not_mutate_the_conversation():
    """The adapter works on `to_dict()` output, which is a fresh copy."""
    conv = canonical_tool_conversation()
    message = conv.messages[FIRST_TOOL_CALL_INDEX]

    create_chat_template_inputs(
        conv, tool_arguments_format="mapping", content_format="empty"
    )

    assert message.content is None
    assert message.tool_calls is not None
    assert message.tool_calls[0].function.arguments == (
        f'{{"city": "{ARGUMENT_SENTINEL}"}}'
    )
    assert (
        "type" not in conv.to_dict()["messages"][FIRST_TOOL_CALL_INDEX]["tool_calls"][0]
    )


#
# reasoning_content preservation through utility reconstructions
#
def test_remove_excessive_images_preserves_reasoning_content():
    """reasoning_content survives image-dropping reconstruction."""
    img = ContentItem(
        type=Type.IMAGE_BINARY,
        binary=create_png_bytes_from_image(PIL.Image.new("RGB", (2, 2))),
    )
    msg = Message(
        role=Role.ASSISTANT,
        content=[ContentItem(type=Type.TEXT, content="answer"), img],
        reasoning_content="thinking",
    )
    result = remove_excessive_images([msg], max_images=0)
    assert len(result) == 1
    assert result[0].reasoning_content == "thinking"


def test_truncate_text_in_content_items_preserves_reasoning_content():
    """reasoning_content survives text-truncation reconstruction."""
    tokenizer = build_tokenizer(ModelParams(model_name="gpt2"))
    msg = Message(
        role=Role.ASSISTANT,
        content="the quick brown fox jumps over the lazy dog",
        reasoning_content="thinking",
    )
    result = truncate_text_in_content_items([msg], tokenizer=tokenizer, max_tokens=3)
    assert len(result) == 1
    assert result[0].reasoning_content == "thinking"


#
# Other Message fields (id, tool_calls, tool_call_id) are also preserved by the
# reconstructions in remove_excessive_images / truncate_text_in_content_items.
# Previously these utilities dropped any field not explicitly threaded through;
# switching to ``model_copy(update=...)`` keeps the model schema-additive.
#
_TOOL_CALL_DICT_FOR_PRESERVATION = {
    "id": "call_xyz",
    "type": "function",
    "function": {"name": "get_weather", "arguments": "{}"},
}


def test_remove_excessive_images_preserves_id():
    """Message.id survives image-dropping reconstruction."""
    img = ContentItem(
        type=Type.IMAGE_BINARY,
        binary=create_png_bytes_from_image(PIL.Image.new("RGB", (2, 2))),
    )
    msg = Message(
        id="msg-1",
        role=Role.USER,
        content=[ContentItem(type=Type.TEXT, content="hi"), img],
    )
    [out] = remove_excessive_images([msg], max_images=0)
    assert out.id == "msg-1"


def test_truncate_text_preserves_tool_calls():
    """Assistant tool-call messages preserve tool_calls through truncation."""
    tokenizer = build_tokenizer(ModelParams(model_name="gpt2"))
    msg = Message(
        role=Role.ASSISTANT,
        content="i should call a tool to answer this question precisely",
        tool_calls=[ToolCall.model_validate(_TOOL_CALL_DICT_FOR_PRESERVATION)],
    )
    [out] = truncate_text_in_content_items([msg], tokenizer=tokenizer, max_tokens=3)
    assert out.tool_calls is not None
    assert out.tool_calls[0].id == "call_xyz"


def test_truncate_text_preserves_tool_call_id():
    """Tool response messages preserve tool_call_id through truncation."""
    tokenizer = build_tokenizer(ModelParams(model_name="gpt2"))
    msg = Message(
        role=Role.TOOL,
        content="the weather is great here today and the sky is very blue",
        tool_call_id="call_xyz",
    )
    [out] = truncate_text_in_content_items([msg], tokenizer=tokenizer, max_tokens=3)
    assert out.tool_call_id == "call_xyz"


def _tool_conversation(*, with_payload: bool) -> Conversation:
    payload = ProviderPayload(
        model="example/model-1",
        data={"thinking_blocks": [{"type": "thinking", "signature": "c2ln"}]},
    )
    tool_call = ToolCall(
        id="toolu_1", function=FunctionCall(name="get_weather", arguments="{}")
    )
    return Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="Be brief."),
            Message(role=Role.USER, content="Weather in Paris?"),
            Message(
                role=Role.ASSISTANT,
                content="Looking it up.",
                tool_calls=[tool_call],
                reasoning_content="The user wants the weather.",
                provider_payload=payload if with_payload else None,
            ),
            Message(role=Role.TOOL, tool_call_id="toolu_1", content="14 C"),
            Message(
                role=Role.ASSISTANT,
                content="It is 14 C.",
                provider_payload=payload if with_payload else None,
            ),
        ]
    )


@pytest.mark.parametrize("group_adjacent_same_role_turns", [False, True])
def test_create_list_of_message_json_dicts_ignores_provider_payload(
    group_adjacent_same_role_turns,
):
    with_payload = _tool_conversation(with_payload=True)
    without_payload = _tool_conversation(with_payload=False)

    assert create_list_of_message_json_dicts(
        with_payload.messages,
        group_adjacent_same_role_turns=group_adjacent_same_role_turns,
    ) == create_list_of_message_json_dicts(
        without_payload.messages,
        group_adjacent_same_role_turns=group_adjacent_same_role_turns,
    )


@pytest.mark.parametrize(
    "template_name",
    sorted(
        path.stem
        for path in (get_oumi_root_directory() / "datasets" / "chat_templates").glob(
            "*.jinja"
        )
    ),
)
def test_chat_templates_render_the_same_with_a_provider_payload(template_name):
    """Every bundled template renders, or fails, exactly as without the payload,
    from both forms of messages oumi hands to ``apply_chat_template``."""
    chat_template = build_chat_template(template_name)

    def render(conversation: Conversation, tool_form: bool) -> str:
        if tool_form:
            messages, tools = create_chat_template_inputs(
                conversation, tool_arguments_format="mapping", content_format="null"
            )
        else:
            messages, tools = [m.model_dump() for m in conversation.messages], None
        try:
            rendered, _ = render_jinja_template(
                conversations=[messages],
                tools=[*tools] if tools else None,
                chat_template=chat_template,
            )
        except Exception as e:
            return f"{type(e).__name__}: {e}"
        return rendered[0]

    for tool_form in (True, False):
        assert render(_tool_conversation(with_payload=True), tool_form) == render(
            _tool_conversation(with_payload=False), tool_form
        )


@pytest.mark.parametrize("image_type", [Type.IMAGE_PATH, Type.IMAGE_URL])
def test_remove_excessive_images_preserves_surviving_image_item(image_type: Type):
    """A single surviving IMAGE_PATH or IMAGE_URL must stay a ContentItem list,
    not collapse into a plain text string."""
    img1 = ContentItem(type=image_type, content="/tmp/first.png")
    img2 = ContentItem(type=image_type, content="/tmp/second.png")
    msg = Message(
        role=Role.USER,
        content=[ContentItem(type=Type.TEXT, content="hi"), img1, img2],
    )

    [out] = remove_excessive_images([msg], max_images=1)
    assert isinstance(out.content, list)
    assert out.content == [
        ContentItem(type=Type.TEXT, content="hi"),
        img1,
    ]

    # Even when the only remaining item after filtering is an image item
    # (e.g. a message starting with two images and keeping one), it must remain
    # a ContentItem list rather than turning into a primitive string.
    img_only_msg = Message(role=Role.USER, content=[img1, img2])
    [out_img_only] = remove_excessive_images([img_only_msg], max_images=1)
    assert isinstance(out_img_only.content, list)
    assert out_img_only.content == [img1]


def test_remove_excessive_images_from_conversation_preserves_tools():
    """remove_excessive_images_from_conversation must preserve conversation.tools."""
    img = ContentItem(type=Type.IMAGE_URL, content="https://oumi.ai/pic.png")
    tools = canonical_tool_conversation().tools
    conv = Conversation(
        conversation_id="mm_tools",
        messages=[
            Message(
                role=Role.USER,
                content=[ContentItem(type=Type.TEXT, content="Check this"), img],
            )
        ],
        metadata={"source": "unit"},
        tools=tools,
    )

    for max_images in (-1, 1, 0):
        out = remove_excessive_images_from_conversation(conv, max_images=max_images)
        assert out.tools == conv.tools
        assert out.conversation_id == "mm_tools"
        assert out.metadata == {"source": "unit"}
    assert remove_excessive_images_from_conversation(conv, max_images=0).messages == [
        Message(role=Role.USER, content="Check this")
    ]
