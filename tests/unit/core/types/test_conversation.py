import base64
import json
from typing import Final, cast

import pydantic
import pytest
from transformers.utils.chat_template_utils import (
    DocstringParsingException,
    get_json_schema,
)

from oumi.core.types.conversation import (
    ContentItem,
    ContentItemCounts,
    Conversation,
    FinishReason,
    Message,
    ProviderPayload,
    Role,
    Type,
)
from oumi.core.types.tool_call import FunctionCall, ToolCall, ToolDefinition
from oumi.datasets.sft.sft_jsonlines import TextSftJsonLinesDataset
from oumi.utils.image_utils import load_image_png_bytes_from_path
from oumi.utils.io_utils import save_jsonlines

_SMALL_B64_IMAGE: Final[str] = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _create_test_image_bytes() -> bytes:
    return base64.b64decode(_SMALL_B64_IMAGE)


@pytest.fixture
def test_conversation():
    role_user = Role.USER
    role_assistant = Role.ASSISTANT

    message1 = Message(role=role_user, content="Hello", id="1")
    message2 = Message(role=role_assistant, content="Hi, how can I help you?")
    message3 = Message(
        role=role_user,
        content=[
            ContentItem(type=Type.TEXT, content="I need assistance with my account."),
            ContentItem(type=Type.IMAGE_BINARY, binary=_create_test_image_bytes()),
        ],
    )

    conversation = Conversation(messages=[message1, message2, message3])
    return conversation, role_user, role_assistant, message1, message2, message3


def test_first_message_no_role(test_conversation):
    conversation, _, _, message1, _, _ = test_conversation
    assert conversation.first_message() == message1


def test_first_message_with_role(test_conversation):
    conversation, _, role_assistant, _, message2, _ = test_conversation
    assert conversation.first_message(role_assistant) == message2


def test_first_message_with_nonexistent_role(test_conversation):
    conversation, _, _, _, _, _ = test_conversation
    role_nonexistent = Role.TOOL
    assert conversation.first_message(role_nonexistent) is None


def test_last_message_no_role(test_conversation):
    conversation, _, _, _, _, message3 = test_conversation
    assert conversation.last_message() == message3


def test_last_message_with_role(test_conversation):
    conversation, role_user, _, _, _, message3 = test_conversation
    assert conversation.last_message(role_user) == message3


def test_last_message_with_nonexistent_role(test_conversation):
    conversation, _, _, _, _, _ = test_conversation
    role_nonexistent = Role.TOOL
    assert conversation.last_message(role_nonexistent) is None


def test_filter_messages_no_role(test_conversation):
    conversation, _, _, message1, message2, message3 = test_conversation
    assert conversation.filter_messages() == [message1, message2, message3]


def test_filter_messages_with_role(test_conversation):
    conversation, role_user, _, message1, _, message3 = test_conversation
    assert conversation.filter_messages(role=role_user) == [message1, message3]
    assert conversation.filter_messages(filter_fn=lambda m: m.role == role_user) == [
        message1,
        message3,
    ]


def test_filter_messages_with_filter_fn(test_conversation):
    conversation, role_user, _, message1, message2, message3 = test_conversation
    assert conversation.filter_messages(filter_fn=lambda m: m.role == role_user) == [
        message1,
        message3,
    ]
    assert conversation.filter_messages(filter_fn=lambda m: m.role != role_user) == [
        message2,
    ]


def test_filter_messages_with_role_and_filter_fn(test_conversation):
    conversation, role_user, _, message1, message2, message3 = test_conversation
    assert conversation.filter_messages(
        role=role_user, filter_fn=lambda m: m.role == role_user
    ) == [
        message1,
        message3,
    ]
    assert (
        conversation.filter_messages(
            role=role_user, filter_fn=lambda m: m.role != role_user
        )
        == []
    )


def test_filter_messages_with_nonexistent_role(test_conversation):
    conversation, _, _, _, _, _ = test_conversation
    role_nonexistent = Role.TOOL
    assert conversation.filter_messages(role=role_nonexistent) == []
    assert (
        conversation.filter_messages(role=role_nonexistent, filter_fn=lambda m: True)
        == []
    )
    assert (
        conversation.filter_messages(filter_fn=lambda m: m.role == role_nonexistent)
        == []
    )


def test_repr(test_conversation):
    conversation, _, _, message1, message2, message3 = test_conversation
    assert repr(message1) == "1 - USER: Hello"
    assert repr(message2) == "ASSISTANT: Hi, how can I help you?"
    assert repr(message3) == "USER: I need assistance with my account. | <IMAGE_BINARY>"
    assert repr(conversation) == (
        "1 - USER: Hello\n"
        "ASSISTANT: Hi, how can I help you?\n"
        "USER: I need assistance with my account. | <IMAGE_BINARY>"
    )


def test_conversation_to_dict_legacy():
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ],
        metadata={"test": "metadata"},
    )
    conv_dict = conv.to_dict()

    assert isinstance(conv_dict, dict)
    assert "messages" in conv_dict
    assert len(conv_dict["messages"]) == 2
    assert conv_dict["metadata"] == {"test": "metadata"}
    assert conv_dict["messages"][0]["role"] == "user"
    assert conv_dict["messages"][0]["content"] == "Hello"
    assert conv_dict["messages"][1]["role"] == "assistant"
    assert conv_dict["messages"][1]["content"] == "Hi there!"


def test_conversation_to_dict_compound_text_content():
    conv = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[ContentItem(type=Type.TEXT, content="Hello")],
            ),
            Message(
                role=Role.ASSISTANT,
                content=[ContentItem(type=Type.TEXT, content="Hi there!")],
            ),
        ],
        metadata={"test": "metadata"},
    )
    conv_dict = conv.to_dict()

    assert isinstance(conv_dict, dict)
    assert "messages" in conv_dict
    assert len(conv_dict["messages"]) == 2
    assert conv_dict["metadata"] == {"test": "metadata"}
    assert conv_dict["messages"][0]["role"] == "user"
    assert conv_dict["messages"][0]["content"] == [{"content": "Hello", "type": "text"}]
    assert conv_dict["messages"][1]["role"] == "assistant"
    assert conv_dict["messages"][1]["content"] == [
        {"content": "Hi there!", "type": "text"}
    ]


def test_conversation_to_dict_compound_mixed_content():
    png_bytes = _create_test_image_bytes()
    conv = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes),
                    ContentItem(type=Type.TEXT, content="Hello"),
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content=[
                    ContentItem(type=Type.TEXT, content="Hi there!"),
                    ContentItem(
                        type=Type.IMAGE_URL,
                        content="/tmp/foo.png",
                        binary=png_bytes,
                    ),
                ],
            ),
        ],
        metadata={"test": "metadata"},
    )
    conv_dict = conv.to_dict()

    assert isinstance(conv_dict, dict)
    assert "messages" in conv_dict
    assert len(conv_dict["messages"]) == 2
    assert conv_dict["metadata"] == {"test": "metadata"}
    assert conv_dict["messages"][0]["role"] == "user"
    assert conv_dict["messages"][0]["content"] == [
        {
            "binary": _SMALL_B64_IMAGE,
            "type": "image_binary",
        },
        {"content": "Hello", "type": "text"},
    ]
    assert conv_dict["messages"][1]["role"] == "assistant"
    assert conv_dict["messages"][1]["content"] == [
        {"content": "Hi there!", "type": "text"},
        {
            "binary": _SMALL_B64_IMAGE,
            "content": "/tmp/foo.png",
            "type": "image_url",
        },
    ]


def test_conversation_from_dict_legacy():
    conv_dict = {
        "messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        "metadata": {"test": "metadata"},
    }
    conv = Conversation.from_dict(conv_dict)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert conv.messages[0].content == "Hello"
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_conversation_from_dict_with_unknown_fields():
    conv_dict = {
        "messages": [
            {"role": "user", "content": "Hello", "foo_unknown": "bar"},
            {"role": "assistant", "content": "Hi there!", "type": "text"},
        ],
        "metadata": {"test": "metadata"},
    }
    conv = Conversation.from_dict(conv_dict)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert conv.messages[0].content == "Hello"
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_conversation_from_dict_compound_mixed_content():
    png_bytes = _create_test_image_bytes()
    conv_dict = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "binary": _SMALL_B64_IMAGE,
                        "type": "image_binary",
                    },
                    {"content": "Hello", "type": "text"},
                ],
            },
            {"role": "assistant", "content": "Hi there!"},
        ],
        "metadata": {"test": "metadata"},
    }
    conv = Conversation.from_dict(conv_dict)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert isinstance(conv.messages[0].content, list)
    assert conv.messages[0].content == [
        ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes),
        ContentItem(type=Type.TEXT, content="Hello"),
    ]
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_conversation_to_json_legacy():
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ],
        metadata={"test": "metadata"},
    )
    json_str = conv.to_json()

    assert isinstance(json_str, str)
    assert '"role":"user"' in json_str
    assert '"content":"Hello"' in json_str
    assert '"role":"assistant"' in json_str
    assert '"content":"Hi there!"' in json_str
    assert '"test":"metadata"' in json_str


def test_conversation_to_json_keeps_null_content_on_tool_calls():
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="What is the weather?"),
            Message(
                role=Role.ASSISTANT,
                content=None,
                tool_calls=[
                    ToolCall(
                        id="call_1",
                        function=FunctionCall(name="get_weather", arguments="{}"),
                    )
                ],
            ),
        ],
    )

    json_str = conv.to_json()

    assert '"content":null' in json_str
    assert Conversation.from_json(json_str) == conv


def test_conversation_to_json_keeps_non_ascii_unescaped():
    """Escaping non-ASCII would change the bytes every cached hash was built on."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="cafe\u0301 \u2615 \U0001f600")]
    )

    json_str = conv.to_json()

    assert "cafe\u0301 \u2615 \U0001f600" in json_str
    assert "\\u" not in json_str
    assert Conversation.from_json(json_str) == conv


def test_conversation_to_json_mixed_content():
    png_bytes = _create_test_image_bytes()
    conv = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes),
                    ContentItem(type=Type.TEXT, content="Hello"),
                ],
            ),
            Message(
                role=Role.ASSISTANT,
                content=[
                    ContentItem(type=Type.TEXT, content="Hi there!"),
                    ContentItem(
                        type=Type.IMAGE_URL,
                        content="/tmp/foo.png",
                        binary=png_bytes,
                    ),
                ],
            ),
        ],
        metadata={"test": "_MY_METADATA_"},
    )
    json_str = conv.to_json()

    assert isinstance(json_str, str)
    assert '"role":"user"' in json_str, json_str
    assert '"type":"image_binary"' in json_str
    assert ('"binary":"' + _SMALL_B64_IMAGE + '"') in json_str, json_str
    assert json_str.count('"binary":"' + _SMALL_B64_IMAGE + '"') == 2, json_str
    assert '"content":"Hello"' in json_str, json_str
    assert '"type":"text"' in json_str
    assert json_str.count('"type":"text"') == 2, json_str
    assert '"role":"assistant"' in json_str
    assert '"type":"image_url"' in json_str
    assert '"content":"Hi there!"' in json_str
    assert '"test":"_MY_METADATA_"' in json_str


def test_conversation_from_json_legacy():
    json_str = '{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi there!"}], "metadata": {"test": "metadata"}}'  # noqa: E501
    conv = Conversation.from_json(json_str)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert conv.messages[0].content == "Hello"
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_conversation_from_json_with_unknown_fields():
    json_str = '{"messages": [{"role": "user", "content": "Hello", "foo_unknown": "Z"}, {"role": "assistant", "content": "Hi there!"}], "metadata": {"test": "metadata"}}'  # noqa: E501
    conv = Conversation.from_json(json_str)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert conv.messages[0].content == "Hello"
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_conversation_from_json_compound_simple():
    json_str = '{"messages": [{"role": "user", "content": [{"type": "text", "content": "Hello"}]}, {"role": "assistant", "content": "Hi there!"}], "metadata": {"test": "metadata"}}'  # noqa: E501
    conv = Conversation.from_json(json_str)

    assert isinstance(conv, Conversation)
    assert len(conv.messages) == 2
    assert conv.metadata == {"test": "metadata"}
    assert conv.messages[0].role == Role.USER
    assert isinstance(conv.messages[0].content, list)
    assert conv.messages[0].content == [ContentItem(type=Type.TEXT, content="Hello")]
    assert conv.messages[1].role == Role.ASSISTANT
    assert conv.messages[1].content == "Hi there!"


def test_roundtrip_dict_legacy(root_testdata_dir):
    original = Conversation(
        messages=[
            Message(id="001", role=Role.SYSTEM, content="Behave!"),
            Message(id="", role=Role.ASSISTANT, content="Hi there!"),
            Message(
                role=Role.TOOL,
                content="lalala",
            ),
            Message(
                id="xyz",
                role=Role.USER,
                content="oumi_logo_dark",
            ),
        ],
        metadata={"test": "metadata"},
    )
    conv_dict = original.to_dict()
    reconstructed = Conversation.from_dict(conv_dict)

    assert original == reconstructed


def test_roundtrip_dict_compound_mixed_content(root_testdata_dir):
    png_logo_bytes = load_image_png_bytes_from_path(
        root_testdata_dir / "images" / "oumi_logo_dark.png"
    )
    png_small_image_bytes = _create_test_image_bytes()

    original = Conversation(
        messages=[
            Message(id="001", role=Role.SYSTEM, content="Behave!"),
            Message(id="", role=Role.ASSISTANT, content="Hi there!"),
            Message(
                id="z072",
                role=Role.USER,
                content=[
                    ContentItem(binary=png_logo_bytes, type=Type.IMAGE_BINARY),
                    ContentItem(binary=png_small_image_bytes, type=Type.IMAGE_BINARY),
                    ContentItem(
                        content="https://www.oumi.ai/logo.png",
                        type=Type.IMAGE_URL,
                    ),
                ],
            ),
            Message(
                id="_xyz",
                role=Role.TOOL,
                content=[
                    ContentItem(
                        content=str(
                            root_testdata_dir / "images" / "oumi_logo_dark.png"
                        ),
                        binary=png_logo_bytes,
                        type=Type.IMAGE_PATH,
                    ),
                    ContentItem(
                        content="http://oumi.ai/bzz.png",
                        binary=png_small_image_bytes,
                        type=Type.IMAGE_URL,
                    ),
                    ContentItem(content="<@>", type=Type.TEXT),
                ],
            ),
        ],
        metadata={"a": "b", "b": "c"},
    )
    conv_dict = original.to_dict()
    reconstructed = Conversation.from_dict(conv_dict)

    assert original == reconstructed


def test_roundtrip_json_legacy(root_testdata_dir):
    original = Conversation(
        messages=[
            Message(id="001", role=Role.SYSTEM, content="Behave!"),
            Message(id="", role=Role.ASSISTANT, content="Hi there!"),
            Message(
                role=Role.USER,
                content="",
            ),
            Message(
                id="xyz",
                role=Role.TOOL,
                content="oumi_logo_dark",
            ),
        ],
        metadata={"test": "metadata"},
    )
    json_str = original.to_json()
    reconstructed = Conversation.from_json(json_str)

    assert original == reconstructed


def test_roundtrip_json_compound_mixed_content(root_testdata_dir):
    png_logo_bytes = load_image_png_bytes_from_path(
        root_testdata_dir / "images" / "oumi_logo_light.png"
    )
    png_small_image_bytes = _create_test_image_bytes()

    original = Conversation(
        messages=[
            Message(id="001", role=Role.SYSTEM, content="Behave!"),
            Message(id="", role=Role.ASSISTANT, content="Hi there!"),
            Message(
                id="z072",
                role=Role.USER,
                content=[
                    ContentItem(binary=png_logo_bytes, type=Type.IMAGE_BINARY),
                    ContentItem(binary=png_small_image_bytes, type=Type.IMAGE_BINARY),
                    ContentItem(
                        content="https://www.oumi.ai/logo.png",
                        type=Type.IMAGE_URL,
                    ),
                ],
            ),
            Message(
                id="_xyz",
                role=Role.TOOL,
                content=[
                    ContentItem(
                        content=str(
                            root_testdata_dir / "images" / "oumi_logo_dark.png"
                        ),
                        binary=png_logo_bytes,
                        type=Type.IMAGE_PATH,
                    ),
                    ContentItem(
                        content="http://oumi.ai/bzz.png",
                        binary=png_small_image_bytes,
                        type=Type.IMAGE_URL,
                    ),
                    ContentItem(content="<@>", type=Type.TEXT),
                ],
            ),
        ],
        metadata={"a": "b", "b": "c"},
    )
    json_str = original.to_json()
    reconstructed = Conversation.from_json(json_str)

    assert original == reconstructed


def test_from_dict_with_invalid_field():
    with pytest.raises(ValueError, match="Field required"):
        Conversation.from_dict({"invalid": "data"})


def test_from_json_with_invalid_field():
    with pytest.raises(ValueError, match="Invalid JSON"):
        Conversation.from_json('{"invalid": json')


def test_from_dict_with_invalid_base64():
    with pytest.raises(ValueError, match="Invalid base64-encoded string"):
        Conversation.from_dict(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "binary": "INVALID_BASE64!",
                                "type": "image_binary",
                            }
                        ],
                    },
                ],
                "metadata": {"test": "metadatazzz"},
            }
        )


def test_empty_content_list():
    message = Message(role=Role.ASSISTANT, content=[])
    assert isinstance(message.content, list)
    assert len(message.content) == 0


def test_empty_content_string():
    message = Message(role=Role.USER, content="")
    assert isinstance(message.content, str)
    assert len(message.content) == 0


def test_incorrect_message_content_item_type():
    with pytest.raises(ValueError, match="Input should be a valid string"):
        ContentItem(
            type=Type.TEXT,
            content=cast(str, 12345.7),  # Hacky way to pass a number as content.
        )
    with pytest.raises(ValueError, match="Either content or binary must be provided"):
        ContentItem(
            type=Type.TEXT,
        )
    with pytest.raises(ValueError, match="No image bytes in message content item"):
        ContentItem(type=Type.IMAGE_BINARY, binary=b"")
    with pytest.raises(ValueError, match="Content not provided"):
        ContentItem(type=Type.IMAGE_URL, binary=b"")
    with pytest.raises(ValueError, match="Content not provided"):
        ContentItem(type=Type.IMAGE_PATH, binary=b"")
    with pytest.raises(ValueError, match="Binary can only be provided for images"):
        ContentItem(type=Type.TEXT, binary=b"")


@pytest.mark.parametrize(
    "role",
    [Role.USER, Role.ASSISTANT, Role.TOOL, Role.SYSTEM],
)
def test_content_item_methods_mixed_items(role: Role):
    text_item1 = ContentItem(type=Type.TEXT, content="aaa")
    image_item1 = ContentItem(type=Type.IMAGE_BINARY, binary=_create_test_image_bytes())
    text_item2 = ContentItem(type=Type.TEXT, content=" B B ")
    image_item2 = ContentItem(
        type=Type.IMAGE_PATH,
        content="/tmp/test/dummy.jpeg",
        binary=_create_test_image_bytes(),
    )
    text_item3 = ContentItem(type=Type.TEXT, content="CC")

    message = Message(
        role=role,
        content=[
            text_item1,
            image_item1,
            text_item2,
            image_item2,
            text_item3,
        ],
    )

    assert message.contains_text()
    assert not message.contains_single_text_content_item_only()
    assert not message.contains_text_content_items_only()

    assert message.contains_images()
    assert not message.contains_single_image_content_item_only()
    assert not message.contains_image_content_items_only()

    assert message.compute_flattened_text_content() == "aaa  B B  CC"
    assert message.compute_flattened_text_content("||") == "aaa|| B B ||CC"

    assert message.content_items == [
        text_item1,
        image_item1,
        text_item2,
        image_item2,
        text_item3,
    ]
    assert message.image_content_items == [image_item1, image_item2]
    assert message.text_content_items == [text_item1, text_item2, text_item3]

    assert message.count_content_items() == ContentItemCounts(
        total_items=5, image_items=2, text_items=3
    )


@pytest.mark.parametrize(
    "image_type",
    [Type.IMAGE_BINARY, Type.IMAGE_PATH, Type.IMAGE_URL],
)
def test_content_item_methods_single_image(image_type):
    test_image_item = ContentItem(
        type=image_type,
        content=(None if image_type == Type.IMAGE_BINARY else "foo"),
        binary=(
            _create_test_image_bytes() if image_type == Type.IMAGE_BINARY else None
        ),
    )
    message = Message(
        role=Role.ASSISTANT,
        content=[test_image_item],
    )

    assert not message.contains_text()
    assert not message.contains_single_text_content_item_only()
    assert not message.contains_text_content_items_only()

    assert message.contains_images()
    assert message.contains_single_image_content_item_only()
    assert message.contains_image_content_items_only()

    assert message.compute_flattened_text_content() == ""
    assert message.compute_flattened_text_content("Z") == ""

    assert message.content_items == [
        test_image_item,
    ]
    assert message.image_content_items == [test_image_item]
    assert message.text_content_items == []

    assert message.count_content_items() == ContentItemCounts(
        total_items=1, image_items=1, text_items=0
    )


def test_content_item_methods_triple_image():
    test_image_item1 = ContentItem(
        type=Type.IMAGE_BINARY,
        binary=(_create_test_image_bytes()),
    )
    test_image_item2 = ContentItem(
        type=Type.IMAGE_URL,
        content="http://oumi.ai/a.png",
    )
    test_image_item3 = ContentItem(
        type=Type.IMAGE_PATH,
        content="/tmp/oumi.ai/b.gif",
    )
    message = Message(
        role=Role.ASSISTANT,
        content=[test_image_item1, test_image_item2, test_image_item3],
    )

    assert not message.contains_text()
    assert not message.contains_single_text_content_item_only()
    assert not message.contains_text_content_items_only()

    assert message.contains_images()
    assert not message.contains_single_image_content_item_only()
    assert message.contains_image_content_items_only()

    assert message.compute_flattened_text_content() == ""
    assert message.compute_flattened_text_content("Z") == ""

    assert message.content_items == [
        test_image_item1,
        test_image_item2,
        test_image_item3,
    ]
    assert message.image_content_items == [
        test_image_item1,
        test_image_item2,
        test_image_item3,
    ]
    assert message.text_content_items == []

    assert message.count_content_items() == ContentItemCounts(
        total_items=3, image_items=3, text_items=0
    )


def test_content_item_methods_legacy_text():
    test_text_item = ContentItem(type=Type.TEXT, content="bzzz")
    message = Message(
        role=Role.USER,
        content=(test_text_item.content or ""),
    )

    assert message.contains_text()
    assert message.contains_single_text_content_item_only()
    assert message.contains_text_content_items_only()

    assert not message.contains_images()
    assert not message.contains_single_image_content_item_only()
    assert not message.contains_image_content_items_only()

    assert message.compute_flattened_text_content() == "bzzz"
    assert message.compute_flattened_text_content("X") == "bzzz"

    assert message.content_items == [
        test_text_item,
    ]
    assert message.image_content_items == []
    assert message.text_content_items == [test_text_item]

    assert message.count_content_items() == ContentItemCounts(
        total_items=1, image_items=0, text_items=1
    )


def test_content_item_methods_double_text():
    test_text_item = ContentItem(type=Type.TEXT, content="bzzz")
    message = Message(
        role=Role.USER,
        content=[test_text_item, test_text_item],
    )

    assert message.contains_text()
    assert not message.contains_single_text_content_item_only()
    assert message.contains_text_content_items_only()

    assert not message.contains_images()
    assert not message.contains_single_image_content_item_only()
    assert not message.contains_image_content_items_only()

    assert message.compute_flattened_text_content() == "bzzz bzzz"
    assert message.compute_flattened_text_content("^") == "bzzz^bzzz"

    assert message.content_items == [
        test_text_item,
        test_text_item,
    ]
    assert message.image_content_items == []
    assert message.text_content_items == [test_text_item, test_text_item]

    assert message.count_content_items() == ContentItemCounts(
        total_items=2, image_items=0, text_items=2
    )


def test_role_str_repr():
    assert str(Role.ASSISTANT) == "assistant"
    assert "assistant" in repr(Role.ASSISTANT)
    assert str(Role.USER) == "user"
    assert "user" in repr(Role.USER)
    assert str(Role.TOOL) == "tool"
    assert "tool" in repr(Role.TOOL)


def test_type_str_repr():
    assert str(Type.TEXT) == "text"
    assert "text" in repr(Type.TEXT)
    assert str(Type.IMAGE_BINARY) == "image_binary"
    assert "image_binary" in repr(Type.IMAGE_BINARY)
    assert str(Type.IMAGE_URL) == "image_url"
    assert "image_url" in repr(Type.IMAGE_URL)
    assert str(Type.IMAGE_PATH) == "image_path"
    assert "image_path" in repr(Type.IMAGE_PATH)


def test_frozen_message_content_item():
    test_item = ContentItem(type=Type.TEXT, content="init")
    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        test_item.content = "foo"
    assert test_item.content == "init"

    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        test_item.type = Type.IMAGE_BINARY
    assert test_item.type == Type.TEXT


def test_frozen_message():
    test_item = ContentItem(type=Type.TEXT, content="bzzz")
    message = Message(
        id="007",
        role=Role.ASSISTANT,
        content=[test_item, test_item],
    )

    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        message.id = "001"
    assert message.id == "007"

    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        message.role = Role.TOOL
    assert message.role == Role.ASSISTANT

    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        message.content = "Hey"
    assert isinstance(message.content, list)
    assert len(message.content) == 2

    # Pydantic "frozen" only ensures that `message.content` can't be re-assigned
    # but it doesn't enforce the field object itself is immutable.
    message.content.append(test_item)
    assert isinstance(message.content, list)
    assert len(message.content) == 3


def test_conversation_metadata_independence():
    conv1 = Conversation(messages=[Message(role=Role.USER, content="hi")])
    conv2 = Conversation(messages=[Message(role=Role.USER, content="hello")])

    conv1.metadata["foo"] = "bar"

    assert conv2.metadata == {}
    assert conv1.metadata == {"foo": "bar"}


def test_finish_reason_enum_values():
    """Test FinishReason enum has expected values."""
    assert FinishReason.STOP.value == "stop"
    assert FinishReason.LENGTH.value == "length"
    assert FinishReason.TOOL_CALLS.value == "tool_calls"
    assert FinishReason.CONTENT_FILTER.value == "content_filter"
    assert FinishReason.ERROR.value == "error"
    assert FinishReason.UNKNOWN.value == "unknown"


def test_finish_reason_str_representation():
    """Test FinishReason __str__ returns value."""
    assert str(FinishReason.STOP) == "stop"
    assert str(FinishReason.LENGTH) == "length"
    assert str(FinishReason.TOOL_CALLS) == "tool_calls"
    assert str(FinishReason.CONTENT_FILTER) == "content_filter"
    assert str(FinishReason.ERROR) == "error"
    assert str(FinishReason.UNKNOWN) == "unknown"


def test_finish_reason_is_str_subclass():
    """Test FinishReason is a str subclass for serialization compatibility."""
    assert isinstance(FinishReason.STOP, str)
    assert isinstance(FinishReason.LENGTH, str)


def test_conversation_with_finish_reason_metadata():
    """Test that finish_reason can be stored in conversation metadata."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="Hello")],
        metadata={"finish_reason": FinishReason.STOP.value},
    )
    assert conv.metadata["finish_reason"] == "stop"

    # Test serialization roundtrip
    conv_dict = conv.to_dict()
    reconstructed = Conversation.from_dict(conv_dict)
    assert reconstructed.metadata["finish_reason"] == "stop"


def test_finish_reason_from_string():
    """Test creating FinishReason from string values."""
    assert FinishReason("stop") == FinishReason.STOP
    assert FinishReason("length") == FinishReason.LENGTH
    assert FinishReason("tool_calls") == FinishReason.TOOL_CALLS
    assert FinishReason("content_filter") == FinishReason.CONTENT_FILTER
    assert FinishReason("error") == FinishReason.ERROR
    assert FinishReason("unknown") == FinishReason.UNKNOWN


# Tests for HuggingFace transformers v5 compatibility
# In v5, apply_chat_template requires dict messages with .get() access


def test_message_to_dict_hf_compatible_simple():
    """Verify Message.model_dump() produces HF-compatible dict format."""
    msg = Message(role=Role.USER, content="Hello")
    msg_dict = msg.model_dump(mode="json", exclude_none=True)

    # HF expects these exact keys with .get() access
    assert "role" in msg_dict
    assert "content" in msg_dict
    assert msg_dict.get("role") == "user"
    assert msg_dict.get("content") == "Hello"


def test_message_to_dict_hf_compatible_all_roles():
    """Verify all Role types produce HF-compatible dict format."""
    for role in [Role.USER, Role.ASSISTANT, Role.SYSTEM, Role.TOOL]:
        msg = Message(role=role, content="test")
        msg_dict = msg.model_dump(mode="json", exclude_none=True)
        assert msg_dict.get("role") == role.value
        assert msg_dict.get("content") == "test"


def test_message_to_dict_hf_compatible_multimodal():
    """Verify multimodal Message converts to HF-compatible format."""
    msg = Message(
        role=Role.USER,
        content=[
            ContentItem(type=Type.TEXT, content="Describe this image"),
            ContentItem(type=Type.IMAGE_URL, content="http://example.com/img.jpg"),
        ],
    )

    msg_dict = msg.model_dump(mode="json", exclude_none=True)

    # Verify structure matches HF expectations
    assert msg_dict.get("role") == "user"
    assert isinstance(msg_dict.get("content"), list)
    assert len(msg_dict["content"]) == 2
    assert msg_dict["content"][0].get("type") == "text"
    assert msg_dict["content"][1].get("type") == "image_url"


def test_conversation_messages_to_dict_list_hf_compatible():
    """Verify conversation messages can be converted to HF-compatible format."""
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content="Hello!"),
            Message(role=Role.USER, content="How are you?"),
        ]
    )

    # This is how code should convert for HF v5
    msg_dicts = conv.to_dict()["messages"]

    assert len(msg_dicts) == 3
    assert all(isinstance(m, dict) for m in msg_dicts)
    assert msg_dicts[0].get("role") == "user"
    assert msg_dicts[0].get("content") == "Hi"
    assert msg_dicts[1].get("role") == "assistant"
    assert msg_dicts[1].get("content") == "Hello!"
    assert msg_dicts[2].get("role") == "user"
    assert msg_dicts[2].get("content") == "How are you?"


# -----------------------------------------------------------------------------
# Tool definitions + structured tool_calls (OpenAI format)
# -----------------------------------------------------------------------------


_TOOL_DEF_GET_WEATHER_DICT = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

_TOOL_CALL_DICT = {
    "id": "call_abc",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
}

# Typed fixtures for direct constructor calls. The dict variants stay
# around to test the legacy-input / model_validate path.
_TOOL_DEF_GET_WEATHER = ToolDefinition.model_validate(_TOOL_DEF_GET_WEATHER_DICT)
_TOOL_CALL = ToolCall.model_validate(_TOOL_CALL_DICT)


def test_message_with_tool_calls_allows_none_content():
    """Assistant tool-call messages may have content=None (OpenAI format)."""
    msg = Message(role=Role.ASSISTANT, content=None, tool_calls=[_TOOL_CALL])
    assert msg.content is None
    assert msg.tool_calls is not None
    assert len(msg.tool_calls) == 1
    assert msg.tool_calls[0].id == "call_abc"
    assert msg.tool_calls[0].function.name == "get_weather"


def test_message_tool_message_has_tool_call_id():
    """Tool response messages carry a tool_call_id linking to the prior call."""
    msg = Message(role=Role.TOOL, content='{"temp": 65}', tool_call_id="call_abc")
    assert msg.role == Role.TOOL
    assert msg.content == '{"temp": 65}'
    assert msg.tool_call_id == "call_abc"


def test_message_rejects_none_content_without_tool_calls():
    """A message must have at least one of content or tool_calls."""
    with pytest.raises(ValueError, match="at least one of `content`"):
        Message(role=Role.ASSISTANT)


def test_message_allows_content_with_tool_calls():
    """Assistant messages can have both content and tool_calls (pre-text + call)."""
    msg = Message(
        role=Role.ASSISTANT,
        content="Let me check that for you.",
        tool_calls=[_TOOL_CALL],
    )
    assert msg.content == "Let me check that for you."
    assert msg.tool_calls is not None
    assert msg.tool_calls[0].function.name == "get_weather"


def test_conversation_accepts_top_level_tools():
    """Conversation.tools stores the OpenAI-format tool definitions."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="Hi")],
        tools=[_TOOL_DEF_GET_WEATHER],
    )
    assert conv.tools is not None
    assert len(conv.tools) == 1
    assert conv.tools[0].function.name == "get_weather"


def test_conversation_to_dict_includes_tools():
    """to_dict() emits `tools` as a top-level key so TRL picks it up."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="Hi")],
        tools=[_TOOL_DEF_GET_WEATHER],
    )
    data = conv.to_dict()
    assert "tools" in data
    # to_dict() emits dict wire format regardless of typed-class storage.
    assert data["tools"] == [_TOOL_DEF_GET_WEATHER_DICT]


def test_conversation_to_dict_omits_tools_when_absent():
    """Backward compat: non-tool conversations don't grow a `tools` key."""
    conv = Conversation(messages=[Message(role=Role.USER, content="Hi")])
    data = conv.to_dict()
    assert "tools" not in data


def test_conversation_to_dict_preserves_null_content_on_tool_call_message():
    """Tool-call assistant messages keep `content: null` (OpenAI wire format)."""
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="Weather in SF?"),
            Message(role=Role.ASSISTANT, content=None, tool_calls=[_TOOL_CALL]),
            Message(role=Role.TOOL, content='{"temp": 65}', tool_call_id="call_abc"),
            Message(role=Role.ASSISTANT, content="It's 65 in SF."),
        ],
        tools=[_TOOL_DEF_GET_WEATHER],
    )
    data = conv.to_dict()
    msgs = data["messages"]
    # Tool-call message keeps `content` key with None value.
    assert "content" in msgs[1]
    assert msgs[1]["content"] is None
    assert msgs[1]["tool_calls"] == [_TOOL_CALL_DICT]
    # Tool response keeps tool_call_id.
    assert msgs[2]["tool_call_id"] == "call_abc"
    # Regular messages unaffected.
    assert msgs[0]["content"] == "Weather in SF?"
    assert msgs[3]["content"] == "It's 65 in SF."


def test_conversation_to_dict_plain_messages_have_no_extra_null_keys():
    """Backward compat: plain messages don't gain null tool_calls/tool_call_id."""
    conv = Conversation(
        messages=[
            Message(role=Role.USER, content="Hi"),
            Message(role=Role.ASSISTANT, content="Hello!"),
        ]
    )
    data = conv.to_dict()
    for msg in data["messages"]:
        assert "tool_calls" not in msg
        assert "tool_call_id" not in msg
        assert msg["content"] is not None


def test_conversation_roundtrip_openai_tool_format():
    """Dict → Conversation → dict preserves all tool-calling fields."""
    raw = {
        "messages": [
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_TOOL_CALL_DICT],
            },
            {
                "role": "tool",
                "content": '{"temp": 65}',
                "tool_call_id": "call_abc",
            },
            {"role": "assistant", "content": "It's 65 in SF."},
        ],
        "tools": [_TOOL_DEF_GET_WEATHER_DICT],
    }
    conv = Conversation.model_validate(raw)
    assert conv.tools is not None
    assert conv.tools[0].function.name == "get_weather"
    assert conv.messages[1].tool_calls is not None
    assert conv.messages[1].tool_calls[0].id == "call_abc"
    assert conv.messages[1].content is None
    assert conv.messages[2].tool_call_id == "call_abc"

    # to_dict() output is the dict wire format; compare directly.
    out = conv.to_dict()
    assert out["tools"] == raw["tools"]
    assert out["messages"][1]["content"] is None
    assert out["messages"][1]["tool_calls"] == [_TOOL_CALL_DICT]
    assert out["messages"][2]["tool_call_id"] == "call_abc"


# -----------------------------------------------------------------------------
# Callable tool definitions (auto-converted to OpenAI schema dicts)
# -----------------------------------------------------------------------------


def _typed_get_weather(city: str) -> str:
    """Get the current weather for a city.

    Args:
        city: The city to fetch weather for.

    Returns:
        A short weather description.
    """
    return f"Sunny in {city}"


def test_conversation_tools_accepts_callable_and_coerces_to_openai_dict():
    """A callable tool input is converted to a ToolDefinition at validation."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="Weather?")],
        tools=[_typed_get_weather],  # type: ignore[list-item]
    )
    assert conv.tools is not None
    assert len(conv.tools) == 1
    assert isinstance(conv.tools[0], ToolDefinition)
    # The dumped form matches what get_json_schema produces.
    assert conv.tools[0].model_dump(mode="json", exclude_none=True) == get_json_schema(
        _typed_get_weather
    )


def test_conversation_tools_accepts_mixed_dicts_and_callables():
    """Mixed input of dict + callable both end up as ToolDefinition instances."""
    conv = Conversation.model_validate(
        {
            "messages": [{"role": "user", "content": "Hi"}],
            # Mix dict input with a callable; the validator handles both.
            "tools": [_TOOL_DEF_GET_WEATHER_DICT, _typed_get_weather],
        }
    )
    assert conv.tools is not None
    assert all(isinstance(tool, ToolDefinition) for tool in conv.tools)
    assert conv.tools[0].function.name == "get_weather"
    assert conv.tools[1].model_dump(mode="json", exclude_none=True) == get_json_schema(
        _typed_get_weather
    )


def test_conversation_tools_callable_without_docstring_raises_clear_error():
    """get_json_schema requires a docstring; missing one raises a clear error.

    Transformers' ``DocstringParsingException`` propagates through the
    validator unchanged so the user sees the original informative message.
    """

    def no_docstring_func(x: int) -> int:
        return x

    with pytest.raises(DocstringParsingException, match="docstring"):
        Conversation(
            messages=[Message(role=Role.USER, content="Hi")],
            tools=[no_docstring_func],  # type: ignore[list-item]
        )


def test_conversation_tools_rejects_non_dict_non_callable():
    """Items that are neither dict nor callable are rejected with a clear message."""
    with pytest.raises(pydantic.ValidationError, match="dict.*callable"):
        Conversation(
            messages=[Message(role=Role.USER, content="Hi")],
            tools=[123],  # type: ignore[list-item]
        )


def test_conversation_tools_callable_round_trips_via_to_dict():
    """Construct with callable, dump to dict, reload — the typed form is stable."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="Hi")],
        tools=[_typed_get_weather],  # type: ignore[list-item]
    )
    dumped = conv.to_dict()
    restored = Conversation.from_dict(dumped)
    # Both are list[ToolDefinition]; Pydantic's frozen-model __eq__ compares
    # field values, so the typed objects compare equal across the round-trip.
    assert restored.tools == conv.tools
    assert all(isinstance(tool, ToolDefinition) for tool in restored.tools or [])


# -----------------------------------------------------------------------------
# Typed-class validation wins (the reason for the typed amendment)
# -----------------------------------------------------------------------------


def test_message_tool_call_missing_id_raises_at_construction():
    """Pydantic catches a missing required field on ToolCall at construction."""
    with pytest.raises(pydantic.ValidationError, match="id"):
        Message.model_validate(
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        # missing "id"
                        "type": "function",
                        "function": {"name": "x", "arguments": "{}"},
                    }
                ],
            }
        )


def test_tool_definition_missing_function_name_raises_at_construction():
    """Pydantic catches a missing function.name on ToolDefinition at construction."""
    with pytest.raises(pydantic.ValidationError, match="name"):
        Conversation.model_validate(
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [{"type": "function", "function": {}}],
            }
        )


def test_message_rejects_empty_tool_calls_with_none_content():
    """Empty tool_calls list with no content is rejected with a sharper error."""
    with pytest.raises(ValueError, match="non-empty"):
        Message(role=Role.ASSISTANT, content=None, tool_calls=[])


def test_to_dict_byte_identical_to_dict_input_for_tool_round_trip():
    """Round-trip dict → Conversation → to_dict produces identical bytes.

    Locks in the wire-format compatibility property the typed-class
    amendment is meant to preserve: anything you load from JSONL dumps
    back the same way, regardless of the typed storage shape.
    """
    raw = {
        "messages": [
            {"role": "user", "content": "Weather in SF?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [_TOOL_CALL_DICT],
            },
            {
                "role": "tool",
                "content": '{"temp": 65}',
                "tool_call_id": "call_abc",
            },
        ],
        "tools": [_TOOL_DEF_GET_WEATHER_DICT],
    }
    assert Conversation.model_validate(raw).to_dict() == raw


def test_typed_field_access_on_conversation_tools():
    """The typed-class win: attribute access works without dict subscripts."""
    conv = Conversation(
        messages=[Message(role=Role.USER, content="x")],
        tools=[_TOOL_DEF_GET_WEATHER],
    )
    assert conv.tools is not None
    assert conv.tools[0].function.name == "get_weather"
    assert conv.tools[0].function.parameters is not None
    assert conv.tools[0].function.parameters.required == ["city"]


def test_typed_field_access_on_message_tool_calls():
    """The typed-class win: attribute access on tool_calls works the same way."""
    msg = Message(role=Role.ASSISTANT, content=None, tool_calls=[_TOOL_CALL])
    assert msg.tool_calls is not None
    assert msg.tool_calls[0].id == "call_abc"
    assert msg.tool_calls[0].function.name == "get_weather"
    assert msg.tool_calls[0].function.arguments == '{"city": "SF"}'


def test_function_call_dict_arguments_coerced_to_json_string():
    """Dict arguments are serialized to a JSON string on input."""
    fc = FunctionCall(name="fn", arguments={"key": "value"})  # type: ignore[arg-type]
    assert fc.arguments == '{"key": "value"}'
    assert isinstance(fc.arguments, str)


def test_function_call_list_arguments_coerced_to_json_string():
    """List arguments are serialized to a JSON string on input."""
    fc = FunctionCall(name="fn", arguments=[1, 2, 3])  # type: ignore[arg-type]
    assert fc.arguments == "[1, 2, 3]"


def test_function_call_string_arguments_pass_through():
    """String arguments pass through the validator unchanged."""
    fc = FunctionCall(name="fn", arguments='{"key": "value"}')
    assert fc.arguments == '{"key": "value"}'


def test_function_call_rejects_unsupported_arguments_type():
    """Non-str/dict/list arguments raise ValueError."""
    with pytest.raises(ValueError, match="must be a str, dict, or list"):
        FunctionCall(name="fn", arguments=42)  # type: ignore[arg-type]


def test_function_call_get_arguments_dict_returns_mapping():
    """get_arguments_dict() decodes the JSON string to a dict."""
    fc = FunctionCall(name="fn", arguments='{"city": "SF"}')
    assert fc.get_arguments_dict() == {"city": "SF"}


def test_function_call_get_arguments_dict_empty_returns_empty_dict():
    """get_arguments_dict() returns {} for empty string arguments."""
    fc = FunctionCall(name="fn", arguments="")
    assert fc.get_arguments_dict() == {}


def test_function_call_get_arguments_dict_invalid_json_raises():
    """get_arguments_dict() raises ValueError naming the function on bad JSON."""
    fc = FunctionCall(name="broken_fn", arguments="{bad json")
    with pytest.raises(ValueError, match="broken_fn"):
        fc.get_arguments_dict()


def test_function_call_get_arguments_dict_non_object_raises():
    """get_arguments_dict() raises ValueError if JSON is valid but not an object."""
    fc = FunctionCall(name="fn", arguments="[1, 2]")
    with pytest.raises(ValueError, match="JSON object"):
        fc.get_arguments_dict()


# -----------------------------------------------------------------------------
# reasoning_content (Fireworks/Together separate-field format)
# -----------------------------------------------------------------------------


def test_message_reasoning_content_field():
    """reasoning_content is preserved alongside content."""
    msg = Message(role=Role.ASSISTANT, content="answer", reasoning_content="thought")
    assert msg.reasoning_content == "thought"
    assert msg.content == "answer"


def test_message_reasoning_content_defaults_to_none():
    """reasoning_content defaults to None when unset."""
    msg = Message(role=Role.ASSISTANT, content="answer")
    assert msg.reasoning_content is None


def test_message_reasoning_content_round_trips_through_dict():
    """reasoning_content survives a model_dump / re-construct cycle."""
    msg = Message(role=Role.ASSISTANT, content="answer", reasoning_content="thought")
    restored = Message(**msg.model_dump(mode="json", exclude_none=True))
    assert restored.reasoning_content == "thought"


def test_message_with_only_reasoning_content_is_invalid():
    """Validator still requires content or tool_calls; reasoning alone isn't enough."""
    with pytest.raises(ValueError, match="at least one of `content`"):
        Message(role=Role.ASSISTANT, reasoning_content="thought")


def test_conversation_to_dict_excludes_none_reasoning_content():
    """to_dict() omits reasoning_content when None (exclude_none semantics)."""
    conv = Conversation(messages=[Message(role=Role.USER, content="hi")])
    d = conv.to_dict()
    assert "reasoning_content" not in d["messages"][0]


def test_conversation_to_dict_includes_set_reasoning_content():
    """to_dict() includes reasoning_content when present."""
    conv = Conversation(
        messages=[
            Message(
                role=Role.ASSISTANT,
                content="answer",
                reasoning_content="thought",
            )
        ]
    )
    d = conv.to_dict()
    assert d["messages"][0]["reasoning_content"] == "thought"


def test_message_get_dict_accessor():
    """Message.get() emulates the dict accessor used by chat templates."""
    message = Message(role=Role.USER, content="hello")
    assert message.get("content") == "hello"
    assert message.get("role") == Role.USER
    assert message.get("tool_calls") is None
    assert message.get("reasoning_content") is None
    assert message.get("nonexistent_key") is None
    assert message.get("nonexistent_key", "default") == "default"
    # Keys that collide with method/attribute names return the default, not the
    # bound method — get exposes declared fields only.
    assert message.get("get") is None
    assert message.get("model_dump", "x") == "x"


def test_message_helpers_tool_only_none_and_empty_list():
    """Content helpers handle tool-only (content=None) and empty list messages."""
    tool_only = Message(role=Role.ASSISTANT, content=None, tool_calls=[_TOOL_CALL])
    assert tool_only.count_content_items() == ContentItemCounts(
        total_items=0, text_items=0, image_items=0
    )
    assert not tool_only.contains_text()
    assert not tool_only.contains_images()
    assert not tool_only.contains_text_content_items_only()
    assert not tool_only.contains_image_content_items_only()
    assert not tool_only.contains_single_text_content_item_only()
    assert not tool_only.contains_single_image_content_item_only()
    assert tool_only.content_items == []
    assert tool_only.text_content_items == []
    assert tool_only.image_content_items == []
    assert tool_only.compute_flattened_text_content() == ""
    assert repr(tool_only) == "ASSISTANT: "

    empty_list = Message(role=Role.USER, content=[])
    assert empty_list.count_content_items() == ContentItemCounts(
        total_items=0, text_items=0, image_items=0
    )
    assert not empty_list.contains_text()
    assert not empty_list.contains_images()
    assert not empty_list.contains_text_content_items_only()
    assert not empty_list.contains_image_content_items_only()
    assert not empty_list.contains_single_text_content_item_only()
    assert not empty_list.contains_single_image_content_item_only()
    assert empty_list.content_items == []
    assert empty_list.compute_flattened_text_content() == ""
    assert repr(empty_list) == "USER: "


def test_first_and_last_message_empty_conversation():
    """first_message and last_message return None on an empty conversation."""
    conv = Conversation(messages=[])
    assert conv.first_message() is None
    assert conv.last_message() is None
    assert conv.first_message(Role.USER) is None
    assert conv.last_message(Role.ASSISTANT) is None


def test_message_get_supports_gemma4_chat_template_pattern():
    """Regression for OPE-1861: Gemma 4's chat template reads message fields via
    ``.get()``, so Message must support that access pattern."""
    message = Message(
        role=Role.ASSISTANT,
        content="answer",
        reasoning_content="because",
    )
    # `reasoning` is not a field; the template falls through to `reasoning_content`.
    assert (message.get("reasoning") or message.get("reasoning_content")) == "because"
    # The template guards optional sections on these keys.
    assert message.get("tool_calls") is None
    assert message.get("tool_responses") is None


# Nulls, unsorted keys, nested lists, non-ASCII text and several kinds of number
# must all come back unchanged.
_PAYLOAD_DATA: Final = {
    "zeta": [{"signature": "c2ln", "text": None}, [1, 2.5, None, True]],
    "alpha": "\u00e9\u2028",
    "empty": {},
}


def _assistant_with_payload() -> Message:
    return Message(
        role=Role.ASSISTANT,
        tool_calls=[_TOOL_CALL],
        provider_payload=ProviderPayload(model="example/model-1", data=_PAYLOAD_DATA),
    )


def test_message_provider_payload_defaults_to_none():
    assert Message(role=Role.ASSISTANT, content="Hi").provider_payload is None


def test_message_provider_payload_unset_leaves_serialization_unchanged(
    test_conversation,
):
    conversation = test_conversation[0]
    # A tool-call conversation as serialized before the field existed.
    serialized = (
        '{"messages":[{"content":"Hi","role":"user"},'
        '{"role":"assistant","tool_calls":[{"id":"call_1","type":"function",'
        '"function":{"name":"f","arguments":"{}"}}],"content":null},'
        '{"content":"ok","role":"tool","tool_call_id":"call_1"}],"metadata":{}}'
    )

    assert Conversation.from_json(serialized).to_json() == serialized
    for conv in (conversation, Conversation.from_json(serialized)):
        assert all(m.provider_payload is None for m in conv.messages)
        assert "provider_payload" not in conv.to_json()
        assert Conversation.from_dict(conv.to_dict()) == conv


def test_message_provider_payload_round_trips_unchanged():
    conversation = Conversation(
        messages=[Message(role=Role.USER, content="Hi"), _assistant_with_payload()]
    )
    serialized = conversation.to_json()

    assert Conversation.from_dict(conversation.to_dict()) == conversation
    assert Conversation.from_json(serialized) == conversation
    assert Conversation.from_json(serialized).to_json() == serialized
    data_json = json.dumps(_PAYLOAD_DATA, separators=(",", ":"), ensure_ascii=False)
    assert f'"data":{data_json}}}' in serialized


def test_message_provider_payload_round_trips_through_a_jsonl_dataset(tmp_path):
    conversation = Conversation(
        messages=[Message(role=Role.USER, content="Hi"), _assistant_with_payload()]
    )
    path = tmp_path / "conversations.jsonl"
    save_jsonlines(path, [conversation.to_dict()])

    dataset = TextSftJsonLinesDataset(dataset_path=path)

    assert dataset.conversation(0) == conversation
    assert dataset.conversation(0).to_json() == conversation.to_json()


def test_provider_payload_ignores_an_unknown_key_on_load():
    stored = {"format": "litellm", "model": "m", "data": {"a": 1}}

    payload = ProviderPayload.model_validate(stored)

    assert payload == ProviderPayload(model="m", data={"a": 1})
    assert "format" not in payload.model_dump()


def test_provider_payload_is_frozen():
    payload = ProviderPayload(model="m", data={})

    with pytest.raises(pydantic.ValidationError, match="Instance is frozen"):
        payload.data = {"a": 1}  # type: ignore[misc]
