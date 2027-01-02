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

import base64
from typing import Any, Literal

import PIL.Image

from oumi.core.tokenizers.base_tokenizer import BaseTokenizer
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    Role,
    Type,
)
from oumi.core.types.tool_call import FunctionCall
from oumi.utils.image_utils import (
    DEFAULT_IMAGE_MODE,
    load_image_png_bytes_from_path,
    load_image_png_bytes_from_url,
    load_pil_image_from_bytes,
    load_pil_image_from_path,
    load_pil_image_from_url,
)
from oumi.utils.str_utils import truncate_text_pieces_to_max_tokens_limit


def load_image_bytes_to_content_item(
    item: ContentItem, mode: str = DEFAULT_IMAGE_MODE
) -> ContentItem:
    """Ensures that message content item contains inline image bytes if it's an image.

    Loads image content if image type is `IMAGE_URL` or `IMAGE_PATH`.
    Otherwise returns the input content item w/o any changes.

    Args:
        item: An input message content item.
        mode: The requested image mode e.g., "RGB", "HSV", "RGBA",
            "P" (8-bit pixels, using a color palette).
            For details, see https://pillow.readthedocs.io/en/stable/handbook/concepts.html#modes

    Returns:
        A content item guaranteed to be `IMAGE_BINARY` if an input content item
        was any of image types (`IMAGE_URL`, `IMAGE_PATH`, `IMAGE_BINARY`).
    """
    if item.type in (Type.IMAGE_PATH, Type.IMAGE_URL):
        if item.type == Type.IMAGE_PATH:
            if item.content is None:
                raise ValueError("Image path is None")
            png_bytes = load_image_png_bytes_from_path(item.content, mode=mode)
        else:
            assert item.type == Type.IMAGE_URL
            if item.content is None:
                raise ValueError("Image URL is None")
            png_bytes = load_image_png_bytes_from_url(item.content, mode=mode)

        return ContentItem(type=Type.IMAGE_BINARY, binary=png_bytes)

    return item


def load_pil_image_from_content_item(
    image_item: ContentItem, mode: str = DEFAULT_IMAGE_MODE
) -> PIL.Image.Image:
    """Loads a PIL image from a message content item.

    Args:
        image_item: A content item representing an image.
        mode: The requested image mode e.g., "RGB", "HSV", "RGBA",
            "P" (8-bit pixels, using a color palette).
            For details, see https://pillow.readthedocs.io/en/stable/handbook/concepts.html#modes

    Returns:
        Image.Image: A PIL image.
    """
    if image_item.type == Type.IMAGE_PATH:
        if image_item.content is None:
            raise ValueError("Image path is None")
        image_bin = load_pil_image_from_path(image_item.content, mode=mode)
    elif image_item.type == Type.IMAGE_URL:
        if image_item.content is None:
            raise ValueError("Image URL is None")
        image_bin = load_pil_image_from_url(image_item.content, mode=mode)
    elif image_item.type == Type.IMAGE_BINARY:
        if image_item.binary is None:
            raise ValueError("Image binary is None")
        image_bin = load_pil_image_from_bytes(image_item.binary, mode=mode)
    else:
        raise ValueError(
            f"Unsupported content item type: {image_item.type}. Not an image!"
        )

    return image_bin


def base64encode_content_item_image_bytes(
    item: ContentItem, *, add_mime_prefix: bool = True
) -> str:
    """Creates base-64 encoded image bytes as ASCII string value.

    Args:
        item: An input message content item of image type
            (one of `IMAGE_BINARY`, `IMAGE_PATH, `IMAGE_URL`)
            with the pre-populated `binary` field.
        add_mime_prefix: Whether to add MIME prefix `data:image/png;base64,`

    Returns:
        String containing base64 encoded image bytes `<BASE64_VALUE>`.
        If `add_mime_prefix` is True, then the following format is used:
        `data:image/png;base64,<BASE64_VALUE>`.
    """
    if not item.is_image():
        raise ValueError(f"Message type is not an image: {item.type}")
    elif not item.binary:
        raise ValueError(f"No image bytes in message: {item.type}")

    base64_str = base64.b64encode(item.binary).decode(encoding="utf8")
    return ("data:image/png;base64," + base64_str) if add_mime_prefix else base64_str


_JSON_DICT_KEY_TYPE: str = "type"
_JSON_DICT_KEY_TEXT: str = "text"
_JSON_DICT_KEY_IMAGE_URL: str = "image_url"
_JSON_DICT_KEY_URL: str = "url"
_TEXT_TYPE_VALUE: str = Type.TEXT.value
_IMAGE_URL_TYPE_VALUE: str = Type.IMAGE_URL.value
_IMAGE_TYPES: frozenset[Type] = frozenset(
    (Type.IMAGE_BINARY, Type.IMAGE_URL, Type.IMAGE_PATH)
)


def convert_message_content_item_to_json_dict(
    item: ContentItem,
) -> dict[str, Any]:
    """Returns the content for a message content item.

    Args:
        item: The message content item to get the content for.

    Returns:
        Dict[str, Any]: The content for the message.
    """
    item_type = item.type
    if item_type == Type.TEXT:
        return {
            _JSON_DICT_KEY_TYPE: _TEXT_TYPE_VALUE,
            _JSON_DICT_KEY_TEXT: (item.content or ""),
        }
    if item_type not in _IMAGE_TYPES:
        raise ValueError(f"Unsupported message type: {item_type}")

    binary = item.binary
    if not binary and item_type != Type.IMAGE_URL:
        item = load_image_bytes_to_content_item(item)
        binary = item.binary

    if binary:
        b64_image = "data:image/png;base64," + base64.b64encode(binary).decode("ascii")
        return {
            _JSON_DICT_KEY_TYPE: _IMAGE_URL_TYPE_VALUE,
            _JSON_DICT_KEY_IMAGE_URL: {_JSON_DICT_KEY_URL: b64_image},
        }

    assert item_type == Type.IMAGE_URL, (
        f"Unexpected message type: {item_type}. Must be a code bug."
    )
    return {
        _JSON_DICT_KEY_TYPE: _IMAGE_URL_TYPE_VALUE,
        _JSON_DICT_KEY_IMAGE_URL: {_JSON_DICT_KEY_URL: item.content or ""},
    }


def convert_content_items_to_json_list(
    content_items: list[ContentItem],
) -> list[dict[str, Any]]:
    """Converts content items to a list of JSON dicts.

    Args:
        content_items: A list of content items.

    Returns:
        list[Dict[str, Any]]: The list of all content items encoded as JSON dicts.
    """
    return [convert_message_content_item_to_json_dict(item) for item in content_items]


def convert_message_to_json_content_list(
    message: Message,
) -> list[dict[str, Any]]:
    """Returns the message content as a list of its content items encoded as JSON dicts.

    Args:
        message: The message to get the content for.

    Returns:
        list[Dict[str, Any]]: The content for the message for all content items.
    """
    content = message.content
    if isinstance(content, str):
        return [{_JSON_DICT_KEY_TYPE: _TEXT_TYPE_VALUE, _JSON_DICT_KEY_TEXT: content}]
    if isinstance(content, list):
        return convert_content_items_to_json_list(content)
    return []


def convert_message_to_json_content(
    message: Message,
) -> str | list[dict[str, Any]]:
    """Returns the message content.

    Args:
        message: The message to get the content for.

    Returns:
        The content for the message returned either as a single string,
        or as a list of content items.
    """
    content = message.content
    if isinstance(content, str):
        return content
    if content is None:
        return ""

    assert isinstance(content, list)
    return convert_content_items_to_json_list(content)


def _has_tool_metadata(message: Message) -> bool:
    """Whether a message carries tool-calling fields that need 1:1 dict mapping."""
    return message.tool_calls is not None or message.tool_call_id is not None


def split_assistant_content_and_tool_calls(messages: list[Message]) -> list[Message]:
    """Splits assistant narration from tool calls while preserving their order.

    Some chat templates render tool calls before the text when both are stored on
    one assistant message. Splitting the message preserves the original chronology:
    assistant narration, assistant tool call, then tool response.

    The transformation is idempotent: messages that contain only narration or only
    tool calls are returned unchanged. Callers must opt in only for chat templates
    that support adjacent assistant messages.

    Args:
        messages: The messages to normalize.

    Returns:
        A message list with fused assistant narration and tool calls split apart.
    """
    result: list[Message] = []
    for message in messages:
        if (
            message.role == Role.ASSISTANT
            and message.tool_calls
            and isinstance(message.content, str)
            # Do not create a narration turn for empty or whitespace-only content.
            and message.content.strip()
        ):
            # Append the narration first and retain its message-level metadata.
            result.append(
                message.model_copy(
                    update={
                        "tool_calls": None,
                        "tool_call_id": None,
                    }
                )
            )
            # Append only the tool calls next. Constructing a fresh message avoids
            # duplicating narration-only fields such as id and reasoning_content.
            result.append(
                Message(
                    role=Role.ASSISTANT,
                    content=None,
                    tool_calls=message.tool_calls,
                )
            )
        else:
            result.append(message)
    return result


def create_list_of_message_json_dicts(
    messages: list[Message],
    *,
    group_adjacent_same_role_turns: bool,
) -> list[dict[str, Any]]:
    """Returns a list of JSON dictionaries representing messages.

    Loads image bytes and encodes them as base64. Forwards ``tool_calls`` and
    ``tool_call_id`` when set on the source message so tool-aware chat
    templates can render multi-turn tool use; non-tool-aware templates
    ignore the extra keys. Messages carrying tool metadata are never grouped
    with adjacent same-role messages, so per-turn tool fields stay aligned.

    Args:
        messages: The input messages.
        group_adjacent_same_role_turns: Whether to pack adjacent messages
            from the same role into a single element in output list. Messages
            with ``tool_calls`` or ``tool_call_id`` set are excluded from
            grouping regardless of this flag.

    Returns:
        list[Dict[str, Any]]: The list of messages encoded as nested JSON dicts.
    """
    num_messages = len(messages)
    result = []
    idx = 0
    while idx < num_messages:
        end_idx = idx + 1
        if group_adjacent_same_role_turns and not _has_tool_metadata(messages[idx]):
            while (
                end_idx < num_messages
                and messages[idx].role == messages[end_idx].role
                and not _has_tool_metadata(messages[end_idx])
            ):
                end_idx += 1

        item: dict[str, Any] = {
            "role": messages[idx].role.value,
        }
        group_size = end_idx - idx
        if group_size == 1:
            msg = messages[idx]
            content = msg.content
            if isinstance(content, str):
                # Common case: text-only message; emit a primitive string directly.
                item["content"] = content
            elif content is None:
                # Assistant message that only carries tool_calls; wire format
                # uses null content here.
                item["content"] = None
            elif len(content) == 1 and content[0].type == Type.TEXT:
                item["content"] = content[0].content or ""
            else:
                item["content"] = convert_content_items_to_json_list(content)
            if msg.tool_calls is not None:
                # Convert structured tool calls into plain JSON-serializable dicts.
                # `exclude_none` keeps the wire format minimal and matches the
                # user's original input shape.
                item["tool_calls"] = [
                    tc.model_dump(mode="json", exclude_none=True)
                    for tc in msg.tool_calls
                ]
            if msg.tool_call_id is not None:
                item["tool_call_id"] = msg.tool_call_id
        else:
            # Multi-message group: pack content items into a single list.
            content_list = []
            for j in range(idx, end_idx):
                msg_j = messages[j]
                content_j = msg_j.content
                if isinstance(content_j, str):
                    content_list.append(
                        {
                            _JSON_DICT_KEY_TYPE: _TEXT_TYPE_VALUE,
                            _JSON_DICT_KEY_TEXT: content_j,
                        }
                    )
                elif isinstance(content_j, list):
                    content_list.extend(convert_content_items_to_json_list(content_j))
            item["content"] = content_list

        idx = end_idx
        result.append(item)

    return result


def create_chat_template_inputs(
    conversation: Conversation,
    *,
    tool_arguments_format: Literal["mapping", "string"],
    content_format: Literal["null", "empty"],
) -> tuple[list[dict], list[dict] | None]:
    """Returns ``(messages, tools)`` shaped for ``tokenizer.apply_chat_template``.

    Adapts the Oumi ``Conversation`` wire format to the form HuggingFace chat
    templates expect. This is one-directional — nothing parses rendered text
    back into a ``Conversation``.

    Args:
        conversation: The source conversation.
        tool_arguments_format: How ``function.arguments`` should appear in the output.
            ``"mapping"`` decodes JSON strings to dicts (required by most
            templates); ``"string"`` leaves them as JSON strings.
        content_format: How ``content`` on assistant messages that carry
            only tool_calls should appear. ``"null"`` keeps ``None``;
            ``"empty"`` coerces to ``""``.
    """
    data = conversation.to_dict()
    messages = data["messages"]

    for msg_idx, msg_dict in enumerate(messages):
        tool_calls = msg_dict.get("tool_calls")
        if not tool_calls:
            continue

        for tool_call in tool_calls:
            _restore_default_type(tool_call)
            if tool_arguments_format != "mapping":
                continue
            function = tool_call["function"]
            try:
                function["arguments"] = FunctionCall.model_validate(
                    function
                ).get_arguments_dict()
            except ValueError as e:
                raise ValueError(f"Message {msg_idx}: {e}") from e

        if content_format == "empty" and msg_dict.get("content") is None:
            msg_dict["content"] = ""

    tools = data.get("tools")
    for tool in tools or []:
        _restore_default_type(tool)

    return messages, tools


def _restore_default_type(entry: dict) -> None:
    """Re-adds ``type: "function"`` when it was left at its default.

    ``Conversation.to_dict()`` dumps with ``exclude_unset=True``, so a
    ``ToolCall`` or ``ToolDefinition`` built in code -- rather than parsed from
    OpenAI-format JSON, which always spells ``type`` out -- loses the key
    entirely. Templates read it directly: DeepSeek-V3 renders ``tool['type']``
    and raises ``UndefinedError`` without it, so a programmatically built tool
    conversation cannot be rendered for that model at all.

    Only entries that actually carry a ``function`` get the key, and only when
    it is missing, so an explicit value passes through and an entry of some
    future non-function tool type is not mislabelled as one.

    Scoped to this adapter rather than fixed in ``to_dict()``: that output also
    feeds the inference engines, JSONL serialization, synthesis and analysis,
    and rendering is the only place the missing key breaks anything.
    """
    if "function" in entry:
        entry.setdefault("type", "function")


def remove_excessive_images(
    messages: list[Message], *, max_images: int
) -> list[Message]:
    """Returns a list of messages with excessive images dropped.

    Args:
        messages: The input messages.
        max_images: The maximum number of images to keep.
            If the limit is exceeded, the first N images are retained, and
            the rest is discarded. If negative, all images are kept.
            If 0, all images are dropped.

    Returns:
        list[Message]: The list of messages with excessive images discarded.
    """
    if max_images < 0:
        return messages

    total_images = 0
    result: list[Message] = []
    image_types = _IMAGE_TYPES
    for message in messages:
        content = message.content
        if not isinstance(content, list):
            result.append(message)
            continue

        remaining_budget = max_images - total_images
        if remaining_budget <= 0:
            has_image = False
            for item in content:
                if item.type in image_types:
                    has_image = True
                    break
            if not has_image:
                result.append(message)
                continue
            images_to_keep = 0
            total_images += 1
        else:
            num_images = 0
            for item in content:
                if item.type in image_types:
                    num_images += 1
                    if total_images + num_images > max_images:
                        break
            if num_images == 0:
                result.append(message)
                continue
            images_to_keep = min(num_images, remaining_budget)
            total_images += num_images
            if images_to_keep == num_images:
                result.append(message)
                continue

        filtered_items: list[ContentItem] = []
        for item in content:
            if item.type in image_types:
                if images_to_keep <= 0:
                    continue
                images_to_keep -= 1
            filtered_items.append(item)
        if (
            len(filtered_items) == 1
            and filtered_items[0].type == Type.TEXT
            and isinstance(filtered_items[0].content, str)
        ):
            new_content: str | list[ContentItem] = filtered_items[0].content
        else:
            new_content = filtered_items
        result.append(message.model_copy(update={"content": new_content}))

    return result


def remove_excessive_images_from_conversation(
    conversation: Conversation, *, max_images: int
) -> Conversation:
    """Returns a conversation with excessive images dropped.

    Args:
        conversation: The input conversation.
        max_images: The maximum number of images to keep.
            If the limit is exceeded, the first N images are retained, and
            the rest is discarded. If negative, all images are kept.
            If 0, all images are dropped.

    Returns:
        Conversation: The conversation with excessive images discarded.
    """
    if max_images >= 0:
        filtered_messages = remove_excessive_images(
            conversation.messages, max_images=max_images
        )
    else:
        filtered_messages = conversation.messages
    return conversation.model_copy(update={"messages": filtered_messages})


def truncate_text_in_content_items(
    messages: list[Message],
    tokenizer: BaseTokenizer,
    *,
    max_tokens: int,
    truncation_side: str = "right",
) -> list[Message]:
    """Truncates text contents in Messages to `max_length` total tokens.

    Note that we have to truncate plain texts *before* we apply chat template
    as the final processed prompt is generally unsafe to truncate at arbitrary
    offset: it may break invariants (e.g., prompt contains `N` images tokens)
    leading to runtime errors in processor.

    Args:
        messages: A list of messages.
        tokenizer: The tokenizer used for encoding the data.
        max_tokens: Maximum number of tokens to keep in all text pieces combined.
        truncation_side: The side to truncate the tokens ("right" or "left").

    Returns:
        A list of messages with potentially truncated text prompts.
        The returned list contains the same messages as the input list,
        except that the text content items may be truncated.
    """
    if max_tokens <= 0:
        raise ValueError("`max_tokens` must be a positive integer")
    elif truncation_side not in ("left", "right"):
        raise ValueError(
            f"Invalid truncation_side: '{truncation_side}'. Expected 'left' or 'right'."
        )

    result = list(messages)  # shallow copy

    text_pieces: list[str] = []
    for message in result:
        content = message.content
        if isinstance(content, str):
            text_pieces.append(content)
        elif isinstance(content, list):
            for item in content:
                if item.type == Type.TEXT:
                    text_pieces.append(item.content or "")

    if not text_pieces:
        return result

    truncated_texts = truncate_text_pieces_to_max_tokens_limit(
        text_pieces,
        tokenizer=tokenizer,
        max_tokens=max_tokens,
        truncation_side=truncation_side,
    )
    assert len(text_pieces) == len(truncated_texts)

    idx = 0
    for msg_idx, message in enumerate(result):
        content = message.content
        if isinstance(content, str):
            new_text = truncated_texts[idx]
            idx += 1
            if new_text != content:
                result[msg_idx] = message.model_copy(update={"content": new_text})
        elif isinstance(content, list):
            has_text = False
            message_truncated = False
            scan_idx = idx
            for item in content:
                if item.type == Type.TEXT:
                    has_text = True
                    if truncated_texts[scan_idx] != (item.content or ""):
                        message_truncated = True
                    scan_idx += 1

            if not has_text:
                continue

            if not message_truncated:
                idx = scan_idx
                continue

            items: list[ContentItem] = []
            for item in content:
                if item.type == Type.TEXT:
                    items.append(
                        ContentItem(
                            content=truncated_texts[idx],
                            type=item.type,
                        )
                    )
                    idx += 1
                else:
                    items.append(item)

            new_content: str | list[ContentItem] = items
            result[msg_idx] = message.model_copy(update={"content": new_content})

    return result
