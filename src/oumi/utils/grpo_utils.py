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

import json
import os
from typing import Any

import datasets as hf_datasets

from oumi.core.types.conversation import Conversation, Role
from oumi.utils.logging import logger


def get_metadata_ground_truth(metadata: dict[str, Any]) -> str:
    """Returns a conversation's reference answer, `metadata["ground_truth"]`, as text.

    Values other than strings are JSON-encoded, so that all rows of a dataset share
    one column type. A missing or null value gives an empty string.
    """
    ground_truth = metadata.get("ground_truth")
    if ground_truth is None:
        return ""
    if isinstance(ground_truth, str):
        return ground_truth
    return json.dumps(ground_truth, ensure_ascii=False)


def extract_prompt_images_completion_from_single_turn_conversation(
    example: dict,
) -> tuple[str, list, str]:
    """Finds prompt, completion, and optional images in a single-turn conversation.

    Args:
        example: A dictionary containing the conversation JSON.

    Returns:
        A tuple containing the prompt, images, and completion.
        The list of images is empty for text-only conversations.
    """
    if "conversation_json" not in example:
        raise ValueError(
            f"Example doesn't contain 'conversation_json' key. "
            f"Available keys: {example.keys()}"
        )

    conversation_json = example["conversation_json"]
    conversation = Conversation.from_json(conversation_json)

    user_messages = conversation.filter_messages(role=Role.USER)
    if len(user_messages) != 1:
        raise ValueError(f"Expected 1 user message, but got {len(user_messages)}.")

    assistant_messages = conversation.filter_messages(role=Role.ASSISTANT)
    if len(assistant_messages) != 1:
        raise ValueError(
            f"Expected 1 assistant message, but got {len(assistant_messages)}."
        )

    user_message = user_messages[0]
    assistant_message = assistant_messages[0]
    user_text_items = user_message.text_content_items
    assistant_text_items = assistant_message.text_content_items
    images = [{"bytes": item.binary} for item in user_message.image_content_items]
    prompt: str = (user_text_items[-1].content or "") if user_text_items else ""
    if not prompt.strip() and not images:
        raise ValueError("Conversation prompt must not be empty.")
    answer: str = (
        (assistant_text_items[-1].content or "") if assistant_text_items else ""
    )
    if not answer.strip():
        raise ValueError("Conversation completion must not be empty.")

    return (prompt, images, answer)


def extract_prompt_images_completion_from_conversation(
    example: dict,
    *,
    allow_prompt_only: bool = False,
) -> tuple[list[dict], list, str]:
    """Splits a (possibly multi-turn) conversation into prompt, images, completion.

    By default, the final message must be an assistant message; its text becomes
    the completion, and all preceding messages form the prompt.
    When ``allow_prompt_only`` is true, a conversation without a final assistant
    message is returned entirely as the prompt with an empty completion.

    Args:
        example: A dictionary containing the conversation JSON.
        allow_prompt_only: Whether to accept a conversation with no reference
            assistant response.

    Returns:
        A tuple ``(prompt_messages, images, completion)``: the prompt as a list of
        chat-format message dicts, the images (empty for text-only conversations),
        and the completion text.

    Raises:
        ValueError: If ``conversation_json`` is missing, the conversation has an
            invalid message sequence, or the prompt or required completion is empty.
    """
    if "conversation_json" not in example:
        raise ValueError(
            f"Example doesn't contain 'conversation_json' key. "
            f"Available keys: {example.keys()}"
        )

    conversation = Conversation.from_json(example["conversation_json"])
    messages = conversation.messages

    has_completion = bool(messages and messages[-1].role == Role.ASSISTANT)
    if not messages or (has_completion and len(messages) < 2):
        raise ValueError(
            f"Conversation must have at least 2 messages (a prompt and a "
            f"final assistant message), but got {len(messages)}."
        )
    if not has_completion and not allow_prompt_only:
        raise ValueError(
            f"The final message of a conversation must be an assistant message "
            f"(used as the completion), but got role '{messages[-1].role}'."
        )

    prompt_source_messages = messages[:-1] if has_completion else messages
    if prompt_source_messages[0].role == Role.ASSISTANT:
        raise ValueError("Conversation prompt cannot start with an assistant message.")

    prompt_has_content = any(
        message.compute_flattened_text_content().strip() or message.image_content_items
        for message in prompt_source_messages
    )
    if not prompt_has_content:
        raise ValueError("Conversation prompt must not be empty.")

    completion = messages[-1].compute_flattened_text_content() if has_completion else ""
    if has_completion and not completion.strip():
        raise ValueError("Conversation completion must not be empty.")

    prompt_messages: list[dict] = []
    images: list = []
    for message in prompt_source_messages:
        content = message.compute_flattened_text_content()
        prompt_messages.append({"role": message.role.value, "content": content})
        images.extend({"bytes": item.binary} for item in message.image_content_items)

    return (prompt_messages, images, completion)


def try_prepare_trl_grpo_example(
    example: dict,
) -> dict:
    """Prepares an example for GRPO_TRL processing.

    This function checks if the input example is one of known special cases
    e.g., SFT example, and transforms it into a GRPO compatible format.
    Otherwise, it returns the original example.

    Args:
        example (dict): The input example.

    Returns:
        GRPO compatible example, or an original example.
    """
    if "conversation_json" in example:
        prompt, images, answer = (
            extract_prompt_images_completion_from_single_turn_conversation(example)
        )
        if len(images) > 0:
            raise ValueError(
                f"Image content is not supported in GRPO_TRL yet. "
                f"Found {len(images)} image(s) in an example."
            )
        return {
            "prompt": prompt,
            "completion": answer,
        }

    return example


def try_prepare_trl_grpo_dataset(
    dataset: hf_datasets.Dataset | hf_datasets.IterableDataset,
) -> hf_datasets.Dataset | hf_datasets.IterableDataset:
    """Prepares a dataset for GRPO_TRL processing."""
    column_names = dataset.column_names
    if column_names and ("conversation_json" not in column_names):
        return dataset
    if isinstance(dataset, hf_datasets.Dataset):
        # Limit the max number of sub-processes to 8 to avoid overloading the system
        # with too many processes.
        # TODO: Make this configurable.
        num_proc = min(8, os.cpu_count() or 1)
        dataset = dataset.map(
            function=try_prepare_trl_grpo_example,
            with_indices=False,
            num_proc=num_proc,
            remove_columns=["conversation_json"],
        )
    else:
        dataset = dataset.map(
            function=try_prepare_trl_grpo_example,
            with_indices=False,
            remove_columns=["conversation_json"],
        )

    logger.info(f"Transformed GRPO Dataset columns: {dataset.column_names}")
    return dataset
