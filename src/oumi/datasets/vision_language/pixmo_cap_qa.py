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

import re

from typing_extensions import override  # noqa: I001

from oumi.core.datasets import VisionLanguageSftDataset
from oumi.core.registry import register_dataset
from oumi.core.types.conversation import (
    ContentItem,
    Conversation,
    Message,
    Role,
    Type,
)


@register_dataset("allenai/pixmo-cap-qa")
class PixmoCapQADataset(VisionLanguageSftDataset):
    """Dataset class for the `allenai/pixmo-cap-qa` dataset.

    The dataset is affected by some image URLs having a 404 issue.
    """

    default_dataset = "allenai/pixmo-cap-qa"

    @override
    def transform_conversation(self, example: dict) -> Conversation:
        """Transform the example into a Conversation object.

        Sample "question": "[USER] Can you come up with a joke? [ASSISTANT]"
        It starts with a [USER] and ends with an [ASSISTANT] role tag. It can have
        several turns, and a turn can have several lines.
        The last Assistant response appears in the "answer" field.

        The "messages" field isn't used: it only has the first line of each turn.
        """
        messages: list[Message] = []
        messages.append(
            Message(
                role=Role.USER,
                content=[
                    ContentItem(type=Type.IMAGE_URL, content=example["image_url"]),
                ],
            )
        )
        # The last [ASSISTANT] tag belongs to the "answer" field.
        question = example["question"].strip().removesuffix("[ASSISTANT]")
        # Splits into: text before the first tag, tag, text, tag, text, ...
        parts = re.split(r"\[(USER|ASSISTANT)\]", question)
        for tag, text in zip(parts[1::2], parts[2::2]):
            messages.append(Message(role=Role[tag], content=text.strip()))
        messages.append(Message(role=Role.ASSISTANT, content=example["answer"]))
        return Conversation(messages=messages)
