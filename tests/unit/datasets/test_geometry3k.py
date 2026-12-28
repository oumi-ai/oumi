import pytest

from oumi.core.types.conversation import Role
from oumi.datasets.vision_language.geometry3k import Geometry3kDataset


@pytest.mark.parametrize("add_system_instruction", [False, True])
def test_the_answer_is_the_final_message_and_the_metadata_ground_truth(
    add_system_instruction,
):
    # Skip `__init__`, which would download the dataset.
    dataset = object.__new__(Geometry3kDataset)
    dataset._add_system_instruction = add_system_instruction

    conversation = dataset.transform_conversation(
        {"problem": "<image>Find x.", "answer": "3\n", "images": [{"bytes": b"img"}]}
    )

    assert conversation.metadata == {"ground_truth": "3"}
    assert conversation.messages[-1].role == Role.ASSISTANT
    assert conversation.messages[-1].content == "3"
