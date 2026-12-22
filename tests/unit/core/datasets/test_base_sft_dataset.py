import pandas as pd
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from oumi.builders import build_tokenizer
from oumi.core.collators.text_completions_collator_with_padding import (
    TextCompletionsCollatorWithPadding,
)
from oumi.core.configs import ModelParams
from oumi.core.constants import LABEL_IGNORE_INDEX
from oumi.core.datasets.base_sft_dataset import BaseSftDataset
from oumi.core.types.conversation import Conversation, Message, Role

_INSTRUCTION_PREFIX = "USER:"
_RESPONSE_PREFIX = "ASSISTANT:"


def _get_hf_collator_result(conversation, tokenizer):
    batch = [
        tokenizer.apply_chat_template(
            conversation,
            tokenize=True,
            return_dict=True,
        )
    ]

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=_INSTRUCTION_PREFIX,
        response_template=_RESPONSE_PREFIX,
        train_target="_legacy_instruction_response",
    )

    return collator(batch)


class TestBaseSftDataset(BaseSftDataset):
    __test__ = False  # Prevent pytest collection

    default_dataset = "test"

    def transform_conversation(self, example):
        return Conversation(
            messages=[
                Message(role=Role.USER, content="Hello"),
                Message(role=Role.ASSISTANT, content="Hi there!"),
            ]
        )

    def _load_data(self):
        return pd.DataFrame({"messages": [{"role": Role.USER, "content": "Hello"}]})


@pytest.fixture
def sft_dataset(gpt2_tokenizer):
    return TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        assistant_only=True,
        response_template=_RESPONSE_PREFIX,
        instruction_template=_INSTRUCTION_PREFIX,
    )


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


def test_tokenize_conversation(
    single_turn_conversation, sft_dataset: TestBaseSftDataset
):
    result = sft_dataset.tokenize(single_turn_conversation)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result
    assert (
        len(result["input_ids"])
        == len(result["attention_mask"])
        == len(result["labels"])
    )


def test_tokenize_assistant_template(sft_dataset, gpt2_tokenizer):
    assert not sft_dataset._is_template_compatible_with_completions_only_training

    enc = gpt2_tokenizer.encode(_RESPONSE_PREFIX, add_special_tokens=False)
    dec = gpt2_tokenizer.decode(enc)

    assert sft_dataset.response_token_ids == gpt2_tokenizer.encode(
        _RESPONSE_PREFIX, add_special_tokens=False
    )
    assert dec.strip() == sft_dataset._response_template

    turn = "Hello\nASSISTANT: Hi there!"
    enc = gpt2_tokenizer.encode(turn, add_special_tokens=False)
    dec = gpt2_tokenizer.decode(enc)

    assert dec == turn


def test_tokenize_long_input(sft_dataset: TestBaseSftDataset, gpt2_tokenizer):
    gpt2_tokenizer.model_max_length = 20
    conversation = Conversation(
        messages=[
            Message(
                role=Role.USER,
                content="This is a very long message that exceeds "
                "the model's maximum length.",
            ),
            Message(
                role=Role.ASSISTANT,
                content="This response is also very long and should be truncated.",
            ),
        ]
    )

    result = sft_dataset.tokenize(conversation)

    assert len(result["input_ids"]) == 20
    assert len(result["attention_mask"]) == 20
    assert len(result["labels"]) == 20


def test_tokenize_empty_conversation(sft_dataset: TestBaseSftDataset):
    conversation = Conversation(messages=[])

    result = sft_dataset.tokenize(conversation)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result
    assert (
        len(result["input_ids"])
        == len(result["attention_mask"])
        == len(result["labels"])
    )


def test_tokenize_user_only_turn(sft_dataset, gpt2_tokenizer):
    assert not sft_dataset._is_template_compatible_with_completions_only_training
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello, oumi!"),
        ]
    )

    result = sft_dataset.tokenize(conversation)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result
    assert (
        len(result["input_ids"])
        == len(result["attention_mask"])
        == len(result["labels"])
    )
    assert all(
        label == LABEL_IGNORE_INDEX for label in result["labels"]
    )  # All labels should be masked


def test_tokenize_assistant_only_turn_with_prefix(sft_dataset, gpt2_tokenizer):
    assert not sft_dataset._is_template_compatible_with_completions_only_training

    conversation = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ]
    )

    result = sft_dataset.tokenize(conversation)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result
    assert (
        len(result["input_ids"])
        == len(result["attention_mask"])
        == len(result["labels"])
    )

    # Masking with prefix is expected to be the same as the HF collator
    hf_batch = _get_hf_collator_result(conversation, gpt2_tokenizer)
    assert all(result["input_ids"] == hf_batch["input_ids"][0])
    assert all(result["attention_mask"] == hf_batch["attention_mask"][0])
    assert all(result["labels"] == hf_batch["labels"][0])

    # Note: THIS IS WRONG, but is expected because of the implementation
    # Correct behavior: Assistant tokens should NOT be masked,
    # Current behavior: Everything is masked, because we don't have a user turn
    assert all(label == LABEL_IGNORE_INDEX for label in result["labels"])


def test_tokenize_assistant_only_with_prefix_does_not_duplicate_bos():
    # Like Llama and Gemma: the tokenizer adds BOS on encode, and the chat template
    # also renders it.
    specials = ["<pad>", "<s>", "</s>", "<unk>", "USER:", "ASSISTANT:"]
    vocab = {token: i for i, token in enumerate(specials + ["Hello", "Hi", "there!"])}
    backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    backend.pre_tokenizer = WhitespaceSplit()
    backend.post_processor = TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", vocab["<s>"])]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
        unk_token="<unk>",
    )
    tokenizer.chat_template = (
        "{{ bos_token }}{% for message in messages %}"
        "{{ message['role'].upper() + ': ' + message['content'] + ' ' }}"
        "{% endfor %}"
    )
    sft_dataset = TestBaseSftDataset(
        tokenizer=tokenizer,
        assistant_only=True,
        response_template=_RESPONSE_PREFIX,
        instruction_template=_INSTRUCTION_PREFIX,
    )
    assert not sft_dataset._is_template_compatible_with_completions_only_training
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ]
    )

    result = sft_dataset.tokenize(conversation)

    expected_input_ids = tokenizer.apply_chat_template(  # type: ignore
        [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there!"},
        ],
        tokenize=True,
        return_dict=True,
    )["input_ids"]
    assert result["input_ids"].tolist() == expected_input_ids
    assert tokenizer.convert_ids_to_tokens(result["input_ids"].tolist()) == [
        "<s>",
        "USER:",
        "Hello",
        "ASSISTANT:",
        "Hi",
        "there!",
    ]
    assert result["labels"].tolist() == [LABEL_IGNORE_INDEX] * 4 + [
        vocab["Hi"],
        vocab["there!"],
    ]


def test_tokenize_assistant_only_turn_with_template():
    tokenizer = build_tokenizer(
        ModelParams(
            model_name="openai-community/gpt2",
            torch_dtype_str="float16",
            trust_remote_code=False,
            chat_template="default_gen",
            tokenizer_pad_token="<|endoftext|>",
        )
    )
    sft_dataset = TestBaseSftDataset(
        tokenizer=tokenizer,
        assistant_only=True,
    )

    assert sft_dataset._is_template_compatible_with_completions_only_training

    conversation = Conversation(
        messages=[
            Message(role=Role.SYSTEM, content="You are a helpful assistant."),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ]
    )

    assistant_tokens = tokenizer.encode("Hi there!", add_special_tokens=False)
    assert len(assistant_tokens) == 3

    result = sft_dataset.tokenize(conversation)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result
    assert (
        len(result["input_ids"])
        == len(result["attention_mask"])
        == len(result["labels"])
    )
    assert all(
        label == LABEL_IGNORE_INDEX
        for label in result["labels"][: -len(assistant_tokens)]
    )  # System turn + assistant prefix should be masked
    assert all(
        label != LABEL_IGNORE_INDEX
        for label in result["labels"][-len(assistant_tokens) :]
    )  # "Hi there!" should NOT be masked


def test_tokenize_return_tensors(gpt2_tokenizer):
    dataset = TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        return_tensors=True,
        assistant_only=True,
        instruction_template=_INSTRUCTION_PREFIX,
        response_template=_RESPONSE_PREFIX,
    )
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ]
    )

    result = dataset.tokenize(conversation)

    assert isinstance(result["input_ids"], torch.Tensor)
    assert isinstance(result["attention_mask"], torch.Tensor)
    assert isinstance(result["labels"], torch.Tensor)


def test_tokenize_invalid_input(sft_dataset):
    with pytest.raises(ValueError):
        sft_dataset.tokenize("invalid input")


def test_tokenize_no_return_tensors(gpt2_tokenizer):
    dataset = TestBaseSftDataset(tokenizer=gpt2_tokenizer, return_tensors=False)
    conversation = Conversation(
        messages=[
            Message(role=Role.USER, content="Hello"),
            Message(role=Role.ASSISTANT, content="Hi there!"),
        ]
    )

    result = dataset.tokenize(conversation)

    for k, v in result.items():
        assert isinstance(v, list)


def test_hf_collator_with_padding(sft_dataset, gpt2_tokenizer):
    conversation = Conversation(
        messages=[
            Message(role=Role.ASSISTANT, content="Hello, oumi!"),
        ]
    )

    result = _get_hf_collator_result(conversation, gpt2_tokenizer)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result


def test_with_generation_prompt():
    tokenizer = build_tokenizer(
        ModelParams(
            model_name="openai-community/gpt2",
            torch_dtype_str="float16",
            trust_remote_code=False,
            chat_template="default_gen",
            tokenizer_pad_token="<|endoftext|>",
        )
    )

    dataset = TestBaseSftDataset(tokenizer=tokenizer, assistant_only=True)

    conversation = Conversation(
        messages=[Message(role=Role.ASSISTANT, content="Hello, oumi!")]
    )

    result = dataset.tokenize(conversation)

    assert dataset._is_template_compatible_with_completions_only_training

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result


def test_return_conversations_json_format(gpt2_tokenizer):
    """Test that return_conversations with 'json' format returns conversation_json."""
    dataset = TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        return_conversations=True,
        return_conversations_format="json",
    )

    result = dataset[0]

    assert "conversation_json" in result
    assert isinstance(result["conversation_json"], str)
    assert "input_ids" not in result
    assert "attention_mask" not in result
    assert "labels" not in result


def test_return_conversations_dict_format(gpt2_tokenizer):
    """Test that return_conversations with 'dict' format returns conversation dict."""
    dataset = TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        return_conversations=True,
        return_conversations_format="dict",
    )

    result = dataset[0]

    # Should return the conversation as a dict
    assert "messages" in result
    assert isinstance(result["messages"], list)
    assert "conversation_json" not in result
    assert "input_ids" not in result
    assert "attention_mask" not in result
    assert "labels" not in result


def test_return_conversations_invalid_format(gpt2_tokenizer):
    """Test that invalid return_conversations_format raises ValueError."""
    dataset = TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        return_conversations=True,
        return_conversations_format="invalid_format",  # type: ignore
    )

    with pytest.raises(ValueError) as excinfo:
        dataset[0]

    assert "Invalid return_conversations_format" in str(excinfo.value)
    assert "invalid_format" in str(excinfo.value)
    assert "json" in str(excinfo.value)
    assert "dict" in str(excinfo.value)


def test_return_conversations_default_format(gpt2_tokenizer):
    """Test that return_conversations defaults to 'json' format."""
    dataset = TestBaseSftDataset(
        tokenizer=gpt2_tokenizer,
        return_conversations=True,
        # Not specifying return_conversations_format, should default to "json"
    )

    result = dataset[0]

    # Default should be JSON format
    assert "conversation_json" in result
    assert isinstance(result["conversation_json"], str)
