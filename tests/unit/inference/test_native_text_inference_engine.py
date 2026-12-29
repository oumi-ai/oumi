from unittest import mock
from unittest.mock import patch

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import BatchEncoding, PreTrainedTokenizerFast

from oumi.core.configs import GenerationParams, InferenceConfig, ModelParams
from oumi.core.types.conversation import Conversation, Message, Role
from oumi.inference import NativeTextInferenceEngine

_TEXT_ONLY = "oumi.inference.native_text_inference_engine"


def _mock_tokenizer(padding_side: str = "right") -> mock.MagicMock:
    tokenizer = mock.MagicMock()
    tokenizer.padding_side = padding_side
    tokenizer.pad_token_id = 0
    tokenizer.eos_token = "<eos>"
    tokenizer.eos_token_id = 2
    return tokenizer


def _build_engine(
    tokenizer: mock.MagicMock,
    *,
    is_vlm: bool = False,
    tokenizer_kwargs: dict | None = None,
) -> NativeTextInferenceEngine:
    model = mock.MagicMock()
    processor = mock.MagicMock() if is_vlm else None
    with patch.multiple(
        _TEXT_ONLY,
        build_model=mock.MagicMock(return_value=model),
        build_tokenizer=mock.MagicMock(return_value=tokenizer),
        build_processor=mock.MagicMock(return_value=processor),
        is_image_text_llm=mock.MagicMock(return_value=is_vlm),
        find_internal_model_config_using_model_name=mock.MagicMock(return_value=None),
    ):
        return NativeTextInferenceEngine(
            ModelParams(
                model_name="test-model", tokenizer_kwargs=tokenizer_kwargs or {}
            ),
            generation_params=GenerationParams(),
        )


def test_text_engine_left_pads_for_batched_generation():
    tokenizer = _mock_tokenizer("right")

    _build_engine(tokenizer)

    assert tokenizer.padding_side == "left"


def test_text_engine_respects_explicit_padding_side():
    tokenizer = _mock_tokenizer("right")

    _build_engine(tokenizer, tokenizer_kwargs={"padding_side": "right"})

    assert tokenizer.padding_side == "right"


def test_vlm_engine_keeps_tokenizer_padding_side():
    tokenizer = _mock_tokenizer("right")

    _build_engine(tokenizer, is_vlm=True)

    assert tokenizer.padding_side == "right"


@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_text_engine_leaves_left_padding_untouched(padding_side: str):
    tokenizer = _mock_tokenizer(padding_side)

    _build_engine(tokenizer)

    assert tokenizer.padding_side == "left"


def test_text_engine_does_not_duplicate_bos_from_chat_template():
    # Like Llama and Gemma: the tokenizer adds BOS on encode, and the chat template
    # also renders it.
    specials = ["<pad>", "<s>", "</s>", "<unk>", "USER:", "ASSISTANT:"]
    vocab = {token: i for i, token in enumerate(specials + ["Hello"])}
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
        "{% endfor %}{% if add_generation_prompt %}{{ 'ASSISTANT:' }}{% endif %}"
    )
    engine = _build_engine(tokenizer)  # type: ignore
    conversation = Conversation(messages=[Message(role=Role.USER, content="Hello")])

    prompt = engine._apply_chat_template_impl(conversation)
    batch = engine._generate_batch_encoding_with_tokenizer([prompt])

    expected_input_ids = tokenizer.apply_chat_template(  # type: ignore
        [{"role": "user", "content": "Hello"}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
    )["input_ids"]
    assert batch["input_ids"][0].tolist() == expected_input_ids
    assert tokenizer.convert_ids_to_tokens(batch["input_ids"][0].tolist()) == [
        "<s>",
        "USER:",
        "Hello",
        "ASSISTANT:",
    ]


def test_infer_does_not_change_the_callers_generation_params():
    tokenizer = _mock_tokenizer()
    tokenizer.apply_chat_template.return_value = "Hello"
    tokenizer.return_value = BatchEncoding({"input_ids": torch.tensor([[5]])})
    tokenizer.batch_decode.return_value = ["Hi"]
    engine = _build_engine(tokenizer)
    engine._model.parameters = lambda: iter([torch.zeros(1)])  # type: ignore
    engine._model.generate = mock.MagicMock(return_value=torch.tensor([[5, 6, 2]]))
    config = InferenceConfig(generation=GenerationParams())

    engine.infer(
        input=[Conversation(messages=[Message(role=Role.USER, content="Hello")])],
        inference_config=config,
    )

    # The engine stops at the tokenizer's EOS token, but only sets it for itself.
    generation_config = engine._model.generate.call_args.kwargs["generation_config"]
    assert generation_config.eos_token_id == [tokenizer.eos_token_id]
    assert config.generation == GenerationParams()
