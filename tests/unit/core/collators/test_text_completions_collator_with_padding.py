import functools
import warnings
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

import oumi.core.constants as constants
from oumi.builders import build_tokenizer
from oumi.core.collators.text_completions_collator_with_padding import (
    TextCompletionsCollatorWithPadding,
)
from oumi.core.configs import ModelParams
from oumi.core.tokenizers.base_tokenizer import BaseTokenizer
from oumi.utils import logging

IGNORE = constants.LABEL_IGNORE_INDEX

# Template strings for span-masking tests — chosen to be unambiguous in GPT-2's vocab.
_RESP_STR = " ASSISTANT_RESPONSE_START"
_EOT_STR = " TURN_ENDS_HERE"
_INST_STR = " USER_TURN_STARTS"

# Markers standing in for a template that renders tool results inside the assistant
# turn (gemma-4 renders <|tool_response>...<tool_response|> there).
_TOOL_OPEN_STR = " TOOL_RESULT_STARTS"
_TOOL_CLOSE_STR = " TOOL_RESULT_ENDS"

# Arbitrary token IDs used as "content" that must not appear in any template.
_SENTINELS = [601, 602, 603, 604, 605, 606, 607, 608]


@pytest.fixture
def mock_tokenizer():
    mock = MagicMock(spec=BaseTokenizer)
    mock.pad_token_id = 32001
    return mock


@functools.cache  # same as @cache added in Python 3.9
def create_test_tokenizer(
    pad_token: str = "<|endoftext|>",
) -> tuple[BaseTokenizer, int]:
    tokenizer = build_tokenizer(
        ModelParams(
            model_name="MlpEncoder",
            torch_dtype_str="float16",
            trust_remote_code=False,
            tokenizer_name="openai-community/gpt2",
            tokenizer_pad_token=pad_token,
        )
    )
    assert tokenizer.pad_token_id
    assert isinstance(tokenizer.pad_token_id, int)
    return tokenizer, int(tokenizer.pad_token_id)


@functools.cache
def encode_template(template: str) -> list[int]:
    """Encode a template, asserting it shares no token ID with _SENTINELS.

    A collision would make a "content survived" assertion pass on a template token,
    so every template used as a boundary marker goes through here.
    """
    tokenizer, _ = create_test_tokenizer()
    ids = tokenizer.encode(template, add_special_tokens=False)
    collisions = sorted(set(ids) & set(_SENTINELS))
    assert not collisions, (
        f"Template {template!r} encodes to sentinel IDs {collisions}. "
        "Adjust _SENTINELS."
    )
    return ids


def test_success_basic():
    tokenizer, pad_token_id = create_test_tokenizer()

    instruction_prefix = "ignore this and after me"
    response_prefix = "ignore this but not after me"

    instruction_prefix_tokens = tokenizer.encode(
        instruction_prefix, add_special_tokens=False
    )
    response_prefix_tokens = tokenizer.encode(response_prefix, add_special_tokens=False)

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=instruction_prefix,
        response_template=response_prefix,
        train_target="_legacy_instruction_response",
    )
    assert callable(collator)

    batch = [
        # Instructions with no response, all tokens are ignored
        {"input_ids": instruction_prefix_tokens + [101] + response_prefix_tokens},
        # Response with no instructions, only in-between tokens are used
        {
            "input_ids": (
                response_prefix_tokens
                + [201, 202, 203, 204]
                + instruction_prefix_tokens
            )
        },
        # No instructions or response, all tokens are ignored
        {"input_ids": [301, 302]},
        # Normal multi-turn conversation, only tokens after response are used
        {
            "input_ids": (
                instruction_prefix_tokens
                + [301, 302]
                + response_prefix_tokens
                + [303, 304]
                + instruction_prefix_tokens
                + [305, 306]
                + response_prefix_tokens
                + [307, 308]
            )
        },
    ]

    pad_length = max([len(b["input_ids"]) for b in batch])
    pad_tokens_per_batch = [
        [-100 for _ in range(pad_length - len(b["input_ids"]))] for b in batch
    ]

    collated_batch = collator(batch)
    instruction_labels = [-100 for _ in instruction_prefix_tokens]
    response_labels = [-100 for _ in response_prefix_tokens]

    expected_input_ids = [
        [
            batch[i]["input_ids"] + [pad_token_id for _ in pad_tokens_per_batch[i]]
            for i in range(len(batch))
        ]
    ]

    expected_attention_masks = [
        [
            [1 for _ in batch[i]["input_ids"]] + [0 for _ in pad_tokens_per_batch[i]]
            for i in range(len(batch))
        ]
    ]

    expected_labels = [
        instruction_labels + [-100] + response_labels + pad_tokens_per_batch[0],
        (
            response_labels
            + [201, 202, 203, 204]
            + instruction_labels
            + pad_tokens_per_batch[1]
        ),
        [-100, -100] + pad_tokens_per_batch[2],
        (
            instruction_labels
            + [-100, -100]
            + response_labels
            + [303, 304]
            + instruction_labels
            + [-100, -100]
            + response_labels
            + [307, 308]
            + pad_tokens_per_batch[3]
        ),
    ]

    assert "input_ids" in collated_batch
    assert len(collated_batch["input_ids"]) == len(batch)
    assert isinstance(collated_batch["input_ids"], torch.Tensor)
    assert np.all(
        collated_batch["input_ids"].numpy()
        == np.array(expected_input_ids, dtype=np.int32)
    )

    assert "attention_mask" in collated_batch
    assert len(collated_batch["attention_mask"]) == len(batch)
    assert isinstance(collated_batch["attention_mask"], torch.Tensor)
    assert np.all(
        collated_batch["attention_mask"].numpy()
        == np.array(expected_attention_masks, dtype=np.int32)
    )

    assert "labels" in collated_batch
    assert len(collated_batch["labels"]) == len(batch)
    assert isinstance(collated_batch["labels"], torch.Tensor)
    assert np.all(
        collated_batch["labels"].numpy() == np.array(expected_labels, dtype=np.int32)
    )


def test_debug_logging(caplog):
    """Test that example debugging logs are correctly generated when debug=True."""
    # Set the logging level to DEBUG for both caplog and the oumi logger
    caplog.set_level("DEBUG")

    # Get and configure the oumi logger to ensure debug messages are captured
    oumi_logger = logging.get_logger("oumi")
    oumi_logger.setLevel("DEBUG")
    oumi_logger.propagate = True  # Ensure propagation to root logger

    tokenizer, pad_token_id = create_test_tokenizer()

    instruction_prefix = "ignore this and after me"
    response_prefix = "ignore this but not after me"

    instruction_prefix_tokens = tokenizer.encode(
        instruction_prefix, add_special_tokens=False
    )
    response_prefix_tokens = tokenizer.encode(response_prefix, add_special_tokens=False)

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=instruction_prefix,
        response_template=response_prefix,
        train_target="_legacy_instruction_response",
        debug=True,
    )
    assert callable(collator)

    batch = [
        # Instructions with no response, all tokens are ignored
        {"input_ids": instruction_prefix_tokens + [101] + response_prefix_tokens},
        # Response with no instructions, only in-between tokens are used
        {
            "input_ids": (
                response_prefix_tokens
                + [201, 202, 203, 204]
                + instruction_prefix_tokens
            )
        },
        # No instructions or response, all tokens are ignored
        {"input_ids": [301, 302]},
        # Normal multi-turn conversation, only tokens after response are used
        {
            "input_ids": (
                instruction_prefix_tokens
                + [301, 302]
                + response_prefix_tokens
                + [303, 304]
                + instruction_prefix_tokens
                + [305, 306]
                + response_prefix_tokens
                + [307, 308]
            )
        },
    ]

    _ = collator(batch)

    # Check that debug logs were generated and verify their content
    log_text = caplog.text

    # Get the first example's token IDs for verification
    first_example_input_ids = batch[0]["input_ids"]

    # Verify raw example (decoded without special tokens)
    expected_raw_text = tokenizer.decode(
        first_example_input_ids, skip_special_tokens=True
    )
    assert f"Raw example: {expected_raw_text}" in log_text

    # Verify formatted example (decoded with special tokens)
    expected_formatted_text = tokenizer.decode(
        first_example_input_ids, skip_special_tokens=False
    )
    assert f"Formatted example: {expected_formatted_text}" in log_text

    # Verify tokenized example (list of tuples with token_id and decoded token)
    expected_tokenized = [
        (token_id, tokenizer.decode([token_id])) for token_id in first_example_input_ids
    ]
    assert f"Tokenized example: {expected_tokenized}" in log_text

    # Verify model input contains the expected structure
    assert "'input_ids':" in log_text
    assert "'attention_mask':" in log_text
    assert "'labels':" in log_text


# ===========================================================================
# Span-based masking tests (tool-aware collation)
# ===========================================================================


def get_template_token_ids() -> tuple[list[int], list[int]]:
    """Return (resp_ids, eot_ids)."""
    return encode_template(_RESP_STR), encode_template(_EOT_STR)


def make_span_collator(
    train_target: str = "all_assistant_turns",
    *,
    tool_bracket: bool = False,
    train_on_tool_response_opener: bool = False,
    train_on_response_template: bool = False,
    instruction_template: str | None = None,
) -> TextCompletionsCollatorWithPadding:
    """Span collator, optionally configured with the tool-result bracket.

    `tool_bracket` is the only difference between the two collators an inertness
    test compares, so both come from here.
    """
    tokenizer, _ = create_test_tokenizer()
    return TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        response_template=_RESP_STR,
        train_target=train_target,
        instruction_template=instruction_template,
        end_of_turn_template=_EOT_STR,
        tool_response_template=_TOOL_OPEN_STR if tool_bracket else None,
        end_of_tool_response_template=_TOOL_CLOSE_STR if tool_bracket else None,
        train_on_tool_response_opener=train_on_tool_response_opener,
        train_on_response_template=train_on_response_template,
    )


def get_span_labels(collator, seq: list[int]) -> list[int]:
    return collator([{"input_ids": seq}])["labels"][0].tolist()


def flat(*parts: list[int]) -> list[int]:
    result = []
    for p in parts:
        result.extend(p)
    return result


# ---------------------------------------------------------------------------
# Single assistant turn
# ---------------------------------------------------------------------------


def test_span_single_turn_content_is_unmasked():
    resp, eot = get_template_token_ids()
    prefix = [_SENTINELS[0], _SENTINELS[1]]
    content = [_SENTINELS[2], _SENTINELS[3]]
    seq = flat(prefix, resp, content, eot)

    labels = get_span_labels(make_span_collator(), seq)

    n_prefix = len(prefix) + len(resp)
    assert all(v == IGNORE for v in labels[:n_prefix])
    assert labels[n_prefix : n_prefix + len(content)] == content
    # EOT tokens are unmasked (model learns to produce the stop token)
    assert labels[n_prefix + len(content) : n_prefix + len(content) + len(eot)] == eot


def test_span_train_on_response_template_keeps_the_opener():
    """A model that emits its own assistant opener learns to produce it."""
    resp, eot = get_template_token_ids()
    prefix = [_SENTINELS[0], _SENTINELS[1]]
    content = [_SENTINELS[2], _SENTINELS[3]]
    seq = flat(prefix, resp, content, eot)

    labels = get_span_labels(make_span_collator(train_on_response_template=True), seq)

    assert all(v == IGNORE for v in labels[: len(prefix)])
    assert labels[len(prefix) :] == flat(resp, content, eot)


# ---------------------------------------------------------------------------
# Multiple assistant turns
# ---------------------------------------------------------------------------


def test_span_two_turns_both_unmasked():
    resp, eot = get_template_token_ids()
    turn1 = [_SENTINELS[0], _SENTINELS[1]]
    middle = [_SENTINELS[2]]
    turn2 = [_SENTINELS[3], _SENTINELS[4]]
    seq = flat(resp, turn1, eot, middle, resp, turn2, eot)

    labels = get_span_labels(make_span_collator(), seq)

    t1_start = len(resp)
    t1_end = t1_start + len(turn1)
    assert labels[t1_start:t1_end] == turn1

    t2_start = t1_end + len(eot) + len(middle) + len(resp)
    t2_end = t2_start + len(turn2)
    assert labels[t2_start:t2_end] == turn2


def test_span_content_between_turns_is_masked():
    resp, eot = get_template_token_ids()
    turn1 = [_SENTINELS[0]]
    between = [_SENTINELS[1], _SENTINELS[2]]
    turn2 = [_SENTINELS[3]]
    seq = flat(resp, turn1, eot, between, resp, turn2, eot)

    labels = get_span_labels(make_span_collator(), seq)

    between_start = len(resp) + len(turn1) + len(eot)
    for i in range(len(between)):
        assert labels[between_start + i] == IGNORE


def test_span_masking_requires_end_of_turn_template():
    tokenizer, _ = create_test_tokenizer()
    with pytest.raises(ValueError, match="end_of_turn_template"):
        TextCompletionsCollatorWithPadding(
            tokenizer=tokenizer,
            response_template=_RESP_STR,
            train_target="all_assistant_turns",
            end_of_turn_template=None,
        )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------


def test_span_no_response_template_all_masked():
    seq = [_SENTINELS[0], _SENTINELS[1], _SENTINELS[2]]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        labels = get_span_labels(make_span_collator(), seq)

    assert all(v == IGNORE for v in labels)
    assert any("response template" in str(w.message).lower() for w in caught)


def test_span_no_eot_unmasked_to_end_of_sequence():
    resp, _ = get_template_token_ids()
    content = [_SENTINELS[0], _SENTINELS[1]]
    seq = flat(resp, content)

    labels = get_span_labels(make_span_collator(), seq)

    assert labels[len(resp) :] == content


def test_span_empty_content_span():
    resp, eot = get_template_token_ids()
    seq = flat(resp, eot)

    labels = get_span_labels(make_span_collator(), seq)

    assert all(v == IGNORE for v in labels)


def test_span_padding_matching_eot_does_not_false_match():
    """When pad_token_id matches the EOT token, padding must not be treated as
    a real end-of-turn boundary."""
    tokenizer, pad_token_id = create_test_tokenizer()
    resp, _ = get_template_token_ids()

    # Use pad_token_id itself as the EOT template — worst case scenario.
    eot_ids = [pad_token_id]
    content = [_SENTINELS[0], _SENTINELS[1]]
    # Sequence: [RESP] content (no real EOT). The longer second example makes the
    # collator pad it.
    seq = flat(resp, content)
    longer = flat(resp, _SENTINELS)

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        response_template=_RESP_STR,
        train_target="all_assistant_turns",
        end_of_turn_template=str(tokenizer.decode(eot_ids)),
    )
    batch = collator([{"input_ids": seq}, {"input_ids": longer}])
    assert batch["input_ids"][0, -1] == pad_token_id
    labels = batch["labels"][0].tolist()

    # Content should be unmasked — the padding should not act as an EOT.
    content_start = len(resp)
    assert labels[content_start : content_start + len(content)] == content
    # Padding should be masked.
    assert all(v == IGNORE for v in labels[content_start + len(content) :])


@pytest.mark.parametrize("pad_token", ["<|endoftext|>", "<|turn_end|>"])
@pytest.mark.parametrize(
    "train_target", ["all_assistant_turns", "final_assistant_turn"]
)
def test_end_of_turn_token_shared_with_padding_is_trained(train_target, pad_token):
    """A tokenizer can use one token to end turns and to pad (DeepSeek-R1 distills).

    The end-of-turn token that closes the last turn is still a training target,
    whether or not it is also the EOS token.
    """
    tokenizer, pad_token_id = create_test_tokenizer(pad_token)
    resp, _ = get_template_token_ids()
    short = flat(resp, [_SENTINELS[0]], [pad_token_id])
    long = flat(resp, _SENTINELS[1:5], [pad_token_id])

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        response_template=_RESP_STR,
        train_target=train_target,
        end_of_turn_template=str(tokenizer.decode([pad_token_id])),
    )
    labels = collator([{"input_ids": short}, {"input_ids": long}])["labels"].tolist()

    n = len(resp)
    assert labels[0] == flat(
        [IGNORE] * n, [_SENTINELS[0]], [pad_token_id], [IGNORE] * 3
    )
    assert labels[1] == flat([IGNORE] * n, _SENTINELS[1:5], [pad_token_id])


def test_final_turn_keeps_separate_pad_token_masked():
    """Padding that is already in `input_ids`, with no mask, stays out of the loss."""
    tokenizer, pad_token_id = create_test_tokenizer("<|padding|>")
    assert pad_token_id != tokenizer.eos_token_id
    resp, _ = get_template_token_ids()
    response = [_SENTINELS[0], _SENTINELS[1], tokenizer.eos_token_id]

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        response_template=_RESP_STR,
        train_target="final_assistant_turn",
    )
    batch = collator([{"input_ids": flat(resp, response, [pad_token_id] * 4)}])

    assert batch["labels"][0].tolist() == flat(
        [IGNORE] * len(resp), response, [IGNORE] * 4
    )


# ---------------------------------------------------------------------------
# Batch processing
# ---------------------------------------------------------------------------


def test_span_batch_two_examples_processed_independently():
    resp, eot = get_template_token_ids()
    _, pad_token_id = create_test_tokenizer()
    content_a = [_SENTINELS[0], _SENTINELS[1]]
    content_b = [_SENTINELS[2]]
    seq_a = flat(resp, content_a, eot)
    seq_b = flat(resp, content_b, eot)

    max_len = max(len(seq_a), len(seq_b))
    pad_a = [pad_token_id] * (max_len - len(seq_a))
    pad_b = [pad_token_id] * (max_len - len(seq_b))

    collator = make_span_collator()
    batch = collator([{"input_ids": seq_a + pad_a}, {"input_ids": seq_b + pad_b}])
    labels_a = batch["labels"][0].tolist()
    labels_b = batch["labels"][1].tolist()

    assert labels_a[len(resp) : len(resp) + len(content_a)] == content_a
    assert labels_b[len(resp) : len(resp) + len(content_b)] == content_b


def test_span_batch_bad_example_does_not_affect_others():
    resp, eot = get_template_token_ids()
    _, pad_token_id = create_test_tokenizer()
    good_seq = flat(resp, [_SENTINELS[0]], eot)
    bad_seq = [_SENTINELS[1], _SENTINELS[2]]

    max_len = max(len(good_seq), len(bad_seq))
    pad_good = [pad_token_id] * (max_len - len(good_seq))
    pad_bad = [pad_token_id] * (max_len - len(bad_seq))

    collator = make_span_collator()
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        batch = collator(
            [{"input_ids": good_seq + pad_good}, {"input_ids": bad_seq + pad_bad}]
        )

    assert batch["labels"][0].tolist()[len(resp)] == _SENTINELS[0]
    assert all(v == IGNORE for v in batch["labels"][1].tolist())


def test_span_labels_shape_matches_input_ids():
    resp, eot = get_template_token_ids()
    seq = flat(resp, [_SENTINELS[0], _SENTINELS[1]], eot)
    batch = make_span_collator()([{"input_ids": seq}])
    assert batch["labels"].shape == batch["input_ids"].shape


# ---------------------------------------------------------------------------
# Leading-newline BPE merge regression tests
# ---------------------------------------------------------------------------


def test_leading_newline_bpe_merge_regression():
    """Stripped response_template matches even when BPE merges trailing \\n.

    BPE tokenizers (e.g. Qwen2.5) merge \\n+\\n into a single \\n\\n
    token.  A response_template ending with \\n will not be found
    when the following content also starts with \\n because the
    merged token differs from the standalone \\n token.  Stripping
    the trailing \\n from the template avoids this.
    """
    from oumi.core.collators.trl_data_collator_for_completion_only_lm import (
        DataCollatorForCompletionOnlyLM,
    )

    find = DataCollatorForCompletionOnlyLM._find_pattern

    SPECIAL, ASST, NL, NL_NL, CONTENT = 100, 200, 198, 271, 300

    stripped_pattern = [SPECIAL, ASST]
    unstripped_pattern = [SPECIAL, ASST, NL]

    # BPE merged template's \n + content's \n into \n\n token
    merged_seq = [SPECIAL, ASST, NL_NL, CONTENT]
    assert find(merged_seq, stripped_pattern) != []
    assert find(merged_seq, unstripped_pattern) == []

    # Normal case (no leading \n): both match
    normal_seq = [SPECIAL, ASST, NL, CONTENT]
    assert find(normal_seq, stripped_pattern) != []
    assert find(normal_seq, unstripped_pattern) != []


def test_span_masking_with_leading_newline_content():
    """Content starting with \\n is correctly unmasked when template is stripped."""
    tokenizer, _ = create_test_tokenizer()
    resp_ids, eot_ids = get_template_token_ids()
    nl_ids = tokenizer.encode("\n\n", add_special_tokens=False)
    content = [_SENTINELS[0], _SENTINELS[1]]

    seq = flat(resp_ids, nl_ids, content, eot_ids)

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        response_template=_RESP_STR,
        train_target="all_assistant_turns",
        end_of_turn_template=_EOT_STR,
    )
    labels = collator([{"input_ids": seq}])["labels"][0].tolist()

    content_start = len(resp_ids)
    content_region = labels[content_start : content_start + len(nl_ids) + len(content)]
    assert all(v != IGNORE for v in content_region)


def test_pad_to_multiple_of_rounds_batch_length_up():
    tokenizer, pad_token_id = create_test_tokenizer()

    instruction_prefix = "ignore this and after me"
    response_prefix = "ignore this but not after me"
    instruction_prefix_tokens = tokenizer.encode(
        instruction_prefix, add_special_tokens=False
    )
    response_prefix_tokens = tokenizer.encode(response_prefix, add_special_tokens=False)

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=instruction_prefix,
        response_template=response_prefix,
        train_target="_legacy_instruction_response",
        pad_to_multiple_of=128,
    )

    short_row = {
        "input_ids": (
            instruction_prefix_tokens + response_prefix_tokens + [201, 202, 203]
        )
    }
    batch = collator([short_row])

    seq_len = batch["input_ids"].shape[1]
    assert seq_len == 128
    num_real = len(short_row["input_ids"])
    # The all-ones attention_mask is dropped for sequential position_ids so
    # compiled attention backends keep the closure-free causal fast path (a
    # mask tensor forces per-batch closures that defeat torch.compile caching;
    # TRL's token accounting accepts position_ids in lieu of a mask). Padding
    # adds no loss (ignore_index) and, under causal attention, is unattended.
    assert "attention_mask" not in batch
    assert (batch["position_ids"][0] == torch.arange(128)).all()
    assert (batch["input_ids"][0, num_real:] == pad_token_id).all()
    assert (batch["labels"][0, num_real:] == IGNORE).all()
    # Real completion tokens keep their labels.
    expected_tail = torch.tensor([201, 202, 203])
    assert (batch["labels"][0, num_real - 3 : num_real] == expected_tail).all()


def test_pad_to_multiple_of_drops_mask_for_mixed_length_batch():
    tokenizer, _ = create_test_tokenizer()

    instruction_prefix = "ignore this and after me"
    response_prefix = "ignore this but not after me"
    instruction_prefix_tokens = tokenizer.encode(
        instruction_prefix, add_special_tokens=False
    )
    response_prefix_tokens = tokenizer.encode(response_prefix, add_special_tokens=False)
    prefix = instruction_prefix_tokens + response_prefix_tokens

    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=instruction_prefix,
        response_template=response_prefix,
        train_target="_legacy_instruction_response",
        pad_to_multiple_of=128,
    )

    # Rows of different lengths: the default collator right-pads the short row,
    # so the mask has real zeros and ``mask.all()`` is False. Under right
    # padding the mask is still dropped for sequential position_ids, so mixed
    # batches (not just batch_size=1) keep the compiled fast path.
    batch = collator(
        [
            {"input_ids": prefix + list(range(201, 231))},
            {"input_ids": prefix + [201, 202, 203]},
        ]
    )
    assert batch["input_ids"].shape == (2, 128)
    assert "attention_mask" not in batch
    assert (batch["position_ids"] == torch.arange(128)).all()


def test_pad_to_multiple_of_none_keeps_longest_in_batch():
    tokenizer, _ = create_test_tokenizer()

    response_prefix = "ignore this but not after me"
    response_prefix_tokens = tokenizer.encode(response_prefix, add_special_tokens=False)

    instruction_prefix = "ignore this and after me"
    instruction_prefix_tokens = tokenizer.encode(
        instruction_prefix, add_special_tokens=False
    )
    collator = TextCompletionsCollatorWithPadding(
        tokenizer=tokenizer,
        instruction_template=instruction_prefix,
        response_template=response_prefix,
        train_target="_legacy_instruction_response",
    )

    row = {
        "input_ids": (
            instruction_prefix_tokens + response_prefix_tokens + [201, 202, 203]
        )
    }
    batch = collator([row])
    assert batch["input_ids"].shape[1] == len(row["input_ids"])


# ---------------------------------------------------------------------------
# Tool results nested inside an assistant turn
# ---------------------------------------------------------------------------


def get_tool_template_token_ids() -> tuple[list[int], list[int]]:
    return encode_template(_TOOL_OPEN_STR), encode_template(_TOOL_CLOSE_STR)


def test_span_tool_response_keeps_model_generated_opener():
    """Masking keys off the markers alone, not on the text between them.

    The opener stays trained. It is the token the model emits to end its turn and hand
    control to the environment, so masking it would remove the only signal for stopping
    after a tool call. Everything after it is the environment's answer.
    """
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    call = [_SENTINELS[0]]
    payload = [_SENTINELS[1], _SENTINELS[2]]
    answer = [_SENTINELS[3]]
    seq = flat(resp, call, tool_open, payload, tool_close, answer, eot)

    labels = get_span_labels(
        make_span_collator(
            tool_bracket=True,
            train_on_tool_response_opener=True,
        ),
        seq,
    )

    at = len(resp)
    assert all(v == IGNORE for v in labels[:at]), "response header must stay masked"
    assert labels[at : at + len(call)] == call, "tool call is the model's own output"
    at += len(call)
    assert labels[at : at + len(tool_open)] == tool_open, (
        "the opener is the model's hand-off to the environment and stays trained"
    )
    at += len(tool_open)
    masked = len(payload) + len(tool_close)
    assert all(v == IGNORE for v in labels[at : at + masked]), (
        "the tool result and its closer are the environment's, and must be masked"
    )
    at += masked
    assert labels[at : at + len(answer)] == answer, (
        "assistant text after the tool result must stay trained"
    )
    assert labels[at + len(answer) :] == eot


def test_span_tool_response_masks_environment_owned_opener_by_default():
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    call = [_SENTINELS[0]]
    payload = [_SENTINELS[1]]
    answer = [_SENTINELS[2]]
    seq = flat(resp, call, tool_open, payload, tool_close, answer, eot)

    labels = get_span_labels(make_span_collator(tool_bracket=True), seq)

    bracket_start = len(resp) + len(call)
    bracket_end = bracket_start + len(tool_open) + len(payload) + len(tool_close)
    assert labels[len(resp) : bracket_start] == call
    assert all(v == IGNORE for v in labels[bracket_start:bracket_end])
    assert labels[bracket_end : bracket_end + len(answer)] == answer


def test_span_parallel_tool_responses_mask_every_opener_but_the_first():
    """Only the first opener is the model's; the rest frame more results it cannot
    predict.

    Nothing in the model's context says whether another result is coming, so
    training it to emit an opener after a closer would teach it to stop where it
    should be replying.
    """
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    call = [_SENTINELS[0]]
    first = [_SENTINELS[1]]
    second = [_SENTINELS[2]]
    answer = [_SENTINELS[3]]
    seq = flat(
        resp,
        call,
        tool_open,
        first,
        tool_close,
        tool_open,
        second,
        tool_close,
        answer,
        eot,
    )

    labels = get_span_labels(
        make_span_collator(
            tool_bracket=True,
            train_on_tool_response_opener=True,
        ),
        seq,
    )

    at = len(resp) + len(call)
    assert labels[at : at + len(tool_open)] == tool_open, "first opener stays trained"
    rest = len(first) + len(tool_close) + len(tool_open) + len(second) + len(tool_close)
    assert all(
        v == IGNORE for v in labels[at + len(tool_open) : at + len(tool_open) + rest]
    ), "both payloads, both closers, and the second opener must be masked"
    assert _SENTINELS[1] not in labels and _SENTINELS[2] not in labels
    assert _SENTINELS[3] in labels


def test_span_unclosed_tool_response_masks_through_span_end():
    resp, eot = get_template_token_ids()
    tool_open, _ = get_tool_template_token_ids()
    payload = [_SENTINELS[0], _SENTINELS[1]]
    # Truncation can drop the closing marker; over-masking is the safe direction.
    # The cost lands on a model that emits the opener without ever nesting a tool
    # result: the rest of that turn drops out of the loss.
    seq = flat(resp, tool_open, payload, eot)

    labels = get_span_labels(
        make_span_collator(
            tool_bracket=True,
            train_on_tool_response_opener=True,
        ),
        seq,
    )

    at = len(resp)
    assert labels[at : at + len(tool_open)] == tool_open, (
        "the opener is still the model's own, even when its closer was truncated away"
    )
    assert all(v == IGNORE for v in labels[at + len(tool_open) :]), (
        "an unclosed tool result must mask through the end of the span"
    )


def test_span_tool_masking_leaves_other_turns_untouched():
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    payload = [_SENTINELS[0]]
    plain = [_SENTINELS[1], _SENTINELS[2]]
    seq = flat(
        resp,
        tool_open,
        payload,
        tool_close,
        eot,
        [_SENTINELS[3]],
        resp,
        plain,
        eot,
    )

    labels = get_span_labels(make_span_collator(tool_bracket=True), seq)

    assert _SENTINELS[0] not in labels
    start = len(seq) - len(plain) - len(eot)
    assert labels[start : start + len(plain)] == plain


def test_span_without_tool_templates_trains_tool_response():
    """Without the pair, behavior is unchanged — this is the bug being fixed."""
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    payload = [_SENTINELS[0]]
    seq = flat(resp, tool_open, payload, tool_close, eot)

    labels = get_span_labels(make_span_collator(), seq)

    assert _SENTINELS[0] in labels


def test_final_assistant_turn_tool_response_is_masked():
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    payload = [_SENTINELS[0]]
    answer = [_SENTINELS[1]]
    seq = flat([_SENTINELS[2]], resp, tool_open, payload, tool_close, answer, eot)

    labels = get_span_labels(
        make_span_collator("final_assistant_turn", tool_bracket=True), seq
    )

    assert _SENTINELS[0] not in labels, "tool result must be masked"
    assert _SENTINELS[1] in labels, "final answer must stay trained"


# ---------------------------------------------------------------------------
# A bracket configured for a model that does not actually nest
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "train_target", ["all_assistant_turns", "final_assistant_turn"]
)
def test_bracket_is_inert_when_markers_never_appear(train_target):
    """The common case: the template simply never emits the bracket."""
    resp, eot = get_template_token_ids()
    call = [_SENTINELS[0]]
    answer = [_SENTINELS[1]]
    seq = flat(resp, call, answer, eot)

    with_bracket = get_span_labels(
        make_span_collator(train_target, tool_bracket=True), seq
    )
    without_bracket = get_span_labels(make_span_collator(train_target), seq)

    assert with_bracket == without_bracket


def test_bracket_is_inert_when_tool_result_sits_in_its_own_turn():
    """Separate-turn templates (e.g. Qwen3) emit the markers outside assistant spans.

    This test asserts that tool response regions remain masked even if the tool
    response prefix is provided for chat templates that do not nest. Re-masking only
    runs over assistant spans that were just unmasked, so the bracket is never even
    scanned.
    """
    resp, eot = get_template_token_ids()
    tool_open, tool_close = get_tool_template_token_ids()
    call = [_SENTINELS[0]]
    payload = [_SENTINELS[1]]
    answer = [_SENTINELS[2]]
    # ... <resp> call <eot> | <tool_open> payload <tool_close> | <resp> answer <eot>
    seq = flat(
        resp,
        call,
        eot,
        tool_open,
        payload,
        tool_close,
        resp,
        answer,
        eot,
    )

    with_bracket = get_span_labels(make_span_collator(tool_bracket=True), seq)
    without_bracket = get_span_labels(make_span_collator(), seq)

    assert with_bracket == without_bracket
    # The tool payload was already masked by span masking alone.
    assert _SENTINELS[1] not in without_bracket
    # Both assistant turns still train.
    assert _SENTINELS[0] in with_bracket
    assert _SENTINELS[2] in with_bracket


# ---------------------------------------------------------------------------
# Legacy instruction/response masking with a bracket configured
# ---------------------------------------------------------------------------


def test_legacy_instruction_response_accepts_the_bracket_but_never_applies_it():
    """A bracket set on the legacy path is tokenized and then ignored.

    ``torch_call`` only re-masks tool results on the two span targets, so a nested
    tool result stays in the loss here. The pair is accepted without complaint,
    which is what makes it easy to miss.
    """
    resp, _ = get_template_token_ids()
    inst = encode_template(_INST_STR)
    tool_open, tool_close = get_tool_template_token_ids()
    question = [_SENTINELS[0]]
    payload = [_SENTINELS[1]]
    answer = [_SENTINELS[2]]
    seq = flat(inst, question, resp, tool_open, payload, tool_close, answer)

    with_bracket = make_span_collator(
        "_legacy_instruction_response",
        tool_bracket=True,
        instruction_template=_INST_STR,
    )
    inner = with_bracket._default_collator
    assert inner.tool_response_token_ids == tool_open, "bracket is stored, not dropped"
    assert inner.end_of_tool_response_token_ids == tool_close

    without_bracket = TextCompletionsCollatorWithPadding(
        tokenizer=create_test_tokenizer()[0],
        response_template=_RESP_STR,
        instruction_template=_INST_STR,
        train_target="_legacy_instruction_response",
    )

    labels = get_span_labels(with_bracket, seq)

    assert labels == get_span_labels(without_bracket, seq), (
        "the bracket changed nothing"
    )
    assert _SENTINELS[0] not in labels, "the user turn is masked, as legacy intends"
    assert _SENTINELS[1] in labels, (
        "the nested tool result is still trained on despite the configured bracket"
    )
