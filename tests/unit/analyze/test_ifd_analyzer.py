# Copyright 2026 - Oumi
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

"""Tests for IfdAnalyzer."""

import math
import subprocess
import sys
from unittest.mock import patch

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from oumi.analyze import create_analyzer_from_config
from oumi.analyze.analyzers.ifd import IfdAnalyzer
from oumi.core.types.conversation import Conversation, Message, Role


@pytest.fixture(scope="module")
def analyzer() -> IfdAnalyzer:
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained("openai-community/gpt2")
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
    )
    return IfdAnalyzer(LlamaForCausalLM(config), tokenizer, batch_size=2)


def _conversation(*contents: str) -> Conversation:
    roles = [Role.USER, Role.ASSISTANT] * len(contents)
    return Conversation(
        messages=[Message(role=r, content=c) for r, c in zip(roles, contents)]
    )


def _loss(analyzer: IfdAnalyzer, prefix: str, response: str) -> float:
    encode = analyzer.tokenizer.encode
    prefix_ids = [analyzer.tokenizer.eos_token_id] + encode(prefix)
    input_ids = torch.tensor([prefix_ids + encode(response)])
    labels = input_ids.clone()
    labels[0, : len(prefix_ids)] = -100
    with torch.no_grad():
        return analyzer.model(input_ids=input_ids, labels=labels).loss.item()


def test_ifd_score(analyzer):
    conversation = _conversation("Hi", "Hello!", "What is 2 + 2?", "It is 4.")

    result = analyzer.analyze(conversation)

    conditioned = _loss(analyzer, "Hi\n\nHello!\n\nWhat is 2 + 2?\n\n", "It is 4.")
    alone = _loss(analyzer, "", "It is 4.")
    assert result.ifd_score == pytest.approx(math.exp(conditioned - alone), rel=1e-4)
    assert result.response_perplexity == pytest.approx(math.exp(alone), rel=1e-4)


def test_batches_match_single_conversations(analyzer):
    conversations = [
        _conversation("Short question?", "Answer."),
        Conversation(messages=[Message(role=Role.ASSISTANT, content="Hi")]),
        _conversation("A much longer question about many things?", "A long answer."),
        _conversation("Last one", "Done"),
    ]

    results = analyzer.analyze_batch(conversations)

    assert results[1].ifd_score is None
    for i in (0, 2, 3):
        single = analyzer.analyze(conversations[i]).ifd_score
        assert results[i].ifd_score == pytest.approx(single, rel=1e-4)


@pytest.mark.parametrize(
    "conversation",
    [
        Conversation(messages=[Message(role=Role.USER, content="No answer")]),
        _conversation(" ", "An answer to nothing."),
        _conversation("A question", ""),
    ],
)
def test_nothing_to_score(analyzer, conversation):
    result = analyzer.analyze(conversation)
    assert result.ifd_score is None and result.response_perplexity is None


def test_long_conversations_are_truncated(analyzer):
    analyzer = IfdAnalyzer(analyzer.model, analyzer.tokenizer, max_length=16)
    conversation = _conversation("word " * 100 + "end", "answer " * 100)

    split = analyzer._split(conversation)

    assert split is not None
    prompt_ids, response_ids = split
    assert len(prompt_ids) + len(response_ids) + 1 == 16
    assert analyzer.tokenizer.decode(prompt_ids).endswith("end\n\n")
    assert analyzer.analyze(conversation).ifd_score is not None


@pytest.mark.parametrize("cuda, device_map", [(False, None), (True, "cuda")])
def test_from_config(cuda, device_map):
    with (
        patch("torch.cuda.is_available", return_value=cuda),
        patch("transformers.AutoModelForCausalLM.from_pretrained") as model,
        patch("transformers.AutoTokenizer.from_pretrained") as tokenizer,
    ):
        analyzer = create_analyzer_from_config(
            "ifd", {"model_name": "my-model", "batch_size": 4}
        )

    model.assert_called_once_with("my-model", device_map=device_map)
    tokenizer.assert_called_once_with("my-model")
    assert isinstance(analyzer, IfdAnalyzer)
    assert analyzer.batch_size == 4


def test_importing_does_not_load_torch():
    # torch is slow to import, and only needed once the analyzer is used.
    code = "import sys, oumi.analyze; assert 'torch' not in sys.modules"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
