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

"""Instruction-following difficulty analyzer implementation."""

import math
from typing import Any

from pydantic import BaseModel, Field

from oumi.analyze.base import ConversationAnalyzer
from oumi.core.registry import register_sample_analyzer
from oumi.core.types.conversation import Conversation, Role

__all__ = ["IfdAnalyzerConfig", "IfdMetrics", "IfdAnalyzer"]


class IfdAnalyzerConfig(BaseModel):
    """Configuration for IfdAnalyzer."""

    model_name: str = Field(
        default="openai-community/gpt2",
        description="HuggingFace causal language model that scores the responses",
    )
    batch_size: int = Field(default=8, description="Conversations scored at once")
    max_length: int = Field(
        default=1024, description="Maximum tokens of the prompt and response"
    )


class IfdMetrics(BaseModel):
    """Result model for the instruction-following difficulty of a conversation.

    Example:
        >>> result = IfdMetrics(ifd_score=0.8, response_perplexity=20.0)
        >>> print(result.ifd_score)
        0.8
    """

    ifd_score: float | None = Field(
        default=None,
        description=(
            "Perplexity of the last assistant message given the earlier messages, "
            "divided by its perplexity alone. None if there's nothing to compare"
        ),
    )
    response_perplexity: float | None = Field(
        default=None,
        description="Perplexity of the last assistant message alone",
    )


@register_sample_analyzer("ifd")
class IfdAnalyzer(ConversationAnalyzer[IfdMetrics]):
    """Scores how much the prompt helps a small model predict the response.

    The instruction-following difficulty (IFD) is the perplexity of the last assistant
    message given the earlier messages, divided by its perplexity alone. Training on
    the conversations with the highest scores below 1 can match training on the whole
    dataset, and a small model like GPT-2 ranks them about as well as a large one
    (https://arxiv.org/abs/2402.00530). A score of 1 or more means that the prompt
    doesn't help, which often means that the response doesn't answer it.

    Example:
        >>> from oumi.analyze.analyzers.ifd import IfdAnalyzer
        >>>
        >>> analyzer = IfdAnalyzer.from_config({"model_name": "openai-community/gpt2"})
        >>> results = analyzer.analyze_batch(conversations)  # doctest: +SKIP

    Args:
        model: Causal language model that scores the responses.
        tokenizer: Tokenizer of the model.
        batch_size: Number of conversations scored at once.
        max_length: Maximum number of tokens of the prompt and response. The start
            of the prompt is cut if needed.
    """

    _result_model = IfdMetrics

    @classmethod
    def get_config_schema(cls) -> dict[str, Any]:
        """Get JSON schema for this analyzer's configuration."""
        return IfdAnalyzerConfig.model_json_schema()

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "IfdAnalyzer":
        """Create an IfdAnalyzer from a config dictionary.

        Args:
            config: See ``IfdAnalyzerConfig`` for supported keys.

        Returns:
            IfdAnalyzer instance with the model loaded.
        """
        # Imported here, since loading torch slows down every `oumi analyze`.
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cfg = IfdAnalyzerConfig(**config)
        device_map = "cuda" if torch.cuda.is_available() else None
        return cls(
            model=AutoModelForCausalLM.from_pretrained(
                cfg.model_name, device_map=device_map
            ),
            tokenizer=AutoTokenizer.from_pretrained(cfg.model_name),
            batch_size=cfg.batch_size,
            max_length=cfg.max_length,
        )

    def __init__(
        self, model: Any, tokenizer: Any, batch_size: int = 8, max_length: int = 1024
    ):
        """Initialize the analyzer."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if max_length < 2:
            raise ValueError("max_length must be at least 2.")
        start_token_id = (
            tokenizer.bos_token_id
            if tokenizer.bos_token_id is not None
            else tokenizer.eos_token_id
        )
        if start_token_id is None:
            raise ValueError(
                "Tokenizer must define either bos_token_id or eos_token_id."
            )
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_length = max_length
        # Without it, the first token of a response couldn't be scored.
        self._start_ids = [start_token_id]

    def _split(self, conversation: Conversation) -> tuple[list[int], list[int]] | None:
        """Returns the token ids of the prompt and of the last assistant message."""
        messages = conversation.messages
        last = max(
            (i for i, m in enumerate(messages) if m.role == Role.ASSISTANT),
            default=None,
        )
        if last is None:
            return None
        prompt = "\n\n".join(self.get_text_content(m) for m in messages[:last])
        response = self.get_text_content(messages[last])
        prompt_ids = self.tokenizer.encode(prompt + "\n\n", add_special_tokens=False)
        response_ids = self.tokenizer.encode(response, add_special_tokens=False)
        response_ids = response_ids[: self.max_length // 2]
        if not prompt.strip() or not response_ids:
            return None
        prompt_budget = self.max_length - len(response_ids) - 1
        truncated_prompt = prompt_ids[-prompt_budget:] if prompt_budget > 0 else []
        return truncated_prompt, response_ids

    def _mean_losses(self, sequences: list[tuple[list[int], list[int]]]) -> list[float]:
        """Returns the mean loss of the targets of every (prefix, targets) pair."""
        import torch

        ids = [self._start_ids + prefix + targets for prefix, targets in sequences]
        # Padding on the right doesn't change the losses of causal models.
        input_ids = torch.full((len(ids), max(map(len, ids))), self._start_ids[0])
        labels = torch.full_like(input_ids, -100)
        for row, ((prefix, targets), x) in enumerate(zip(sequences, ids)):
            input_ids[row, : len(x)] = torch.tensor(x)
            labels[row, len(x) - len(targets) : len(x)] = torch.tensor(targets)
        device = self.model.device
        with torch.no_grad():
            logits = self.model(input_ids=input_ids.to(device)).logits[:, :-1]
        labels = labels[:, 1:].to(device)
        losses = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2).float(), labels, reduction="none"
        )
        return (losses.sum(dim=1) / (labels != -100).sum(dim=1)).tolist()

    def analyze(self, conversation: Conversation) -> IfdMetrics:
        """Score a single conversation."""
        return self.analyze_batch([conversation])[0]

    def analyze_batch(self, conversations: list[Conversation]) -> list[IfdMetrics]:
        """Score the last assistant message of every conversation.

        Args:
            conversations: The conversations to score.

        Returns:
            Results for each conversation, in the same order.
        """
        splits = [self._split(c) for c in conversations]
        scored = [s for s in splits if s is not None]
        losses: list[tuple[float, float]] = []
        for start in range(0, len(scored), self.batch_size):
            batch = scored[start : start + self.batch_size]
            conditioned = self._mean_losses(batch)
            alone = self._mean_losses([([], response) for _, response in batch])
            losses.extend(zip(conditioned, alone))
        results = []
        it = iter(losses)
        for split in splits:
            if split is None:
                results.append(IfdMetrics())
                continue
            conditioned, alone = next(it)
            results.append(
                IfdMetrics(
                    ifd_score=math.exp(conditioned - alone),
                    response_perplexity=math.exp(alone),
                )
            )
        return results
