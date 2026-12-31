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

"""Near-duplicate analyzer implementation."""

import numpy as np
import tiktoken
from pydantic import BaseModel, Field

from oumi.analyze.base import ConversationAnalyzer
from oumi.core.registry import register_sample_analyzer
from oumi.core.types.conversation import Conversation, Role

__all__ = ["NearDuplicateMetrics", "NearDuplicateAnalyzer"]

_PRIME = (1 << 31) - 1


class NearDuplicateMetrics(BaseModel):
    """Result model for finding near-duplicate conversations.

    Example:
        >>> result = NearDuplicateMetrics(
        ...     is_near_duplicate=True, duplicate_of=0, similarity=0.9
        ... )
        >>> print(result.duplicate_of)
        0
    """

    is_near_duplicate: bool = Field(
        description="True if the conversation is similar to an earlier one"
    )
    duplicate_of: int | None = Field(
        default=None,
        description="Index of the earlier conversation that this one duplicates",
    )
    similarity: float | None = Field(
        default=None,
        description="Estimated Jaccard similarity to the earlier conversation",
    )


@register_sample_analyzer("near_duplicates")
class NearDuplicateAnalyzer(ConversationAnalyzer[NearDuplicateMetrics]):
    """Analyzer that finds conversations that are near-duplicates of earlier ones.

    Compares the token n-grams of conversations with MinHash and locality-sensitive
    hashing, as in https://arxiv.org/abs/2107.06499, so the time grows linearly with
    the dataset size. System messages are ignored, since many datasets share them. The
    first conversation of a group of near-duplicates is not flagged.

    Example:
        >>> from oumi.analyze.analyzers.near_duplicates import NearDuplicateAnalyzer
        >>> from oumi.core.types.conversation import Conversation, Message, Role
        >>>
        >>> analyzer = NearDuplicateAnalyzer()
        >>> conversation = Conversation(messages=[
        ...     Message(role=Role.USER, content="What is the capital of France?"),
        ...     Message(role=Role.ASSISTANT, content="Paris."),
        ... ])
        >>> results = analyzer.analyze_batch([conversation, conversation])
        >>> print(results[1].duplicate_of)
        0

    Args:
        threshold: Minimum estimated Jaccard similarity of near-duplicates.
        ngram_size: Number of tokens in each n-gram.
        num_permutations: Number of MinHash permutations. More are more accurate.
        seed: Seed of the MinHash permutations.
    """

    _result_model = NearDuplicateMetrics

    def __init__(
        self,
        threshold: float = 0.8,
        ngram_size: int = 5,
        num_permutations: int = 128,
        seed: int = 0,
    ):
        """Initializes the analyzer."""
        if not 0 < threshold <= 1:
            raise ValueError(f"threshold must be in (0, 1]. Actual: {threshold}")
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be at least 1. Actual: {ngram_size}")
        self.threshold = threshold
        self.ngram_size = ngram_size
        # Splits languages other than English into fewer tokens than cl100k_base, so
        # that an n-gram covers a similar amount of text in most languages.
        self._tokenizer = tiktoken.get_encoding("o200k_base")
        rng = np.random.default_rng(seed)
        # The permutations overflow on purpose, which is faster than a modulo.
        int64 = np.iinfo(np.int64)
        self._a, self._b = rng.integers(
            int64.min, int64.max, size=(2, num_permutations, 1)
        )
        self._ngram_weights = rng.integers(1, _PRIME, size=ngram_size)
        # Use the fewest bands that still find 99% of pairs at the threshold.
        rows = next(
            r
            for r in (16, 8, 4, 2, 1)
            if num_permutations % r == 0
            and 1 - (1 - threshold**r) ** (num_permutations // r) >= 0.99
        )
        self._bands = [slice(i, i + rows) for i in range(0, num_permutations, rows)]

    @classmethod
    def get_config_schema(cls) -> dict:
        """Get JSON schema for NearDuplicateAnalyzer configuration."""
        return {
            "properties": {
                "threshold": {"type": "number", "default": 0.8},
                "ngram_size": {"type": "integer", "default": 5},
                "num_permutations": {"type": "integer", "default": 128},
                "seed": {"type": "integer", "default": 0},
            }
        }

    def _signature(self, conversation: Conversation) -> np.ndarray:
        text = " ".join(
            self.get_text_content(m)
            for m in conversation.messages
            if m.role != Role.SYSTEM
        ).lower()
        # Normalize whitespace, since it is part of the tokens.
        tokens = self._tokenizer.encode_ordinary(" ".join(text.split())) or [-1]
        n = min(self.ngram_size, len(tokens))
        ngrams = np.lib.stride_tricks.sliding_window_view(tokens, n)
        hashes = ngrams @ self._ngram_weights[:n] % _PRIME
        return (self._a * hashes + self._b).min(axis=1)

    def analyze(self, conversation: Conversation) -> NearDuplicateMetrics:
        """Analyze a single conversation, which has no earlier conversations."""
        return NearDuplicateMetrics(is_near_duplicate=False)

    def analyze_batch(
        self, conversations: list[Conversation]
    ) -> list[NearDuplicateMetrics]:
        """Finds the conversations that are near-duplicates of earlier ones.

        Args:
            conversations: All conversations to compare.

        Returns:
            Results for each conversation, in the same order.
        """
        signatures: list[np.ndarray] = []
        buckets: list[dict[bytes, list[int]]] = [{} for _ in self._bands]
        results = []
        for i, conversation in enumerate(conversations):
            signature = self._signature(conversation)
            signatures.append(signature)
            keys = [signature[band].tobytes() for band in self._bands]
            candidates = {
                j for bucket, key in zip(buckets, keys) for j in bucket.get(key, [])
            }
            # The most similar earlier conversation, or the first one if tied.
            similarity, duplicate_of = max(
                ((float(np.mean(signatures[j] == signature)), -j) for j in candidates),
                default=(0.0, 0),
            )
            if similarity >= self.threshold:
                results.append(
                    NearDuplicateMetrics(
                        is_near_duplicate=True,
                        duplicate_of=-duplicate_of,
                        similarity=similarity,
                    )
                )
                continue
            # Only originals are compared, so that groups of duplicates stay cheap.
            for bucket, key in zip(buckets, keys):
                bucket.setdefault(key, []).append(i)
            results.append(NearDuplicateMetrics(is_near_duplicate=False))
        return results
