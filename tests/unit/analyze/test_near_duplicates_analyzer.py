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

"""Tests for NearDuplicateAnalyzer."""

import random

import pytest

from oumi.analyze import create_analyzer_from_config
from oumi.analyze.analyzers.near_duplicates import NearDuplicateAnalyzer
from oumi.core.types.conversation import Conversation, Message, Role

_WORDS = [f"word{i}" for i in range(1000)]


def _text(seed: int, num_words: int = 100) -> list[str]:
    return random.Random(seed).choices(_WORDS, k=num_words)


def _conversation(words: list[str], system: str | None = None) -> Conversation:
    messages = [Message(role=Role.SYSTEM, content=system)] if system else []
    half = len(words) // 2
    messages += [
        Message(role=Role.USER, content=" ".join(words[:half])),
        Message(role=Role.ASSISTANT, content=" ".join(words[half:])),
    ]
    return Conversation(messages=messages)


def _flags(results) -> list[int | None]:
    return [r.duplicate_of if r.is_near_duplicate else None for r in results]


def test_finds_near_duplicates_of_the_first_conversation():
    original = _text(0)
    edited = list(original)
    edited[50] = "changed"
    conversations = [
        _conversation(original),
        _conversation(_text(1)),
        _conversation(edited),
        _conversation(original, system="A different system prompt."),
        _conversation(original),
    ]

    results = NearDuplicateAnalyzer().analyze_batch(conversations)

    assert _flags(results) == [None, None, 0, 0, 0]
    assert results[2].similarity is not None and 0.8 <= results[2].similarity < 1
    assert results[4].similarity == 1.0


@pytest.mark.parametrize("first_char", [0x4E00, 0x30A0])
def test_languages_without_spaces(first_char):
    # Chinese and Japanese (Katakana) text, which have no spaces between words.
    chars = [chr(first_char + i) for i in range(90)]
    original = "".join(random.Random(0).choices(chars, k=100))
    edited = original[:50] + chr(first_char + 95) + original[51:]
    conversations = [
        Conversation(messages=[Message(role=Role.USER, content=text)])
        for text in [original, "".join(random.Random(1).choices(chars, k=100)), edited]
    ]

    assert _flags(NearDuplicateAnalyzer().analyze_batch(conversations)) == [
        None,
        None,
        0,
    ]


def test_system_prompts_are_ignored():
    system = " ".join(_text(2, num_words=2000))
    conversations = [
        _conversation(_text(0), system=system),
        _conversation(_text(1), system=system),
    ]

    assert _flags(NearDuplicateAnalyzer().analyze_batch(conversations)) == [None, None]


@pytest.mark.parametrize("threshold,expected", [(0.25, [None, 0]), (0.5, [None, None])])
def test_threshold(threshold, expected):
    # The word sets have a Jaccard similarity of 50 / 150.
    original = [f"a{i}" for i in range(100)]
    conversations = [
        _conversation(original),
        _conversation(original[:50] + [f"b{i}" for i in range(50)]),
    ]

    analyzer = NearDuplicateAnalyzer(threshold=threshold, ngram_size=1)
    assert _flags(analyzer.analyze_batch(conversations)) == expected


def test_short_and_empty_conversations():
    conversations = [
        _conversation(["hi"]),
        _conversation(["hello"]),
        _conversation(["Hi"]),
        Conversation(messages=[]),
        Conversation(messages=[]),
    ]

    assert _flags(NearDuplicateAnalyzer().analyze_batch(conversations)) == [
        None,
        None,
        0,
        None,
        3,
    ]


def test_single_conversation_is_not_a_duplicate():
    result = NearDuplicateAnalyzer().analyze(_conversation(_text(0)))
    assert not result.is_near_duplicate


def test_from_config():
    analyzer = create_analyzer_from_config("near_duplicates", {"threshold": 0.9})

    assert isinstance(analyzer, NearDuplicateAnalyzer)
    assert analyzer.threshold == 0.9


@pytest.mark.parametrize("threshold", [0, 1.5])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError, match="threshold must be in"):
        NearDuplicateAnalyzer(threshold=threshold)
