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

"""Simulated-user turns for oumi's multi-turn agent loop, in the stdlib so CI runs it.

The job names a user client class in ``$OUMI_USER_CLIENT_CLASS``, as
``module.Class`` on the rollout workers' import path. The multi-turn loop builds
it once per process, with no arguments, and asks it for the run's loop settings and
for each user message.
"""

import functools
import importlib
import os
from typing import Any, Final, Protocol

USER_CLIENT_CLASS_ENV: Final = "OUMI_USER_CLIENT_CLASS"
MULTITURN_AGENT_LOOP_NAME: Final = "oumi_multiturn_agent"

USER_TURNS_KEY: Final = "oumi_user_turns"
USER_ENDED_KEY: Final = "oumi_user_ended"
ASSISTANT_CAP_HIT_KEY: Final = "oumi_assistant_cap_hit"
SAMPLES_PER_EPISODE_KEY: Final = "oumi_samples_per_episode"
CONTEXT_EXHAUSTED_KEY: Final = "oumi_context_exhausted"


class UserClient(Protocol):
    """Plays the user for the multi-turn loop, called concurrently from threads."""

    def loop_settings(self) -> dict[str, Any]:
        """The run's settings, which the loop reads once per process.

        ``max_user_turns`` caps the user's messages, ``max_tokens_per_turn`` caps
        each assistant generation, and ``turn_limit_text`` replaces a reply that
        still calls tools at the assistant's turn cap.
        """
        ...

    def next_user_turn(
        self,
        *,
        session_id: str,
        messages: list[dict[str, Any]],
        metadata: dict[str, Any],
    ) -> str | None:
        """The user's next message, or None when the user ended the conversation.

        ``messages`` is the conversation so far, the assistant's replies without
        their reasoning, and ``metadata`` is the row's. A failure raises.
        """
        ...


@functools.cache
def load_user_client() -> UserClient:
    """The class named in ``$OUMI_USER_CLIENT_CLASS``, built once per process."""
    module_name, _, class_name = os.environ[USER_CLIENT_CLASS_ENV].rpartition(".")
    return getattr(importlib.import_module(module_name), class_name)()


def appended_tokens(stream: list[int], rendered: list[int]) -> list[int] | None:
    """The tokens a render of the whole conversation appends to the current sample.

    A chat template can rewrite earlier turns, such as dropping past reasoning, so
    a render that doesn't start with the sample's tokens gives None: it starts a
    new sample.
    """
    if rendered[: len(stream)] == stream:
        return rendered[len(stream) :]
    return None


def room_left(
    *,
    sample_prompt_tokens: int,
    sample_response_tokens: int,
    total_budget: int,
    response_budget: int,
) -> int:
    """The tokens the current sample can still take, never negative.

    The current sample always holds the whole conversation, so the first bound is
    the episode's room and the second is verl's padded response width.
    """
    return max(
        min(
            total_budget - sample_prompt_tokens - sample_response_tokens,
            response_budget - sample_response_tokens,
        ),
        0,
    )


def answer_only(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages as the user sees them: assistant replies without reasoning.

    The simulated user reads answers only, as it does in evaluation. The episode's
    own messages keep the reasoning, which the chat template needs to render them.
    """
    return [
        {
            **message,
            # A turn that only calls tools has no content.
            "content": (message.get("content") or "")
            .rpartition("</think>")[2]
            .lstrip(),
        }
        if message["role"] == "assistant"
        else message
        for message in messages
    ]
