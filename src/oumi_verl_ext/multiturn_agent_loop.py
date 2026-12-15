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

"""oumi's multi-turn agent loop: the model holds a conversation with a simulated user.

After each reply without a tool call, the job's user client writes the next user
message, until the user ends the conversation or a turn limit is reached. Within
each assistant turn the model calls tools as in the multi-step loop.

The episode copies the turn rules of the evaluation it trains for. It renders the
whole conversation before each assistant turn and keeps one verl sample while each
render extends the last one. A render that rewrites earlier turns, such as one
that drops past reasoning, starts a new sample.

verl imports it in its rollout workers, so it imports only verl, the standard
library and ``oumi_verl_ext``.
"""

import asyncio
import functools
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any
from uuid import uuid4

from verl.experimental.agent_loop.agent_loop import (  # pyright: ignore[reportMissingImports]
    AgentLoopOutput,
)
from verl.experimental.agent_loop.tool_agent_loop import (  # pyright: ignore[reportMissingImports]
    AgentData,
)

from oumi_verl_ext.multistep_agent_loop import OumiMultiStepAgentLoop
from oumi_verl_ext.tool_episode import (
    DROPPED_CALLS_KEY,
    MALFORMED_CALLS_KEY,
    call_problems,
    judge_transcript,
)
from oumi_verl_ext.user_episode import (
    ASSISTANT_CAP_HIT_KEY,
    CONTEXT_EXHAUSTED_KEY,
    SAMPLES_PER_EPISODE_KEY,
    USER_ENDED_KEY,
    USER_TURNS_KEY,
    answer_only,
    appended_tokens,
    load_user_client,
    room_left,
)


# The settings hold for the whole run, so each process caches them.
@functools.cache
def _loop_settings() -> dict[str, Any]:
    return load_user_client().loop_settings()


class _Step(Enum):
    """The episode's next step: two of verl's tool-loop states, then the user's."""

    GENERATING = "generating"
    PROCESSING_TOOLS = "processing_tools"
    INTERACTING = "interacting"


class _End(Enum):
    """Why the episode ended."""

    UNRUNNABLE_CALLS = "unrunnable_calls"
    MAX_USER_TURNS = "max_user_turns"
    USER_ENDED = "user_ended"
    CONTEXT_EXHAUSTED = "context_exhausted"


@dataclass
class _Episode:
    """One episode's state. ``data`` holds the messages and the reply's calls.

    The turn counts stay off ``data``, which verl hands to each tool call.
    """

    data: AgentData
    samples: list[AgentLoopOutput]
    settings: dict[str, Any]
    sampling_params: dict[str, Any]
    session_id: str
    metadata_json: str | None
    user_turns: int
    assistant_turns: int = 0
    cap_hit: bool = False
    malformed_calls: int = 0
    dropped_calls: int = 0


def _new_sample(prompt_ids: list[int]) -> AgentLoopOutput:
    return AgentLoopOutput(
        prompt_ids=prompt_ids,
        response_ids=[],
        response_mask=[],
        response_logprobs=[],
        metrics={},
        extra_fields={},
    )


def _append(
    sample: AgentLoopOutput,
    token_ids: list[int],
    *,
    sampled: bool,
    logprobs: list[float] | None = None,
) -> None:
    """Appends tokens to a sample; only sampled ones are trained."""
    sample.response_ids += token_ids
    sample.response_mask += [int(sampled)] * len(token_ids)
    sample.response_logprobs += logprobs or [0.0] * len(token_ids)


class OumiMultiTurnAgentLoop(OumiMultiStepAgentLoop):
    """The multi-step loop, with the job's user client answering each final reply.

    It shares the multi-step loop's tools and parser but runs the episode itself, so
    it can return several samples: verl's own states keep one token stream that only
    grows. The episode moves between three steps:

    - GENERATING: the model replies. Calls go to PROCESSING_TOOLS, unless the
      assistant is at its turn cap; a reply without calls goes to INTERACTING.
    - PROCESSING_TOOLS: the tools answer, then the model replies again.
    - INTERACTING: the user answers, then the model replies again.
    """

    async def run(
        self, sampling_params: dict[str, Any], **kwargs: Any
    ) -> list[AgentLoopOutput]:
        """Runs a simulated-user episode, returning one output per sample.

        The last output carries the judge's transcript, the tools and the episode's
        counts. A user client failure raises, as does an opening prompt with no
        room to generate or a generation with no tokens, so the episode leaves no
        sample.
        """
        trainer = self.config.trainer
        if not (trainer.use_v1 and trainer.v1.trainer_mode == "sync"):
            raise RuntimeError(
                "Simulated-user turns need verl's V1 trainer in sync mode."
            )
        if (
            self.prompt_length
            < self.data_config.max_prompt_length + self.response_length
        ):
            raise RuntimeError(
                "Simulated-user runs need rollout.prompt_length to hold a whole "
                "conversation: at least data.max_prompt_length + "
                "rollout.response_length."
            )
        settings = await asyncio.to_thread(_loop_settings)

        data = AgentData(
            messages=list(kwargs["raw_prompt"]),
            image_data=None,
            video_data=None,
            audio_data=None,
            mm_processor_kwargs=None,
            metrics={},
            request_id=uuid4().hex,
            # As in the multi-step loop, parquet can read a row's tools_kwargs as None.
            tools_kwargs=kwargs.get("tools_kwargs") or {},
        )
        # As verl's loop does, so a model that doesn't end its turn after a call
        # stops.
        if self.tool_parser.stop_token_ids:
            stop_token_ids = list(
                set(
                    (sampling_params.get("stop_token_ids") or [])
                    + self.tool_parser.stop_token_ids
                )
            )
            sampling_params = {**sampling_params, "stop_token_ids": stop_token_ids}

        opening = await self._render(data.messages)
        if len(opening) >= self.prompt_length:
            raise RuntimeError(
                f"The opening prompt has {len(opening)} tokens, which leaves no room "
                f"to generate within rollout.prompt_length ({self.prompt_length})."
            )
        episode = _Episode(
            data=data,
            samples=[_new_sample(opening)],
            settings=settings,
            sampling_params=sampling_params,
            session_id=f"{kwargs['uid']}_{kwargs['session_id']}",
            metadata_json=kwargs["extra_info"].get("metadata"),
            user_turns=sum(message["role"] == "user" for message in data.messages),
        )

        steps = {
            _Step.GENERATING: self._generate_turn,
            _Step.PROCESSING_TOOLS: self._run_tools,
            _Step.INTERACTING: self._ask_user,
        }
        step: _Step | _End = _Step.GENERATING
        while isinstance(step, _Step):
            step = await steps[step](episode)
        end = step

        samples = episode.samples
        # As verl's loop returns them, so the judge sees a tool's failure flag. The
        # episode's own fields win.
        samples[-1].extra_fields = data.extra_fields | samples[-1].extra_fields
        samples[-1].extra_fields |= {
            "oumi_tool_transcript_json": json.dumps(
                judge_transcript(data.messages, None, self.tokenizer.all_special_tokens)
            ),
            "oumi_tool_schemas_json": json.dumps(self.tool_schemas),
            MALFORMED_CALLS_KEY: episode.malformed_calls,
            DROPPED_CALLS_KEY: episode.dropped_calls,
            USER_TURNS_KEY: episode.user_turns,
            USER_ENDED_KEY: end is _End.USER_ENDED,
            ASSISTANT_CAP_HIT_KEY: episode.cap_hit,
            SAMPLES_PER_EPISODE_KEY: len(samples),
            CONTEXT_EXHAUSTED_KEY: end is _End.CONTEXT_EXHAUSTED,
        }
        for sample in samples:
            sample.num_turns = len(data.messages)
            if not sampling_params.get("logprobs"):
                sample.response_logprobs = None
        return samples

    async def _generate_turn(self, episode: _Episode) -> _Step | _End:
        """The model replies; its calls decide the next step."""
        data, sample = episode.data, episode.samples[-1]
        max_tokens = min(episode.settings["max_tokens_per_turn"], self._room(episode))
        if max_tokens == 0:
            return _End.CONTEXT_EXHAUSTED
        output = await self.server_manager.generate(
            request_id=data.request_id,
            prompt_ids=sample.prompt_ids + sample.response_ids,
            sampling_params={**episode.sampling_params, "max_tokens": max_tokens},
        )
        # A sample with no sampled token can't carry a reward.
        if not output.token_ids:
            raise RuntimeError("The rollout server returned no tokens for a turn.")
        # In sync mode the weights don't change during an episode, so the first
        # generation's fields, such as the weights' step, hold for the sample.
        sample.extra_fields = output.extra_fields | sample.extra_fields
        _append(sample, output.token_ids, sampled=True, logprobs=output.log_probs)
        episode.assistant_turns += 1
        content, data.tool_calls = await self.tool_parser.extract_tool_calls(
            output.token_ids, [tool.tool_schema for tool in self.tools.values()]
        )
        # The template writes the turn's closing token itself, so content that
        # kept the model's would render it twice.
        for token in self.tokenizer.all_special_tokens:
            content = content.replace(token, "")
        data.messages.append(self._build_assistant_message(content, data))

        # The limit sent, since the sample's room can be below the per-turn cap.
        cut_off = len(output.token_ids) >= max_tokens
        # A call cut short by the limit doesn't count as malformed.
        if not cut_off:
            malformed, dropped = call_problems(
                self.tokenizer.decode(output.token_ids),
                getattr(self.tool_parser, "tool_call_start_token", None),
                len(data.tool_calls),
                self.max_parallel_calls,
            )
            episode.malformed_calls += malformed
            episode.dropped_calls += dropped
        if not data.tool_calls:
            return _Step.INTERACTING
        if not self.tools or cut_off:
            return _End.UNRUNNABLE_CALLS
        if (
            self.max_assistant_turns
            and episode.assistant_turns >= self.max_assistant_turns
        ):
            # As eval does at the cap: the reply becomes the turn-limit text.
            data.messages[-1] = {
                "role": "assistant",
                "content": episode.settings["turn_limit_text"],
            }
            episode.cap_hit = True
            return _Step.INTERACTING
        return _Step.PROCESSING_TOOLS

    async def _run_tools(self, episode: _Episode) -> _Step | _End:
        """The tools answer the reply's calls."""
        data = episode.data
        calls = data.tool_calls[: self.max_parallel_calls]
        responses = await asyncio.gather(
            *(self._call_tool(call, data.tools_kwargs, data) for call in calls)
        )
        for call, (response, _, _) in zip(calls, responses, strict=True):
            message = {"role": "tool", "content": response.text or ""}
            if call.tool_call_id is not None:
                message["tool_call_id"] = call.tool_call_id
            data.messages.append(message)
        if not await self._fit(episode):
            return _End.CONTEXT_EXHAUSTED
        return _Step.GENERATING

    async def _ask_user(self, episode: _Episode) -> _Step | _End:
        """The user answers the reply, or ends the conversation."""
        data = episode.data
        if episode.user_turns >= episode.settings["max_user_turns"]:
            return _End.MAX_USER_TURNS
        reply = await asyncio.to_thread(
            load_user_client().next_user_turn,
            session_id=episode.session_id,
            messages=answer_only(data.messages),
            # A row may have no metadata.
            metadata=json.loads(episode.metadata_json or "{}"),
        )
        if reply is None:
            return _End.USER_ENDED
        data.messages.append({"role": "user", "content": reply})
        episode.assistant_turns = 0
        if not await self._fit(episode):
            return _End.CONTEXT_EXHAUSTED
        # Counted once it fits, so a user message that didn't fit is left out.
        episode.user_turns += 1
        return _Step.GENERATING

    async def _fit(self, episode: _Episode) -> bool:
        """Adds the new messages' tokens to the samples; False when they don't fit.

        They extend the current sample when the render starts with it, and
        otherwise start a new sample.
        """
        sample = episode.samples[-1]
        rendered = await self._render(episode.data.messages)
        appended = appended_tokens(sample.prompt_ids + sample.response_ids, rendered)
        if appended is None:
            # A new sample needs room for at least one sampled token.
            if len(rendered) >= self.prompt_length:
                return False
            episode.samples.append(_new_sample(rendered))
        elif len(appended) > self._room(episode):
            return False
        else:
            _append(sample, appended, sampled=False)
        return True

    async def _render(self, messages: list[dict[str, Any]]) -> list[int]:
        """The whole conversation's tokens, ending with the assistant's turn start."""
        return await asyncio.to_thread(
            self.continuous_token_builder.build_initial_tokens,
            messages,
            tools=self.tool_schemas,
        )

    def _room(self, episode: _Episode) -> int:
        sample = episode.samples[-1]
        return room_left(
            sample_prompt_tokens=len(sample.prompt_ids),
            sample_response_tokens=len(sample.response_ids),
            total_budget=self.prompt_length,
            response_budget=self.response_length,
        )
