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


class OumiMultiTurnAgentLoop(OumiMultiStepAgentLoop):
    """The multi-step loop, with the job's user client answering each final reply.

    It shares the multi-step loop's tools, parser and judge fields but runs the
    episode itself, so it can return several samples.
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

        messages = list(kwargs["raw_prompt"])
        agent_data = AgentData(
            messages=messages,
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
        tools = [tool.tool_schema for tool in self.tools.values()]
        # The whole conversation's tokens, ending with the assistant's turn start.
        render = functools.partial(
            asyncio.to_thread,
            self.continuous_token_builder.build_initial_tokens,
            tools=self.tool_schemas,
        )

        def new_sample(prompt_ids: list[int]) -> AgentLoopOutput:
            return AgentLoopOutput(
                prompt_ids=prompt_ids,
                response_ids=[],
                response_mask=[],
                response_logprobs=[],
                metrics={},
                extra_fields={},
            )

        def room() -> int:
            return room_left(
                sample_prompt_tokens=len(samples[-1].prompt_ids),
                sample_response_tokens=len(samples[-1].response_ids),
                total_budget=self.prompt_length,
                response_budget=self.response_length,
            )

        def append(
            token_ids: list[int], *, sampled: bool, logprobs: list[float] | None = None
        ) -> None:
            """Appends tokens to the current sample; only sampled ones are trained."""
            samples[-1].response_ids += token_ids
            samples[-1].response_mask += [int(sampled)] * len(token_ids)
            samples[-1].response_logprobs += logprobs or [0.0] * len(token_ids)

        opening = await render(messages)
        if len(opening) >= self.prompt_length:
            raise RuntimeError(
                f"The opening prompt has {len(opening)} tokens, which leaves no room "
                f"to generate within rollout.prompt_length ({self.prompt_length})."
            )
        samples = [new_sample(opening)]
        user_turns = sum(message["role"] == "user" for message in messages)
        assistant_turns = malformed_calls = dropped_calls = 0
        user_ended = cap_hit = context_exhausted = False
        while True:
            sample = samples[-1]
            max_tokens = min(settings["max_tokens_per_turn"], room())
            if max_tokens == 0:
                context_exhausted = True
                break
            output = await self.server_manager.generate(
                request_id=agent_data.request_id,
                prompt_ids=sample.prompt_ids + sample.response_ids,
                sampling_params={**sampling_params, "max_tokens": max_tokens},
            )
            # A sample with no sampled token can't carry a reward.
            if not output.token_ids:
                raise RuntimeError("The rollout server returned no tokens for a turn.")
            # In sync mode the weights don't change during an episode, so the first
            # generation's fields, such as the weights' step, hold for the sample.
            sample.extra_fields = output.extra_fields | sample.extra_fields
            append(output.token_ids, sampled=True, logprobs=output.log_probs)
            assistant_turns += 1
            content, agent_data.tool_calls = await self.tool_parser.extract_tool_calls(
                output.token_ids, tools
            )
            # The template writes the turn's closing token itself, so content that
            # kept the model's would render it twice.
            for token in self.tokenizer.all_special_tokens:
                content = content.replace(token, "")
            messages.append(self._build_assistant_message(content, agent_data))

            calls = agent_data.tool_calls
            # The limit sent, since the sample's room can be below the per-turn cap.
            cut_off = len(output.token_ids) >= max_tokens
            # A call cut short by the limit doesn't count as malformed.
            if not cut_off:
                malformed, dropped = call_problems(
                    self.tokenizer.decode(output.token_ids),
                    getattr(self.tool_parser, "tool_call_start_token", None),
                    len(calls),
                    self.max_parallel_calls,
                )
                malformed_calls += malformed
                dropped_calls += dropped
            if calls and (not self.tools or cut_off):
                break
            if calls and not (
                self.max_assistant_turns and assistant_turns >= self.max_assistant_turns
            ):
                calls = calls[: self.max_parallel_calls]
                responses = await asyncio.gather(
                    *(
                        self._call_tool(call, agent_data.tools_kwargs, agent_data)
                        for call in calls
                    )
                )
                for call, (response, _, _) in zip(calls, responses, strict=True):
                    message = {"role": "tool", "content": response.text or ""}
                    if call.tool_call_id is not None:
                        message["tool_call_id"] = call.tool_call_id
                    messages.append(message)
            else:
                if calls:
                    messages[-1] = {
                        "role": "assistant",
                        "content": settings["turn_limit_text"],
                    }
                    cap_hit = True
                if user_turns >= settings["max_user_turns"]:
                    break
                reply = await asyncio.to_thread(
                    load_user_client().next_user_turn,
                    session_id=f"{kwargs['uid']}_{kwargs['session_id']}",
                    messages=answer_only(messages),
                    # A row may have no metadata.
                    metadata=json.loads(kwargs["extra_info"].get("metadata") or "{}"),
                )
                if reply is None:
                    user_ended = True
                    break
                messages.append({"role": "user", "content": reply})
                assistant_turns = 0

            rendered = await render(messages)
            appended = appended_tokens(
                sample.prompt_ids + sample.response_ids, rendered
            )
            if appended is None:
                # A new sample needs room for at least one sampled token.
                if len(rendered) >= self.prompt_length:
                    context_exhausted = True
                    break
                samples.append(new_sample(rendered))
            elif len(appended) > room():
                context_exhausted = True
                break
            else:
                append(appended, sampled=False)
            # Counted here, so a user message that didn't fit in a sample is left out.
            user_turns += messages[-1]["role"] == "user"

        # As verl's loop returns them, so the judge sees a tool's failure flag. The
        # episode's own fields win.
        samples[-1].extra_fields = agent_data.extra_fields | samples[-1].extra_fields
        samples[-1].extra_fields |= {
            **self._judge_fields(messages, None),
            MALFORMED_CALLS_KEY: malformed_calls,
            DROPPED_CALLS_KEY: dropped_calls,
            USER_TURNS_KEY: user_turns,
            USER_ENDED_KEY: user_ended,
            ASSISTANT_CAP_HIT_KEY: cap_hit,
            SAMPLES_PER_EPISODE_KEY: len(samples),
            CONTEXT_EXHAUSTED_KEY: context_exhausted,
        }
        for sample in samples:
            sample.num_turns = len(messages)
            if not sampling_params.get("logprobs"):
                sample.response_logprobs = None
        return samples
