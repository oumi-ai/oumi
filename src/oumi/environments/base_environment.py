# Copyright 2025 - Oumi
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

"""Abstract base class for tool environments."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

from oumi.core.configs.params.grounding_params import GroundingFact
from oumi.core.configs.params.tool_params import ToolParams
from oumi.core.types.tool_call import ToolResult
from oumi.environments.utils import describe_grounding_default


class PartialStepError(Exception):
    """Raised by `step()` when some calls succeeded before another one failed.

    ``results`` holds the calls that already produced a :class:`ToolResult`,
    keyed by their index in the batch that raised. A caller that would otherwise
    re-send the whole batch can keep those results and re-send only the calls
    that are missing, so a tool with side effects still executes each call once.
    Callers that do not handle it still see ``cause`` in the message.
    """

    def __init__(self, results: dict[int, ToolResult], cause: BaseException) -> None:
        """Record the per-call results produced before the failure."""
        super().__init__(str(cause))
        self.results = results
        self.cause = cause


class BaseEnvironment(ABC):
    """Abstract base class for tool environments."""

    tool_params_cls: type[ToolParams] = ToolParams

    @abstractmethod
    def step(self, calls: list[tuple[str, dict[str, Any]]]) -> list[ToolResult]:
        """Execute a batch of tool calls; returns results in the same order.

        An env that can fail after some calls of the batch already succeeded
        may raise :class:`PartialStepError` instead of the underlying error, so
        the caller can keep those results and re-send only the missing calls.
        """

    def requires_isolation(self) -> bool:
        """Whether this env must be rebuilt per sample to avoid cross-sample leakage.

        Default ``False`` — the env is safe to share across samples.
        Override and return ``True`` for envs carrying mutable per-sample
        state (e.g. stateful simulated tool execution).
        """
        return False

    def is_replayable(self) -> bool:
        """Whether this env's calls are safe to run more than once. Default True.

        Return False when calls have side effects outside the process (a live
        browser, a remote API). ``ConversationSynthesizer`` then routes such envs
        one call at a time, so a failed batch never re-runs calls that succeeded.
        """
        return True

    def close(self) -> None:
        """Release resources owned by this env. Default no-op.

        Counterpart to ``requires_isolation``: envs rebuilt per sample (e.g. a
        DB session) override this to release their resources at episode end.
        """
        return None

    def sample_grounding(
        self,
        n: int,
        *,
        rng: random.Random,
        tool_ids: set[str] | None = None,
    ) -> list[GroundingFact]:
        """Sample grounding facts from this environment. Default: ``[]``."""
        return []

    def describe_grounding(self, facts: list[GroundingFact]) -> str:
        """Render grounding facts as a bulleted markdown block."""
        return describe_grounding_default(facts)
