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

import copy
from typing import Any

from typing_extensions import override

from oumi.core.configs import GenerationParams, ModelParams, RemoteParams
from oumi.core.types.conversation import Conversation
from oumi.inference.remote_inference_engine import RemoteInferenceEngine
from oumi.utils.logging import logger

# OpenAI reasoning models, which don't support logit_bias.
# Reference: https://platform.openai.com/docs/guides/reasoning
_REASONING_MODEL_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")

# Reasoning models whose default reasoning_effort is "none". They accept any
# temperature while not reasoning; every other reasoning model only accepts 1.0.
_NO_REASONING_BY_DEFAULT_PREFIXES = ("gpt-5.1", "gpt-5.2", "gpt-5.4")

# Reasoning models that reject function tools on chat completions unless
# reasoning_effort is "none".
_TOOLS_WITHOUT_REASONING_PREFIXES = ("gpt-5.6", "gpt-6")


def _is_reasoning_model(model_name: str) -> bool:
    """Check if a model is an OpenAI reasoning model.

    Reasoning models don't support logit_bias.

    Args:
        model_name: The name of the model to check.

    Returns:
        True if the model is a reasoning model, False otherwise.
    """
    return model_name.startswith(_REASONING_MODEL_PREFIXES)


def _requires_default_temperature(model_name: str) -> bool:
    """Check if a model only accepts temperature=1.0 at its default reasoning effort.

    Args:
        model_name: The name of the model to check.

    Returns:
        True if any other temperature is rejected, False otherwise.
    """
    return _is_reasoning_model(model_name) and not model_name.startswith(
        _NO_REASONING_BY_DEFAULT_PREFIXES
    )


# Blocklist of OpenAI model prefixes that are not chat models.
# OpenAI's /v1/models endpoint does not expose a "type" or "capability" field,
# so prefix matching is the only reliable heuristic.
# This list needs updating when OpenAI adds new non-chat model families.
# Reference: https://platform.openai.com/docs/models
_NON_CHAT_PREFIXES = (
    "babbage-",
    "dall-e-",
    "davinci-",
    "omni-moderation-",
    "sora-",
    "text-embedding-",
    "tts-",
    "whisper-",
)


class OpenAIInferenceEngine(RemoteInferenceEngine):
    """Engine for running inference against the OpenAI API."""

    @override
    def _filter_chat_models(self, models: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Filters out non-chat OpenAI models (embeddings, TTS, DALL-E, etc.)."""
        return [m for m in models if not m.get("id", "").startswith(_NON_CHAT_PREFIXES)]

    @property
    @override
    def base_url(self) -> str | None:
        """Return the default base URL for the OpenAI API."""
        return "https://api.openai.com/v1/chat/completions"

    @property
    @override
    def api_key_env_varname(self) -> str | None:
        """Return the default environment variable name for the OpenAI API key."""
        return "OPENAI_API_KEY"

    @override
    def _convert_conversation_to_api_input(
        self,
        conversation: Conversation,
        generation_params: GenerationParams,
        model_params: ModelParams,
    ) -> dict[str, Any]:
        """Converts a conversation to an OpenAI input.

        Documentation: https://platform.openai.com/docs/api-reference/chat/create

        Args:
            conversation: The conversation to convert.
            generation_params: Parameters for generation during inference.
            model_params: Model parameters to use during inference.

        Returns:
            Dict[str, Any]: A dictionary representing the OpenAI input.
        """
        if _is_reasoning_model(model_params.model_name):
            generation_params = copy.deepcopy(generation_params)

            # Reasoning models do NOT support logit_bias.
            generation_params.logit_bias = {}

        api_input = super()._convert_conversation_to_api_input(
            conversation=conversation,
            generation_params=generation_params,
            model_params=model_params,
        )
        if _requires_default_temperature(model_params.model_name):
            # Omitted rather than pinned, so the API applies its own defaults.
            for param in ("temperature", "top_p"):
                value = api_input.pop(param, None)
                if value is not None and value != 1.0:
                    logger.warning(
                        "%r does not accept a custom %s; omitting %s=%s.",
                        model_params.model_name,
                        param,
                        param,
                        value,
                    )
        if api_input.get("tools") and model_params.model_name.startswith(
            _TOOLS_WITHOUT_REASONING_PREFIXES
        ):
            logger.debug(
                "Turning reasoning off for %r, which rejects tools otherwise.",
                model_params.model_name,
            )
            api_input["reasoning_effort"] = "none"
        if self._remote_params.user_id:
            api_input["user"] = self._remote_params.user_id
        return api_input

    @override
    def _default_remote_params(self) -> RemoteParams:
        """Returns the default remote parameters."""
        return RemoteParams(num_workers=50, politeness_policy=60.0)
