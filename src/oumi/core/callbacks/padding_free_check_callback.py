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

"""A callback to check that padding-free training keeps examples separate."""

from typing import Any, cast

import torch
import transformers
from torch.distributed.fsdp import FullyShardedDataParallel

from oumi.core.callbacks.base_trainer_callback import BaseTrainerCallback
from oumi.core.configs import TrainingParams
from oumi.exceptions import OumiConfigError

_EXAMPLE_LENGTH = 8


class PaddingFreeCheckCallback(BaseTrainerCallback):
    """Trainer callback to check that a model keeps padding-free examples separate.

    Models with recurrent layers, or that don't use `position_ids` in their attention
    mask, silently leak each example into the next one.
    """

    def on_train_begin(
        self,
        args: transformers.TrainingArguments | TrainingParams,
        state: transformers.TrainerState | None = None,
        control: transformers.TrainerControl | None = None,
        **kwargs,
    ):
        """Event called at the beginning of training.

        Raises:
            OumiConfigError: If the second of two concatenated examples depends on the
                first one.
        """
        model: torch.nn.Module = kwargs["model"]
        # The model may be wrapped, e.g. for distributed training.
        hf_model: Any = next(
            (m for m in model.modules() if hasattr(m, "get_input_embeddings")), None
        )
        if hf_model is None:
            raise OumiConfigError("`padding_free` requires a transformers model.")

        embeddings: list[torch.Tensor] = []

        def _track_gradient(module, args, output):
            embeddings.append(output.detach().requires_grad_())
            return embeddings[-1]

        embedding_layer = hf_model.get_input_embeddings()
        device = embedding_layer.weight.device
        positions = torch.arange(_EXAMPLE_LENGTH, device=device)
        hook = embedding_layer.register_forward_hook(_track_gradient)
        is_training = model.training
        model.eval()
        try:
            # Don't compile the model just for this check.
            with torch.enable_grad(), torch.compiler.set_stance("force_eager"):
                logits = model(
                    input_ids=torch.arange(2 * _EXAMPLE_LENGTH, device=device)[None],
                    position_ids=torch.cat([positions, positions])[None],
                ).logits
        finally:
            hook.remove()
            model.train(is_training)

        # Compare gradients, not outputs. They are exactly 0 if there is no leak, while
        # the outputs of mixture-of-experts models always change by rounding errors.
        second_example = logits[0, _EXAMPLE_LENGTH:].sum()
        if isinstance(model, FullyShardedDataParallel):
            # FSDP only restores its parameters after a full backward pass.
            second_example.backward()
            gradient = cast(torch.Tensor, embeddings[0].grad)
            model.zero_grad()
        else:
            (gradient,) = torch.autograd.grad(second_example, embeddings)
        if gradient[0, :_EXAMPLE_LENGTH].any():
            attention = getattr(hf_model.config, "_attn_implementation", None)
            raise OumiConfigError(
                f"`padding_free` doesn't work with {hf_model.config.model_type} models "
                f"and attn_implementation={attention!r}, because the examples in a "
                "batch affect each other. Set `padding_free` to False, or try another "
                "`attn_implementation`."
            )
