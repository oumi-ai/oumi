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

import pytest
import torch
from peft import get_peft_model_state_dict
from transformers import LlamaConfig, LlamaForCausalLM

from oumi.builders.models import build_peft_model
from oumi.core.configs import PeftParams


def _build_model(lora_freeze_a: bool):
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
    )
    return build_peft_model(
        LlamaForCausalLM(config),
        use_gradient_checkpointing=False,
        peft_params=PeftParams(
            lora_r=2,
            lora_target_modules=["q_proj", "down_proj"],
            lora_freeze_a=lora_freeze_a,
        ),
    )


@pytest.mark.parametrize("lora_freeze_a", [False, True])
def test_lora_freeze_a_only_trains_b(lora_freeze_a):
    model = _build_model(lora_freeze_a)

    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert any("lora_B" in name for name in trainable)
    assert any("lora_A" in name for name in trainable) != lora_freeze_a
    # The adapter is only usable if the frozen matrices are saved too.
    assert any("lora_A" in name for name in get_peft_model_state_dict(model))


def test_lora_freeze_a_does_not_keep_layer_inputs():
    def _count_saved_layer_inputs(model) -> int:
        saved_ids = set()
        inputs = {}
        for name, module in model.named_modules():
            if name.endswith("lora_A.default"):
                module.register_forward_hook(
                    lambda m, args, out, name=name: inputs.update({name: args[0]})
                )
        with torch.autograd.graph.saved_tensors_hooks(
            lambda t: saved_ids.add(t.data_ptr()) or t, lambda t: t
        ):
            tokens = torch.arange(8).unsqueeze(0)
            model(input_ids=tokens, labels=tokens)
        assert len(inputs) == 4
        return sum(x.data_ptr() in saved_ids for x in inputs.values())

    assert _count_saved_layer_inputs(_build_model(lora_freeze_a=False)) == 4
    assert _count_saved_layer_inputs(_build_model(lora_freeze_a=True)) < 4
