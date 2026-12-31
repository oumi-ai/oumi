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

import copy

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.distributed.fsdp import FullyShardedDataParallel
from transformers import AutoConfig, AutoModelForCausalLM

from oumi.core.callbacks.padding_free_check_callback import PaddingFreeCheckCallback
from oumi.core.configs import TrainingParams
from oumi.exceptions import OumiConfigError


def _model(model_type: str, attn_implementation: str = "eager", **kwargs):
    torch.manual_seed(0)
    config = AutoConfig.for_model(
        model_type,
        vocab_size=32,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
        use_cache=False,
        **kwargs,
    )
    return AutoModelForCausalLM.from_config(
        config, attn_implementation=attn_implementation
    )


def _check(model):
    PaddingFreeCheckCallback().on_train_begin(TrainingParams(), model=model)


@pytest.mark.parametrize("attn_implementation", ["sdpa", "eager"])
@pytest.mark.parametrize(
    "model_type,kwargs",
    [
        ("llama", {}),
        # The outputs of the second example change by rounding errors, but don't leak.
        ("mixtral", {"num_local_experts": 4}),
    ],
)
def test_accepts_models_that_separate_examples(model_type, kwargs, attn_implementation):
    _check(_model(model_type, attn_implementation, **kwargs))


@pytest.mark.parametrize(
    "model_type,kwargs",
    [
        # Doesn't pass `position_ids` to the attention mask.
        ("gpt_oss", {"head_dim": 8, "num_local_experts": 4}),
        # Convolutions, which leak very little.
        ("lfm2", {"layer_types": ["conv", "full_attention"]}),
        # Linear attention.
        ("qwen3_5_text", {"layer_types": ["linear_attention", "full_attention"]}),
    ],
)
def test_rejects_models_that_leak(model_type, kwargs):
    with pytest.raises(OumiConfigError, match=f"work with {model_type} models"):
        _check(_model(model_type, **kwargs))


def test_rejects_other_models():
    with pytest.raises(OumiConfigError, match="requires a transformers model"):
        _check(torch.nn.Linear(1, 1))


def test_supports_wrapped_models():
    model = _model("llama")
    _check(torch.compile(copy.deepcopy(model)))
    _check(get_peft_model(model, LoraConfig(target_modules=["q_proj"])))


def test_training_works_after_check_with_fsdp():
    torch.distributed.init_process_group(
        "gloo", store=torch.distributed.HashStore(), rank=0, world_size=1
    )
    try:
        model = FullyShardedDataParallel(
            _model("llama", tie_word_embeddings=True),
            device_id=torch.device("cpu"),
            use_orig_params=True,
        )
        _check(model)
        assert all(p.grad is None for p in model.parameters())

        input_ids = torch.arange(8)[None]
        for _ in range(2):
            model(input_ids=input_ids, labels=input_ids).loss.backward()
        assert all(p.grad is not None for p in model.parameters())
    finally:
        torch.distributed.destroy_process_group()


def test_leaves_model_unchanged():
    model = _model("llama").train()
    state = copy.deepcopy(model.state_dict())

    _check(model)

    assert model.training
    assert all(p.grad is None for p in model.parameters())
    assert not model.get_input_embeddings()._forward_hooks
    torch.testing.assert_close(model.state_dict(), state, rtol=0, atol=0)
