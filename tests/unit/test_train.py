from unittest.mock import Mock, patch

import pytest

from oumi.core.callbacks import BaseTrainerCallback
from oumi.core.configs import (
    DataParams,
    DatasetParams,
    DatasetSplitParams,
    ModelParams,
    PeftParams,
    TrainingConfig,
    TrainingParams,
)
from oumi.core.tokenizers.base_tokenizer import BaseTokenizer
from oumi.train import train


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer with required properties."""
    mock_tokenizer = Mock(spec=BaseTokenizer)
    mock_tokenizer.padding_side = "right"
    mock_tokenizer.pad_token_id = 0
    mock_tokenizer.model_max_length = 2048
    return mock_tokenizer


@pytest.fixture
def base_training_config():
    """Base training config without debug flag set."""
    return TrainingConfig(
        data=DataParams(
            train=DatasetSplitParams(
                collator_name="text_with_padding",
                datasets=[DatasetParams(dataset_name="dummy", split="train")],
            )
        ),
        model=ModelParams(
            model_name="openai-community/gpt2",
            tokenizer_name="openai-community/gpt2",
            model_max_length=1024,
        ),
        training=TrainingParams(
            log_examples=False,  # Default value
        ),
    )


@pytest.fixture
def debug_training_config(base_training_config):
    """Training config with debug flag enabled."""
    config = base_training_config
    config.training.log_examples = True
    return config


@pytest.fixture
def mock_log_params():
    """Mock for log_number_of_model_parameters function."""
    with patch("oumi.train.log_number_of_model_parameters") as mock:
        yield mock


@pytest.fixture
def mock_build_collator():
    """Mock for build_collator_from_config function."""
    with patch("oumi.train.build_collator_from_config") as mock:
        yield mock


@pytest.fixture
def mock_build_model():
    """Mock for build_model function."""
    with patch("oumi.train.build_model") as mock:
        yield mock


@pytest.fixture
def mock_build_dataset_mixture():
    """Mock for build_dataset_mixture function."""
    with patch("oumi.train.build_dataset_mixture") as mock:
        yield mock


@pytest.fixture
def mock_build_trainer():
    """Mock for build_trainer function."""
    with patch("oumi.train.build_trainer") as mock:
        yield mock


@pytest.fixture
def mock_configure_logger():
    """Mock for configure_logger function."""
    with patch("oumi.train.configure_logger") as mock:
        yield mock


def test_train_function_passes_debug_flag_correctly(
    mock_build_trainer,
    mock_build_dataset_mixture,
    mock_build_model,
    mock_build_collator,
    mock_log_params,
    mock_configure_logger,
    debug_training_config,
):
    """Test that train function passes log_examples to build_collator_from_config."""

    # Setup mocks to avoid actual training
    mock_model = Mock()
    mock_model.named_modules.return_value = []
    mock_tokenizer = Mock()
    mock_model_tuple = (mock_model, mock_tokenizer)
    mock_build_model.return_value = mock_model_tuple

    mock_dataset = Mock()
    mock_build_dataset_mixture.return_value = mock_dataset

    mock_collator = Mock()
    mock_build_collator.return_value = mock_collator

    mock_trainer = Mock()
    mock_build_trainer.return_value = mock_trainer
    mock_trainer.train.return_value = Mock()

    # Call train function
    train(debug_training_config)

    # Verify that build_collator_from_config was called with the correct debug flag
    mock_build_collator.assert_called_once()
    call_args = mock_build_collator.call_args

    # The debug parameter should match config.training.log_examples
    assert call_args.args[0] is debug_training_config
    assert call_args.kwargs["debug"] is True

    # Verify the debug flag came from the config
    assert debug_training_config.training.log_examples is True


def test_train_adds_additional_callbacks(
    mock_build_trainer,
    mock_build_dataset_mixture,
    mock_build_model,
    mock_build_collator,
    mock_log_params,
    mock_configure_logger,
    base_training_config,
):
    mock_model = Mock()
    mock_model.named_modules.return_value = []
    mock_build_model.return_value = (mock_model, Mock())
    callback = BaseTrainerCallback()

    train(base_training_config, additional_callbacks=[callback])

    create_trainer_fn = mock_build_trainer.return_value
    assert callback in create_trainer_fn.call_args.kwargs["callbacks"]


def _config_with_collator_kwargs(collator_kwargs):
    return TrainingConfig(
        data=DataParams(
            train=DatasetSplitParams(
                collator_name="text_completions_only_with_padding",
                collator_kwargs=collator_kwargs,
                datasets=[DatasetParams(dataset_name="dummy", split="train")],
            )
        ),
        model=ModelParams(model_name="openai-community/gpt2"),
        training=TrainingParams(),
    )


def _dynamo_config_entries():
    """torch's private per-setting config entries (not in its type stubs)."""
    import torch

    return getattr(torch._dynamo.config, "_config")


@pytest.fixture
def restore_dynamo_limits():
    """Save/restore global torch dynamo limits mutated by the helper under test."""
    import torch

    # `cache_size_limit` exists in all supported torch versions; torch>=2.7 aliases
    # it to `recompile_limit`. Assert on `cache_size_limit` so tests work on both.
    saved = torch._dynamo.config.cache_size_limit
    entries = _dynamo_config_entries()
    saved_defaults = {name: entry.default for name, entry in entries.items()}
    yield
    torch._dynamo.config.cache_size_limit = saved
    for name, default in saved_defaults.items():
        entries[name].default = default


def test_train_keeps_a_trainable_adapter_instead_of_wrapping_it(
    mock_build_trainer,
    mock_build_dataset_mixture,
    mock_build_model,
    mock_build_collator,
    mock_log_params,
    mock_configure_logger,
    base_training_config,
):
    """A PEFT run continuing a loaded adapter must not stack a new one on it."""
    config = base_training_config
    config.model.adapter_model = "/adapters/sft"
    config.model.adapter_trainable = True
    config.training.use_peft = True
    config.peft = PeftParams()
    mock_model = Mock()
    mock_model.named_modules.return_value = []
    mock_build_model.return_value = (mock_model, Mock())
    mock_build_trainer.return_value.train.return_value = Mock()

    with patch("oumi.train.build_peft_model") as mock_build_peft_model:
        train(config)

    mock_build_model.assert_called_once()
    mock_build_peft_model.assert_not_called()


def test_train_rejects_a_frozen_adapter_with_use_peft(
    mock_build_trainer,
    mock_build_dataset_mixture,
    mock_build_model,
    mock_build_collator,
    mock_log_params,
    mock_configure_logger,
    base_training_config,
):
    """Stacking a new adapter on a frozen one saves an adapter that has no effect."""
    config = base_training_config
    config.model.adapter_model = "/adapters/sft"
    config.training.use_peft = True
    mock_model = Mock()
    mock_model.named_modules.return_value = []
    mock_build_model.return_value = mock_model

    with patch("oumi.train.build_peft_model") as mock_build_peft_model:
        with pytest.raises(ValueError, match="adapter_trainable"):
            train(config)

    mock_build_model.assert_not_called()
    mock_build_peft_model.assert_not_called()


def test_train_wraps_the_base_model_with_use_peft(
    mock_build_trainer,
    mock_build_dataset_mixture,
    mock_build_model,
    mock_build_collator,
    mock_log_params,
    mock_configure_logger,
    base_training_config,
):
    """Without a loaded adapter, a PEFT run still creates a new one."""
    config = base_training_config
    config.training.use_peft = True
    mock_model = Mock()
    mock_model.named_modules.return_value = []
    mock_build_model.return_value = mock_model

    with patch("oumi.train.build_peft_model") as mock_build_peft_model:
        mock_build_peft_model.return_value = mock_model
        train(config)

    mock_build_peft_model.assert_called_once()


def test_recompile_limit_unset_without_pad_to_multiple_of(
    monkeypatch, restore_dynamo_limits
):
    import torch

    from oumi.train import _maybe_raise_dynamo_recompile_limit

    monkeypatch.delenv("OUMI_DYNAMO_RECOMPILE_LIMIT", raising=False)
    torch._dynamo.config.cache_size_limit = 8
    _maybe_raise_dynamo_recompile_limit(_config_with_collator_kwargs(None))
    assert torch._dynamo.config.cache_size_limit == 8
    _maybe_raise_dynamo_recompile_limit(_config_with_collator_kwargs({}))
    assert torch._dynamo.config.cache_size_limit == 8


def test_recompile_limit_self_set_with_pad_to_multiple_of(
    monkeypatch, restore_dynamo_limits
):
    import torch

    from oumi.train import (
        _DEFAULT_DYNAMO_RECOMPILE_LIMIT,
        _maybe_raise_dynamo_recompile_limit,
    )

    monkeypatch.delenv("OUMI_DYNAMO_RECOMPILE_LIMIT", raising=False)
    torch._dynamo.config.cache_size_limit = 8
    _maybe_raise_dynamo_recompile_limit(
        _config_with_collator_kwargs({"pad_to_multiple_of": 8192})
    )
    assert torch._dynamo.config.cache_size_limit == _DEFAULT_DYNAMO_RECOMPILE_LIMIT


def test_recompile_limit_reaches_threads_without_the_override(
    monkeypatch, restore_dynamo_limits
):
    """Autograd runs backward on its own threads; torch>=2.12 config is per thread."""
    import contextvars
    import threading

    import torch

    from oumi.train import (
        _DEFAULT_DYNAMO_RECOMPILE_LIMIT,
        _maybe_raise_dynamo_recompile_limit,
    )

    monkeypatch.delenv("OUMI_DYNAMO_RECOMPILE_LIMIT", raising=False)
    _maybe_raise_dynamo_recompile_limit(
        _config_with_collator_kwargs({"pad_to_multiple_of": 8192})
    )
    seen = []
    fresh_context = contextvars.Context()
    thread = threading.Thread(
        target=fresh_context.run,
        args=(lambda: seen.append(torch._dynamo.config.cache_size_limit),),
    )
    thread.start()
    thread.join()
    assert seen == [_DEFAULT_DYNAMO_RECOMPILE_LIMIT]
    entries = _dynamo_config_entries()
    name = "recompile_limit" if "recompile_limit" in entries else "cache_size_limit"
    assert entries[name].default == _DEFAULT_DYNAMO_RECOMPILE_LIMIT


def test_recompile_limit_env_override_wins(monkeypatch, restore_dynamo_limits):
    import torch

    from oumi.train import _maybe_raise_dynamo_recompile_limit

    monkeypatch.setenv("OUMI_DYNAMO_RECOMPILE_LIMIT", "128")
    torch._dynamo.config.cache_size_limit = 8
    _maybe_raise_dynamo_recompile_limit(
        _config_with_collator_kwargs({"pad_to_multiple_of": 8192})
    )
    assert torch._dynamo.config.cache_size_limit == 128
