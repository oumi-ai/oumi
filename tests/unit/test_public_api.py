import importlib
from unittest.mock import patch

import pytest

import oumi


@pytest.mark.parametrize(
    "name", ["evaluate", "evaluate_async", "infer", "quantize", "train", "tune"]
)
def test_function_works_after_submodule_import(name: str) -> None:
    module = importlib.import_module(f"oumi.{name}")
    with patch.object(module, name) as mock_function:
        getattr(oumi, name)("config")
    mock_function.assert_called_once()
