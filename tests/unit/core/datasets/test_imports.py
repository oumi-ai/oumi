import subprocess
import sys

import pytest


@pytest.mark.parametrize(
    "module",
    [
        "oumi.core.datasets",
        "oumi.datasets",
        "oumi.builders",
    ],
)
def test_module_can_be_imported_first(module):
    # Use a new process since circular imports only fail if nothing else was imported.
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
