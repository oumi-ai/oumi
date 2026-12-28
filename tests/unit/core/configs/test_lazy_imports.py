import subprocess
import sys

import pytest

import oumi.core.configs
from oumi.core.configs import DatasetSource, DatasetSourceParam
from oumi.core.configs.params import synthesis_params

_TRAINING_PACKAGES = ("mlflow", "peft", "trl", "wandb")


@pytest.mark.parametrize("name", oumi.core.configs.__all__)
def test_all_exports_resolve(name):
    assert getattr(oumi.core.configs, name).__name__


def test_dir_includes_all_exports():
    assert set(oumi.core.configs.__all__) <= set(dir(oumi.core.configs))


def test_dataset_source_exports_are_distinct():
    assert DatasetSourceParam is synthesis_params.DatasetSource
    assert DatasetSource is not DatasetSourceParam


def test_unknown_export():
    with pytest.raises(AttributeError, match="has no attribute 'NotAConfig'"):
        _ = oumi.core.configs.NotAConfig  # type: ignore


@pytest.mark.parametrize(
    "statement",
    [
        "from oumi.core.configs import JobConfig",
        "import oumi.analyze",
        "import oumi.launcher; oumi.launcher.which_clouds()",
        "from oumi.analyze import create_analyzer_from_config as create; "
        "assert create('quality', {})",
    ],
)
def test_import_does_not_load_training_packages(statement):
    # Use a new process since other tests have already imported these packages.
    code = (
        f"import sys; {statement}; "
        f"print([p for p in {_TRAINING_PACKAGES} if p in sys.modules])"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert result.stdout.strip().splitlines()[-1] == "[]"
