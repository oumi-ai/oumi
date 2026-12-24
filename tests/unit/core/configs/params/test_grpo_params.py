import math

import pytest

from oumi.core.configs.params.grpo_params import GrpoParams
from oumi.exceptions import OumiConfigError


@pytest.mark.parametrize("temperature", [0.1, 0.9, 1.0, 1.2, 1.4])
def test_temperature(temperature):
    params = GrpoParams(temperature=temperature)

    assert params.to_hf_trainer_kwargs()["temperature"] == temperature


@pytest.mark.parametrize("temperature", [0.0, -0.5, math.inf, math.nan])
def test_invalid_temperature(temperature):
    with pytest.raises(OumiConfigError, match="temperature must be positive"):
        GrpoParams(temperature=temperature)
