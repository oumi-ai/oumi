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

"""Strict merging of verl settings onto the pinned verl defaults.

This module imports only omegaconf and the standard library, so it can be used
from environments that have neither verl nor Oumi's trainer stack installed.
"""

import functools
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

from omegaconf import DictConfig, OmegaConf, ValueNode
from omegaconf.errors import ConfigKeyError, ConfigTypeError

from oumi.verl_grpo.errors import UnknownVerlKeyError

# Bump with scripts/verl/refresh_defaults.py.
VERL_VERSION: Final = "0.9.1"
VERL_DEFAULTS_SHA256: Final = (
    "f19ebe24c2995052ca5a00de9c4ac302f6ba8c379effcc3ff83f058b0f9dcc90"
)
# Unedited copy of volcengine/verl v0.9.1
# `verl/trainer/config/_generated_ppo_trainer.yaml` (Apache-2.0).
VERL_DEFAULTS_FILE: Final[Path] = (
    Path(__file__).parent / f"ppo_trainer_defaults_{VERL_VERSION}.yaml"
)


def _open_free_form_maps(node: DictConfig) -> None:
    """Lets maps that are empty in the defaults accept arbitrary new keys."""
    if len(node) == 0:
        OmegaConf.set_struct(node, False)
        return
    for key in node.keys():
        child = node._get_node(key)
        if isinstance(child, DictConfig):
            _open_free_form_maps(child)


def _check_shapes_survive(defaults: DictConfig, merged: DictConfig, path: str) -> None:
    """Checks that no layer turned a map into a non-map, or a scalar into a map.

    OmegaConf lets a scalar replace a map on merge, and lets a map replace a scalar
    below a struct node, so both are checked here. Interpolations are allowed to
    alias a whole section, and null defaults may take a map.
    """
    for key in defaults.keys():
        default_child = defaults._get_node(key)
        merged_child = merged._get_node(key)
        child_path = f"{path}.{key}" if path else str(key)
        if isinstance(default_child, DictConfig):
            if isinstance(merged_child, DictConfig):
                _check_shapes_survive(default_child, merged_child, child_path)
            elif not merged_child._is_interpolation():  # type: ignore[union-attr]
                raise ValueError(f"verl setting '{child_path}' must be a mapping.")
        elif (
            isinstance(default_child, ValueNode)
            and not default_child._is_none()
            and not default_child._is_interpolation()
            and isinstance(merged_child, DictConfig)
        ):
            raise ValueError(f"verl setting '{child_path}' must not be a mapping.")


def _find_list_over_map(
    defaults: DictConfig, layer: Mapping[Any, Any], path: str
) -> str | None:
    """Returns the dotted key of the first list that a layer puts over a map."""
    for key, value in layer.items():
        default_child = defaults._get_node(key) if key in defaults else None
        if not isinstance(default_child, DictConfig):
            continue
        child_path = f"{path}.{key}" if path else str(key)
        if isinstance(value, list):
            return child_path
        if isinstance(value, Mapping):
            found = _find_list_over_map(default_child, value, child_path)
            if found:
                return found
    return None


@functools.cache
def _load_defaults() -> DictConfig:
    defaults = OmegaConf.load(VERL_DEFAULTS_FILE)
    assert isinstance(defaults, DictConfig)
    # verl reads this map but leaves it out of its defaults.
    OmegaConf.update(
        defaults, "reward.custom_reward_function.reward_kwargs", {}, force_add=True
    )
    # oumi_verl_ext reads this in verl's trainer process.
    OmegaConf.update(defaults, "oumi.per_episode_loss", False, force_add=True)
    OmegaConf.set_struct(defaults, True)
    _open_free_form_maps(defaults)
    return defaults


def merge_verl_config(*layers: Mapping[str, Any] | DictConfig) -> DictConfig:
    """Merges layers onto the pinned verl defaults; later layers win.

    Only maps that are empty in verl's defaults, and `reward_kwargs`, accept keys
    verl doesn't define. `oumi.per_episode_loss` is oumi's own setting, which verl
    ignores. Interpolations are left unresolved.

    Args:
        layers: Settings to merge, in increasing precedence.

    Returns:
        A new, writable, struct-mode config.

    Raises:
        UnknownVerlKeyError: If a layer sets a key verl doesn't define.
        ValueError: If a layer gives a setting the wrong shape, such as a scalar or
            list where verl has a map.
    """
    # The layers are combined before the struct merge so that a map set on a null
    # default accepts keys from a later layer, whatever way the layers are split.
    plain_layers = [
        OmegaConf.to_container(layer, resolve=False)
        if isinstance(layer, DictConfig)
        else dict(layer)
        for layer in layers
    ]
    combined = OmegaConf.to_container(OmegaConf.merge({}, *plain_layers), resolve=False)
    assert isinstance(combined, dict)
    defaults = _load_defaults()
    try:
        merged = OmegaConf.merge(defaults, combined)
    except ConfigKeyError as exc:
        raise UnknownVerlKeyError(str(exc.full_key), VERL_VERSION) from exc
    except TypeError as exc:
        # omegaconf raises ConfigTypeError for most shape mismatches, but a plain
        # TypeError when a list is merged over a map.
        full_key = exc.full_key if isinstance(exc, ConfigTypeError) else ""
        key = _find_list_over_map(defaults, combined, "") or str(full_key)
        raise ValueError(f"verl setting '{key}' has the wrong type.") from exc
    assert isinstance(merged, DictConfig)
    _check_shapes_survive(defaults, merged, "")
    return merged
