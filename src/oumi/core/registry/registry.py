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

import importlib
import os
import sys
from collections import namedtuple
from collections.abc import Callable
from enum import Enum, auto
from pathlib import Path
from typing import Any

from oumi.utils.logging import logger


class RegistryType(Enum):
    CLOUD = auto()
    DATASET = auto()
    METRICS_FUNCTION = auto()
    REWARD_FUNCTION = auto()
    ROLLOUT_FUNCTION = auto()
    MODEL_CONFIG = auto()
    MODEL = auto()
    JUDGE_CONFIG = auto()
    EVALUATION_FUNCTION = auto()
    SAMPLE_ANALYZER = auto()
    RULE = auto()
    ENVIRONMENT = auto()
    TOOL_EXECUTOR = auto()


class RegistryKey(namedtuple("RegistryKey", ["name", "registry_type"])):
    def __new__(cls, name: str, registry_type: RegistryType):
        """Create a new RegistryKey instance.

        Args:
            name: The name of the registry key.
            registry_type: The type of the registry.

        Returns:
            A new RegistryKey instance with lowercase name.
        """
        return super().__new__(cls, name.lower(), registry_type)


def _load_user_requirements(requirements_file: str):
    """Loads user-defined requirements from a file."""
    logger.info(f"Loading user-defined registry from: {requirements_file}")
    logger.info(
        "This value can be set using the OUMI_EXTRA_DEPS_FILE environment variable."
    )
    requirements_path = Path(requirements_file)
    if not requirements_path.exists():
        logger.error(f"OUMI_EXTRA_DEPS_FILE file not found: {requirements_file}")
        raise FileNotFoundError(
            f"OUMI_EXTRA_DEPS_FILE file not found: {requirements_file}"
        )
    with open(requirements_path) as f:
        import_count = 0
        for idx, line in enumerate(f):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            import_count += 1
            import_path = Path(line)
            logger.info(f"Loading user-defined registry module: {import_path}")
            mod_name = import_path.stem
            sys.path.append(str(import_path.parent))
            try:
                importlib.import_module(mod_name)
            except Exception as e:
                logger.error(
                    "Failed to load a user-defined module in "
                    f"OUMI_EXTRA_DEPS_FILE: {line}"
                )
                raise ImportError(f"Failed to load user-defined module: {line}") from e
        logger.info(f"Loaded {import_count} user-defined registry modules.")


# The modules that register Oumi's own records.
_CORE_MODULES = (
    "oumi.core.analyze",
    "oumi.datasets",
    "oumi.launcher",
    "oumi.models",
)

# Types whose records don't need all of `_CORE_MODULES`. Importing every dataset and
# model takes seconds, which is noticeable in e.g. `oumi launch` and `oumi analyze`.
_CORE_MODULES_BY_TYPE = {
    RegistryType.CLOUD: ("oumi.launcher",),
    RegistryType.ENVIRONMENT: ("oumi.environments",),
    # Analyzers are registered by `oumi.analyze`, not by any of the core modules.
    RegistryType.SAMPLE_ANALYZER: (),
}


class Registry:
    _initialized: bool = False

    def __init__(self):
        """Initializes the class Registry."""
        self._registry = dict()
        self._loaded_modules: set[str] = set()

    #
    # Public functions
    #
    def contains(self, name: str, type: RegistryType) -> bool:
        """Indicates whether a record exists in the registry."""
        self._load_dependencies(type)
        return self._contains(RegistryKey(name, type))

    def clear(self) -> None:
        """Clears the registry."""
        self._load_dependencies()
        self._registry = dict()

    def register(self, name: str, type: RegistryType, value: Any) -> None:
        """Registers a new record."""
        self._load_dependencies(type)
        registry_key = RegistryKey(name, type)
        if self._contains(registry_key):
            current_value = self.get(name=name, type=type)
            raise ValueError(
                f"Registry: `{name}` of `{type}` "
                f"is already registered as `{current_value}`."
            )
        if type in (
            RegistryType.METRICS_FUNCTION,
            RegistryType.REWARD_FUNCTION,
            RegistryType.ROLLOUT_FUNCTION,
            RegistryType.TOOL_EXECUTOR,
        ) and not callable(value):
            raise ValueError(f"Registry: `{name}` of `{type}` must be callable.")

        self._registry[registry_key] = value

    def get(
        self,
        name: str,
        type: RegistryType,
    ) -> Callable | None:
        """Gets a record by name and type."""
        self._load_dependencies(type)
        registry_key = RegistryKey(name, type)
        return self._registry.get(registry_key)

    def get_all(self, type: RegistryType) -> dict:
        """Gets all records of a specific type."""
        self._load_dependencies(type)
        return {
            key.name: value
            for key, value in self._registry.items()
            if key.registry_type == type
        }

    #
    # Convenience public function wrappers.
    #
    def get_model(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered model."""
        return self.get(name, RegistryType.MODEL)

    def get_model_config(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered config."""
        return self.get(name, RegistryType.MODEL_CONFIG)

    def get_metrics_function(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered metrics function."""
        return self.get(name, RegistryType.METRICS_FUNCTION)

    def get_reward_function(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered rewards function."""
        return self.get(name, RegistryType.REWARD_FUNCTION)

    def get_rollout_function(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered rollout function."""
        return self.get(name, RegistryType.ROLLOUT_FUNCTION)

    def get_judge_config(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered judge config."""
        return self.get(name, RegistryType.JUDGE_CONFIG)

    def get_evaluation_function(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered evaluation function."""
        return self.get(name, RegistryType.EVALUATION_FUNCTION)

    def get_sample_analyzer(self, name: str) -> Callable | None:
        """Gets a record that corresponds to a registered sample analyzer."""
        return self.get(name, RegistryType.SAMPLE_ANALYZER)

    def get_dataset(self, name: str, subset: str | None = None) -> Callable | None:
        """Gets a record that corresponds to a registered dataset."""
        if subset:
            # If a subset is provided, first check for subset-specific dataset.
            # If not found, try to get the dataset directly.
            dataset_cls = self.get(f"{name}/{subset}", RegistryType.DATASET)
            if dataset_cls is not None:
                return dataset_cls

        return self.get(name, RegistryType.DATASET)

    #
    # Private functions
    #
    def _load_dependencies(self, type: RegistryType | None = None) -> None:
        """Imports the modules that register records of the given type.

        Args:
            type: The type being accessed. If None, imports all core modules.
        """
        is_first_use = not self._initialized
        if is_first_use:
            self._initialized = True
            self._loaded_modules.clear()

        modules = _CORE_MODULES
        if type is not None:
            modules = _CORE_MODULES_BY_TYPE.get(type, _CORE_MODULES)
        for module in modules:
            if module not in self._loaded_modules:
                # Immediately mark the module as loaded to avoid infinite recursion.
                self._loaded_modules.add(module)
                importlib.import_module(module)

        # Import user-defined dependencies.
        if is_first_use:
            user_req_file = os.environ.get("OUMI_EXTRA_DEPS_FILE", None)
            if user_req_file:
                _load_user_requirements(user_req_file)

    def _contains(self, key: RegistryKey) -> bool:
        """Indicates whether a record already exists in the registry."""
        return key in self._registry

    #
    # Magic methods
    #
    def __getitem__(self, args: tuple[str, RegistryType]) -> Callable:
        """Gets a record by name and type."""
        if not isinstance(args, tuple) or len(args) != 2:
            raise ValueError(
                "Expected a tuple of length 2 with the first element being the name "
                "and the second element being the type."
            )

        name, type = args

        registry_key = RegistryKey(name, type)

        if not self._contains(registry_key):
            raise KeyError(f"Registry: `{name}` of `{type}` does not exist.")
        else:
            return self._registry[registry_key]

    def __repr__(self) -> str:
        """Defines how this class is properly printed."""
        return "\n".join(f"{key}: {value}" for key, value in self._registry.items())


REGISTRY = Registry()


def register(registry_name: str, registry_type: RegistryType) -> Callable:
    """Returns function to register decorated `obj` in the Oumi global registry.

    Args:
        registry_name: The name that the object should be registered with.
        registry_type: The type of object we are registering.

    Returns:
        Decorator function to register the target object.
    """

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        REGISTRY.register(name=registry_name, type=registry_type, value=obj)
        return obj

    return decorator_register


def register_dataset(registry_name: str, subset: str | None = None) -> Callable:
    """Returns function to register decorated `obj` in the Oumi global registry.

    Args:
        registry_name: The name that the object should be registered with.
        subset: The type of object we are registering.

    Returns:
        Decorator function to register the target object.
    """

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        full_name = f"{registry_name}/{subset}" if subset else registry_name
        REGISTRY.register(name=full_name, type=RegistryType.DATASET, value=obj)
        return obj

    return decorator_register


def register_cloud_builder(registry_name: str) -> Callable:
    """Returns a function to register decorated builder in the Oumi global registry.

    Use this decorator to register cloud builder functions in the global registry.
    A cloud builder function is a function that accepts no arguments and returns an
    instance of a class that implements the `BaseCloud` interface.

    Args:
        registry_name: The name that the builder should be registered with.

    Returns:
        Decorator function to register the target builder.
    """

    def decorator_register(obj):
        """Decorator to register its target builder."""
        REGISTRY.register(name=registry_name, type=RegistryType.CLOUD, value=obj)
        return obj

    return decorator_register


def register_evaluation_function(registry_name: str) -> Callable:
    """Returns function to register an evaluation function in the Oumi global registry.

    Args:
        registry_name: The name that the evaluation function should be registered with.

    Returns:
        Decorator function to register the target evaluation function.
    """

    def check_evaluation_function_signature(evaluation_fn):
        if not callable(evaluation_fn):
            raise TypeError(
                f"Registry `{registry_name}` does not correspond to a callable object. "
                "It is required that registered evaluation functions of type "
                f"`{RegistryType.EVALUATION_FUNCTION}` must be callable."
            )

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        check_evaluation_function_signature(obj)

        REGISTRY.register(
            name=registry_name, type=RegistryType.EVALUATION_FUNCTION, value=obj
        )
        return obj

    return decorator_register


def register_sample_analyzer(registry_name: str) -> Callable:
    """Returns function to register a sample analyzer in the Oumi global registry.

    Args:
        registry_name: The name that the sample analyzer should be registered with.

    Returns:
        Decorator function to register the target sample analyzer.
    """

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        REGISTRY.register(
            name=registry_name, type=RegistryType.SAMPLE_ANALYZER, value=obj
        )
        return obj

    return decorator_register


def register_environment(registry_name: str) -> Callable:
    """Returns function to register an environment class in the Oumi global registry.

    Args:
        registry_name: The name to register the environment under.

    Returns:
        Decorator function to register the target environment class.
    """

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        REGISTRY.register(name=registry_name, type=RegistryType.ENVIRONMENT, value=obj)
        return obj

    return decorator_register


def register_tool_executor(registry_name: str) -> Callable:
    """Returns function to register a tool executor in the Oumi global registry.

    Args:
        registry_name: The name to register the executor under.

    Returns:
        Decorator function to register the target executor callable.
    """

    def decorator_register(obj):
        """Decorator to register its target `obj`."""
        REGISTRY.register(
            name=registry_name, type=RegistryType.TOOL_EXECUTOR, value=obj
        )
        return obj

    return decorator_register
