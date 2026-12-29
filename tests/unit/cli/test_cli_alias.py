import re

import pytest

from oumi.cli.alias import _ALIASES, AliasType, try_get_config_name_for_alias
from oumi.utils.io_utils import get_oumi_root_directory

# get_oumi_root_directory() returns src/oumi/, go up two levels to get repo root
_REPO_ROOT = get_oumi_root_directory()
_CONFIG_ROOT = _REPO_ROOT.parent.parent / "configs"
_OUMI_PREFIX = "oumi://configs"


def test_alias_all_entries():
    for alias in _ALIASES:
        for alias_type in _ALIASES[alias]:
            config_path = try_get_config_name_for_alias(alias, alias_type)
            assert config_path == _ALIASES[alias][alias_type], (
                f"Alias '{alias}' with type '{alias_type}' did not resolve correctly."
                f" Expected: {config_path}, Actual: {_ALIASES[alias][alias_type]}"
            )


def test_alias_not_found():
    alias = "non_existent_alias"
    alias_type = AliasType.TRAIN
    config_path = try_get_config_name_for_alias(alias, alias_type)
    assert config_path == alias, (
        f"Expected the original alias '{alias}' to be returned."
    )


def test_alias_type_not_found():
    alias = "llama4-scout"
    config_path = try_get_config_name_for_alias(alias, AliasType.EVAL)
    assert config_path == alias, (
        f"Expected the original alias '{alias}' to be returned."
    )


def test_alias_configs_exist():
    """Verify all aliased config files actually exist on disk."""

    if not _CONFIG_ROOT.exists():
        pytest.skip(
            "configs directory not found - this can happen with pip installed oumi"
        )

    missing_configs = []

    for alias in _ALIASES:
        for alias_type in _ALIASES[alias]:
            config_path = _ALIASES[alias][alias_type]

            # Convert oumi:// path to actual file path
            if config_path.startswith(_OUMI_PREFIX):
                relative_path = config_path[len(_OUMI_PREFIX) :].lstrip("/")
                actual_path = _CONFIG_ROOT / relative_path

                if not actual_path.exists():
                    missing_configs.append(
                        f"  - {alias} ({alias_type.value}): {config_path}"
                    )

    assert not missing_configs, (
        "The following aliased config files do not exist:\n"
        "Config root: " + str(_CONFIG_ROOT) + "\n"
        "Repo root: " + str(_REPO_ROOT) + "\n" + "\n".join(missing_configs)
    )


def test_no_duplicate_aliases():
    """Detect duplicate alias definitions in source code."""
    import ast

    source_path = _REPO_ROOT / "cli/alias.py"
    tree = ast.parse(source_path.read_text())

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_ALIASES":
                    if isinstance(node.value, ast.Dict):
                        keys = [
                            k.value
                            for k in node.value.keys
                            if isinstance(k, ast.Constant)
                        ]
                        duplicates = [k for k in keys if keys.count(k) > 1]
                        assert not duplicates, (
                            f"Duplicate aliases found: {set(duplicates)}"
                        )


# Model IDs Anthropic has retired; requests to them return 404 not_found_error.
# https://platform.claude.com/docs/en/about-claude/model-deprecations
_RETIRED_ANTHROPIC_MODEL_PREFIXES = (
    "claude-instant",
    "claude-2",
    "claude-3-",
    "claude-opus-4-1",
    "claude-opus-4-20250514",
    "claude-sonnet-4-20250514",
    "claude-sonnet-4-5",
)


def _anthropic_model_names(node):
    """Yield model names of Anthropic engine blocks found anywhere in a config."""
    if isinstance(node, dict):
        model = node.get("model")
        if node.get("engine") == "ANTHROPIC" and isinstance(model, dict):
            yield model.get("model_name") or ""
        for value in node.values():
            yield from _anthropic_model_names(value)
    elif isinstance(node, list):
        for value in node:
            yield from _anthropic_model_names(value)


def test_anthropic_api_configs_use_available_models():
    """Configs and notebooks that call the Anthropic API should use served models."""
    import yaml

    if not _CONFIG_ROOT.exists():
        pytest.skip(
            "configs directory not found - this can happen with pip installed oumi"
        )
    repo_root = _CONFIG_ROOT.parent

    retired = []
    config_files = sorted(_CONFIG_ROOT.rglob("*.yaml")) + sorted(
        (repo_root / "scripts").rglob("*.yaml")
    )
    for config_file in config_files:
        try:
            config = yaml.safe_load(config_file.read_text())
        except yaml.YAMLError:
            continue
        for model_name in _anthropic_model_names(config):
            if model_name.startswith(_RETIRED_ANTHROPIC_MODEL_PREFIXES):
                retired.append(
                    f"  - {config_file.relative_to(repo_root)}: {model_name}"
                )

    # Notebooks keep configs inside cell strings, so match the model IDs
    # directly. Bedrock IDs ("anthropic.claude-...") follow AWS's own schedule.
    retired_id = re.compile(
        r"(?<!anthropic\.)\b("
        + "|".join(re.escape(p) for p in _RETIRED_ANTHROPIC_MODEL_PREFIXES)
        + r")[\w.-]*"
    )
    for notebook in sorted((repo_root / "notebooks").glob("*.ipynb")):
        for match in retired_id.finditer(notebook.read_text()):
            retired.append(f"  - {notebook.relative_to(repo_root)}: {match.group(0)}")

    assert not retired, "Anthropic examples use retired models:\n" + "\n".join(retired)
