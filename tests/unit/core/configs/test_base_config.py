import os
import tempfile
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError, GrammarParseError

from oumi.core.configs.base_config import (
    BaseConfig,
    _handle_non_primitives,
    _read_config_without_interpolation,
)
from oumi.exceptions import OumiConfigError, OumiConfigParsingError


class TestEnum(Enum):
    __test__ = False  # Prevent pytest collection

    VALUE1 = "value1"
    VALUE2 = "value2"


@dataclass(eq=False)
class TestConfig(BaseConfig):
    __test__ = False  # Prevent pytest collection

    str_value: str
    int_value: int
    float_value: float
    bool_value: bool
    none_value: Any | None
    bytes_value: bytes
    path_value: Path
    enum_value: TestEnum
    list_value: list[Any]
    dict_value: dict[str, Any]
    func_value: Any | None = None


# Full valid TestConfig YAML (shared by from_str tests).
_TEST_CONFIG_YAML = """
        str_value: "test"
        int_value: 42
        float_value: 3.14
        bool_value: true
        none_value: null
        bytes_value: !!binary dGVzdA==
        path_value: "test/path"
        enum_value: "VALUE1"
        list_value: ["primitive", [1, 2, 3]]
        dict_value:
            primitive: "value"
            nested:
                list: [1, 2, 3]
        func_value: "def test_func(x): return x * 2"
    """


def test_primitive_types():
    """Test that primitive types are preserved."""
    config = {
        "str": "test",
        "int": 42,
        "float": 3.14,
        "bool": True,
        "none": None,
        "bytes": b"test",
        "path": Path("test/path"),
        "enum": TestEnum.VALUE1,
    }

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert result == config
    assert not removed_paths


def test_nested_lists():
    """Test handling of nested lists with primitive and non-primitive values."""
    config = {"list": ["primitive", {"nested": "value"}, [1, 2, 3], lambda x: x * 2]}

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert result["list"][0] == "primitive"
    assert result["list"][1] == {"nested": "value"}
    assert result["list"][2] == [1, 2, 3]
    assert result["list"][3] is None
    assert "list[3]" in removed_paths


def test_nested_dicts():
    """Test handling of nested dictionaries with primitive and non-primitive values."""
    config = {
        "dict": {
            "primitive": "value",
            "nested": {"func": lambda x: x * 2, "list": [1, 2, 3]},
        }
    }

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert result["dict"]["primitive"] == "value"
    assert result["dict"]["nested"]["list"] == [1, 2, 3]
    assert result["dict"]["nested"]["func"] is None
    assert "dict.nested.func" in removed_paths


def test_function_conversion():
    """Test that functions are converted to their source code when possible."""

    def test_func(x):
        return x * 2

    config = {"func": test_func}

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert isinstance(result["func"], str)
    assert "def test_func" in result["func"]
    assert "return x * 2" in result["func"]
    assert not removed_paths


def test_builtin_function():
    """Test that built-in functions are removed."""
    config = {"func": len}

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert result["func"] is None
    assert "func" in removed_paths


def test_complex_object():
    """Test that complex objects are removed."""

    class ComplexObject:
        def __init__(self):
            self.value = 42

    config = {"obj": ComplexObject()}

    removed_paths = set()
    result = _handle_non_primitives(config, removed_paths)

    assert result["obj"] is None
    assert "obj" in removed_paths


def test_config_serialization():
    """Test config serialization to YAML file."""
    with tempfile.TemporaryDirectory() as folder:
        config = TestConfig(
            str_value="test",
            int_value=42,
            float_value=3.14,
            bool_value=True,
            none_value=None,
            bytes_value=b"test",
            path_value=Path("test/path"),
            enum_value=TestEnum.VALUE1,
            list_value=["primitive", [1, 2, 3]],
            dict_value={"primitive": "value", "nested": {"list": [1, 2, 3]}},
            func_value=lambda x: x * 2,
        )

        filename = os.path.join(folder, "test_config.yaml")
        config.to_yaml(filename)

        assert os.path.exists(filename)

        loaded_config = TestConfig.from_yaml(filename)
        assert loaded_config.str_value == config.str_value
        assert loaded_config.int_value == config.int_value
        assert loaded_config.float_value == config.float_value
        assert loaded_config.bool_value == config.bool_value
        assert loaded_config.none_value == config.none_value
        assert str(loaded_config.bytes_value) == str(config.bytes_value)
        assert loaded_config.path_value == config.path_value
        assert loaded_config.enum_value == config.enum_value
        assert loaded_config.list_value == config.list_value
        assert loaded_config.dict_value == config.dict_value
        assert loaded_config.func_value is None


def test_config_loading_from_str():
    """Test loading config from YAML string."""
    config = TestConfig.from_str(_TEST_CONFIG_YAML)
    assert config.str_value == "test"
    assert config.int_value == 42
    assert config.float_value == 3.14
    assert config.bool_value is True
    assert config.none_value is None
    assert config.bytes_value == b"test"
    assert config.path_value == Path("test/path")
    assert config.enum_value == TestEnum.VALUE1
    assert config.list_value == ["primitive", [1, 2, 3]]
    assert config.dict_value == {"primitive": "value", "nested": {"list": [1, 2, 3]}}


def test_from_str_unknown_field_raises_config_parsing_error():
    """Unknown YAML key raises OumiConfigParsingError with chained cause."""
    yaml_str = _TEST_CONFIG_YAML + "\n        unknown_key: 1\n"
    with pytest.raises(OumiConfigParsingError) as exc_info:
        TestConfig.from_str(yaml_str)
    assert exc_info.value.config_key == "unknown_key"
    assert isinstance(exc_info.value.__cause__, ConfigKeyError)


def test_from_str_malformed_interpolation_raises_config_parsing_error():
    """Malformed interpolation raises OumiConfigParsingError with chained cause."""
    # Standalone YAML overriding str_value with an unclosed interpolation.
    # GrammarParseError is raised by OmegaConf during OmegaConf.to_object().
    yaml_str = 'str_value: "${bad"'
    with pytest.raises(OumiConfigParsingError) as exc_info:
        TestConfig.from_str(yaml_str)
    assert isinstance(exc_info.value.__cause__, GrammarParseError)


def test_config_equality():
    """Test config equality comparison."""
    config_a = TestConfig(
        str_value="test",
        int_value=42,
        float_value=3.14,
        bool_value=True,
        none_value=None,
        bytes_value=b"test",
        path_value=Path("test/path"),
        enum_value=TestEnum.VALUE1,
        list_value=["primitive"],
        dict_value={"key": "value"},
        func_value=lambda x: x * 2,
    )

    config_b = TestConfig(
        str_value="test",
        int_value=42,
        float_value=3.14,
        bool_value=True,
        none_value=None,
        bytes_value=b"test",
        path_value=Path("test/path"),
        enum_value=TestEnum.VALUE1,
        list_value=["primitive"],
        dict_value={"key": "value"},
        func_value=lambda x: x * 2,
    )

    assert config_a == config_b

    config_b.str_value = "different"
    assert config_a != config_b


def test_config_override():
    """Test config override with CLI arguments."""
    base_config = TestConfig(
        str_value="base",
        int_value=1,
        float_value=1.0,
        bool_value=True,
        none_value=None,
        bytes_value=b"base",
        path_value=Path("base/path"),
        enum_value=TestEnum.VALUE1,
        list_value=["base"],
        dict_value={"key": "base"},
        func_value=lambda x: x,
    )

    override_config = TestConfig(
        str_value="override",
        int_value=2,
        float_value=2.0,
        bool_value=False,
        none_value=None,
        bytes_value=b"override",
        path_value=Path("override/path"),
        enum_value=TestEnum.VALUE2,
        list_value=["override"],
        dict_value={"key": "override"},
        func_value=lambda x: x * 2,
    )

    # Convert configs to dictionaries and process non-primitives before OmegaConf
    base_dict = {}
    for field_name, field_value in base_config:
        base_dict[field_name] = field_value
    removed_paths = set()
    base_processed = _handle_non_primitives(base_dict, removed_paths)

    override_dict = {}
    for field_name, field_value in override_config:
        override_dict[field_name] = field_value
    removed_paths = set()
    override_processed = _handle_non_primitives(override_dict, removed_paths)

    base_omega = OmegaConf.create(base_processed)
    override_omega = OmegaConf.create(override_processed)
    merged_config = OmegaConf.merge(base_omega, override_omega)

    assert merged_config.str_value == "override"
    assert merged_config.int_value == 2
    assert merged_config.float_value == 2.0
    assert merged_config.bool_value is False
    assert str(merged_config.bytes_value) == "b'override'"
    assert str(merged_config.path_value) == "override/path"
    assert merged_config.enum_value == TestEnum.VALUE2
    assert merged_config.list_value == ["override"]
    assert merged_config.dict_value == {"key": "override"}
    assert merged_config.func_value is None


def test_config_from_yaml_and_arg_list():
    """Test loading config from YAML and CLI arguments."""
    with tempfile.TemporaryDirectory() as folder:
        config = TestConfig(
            str_value="base",
            int_value=1,
            float_value=1.0,
            bool_value=True,
            none_value=None,
            bytes_value=b"base",
            path_value=Path("base/path"),
            enum_value=TestEnum.VALUE1,
            list_value=["base"],
            dict_value={"key": "base"},
            func_value=lambda x: x,
        )

        filename = os.path.join(folder, "test_config.yaml")
        config.to_yaml(filename)

        new_config = TestConfig.from_yaml_and_arg_list(
            filename,
            [
                "str_value=override",
                "int_value=2",
                "float_value=2.0",
                "bool_value=false",
                "list_value[0]=override",
                "dict_value.key=override",
            ],
        )

        assert new_config.str_value == "override"
        assert new_config.int_value == 2
        assert new_config.float_value == 2.0
        assert new_config.bool_value is False
        assert new_config.list_value[0] == "override"
        assert new_config.dict_value["key"] == "override"


def test_exception_class_hierarchy():
    """Test that OumiConfigError forms the expected inheritance hierarchy."""
    assert issubclass(OumiConfigError, Exception)


def test_read_config_without_interpolation_utf8(tmp_path: Path):
    path = tmp_path / "config.yaml"
    content = "prompt: Résumé 你好"
    path.write_text(content, encoding="utf-8")

    with patch("oumi.core.configs.base_config.open", partial(open, encoding="latin-1")):
        assert _read_config_without_interpolation(str(path)) == content


def test_read_config_without_interpolation_file_not_found():
    """Test that a non-existent path raises OumiConfigError."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        _read_config_without_interpolation("/nonexistent/path/config.yaml")


def test_read_config_without_interpolation_directory_path(tmp_path: Path):
    """Test that a directory path raises OumiConfigError."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        _read_config_without_interpolation(str(tmp_path))


def test_from_yaml_file_not_found():
    """from_yaml raises OumiConfigError for a missing config path."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        TestConfig.from_yaml("/nonexistent/path/config.yaml")


def test_from_yaml_path_is_directory(tmp_path: Path):
    """Test that from_yaml raises OumiConfigError when given a directory."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        TestConfig.from_yaml(tmp_path)


def test_to_yaml_missing_parent_directory():
    """Test that to_yaml raises OumiConfigError when the output directory is missing."""
    config = TestConfig(
        str_value="test",
        int_value=1,
        float_value=1.0,
        bool_value=True,
        none_value=None,
        bytes_value=b"test",
        path_value=Path("test/path"),
        enum_value=TestEnum.VALUE1,
        list_value=[],
        dict_value={},
    )
    with pytest.raises(
        OumiConfigError,
        match="parent directory does not exist or is not a directory",
    ):
        config.to_yaml("/nonexistent/subdir/out.yaml")


def test_from_yaml_file_not_found_no_interpolation():
    """from_yaml with ignore_interpolation=False raises on missing file."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        TestConfig.from_yaml(
            "/nonexistent/path/config.yaml", ignore_interpolation=False
        )


def test_from_yaml_and_arg_list_nonexistent_config():
    """from_yaml_and_arg_list raises OumiConfigError if file missing."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        TestConfig.from_yaml_and_arg_list(
            config_path="/nonexistent/path/config.yaml",
            arg_list=[],
        )


def test_from_yaml_and_arg_list_nonexistent_config_no_interpolation(tmp_path: Path):
    """Test OumiConfigError via the ignore_interpolation=False branch."""
    with pytest.raises(
        OumiConfigError,
        match="Config file not found or path is not a file",
    ):
        TestConfig.from_yaml_and_arg_list(
            config_path=str(tmp_path / "nonexistent.yaml"),
            arg_list=[],
            ignore_interpolation=False,
        )
