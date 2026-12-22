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

import json
from itertools import islice
from pathlib import Path
from typing import Any

import jsonlines
import pandas as pd

try:
    import openpyxl  # noqa: F401  # pyright: ignore[reportMissingModuleSource]
except ImportError:
    openpyxl = None  # type: ignore[assignment]


def load_json(filename: str | Path) -> Any:
    """Load JSON data from a file.

    Args:
        filename: Path to the JSON file.

    Returns:
        dict: Parsed JSON data.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        json.JSONDecodeError: If the file contains invalid JSON.
    """
    file_path = Path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"The file {filename} does not exist.")

    with file_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: dict[str, Any], filename: str | Path, indent: int = 2) -> None:
    """Save data as a formatted JSON file.

    Args:
        data: The data to be saved as JSON.
        filename: Path where the JSON file will be saved.
        indent: Number of spaces for indentation. Defaults to 2.

    Raises:
        TypeError: If the data is not JSON serializable.
    """
    file_path = Path(filename)
    with file_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=indent, ensure_ascii=False)


def load_file(filename: str | Path, encoding: str = "utf-8") -> str:
    """Load a file as a string.

    Args:
        filename: Path to the file.
        encoding: Encoding to use when reading the file. Defaults to "utf-8".

    Returns:
        str: The content of the file.

    Raises:
        FileNotFoundError: If the file doesn't exist.
    """
    file_path = Path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"The file {filename} does not exist.")

    with file_path.open("r", encoding=encoding) as file:
        return file.read()


def get_oumi_root_directory() -> Path:
    """Get the root directory of the Oumi project.

    Returns:
        Path: The absolute path to the Oumi project's root directory.
    """
    return Path(__file__).parent.parent.resolve()


def load_jsonlines(
    filename: str | Path, max_items: int | None = None
) -> list[dict[str, Any]]:
    """Load a jsonlines file.

    Args:
        filename: Path to the jsonlines file.
        max_items: Maximum number of items to load. The rest of the file is not read.
            If None, loads all items.

    Returns:
        List[Dict[str, Any]]: A list of dictionaries, each representing a
            JSON object from the file.

    Raises:
        FileNotFoundError: If the file doesn't exist.
        jsonlines.InvalidLineError: If the file contains invalid JSON.
    """
    file_path = Path(filename)

    if file_path.is_dir():
        raise ValueError(
            f"Provided path is a directory, expected a file: '{filename}'."
        )

    if not file_path.is_file():
        raise FileNotFoundError(f"Provided path does not exist: '{filename}'.")

    with jsonlines.open(file_path) as reader:
        return list(islice(reader, max_items))


def save_jsonlines(filename: str | Path, data: list[dict[str, Any]]) -> None:
    """Save a list of dictionaries to a jsonlines file.

    Args:
        filename: Path to the jsonlines file to be created or overwritten.
        data: A list of dictionaries to be saved as JSON objects.

    Raises:
        IOError: If there's an error writing to the file.
    """
    file_path = Path(filename)

    try:
        with jsonlines.open(file_path, mode="w") as writer:
            writer.write_all(data)
    except OSError as e:
        raise OSError(f"Error writing to file {filename}") from e


def load_xlsx_all_sheets(filename: str | Path) -> pd.DataFrame:
    """Load all sheets from an XLSX file and concatenate them into a single DataFrame.

    Args:
        filename: Path to the XLSX file.

    Returns:
        pd.DataFrame: DataFrame containing all data from all sheets concatenated.

    Raises:
        ImportError: If openpyxl is not installed.
        FileNotFoundError: If the file doesn't exist.
    """
    if openpyxl is None:
        raise ImportError(
            "openpyxl is not installed. Please install it with "
            "`pip install oumi[synthesis]` or `pip install openpyxl`."
        )

    file_path = Path(filename)
    if not file_path.exists():
        raise FileNotFoundError(f"The file {filename} does not exist.")

    # Read all sheets from the XLSX file
    all_sheets = pd.read_excel(file_path, sheet_name=None, engine="openpyxl")

    # Handle empty XLSX files (no sheets)
    if not all_sheets:
        return pd.DataFrame()

    # Concatenate all DataFrames from all sheets
    return pd.concat(all_sheets.values(), ignore_index=True)
