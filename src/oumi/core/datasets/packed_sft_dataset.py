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


from array import array
from typing import cast

import torch
from tqdm import tqdm
from typing_extensions import override

from oumi.core.constants import LABEL_IGNORE_INDEX
from oumi.core.datasets.base_map_dataset import BaseMapDataset
from oumi.core.datasets.base_sft_dataset import BaseSftDataset
from oumi.utils.logging import logger


class PackedSftDataset(BaseMapDataset):
    """A dataset that packs samples from a base SFT dataset to maximize efficiency."""

    def __init__(
        self,
        base_dataset: BaseSftDataset,
        max_seq_len: int,
        show_progress: bool = True,
        split_samples: bool = False,
        concat_token_id: int | None = None,
        pad_token_id: int | None = None,
        enable_padding: bool = True,
        **kwargs,
    ):
        """Initialize the PackedSftDataset.

        Args:
            base_dataset: The base SFT dataset to pack samples from.
            max_seq_len: Maximum sequence length for packed samples.
            show_progress: Whether to show progress bar during packing.
                Defaults to True.
            split_samples: Whether to split samples that are longer than max_seq_len.
                If False, samples longer than max_seq_len will be skipped.
                Defaults to False.
            concat_token_id: Token ID to use for concatenating samples.
                If None, samples will be concatenated without a separator token.
                Defaults to None.
            pad_token_id: Token ID to use for padding.
                Required if enable_padding is True. Defaults to None.
            enable_padding: Whether to pad sequences to max_seq_len.
                If True, pad_token_id must be provided. Defaults to True.
            **kwargs: Additional arguments passed to BaseMapDataset.
        """
        super().__init__(**kwargs, dataset_name=base_dataset.dataset_name)

        self.base_dataset = base_dataset

        self._max_seq_len = max_seq_len
        self._disable_tqdm = not show_progress
        self._split_samples = split_samples
        self._concat_token_id = concat_token_id
        self._pad_token_id = pad_token_id
        self._enable_padding = enable_padding
        self._data: list[dict[str, torch.Tensor]] = []

        if max_seq_len <= 0:
            raise ValueError("`max_seq_len` must be a positive integer.")

        if self._enable_padding and self._pad_token_id is None:
            raise ValueError(
                "`pad_token_id` must be provided if `enable_padding` is True"
            )

        self._check_dataset_compatibility()
        self._load_data()

    @override
    def _load_data(self) -> None:
        """Pack the base dataset into constant-length samples."""
        num_samples = len(self.base_dataset)
        if num_samples == 0:
            return

        # Inspect the first non-empty sample to pick the zero-unboxing path.
        # Tensor inputs (e.g., BaseSftDataset(return_tensors=True)) stay in C++
        # int64 tensors via chunk concatenation; Python list inputs pack into a
        # contiguous C int64 array('q') buffer so torch.frombuffer avoids
        # per-element PyLong unboxing/reboxing.
        use_tensor_path: bool | None = None
        for probe_idx in range(num_samples):
            probe_ids = self.base_dataset[probe_idx]["input_ids"]
            if len(probe_ids) > 0:
                use_tensor_path = isinstance(probe_ids, torch.Tensor)
                break

        if use_tensor_path is None:
            # All samples are empty; still verify label lengths match.
            for idx in range(num_samples):
                sample = self.base_dataset[idx]
                ids_len = len(sample["input_ids"])
                labels_len = len(sample["labels"])
                if ids_len != labels_len:
                    raise ValueError(
                        f"Sample {idx} has mismatched 'input_ids' ({ids_len}) "
                        f"and 'labels' ({labels_len}) lengths."
                    )
            return

        iterator = tqdm(
            range(num_samples),
            desc="Packing dataset",
            dynamic_ncols=True,
            disable=self._disable_tqdm,
        )
        if use_tensor_path:
            self._pack_tensor_samples(iterator)
        else:
            self._pack_sequence_samples(iterator)

    def _pack_tensor_samples(self, iterator) -> None:
        """Pack tensor samples directly without per-token Python unboxing."""
        max_len = self._max_seq_len
        split_samples = self._split_samples
        concat_token_id = self._concat_token_id
        pad_enabled = self._enable_padding and self._pad_token_id is not None
        pad_token_id = self._pad_token_id if self._pad_token_id is not None else 0

        concat_id_tensor = (
            torch.tensor([concat_token_id], dtype=torch.long)
            if concat_token_id is not None
            else None
        )
        concat_label_tensor = (
            torch.tensor([LABEL_IGNORE_INDEX], dtype=torch.long)
            if concat_token_id is not None
            else None
        )

        ids_chunks: list[torch.Tensor] = []
        labels_chunks: list[torch.Tensor] = []
        buf_len = 0
        data = self._data

        def _flush_tensor_chunks() -> None:
            nonlocal buf_len
            if len(ids_chunks) == 1:
                cat_ids = ids_chunks[0]
                cat_labels = labels_chunks[0]
                owns_storage = False
            else:
                cat_ids = torch.cat(ids_chunks)
                cat_labels = torch.cat(labels_chunks)
                owns_storage = True

            if pad_enabled and buf_len < max_len:
                out_ids = torch.empty(max_len, dtype=torch.long)
                out_ids[:buf_len] = cat_ids
                out_ids[buf_len:] = pad_token_id

                out_labels = torch.empty(max_len, dtype=torch.long)
                out_labels[:buf_len] = cat_labels
                out_labels[buf_len:] = LABEL_IGNORE_INDEX
                data.append({"input_ids": out_ids, "labels": out_labels})
            elif owns_storage:
                data.append({"input_ids": cat_ids, "labels": cat_labels})
            else:
                data.append(
                    {"input_ids": cat_ids.clone(), "labels": cat_labels.clone()}
                )

            ids_chunks.clear()
            labels_chunks.clear()
            buf_len = 0

        def _to_1d_long(value) -> torch.Tensor:
            if isinstance(value, torch.Tensor):
                t = value if value.dtype == torch.long else value.to(dtype=torch.long)
                return t if t.ndim == 1 else t.reshape(-1)
            return torch.as_tensor(value, dtype=torch.long).reshape(-1)

        for idx in iterator:
            sample = self.base_dataset[idx]
            src_ids = sample["input_ids"]
            src_labels = sample["labels"]
            sample_len = (
                src_ids.numel() if isinstance(src_ids, torch.Tensor) else len(src_ids)
            )
            labels_len = (
                src_labels.numel()
                if isinstance(src_labels, torch.Tensor)
                else len(src_labels)
            )
            if sample_len != labels_len:
                raise ValueError(
                    f"Sample {idx} has mismatched 'input_ids' ({sample_len}) "
                    f"and 'labels' ({labels_len}) lengths."
                )

            if sample_len > max_len and not split_samples:
                logger.warning(
                    f"Dataset sample is too long ({sample_len} > {max_len}). "
                    "Please set `split_samples=True` or increase `max_seq_len`. "
                    "This sample will be skipped."
                )
                continue

            if sample_len == 0:
                continue

            add_concat = concat_token_id is not None and buf_len > 0
            potential_len = buf_len + sample_len + (1 if add_concat else 0)

            if not split_samples and potential_len > max_len and buf_len > 0:
                _flush_tensor_chunks()
                add_concat = False
                potential_len = sample_len

            if add_concat:
                assert concat_id_tensor is not None
                assert concat_label_tensor is not None
                ids_chunks.append(concat_id_tensor)
                labels_chunks.append(concat_label_tensor)

            ids_chunks.append(_to_1d_long(src_ids))
            labels_chunks.append(_to_1d_long(src_labels))
            buf_len = potential_len

            if split_samples:
                if buf_len >= max_len:
                    flat_ids = (
                        ids_chunks[0] if len(ids_chunks) == 1 else torch.cat(ids_chunks)
                    )
                    flat_labels = (
                        labels_chunks[0]
                        if len(labels_chunks) == 1
                        else torch.cat(labels_chunks)
                    )
                    offset = 0
                    while buf_len - offset >= max_len:
                        end = offset + max_len
                        data.append(
                            {
                                "input_ids": flat_ids[offset:end].clone(),
                                "labels": flat_labels[offset:end].clone(),
                            }
                        )
                        offset = end

                    rem = buf_len - offset
                    ids_chunks.clear()
                    labels_chunks.clear()
                    if rem > 0:
                        ids_chunks.append(flat_ids[offset:].clone())
                        labels_chunks.append(flat_labels[offset:].clone())
                    buf_len = rem
            elif buf_len == max_len:
                _flush_tensor_chunks()

        if buf_len > 0:
            _flush_tensor_chunks()

    def _pack_sequence_samples(self, iterator) -> None:
        """Pack Python sequence samples using a contiguous C int64 array buffer."""
        max_len = self._max_seq_len
        split_samples = self._split_samples
        concat_token_id = self._concat_token_id
        pad_enabled = self._enable_padding and self._pad_token_id is not None
        pad_token_id = self._pad_token_id if self._pad_token_id is not None else 0

        buf_ids = array("q")
        buf_labels = array("q")
        data = self._data

        def _flush_array_buffer() -> None:
            length = len(buf_ids)
            if pad_enabled and length < max_len:
                out_ids = torch.empty(max_len, dtype=torch.long)
                out_ids[:length] = torch.frombuffer(buf_ids, dtype=torch.long)
                out_ids[length:] = pad_token_id

                out_labels = torch.empty(max_len, dtype=torch.long)
                out_labels[:length] = torch.frombuffer(buf_labels, dtype=torch.long)
                out_labels[length:] = LABEL_IGNORE_INDEX
                data.append({"input_ids": out_ids, "labels": out_labels})
            else:
                data.append(
                    {
                        "input_ids": torch.frombuffer(
                            buf_ids, dtype=torch.long
                        ).clone(),
                        "labels": torch.frombuffer(
                            buf_labels, dtype=torch.long
                        ).clone(),
                    }
                )

        for idx in iterator:
            sample = self.base_dataset[idx]
            src_ids = sample["input_ids"]
            src_labels = sample["labels"]
            sample_len = (
                src_ids.numel() if isinstance(src_ids, torch.Tensor) else len(src_ids)
            )
            labels_len = (
                src_labels.numel()
                if isinstance(src_labels, torch.Tensor)
                else len(src_labels)
            )
            if sample_len != labels_len:
                raise ValueError(
                    f"Sample {idx} has mismatched 'input_ids' ({sample_len}) "
                    f"and 'labels' ({labels_len}) lengths."
                )

            if sample_len > max_len and not split_samples:
                logger.warning(
                    f"Dataset sample is too long ({sample_len} > {max_len}). "
                    "Please set `split_samples=True` or increase `max_seq_len`. "
                    "This sample will be skipped."
                )
                continue

            if sample_len == 0:
                continue

            buf_len = len(buf_ids)
            add_concat = concat_token_id is not None and buf_len > 0
            potential_len = buf_len + sample_len + (1 if add_concat else 0)

            if not split_samples and potential_len > max_len and buf_len > 0:
                _flush_array_buffer()
                buf_ids = array("q")
                buf_labels = array("q")
                buf_len = 0
                add_concat = False
                potential_len = sample_len

            if add_concat:
                buf_ids.append(concat_token_id)  # type: ignore[arg-type]
                buf_labels.append(LABEL_IGNORE_INDEX)

            if isinstance(src_ids, torch.Tensor) and isinstance(
                src_labels, torch.Tensor
            ):
                buf_ids.extend(cast(list[int], src_ids.reshape(-1).tolist()))
                buf_labels.extend(cast(list[int], src_labels.reshape(-1).tolist()))
            else:
                buf_ids.extend(
                    src_ids.reshape(-1).tolist()
                    if isinstance(src_ids, torch.Tensor)
                    else src_ids
                )
                buf_labels.extend(
                    cast(list[int], src_labels.reshape(-1).tolist())
                    if isinstance(src_labels, torch.Tensor)
                    else src_labels
                )

            if split_samples:
                cur_len = len(buf_ids)
                if cur_len >= max_len:
                    view_ids = torch.frombuffer(buf_ids, dtype=torch.long)
                    view_labels = torch.frombuffer(buf_labels, dtype=torch.long)
                    offset = 0
                    while cur_len - offset >= max_len:
                        end = offset + max_len
                        data.append(
                            {
                                "input_ids": view_ids[offset:end].clone(),
                                "labels": view_labels[offset:end].clone(),
                            }
                        )
                        offset = end

                    if offset < cur_len:
                        buf_ids = array("q", buf_ids[offset:])
                        buf_labels = array("q", buf_labels[offset:])
                    else:
                        buf_ids = array("q")
                        buf_labels = array("q")
            elif len(buf_ids) == max_len:
                _flush_array_buffer()
                buf_ids = array("q")
                buf_labels = array("q")

        if len(buf_ids) > 0:
            _flush_array_buffer()

    @override
    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """Get a pack from the dataset by index."""
        if idx >= len(self):
            raise IndexError(f"Index {idx} is out of bounds for PackedSftDataset")
        return self._data[idx]

    @override
    def transform(self, example: dict) -> dict:
        """No-op transform."""
        return example

    #
    # Private methods
    #
    def _append_packed_sample_to_dataset(self, buffer: dict[str, list]) -> None:
        """Creates a fixed length training sample from the buffer and add to dataset."""
        buffer_len = self._get_sample_len(buffer)

        if buffer_len > self._max_seq_len:
            raise ValueError(
                "Buffer is too long "
                f"({buffer_len} >= {self._max_seq_len}). "
                "Please increase `max_seq_len`."
            )

        # Convert lists to tensors
        sample = {k: torch.tensor(v, dtype=torch.long) for k, v in buffer.items()}

        # Pad if needed
        if self._enable_padding and self._pad_token_id is not None:
            if buffer_len < self._max_seq_len:
                pad_length = self._max_seq_len - buffer_len
                for name, value in sample.items():
                    if name == "labels":
                        pad_value = LABEL_IGNORE_INDEX
                    else:
                        pad_value = self._pad_token_id

                    sample[name] = torch.cat(
                        [
                            sample[name],
                            torch.full(
                                (pad_length,), fill_value=pad_value, dtype=torch.long
                            ),
                        ]
                    )

        self._data.append(sample)

    def _append_sample_to_buffer(
        self, sample: dict[str, list], buffer: dict[str, list]
    ) -> None:
        """Append a single training sample to the buffer.

        If concat token is enabled, and if and only if we actually concatenate
        two samples, we add the concat token in between the two samples
        """
        if len(sample["input_ids"]) == 0:
            # Nothing to add
            return

        should_add_concat_token = self._concat_token_id is not None

        if len(buffer["input_ids"]) == 0:
            # Buffer is empty, so we're not concatenating two different samples
            # no need to add concat token
            should_add_concat_token = False

        if should_add_concat_token:
            buffer["input_ids"].append(self._concat_token_id)
            buffer["labels"].append(LABEL_IGNORE_INDEX)  # exclude from loss

        buffer["input_ids"].extend(sample["input_ids"])
        buffer["labels"].extend(sample["labels"])

    def _split_sample(
        self, sample: dict[str, list], cutoff: int
    ) -> tuple[dict[str, list], dict[str, list]]:
        """Split a sample into two parts at the cutoff point.

        Args:
            sample: Dictionary containing lists to split
            cutoff: Index at which to split the lists

        Returns:
            Tuple of two dictionaries containing the split lists
        """
        first_half = {k: v[:cutoff] for k, v in sample.items()}
        second_half = {k: v[cutoff:] for k, v in sample.items()}
        return first_half, second_half

    def _get_empty_buffer(self) -> dict[str, list]:
        """Get an empty buffer with all required fields."""
        return {
            "input_ids": [],
            "labels": [],
        }

    def _get_sample_len(self, buffer: dict[str, list]) -> int:
        """Get the length of the samples in the buffer."""
        return len(buffer["input_ids"])

    def _get_potential_sample_len(
        self, sample: dict[str, list], buffer: dict[str, list]
    ) -> int:
        """Get the length of the samples in the buffer."""
        buffer_len = self._get_sample_len(buffer)
        sample_len = self._get_sample_len(sample)

        # In case we don't need to add a concat token
        if self._concat_token_id is None or buffer_len == 0 or sample_len == 0:
            return buffer_len + sample_len

        # In case we need to add a concat token
        return buffer_len + sample_len + 1

    def _check_dataset_compatibility(self) -> None:
        """Check the base dataset for errors."""
        if len(self.base_dataset) == 0:
            raise ValueError("Base dataset is empty. Cannot pack empty dataset.")

        keys = set(self.base_dataset[0].keys())

        if "input_ids" not in keys:
            raise ValueError("Base dataset must contain 'input_ids' key.")

        if "labels" not in keys:
            raise ValueError("Base dataset must contain 'labels' key.")

        if set(keys) != {"input_ids", "labels"}:
            logger.warning(
                "Base dataset contains additional keys. "
                "Only 'input_ids' and 'labels' will be used."
            )
