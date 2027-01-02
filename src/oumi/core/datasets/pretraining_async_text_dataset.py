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

import array
import itertools
import queue
import random
import threading
from collections.abc import Callable, Sequence
from typing import Any, cast

import datasets
import torch
from torch.utils.data import IterableDataset

from oumi.core.tokenizers import BaseTokenizer
from oumi.utils.logging import logger

_LARGEST_PRIORITY_VALUE = 2**20
_SMALLEST_PRIORITY_VALUE = 0
_END_PRIORITY_VALUE = _LARGEST_PRIORITY_VALUE + 1
_TOKENIZE_BATCH_SIZE = 256
_BUFFER_COMPACT_MIN_PREFIX = 65536
_QUEUE_PUT_TIMEOUT_SEC = 0.05


class PretrainingAsyncTextDataset(IterableDataset):
    """Iterable dataset that returns constant length chunks of tokens.

    Prefetches, formats, and tokenizes asynchronously from main thread.
    """

    def __init__(
        self,
        tokenizer: BaseTokenizer | None,
        dataset: datasets.Dataset,
        dataset_text_field: str | None = None,
        formatting_func: Callable | None = None,
        infinite: bool = False,
        seq_length: int = 1024,
        sequence_buffer_size: int = 1024,
        eos_token_id: int = 0,
        shuffle: bool = False,
        append_concat_token: bool = True,
        add_special_tokens: bool = True,
        pretokenized: bool = True,
    ):
        """Iterable dataset that returns constant length chunks of tokens.

        Args:
            tokenizer (`BaseTokenizer`):
                The tokenizer used for converting strings to tokens.
            dataset (`dataset.Dataset`):
                Dataset of text samples.
            dataset_text_field (`str`, **optional**):
                Name of the field in the dataset that contains the text.
                Used only if `formatting_func` is `None`.
            formatting_func (`Callable`, **optional**):
                Function that formats the text before tokenization.
                Usually it is recommended to have follows a certain
                pattern such as `"### Question: {question} ### Answer: {answer}"`
            infinite (`bool`, *optional*, defaults to `False`):
                If True the iterator is reset after dataset reaches end else stops.
            seq_length (`int`, *optional*, defaults to `1024`):
                Length of token sequences to return.
                Should set to global_batch_size * 2 for minimum delay.
            sequence_buffer_size (`int`, *optional*, defaults to `1024`):
                Number of token sequences to keep in buffer.
            chars_per_token (`int`, *optional*, defaults to `3.6`):
                Number of characters per token used to estimate number of tokens in
                text buffer.
            eos_token_id (`int`, *optional*, defaults to `0`):
                Id of the end of sequence token if the passed tokenizer does not have
                an EOS token.
            shuffle (`bool`, *optional*, defaults to False):
                Shuffle the examples before they are returned.
            append_concat_token (`bool`, *optional*, defaults to True):
                If true, appends `eos_token_id` at the end of each sample being packed.
            add_special_tokens (`bool`, *optional*, defaults to True):
                If true, tokenizers adds special tokens to each sample being packed.
            pretokenized (`bool`, *optional*, defaults to False):
                If true, the dataset is already tokenized and formatted, and each sample
                is expected to have an "input_ids" field.
        """
        self.tokenizer = tokenizer

        if seq_length <= 0:
            raise ValueError("`seq_length` must be a positive integer.")
        if sequence_buffer_size <= 0:
            raise ValueError("`sequence_buffer_size` must be a positive integer.")

        if not pretokenized and tokenizer is None:
            raise ValueError("Tokenizer is required when dataset is not pretokenized.")

        if tokenizer is None or tokenizer.eos_token_id is None:
            logger.warning(
                "The passed tokenizer does not have an EOS token. We will use the"
                " passed eos_token_id instead which corresponds"
                f" to {eos_token_id}. If this is not the correct EOS token, make sure "
                "to pass the correct eos_token_id."
            )

        self.concat_token_id = (
            tokenizer.eos_token_id
            if tokenizer is not None and tokenizer.eos_token_id is not None
            else eos_token_id
        )
        self.dataset = dataset
        self.seq_length = seq_length
        self._sequence_buffer_size = sequence_buffer_size
        self.infinite = infinite
        self.append_concat_token = append_concat_token
        self.add_special_tokens = add_special_tokens
        self.shuffle = shuffle
        self.pretokenized = pretokenized

        self.tokenized_example_queue = self._create_example_queue()
        # Breaks ties between equal priorities, since the examples can't be compared.
        self._example_counter = itertools.count()
        self._worker_error: Exception | None = None
        self._active_stop_event: threading.Event | None = None
        self._active_worker_thread: threading.Thread | None = None

        if formatting_func is not None:
            self.formatting_func = formatting_func

            if formatting_func.__code__.co_argcount != 1:
                logger.warning(
                    "The passed formatting_func does not have exactly 1 argument. Note "
                    "that additional arguments will remain unused."
                )
        elif dataset_text_field is not None:
            self.formatting_func = lambda x: x[dataset_text_field]
        else:
            self.formatting_func = lambda x: x

    def _create_example_queue(self) -> queue.Queue:
        """Create a fresh bounded queue matching the configured shuffle mode."""
        if self.shuffle:
            return queue.PriorityQueue(maxsize=self._sequence_buffer_size)
        return queue.Queue(maxsize=self._sequence_buffer_size)

    @property
    def column_names(self) -> list[str]:
        """Returns the column names of the dataset."""
        return ["input_ids", "labels"]

    def _put_queue_item(
        self,
        target_queue: queue.Queue,
        item: tuple,
        stop_event: threading.Event,
    ) -> bool:
        """Put an item on the queue without blocking forever on early consumer exit."""
        while not stop_event.is_set():
            try:
                target_queue.put(item, timeout=_QUEUE_PUT_TIMEOUT_SEC)
                return True
            except queue.Full:
                continue
        return False

    def _add_example_to_queue(
        self,
        example,
        *,
        target_queue: queue.Queue | None = None,
        stop_event: threading.Event | None = None,
    ) -> bool:
        """Adds a single example to the queue."""
        queue_ref = (
            target_queue if target_queue is not None else self.tokenized_example_queue
        )
        # Shuffle by using a priority queue with random priority values
        # Note that the tensors themselves are identical,
        # Only the order they are returned is shuffled.
        priority = _SMALLEST_PRIORITY_VALUE
        if self.shuffle:
            priority = random.randint(_SMALLEST_PRIORITY_VALUE, _LARGEST_PRIORITY_VALUE)

        if isinstance(example, dict):
            payload = example
        else:
            input_ids = torch.as_tensor(example, dtype=torch.long)
            payload = {
                "input_ids": input_ids,
                "labels": input_ids.clone(),
            }

        item = (priority, next(self._example_counter), payload)
        if stop_event is not None:
            return self._put_queue_item(queue_ref, item, stop_event)
        queue_ref.put(item)
        return True

    def _dataset_iterator_worker(
        self,
        target_queue: queue.Queue | None = None,
        stop_event: threading.Event | None = None,
    ):
        """Fills the queue, then signals that there are no more samples."""
        queue_ref = (
            target_queue if target_queue is not None else self.tokenized_example_queue
        )
        try:
            self._add_examples_to_queue(
                target_queue=queue_ref,
                stop_event=stop_event,
            )
        except Exception as e:
            # Raised in the main thread by `__iter__`.
            self._worker_error = e
        finally:
            # Have this be the last value. Without it, the main thread waits forever.
            sentinel = (_END_PRIORITY_VALUE, next(self._example_counter), None)
            if stop_event is not None:
                self._put_queue_item(queue_ref, sentinel, stop_event)
            else:
                queue_ref.put(sentinel)

    def _add_examples_to_queue(
        self,
        *,
        target_queue: queue.Queue | None = None,
        stop_event: threading.Event | None = None,
    ):
        queue_ref = (
            target_queue if target_queue is not None else self.tokenized_example_queue
        )
        stop_ref = stop_event if stop_event is not None else threading.Event()
        iterator = iter(self.dataset)
        token_buffer: list[int] = []
        read_pos = 0
        seq_length = self.seq_length
        append_concat = self.append_concat_token
        concat_token_id = cast(int, self.concat_token_id)

        def _flush_full_chunks() -> bool:
            nonlocal read_pos, token_buffer
            available = len(token_buffer) - read_pos
            if available < seq_length:
                return True
            num_chunks = available // seq_length
            end_pos = read_pos + num_chunks * seq_length
            # Convert the contiguous slice once, then clone per chunk so input_ids
            # and labels own independent int64 storage.
            slab = array.array("q", token_buffer[read_pos:end_pos])
            chunks_tensor = torch.frombuffer(slab, dtype=torch.int64).reshape(
                num_chunks, seq_length
            )
            read_pos = end_pos
            if read_pos >= _BUFFER_COMPACT_MIN_PREFIX and read_pos * 2 >= len(
                token_buffer
            ):
                token_buffer = token_buffer[read_pos:]
                read_pos = 0

            for chunk_idx in range(num_chunks):
                if stop_ref.is_set():
                    return False
                input_ids = chunks_tensor[chunk_idx].clone()
                if not self._add_example_to_queue(
                    {"input_ids": input_ids, "labels": input_ids.clone()},
                    target_queue=queue_ref,
                    stop_event=stop_ref,
                ):
                    return False
            return True

        while not stop_ref.is_set():
            raw_batch = []
            for _ in range(_TOKENIZE_BATCH_SIZE):
                try:
                    raw_batch.append(next(iterator))
                except StopIteration:
                    if self.infinite:
                        iterator = iter(self.dataset)
                        logger.warning(
                            "Reached the end of the dataset, resetting to the start."
                        )
                        try:
                            raw_batch.append(next(iterator))
                        except StopIteration:
                            break
                    else:
                        break

            if not raw_batch:
                break

            tokenized_inputs: Sequence[Any]
            if not self.pretokenized:
                if self.tokenizer is None:
                    raise ValueError("Tokenizer is not initialized")
                formatted_batch = [self.formatting_func(sample) for sample in raw_batch]
                tokenized = self.tokenizer(
                    formatted_batch,
                    add_special_tokens=self.add_special_tokens,
                    truncation=False,
                )
                tokenized_inputs = tokenized["input_ids"]  # type: ignore[index]
            else:
                tokenized_inputs = []
                for sample in raw_batch:
                    if "input_ids" not in sample:
                        raise ValueError(
                            "The dataset is pretokenized but does not have an "
                            "'input_ids' field."
                        )
                    tokenized_inputs.append(sample["input_ids"])

            for tokenized_input in tokenized_inputs:
                if isinstance(tokenized_input, list):
                    token_buffer.extend(tokenized_input)
                elif hasattr(tokenized_input, "tolist"):
                    token_buffer.extend(tokenized_input.tolist())
                else:
                    token_buffer.extend(tokenized_input)
                if append_concat:
                    token_buffer.append(concat_token_id)

            if not _flush_full_chunks():
                return

        # Add any remaining tokens as a final example that's padded
        token_limit = 1 if append_concat else 0
        num_remaining_tokens = len(token_buffer) - read_pos
        if num_remaining_tokens > token_limit and not stop_ref.is_set():
            trailing = array.array("q", token_buffer[read_pos:])
            pad_len = seq_length - num_remaining_tokens
            if pad_len > 0:
                trailing.extend([concat_token_id] * pad_len)
            input_ids = torch.frombuffer(trailing, dtype=torch.int64).clone()
            self._add_example_to_queue(
                {"input_ids": input_ids, "labels": input_ids.clone()},
                target_queue=queue_ref,
                stop_event=stop_ref,
            )

    def __iter__(self):
        """Iterates through the dataset with most work on a separate thread."""
        # Clean up any leftover worker from a previous partially consumed iterator.
        if self._active_stop_event is not None:
            self._active_stop_event.set()
        if (
            self._active_worker_thread is not None
            and self._active_worker_thread.is_alive()
        ):
            self._active_worker_thread.join()

        self._worker_error = None
        target_queue = self._create_example_queue()
        self.tokenized_example_queue = target_queue
        stop_event = threading.Event()
        self._active_stop_event = stop_event

        # Set worker thread to daemon so it dies when the program finishes.
        worker_thread = threading.Thread(
            target=self._dataset_iterator_worker,
            args=(target_queue, stop_event),
            daemon=True,
        )
        self._active_worker_thread = worker_thread
        worker_thread.start()
        try:
            while True:
                _, _, tensors = target_queue.get()
                if tensors is None:
                    break
                yield tensors
        finally:
            stop_event.set()
            worker_thread.join()

        if self._worker_error is not None:
            raise self._worker_error
