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

import asyncio
import bisect
import operator
import time
from collections import deque
from dataclasses import dataclass

_SECOND_ITEM = operator.itemgetter(1)


@dataclass
class RequestRecord:
    """A single request's token usage recorded in the sliding window."""

    timestamp: float
    """Unix timestamp when this request was recorded."""

    input_tokens: int
    """Number of input (prompt) tokens consumed by this request."""

    output_tokens: int
    """Number of output (completion) tokens consumed by this request."""

    is_request: bool = True
    """Whether this record counts as a request toward the RPM limit. A request is
    counted when it is sent; the tokens its response reports are recorded later
    in a record that doesn't count again."""


@dataclass
class UsageStats:
    """Aggregated usage statistics over the current sliding window."""

    requests: int
    """Number of requests made within the sliding window."""

    input_tokens: int
    """Total input tokens consumed within the sliding window."""

    output_tokens: int
    """Total output tokens consumed within the sliding window."""


class UsageTracker:
    """Tracks API usage within a sliding time window.

    Maintains a deque of RequestRecord entries and purges records that have expired
    from the current window. Methods are thread safe using asyncio lock.
    """

    def __init__(self, window_size_seconds: float = 60.0):
        """Initialize the usage tracker.

        Args:
            window_size_seconds: Width of the sliding window in seconds.
            (Default is 60s per OpenAI and Anthropic)
        """
        self._window_size_seconds = window_size_seconds
        self._history: deque[RequestRecord] = deque()
        self._lock = asyncio.Lock()
        # Parallel O(1)/O(log W) sliding-window indices synced with `_history`.
        self._request_timestamps: deque[float] = deque()
        self._input_token_prefix: deque[tuple[float, int]] = deque()
        self._output_token_prefix: deque[tuple[float, int]] = deque()
        self._input_prefix_offset: int = 0
        self._output_prefix_offset: int = 0
        self._total_requests: int = 0
        self._total_input_tokens: int = 0
        self._total_output_tokens: int = 0
        self._indexed_history_id: int = id(self._history)
        self._indexed_history_len: int = 0

    def _is_index_synced(self) -> bool:
        """Return True if parallel indices match `_history` without external edits."""
        return (
            id(self._history) == self._indexed_history_id
            and len(self._history) == self._indexed_history_len
        )

    def _rebuild_index(self) -> None:
        """Rebuild parallel indices from `_history` after external mutation."""
        self._request_timestamps.clear()
        self._input_token_prefix.clear()
        self._output_token_prefix.clear()
        self._input_prefix_offset = 0
        self._output_prefix_offset = 0
        self._total_requests = 0
        self._total_input_tokens = 0
        self._total_output_tokens = 0

        in_cum = 0
        out_cum = 0
        for rec in self._history:
            if rec.is_request:
                self._request_timestamps.append(rec.timestamp)
                self._total_requests += 1
            if rec.input_tokens > 0:
                in_cum += rec.input_tokens
                self._input_token_prefix.append((rec.timestamp, in_cum))
                self._total_input_tokens += rec.input_tokens
            if rec.output_tokens > 0:
                out_cum += rec.output_tokens
                self._output_token_prefix.append((rec.timestamp, out_cum))
                self._total_output_tokens += rec.output_tokens

        self._indexed_history_id = id(self._history)
        self._indexed_history_len = len(self._history)

    def _append_record(self, record: RequestRecord) -> None:
        """Append a record to `_history` and maintain parallel indices in O(1)."""
        if not self._is_index_synced():
            self._history.append(record)
            self._rebuild_index()
            return

        self._history.append(record)
        self._indexed_history_len += 1
        if record.is_request:
            self._request_timestamps.append(record.timestamp)
            self._total_requests += 1
        if record.input_tokens > 0:
            prev_cum = (
                self._input_token_prefix[-1][1]
                if self._input_token_prefix
                else self._input_prefix_offset
            )
            self._input_token_prefix.append(
                (record.timestamp, prev_cum + record.input_tokens)
            )
            self._total_input_tokens += record.input_tokens
        if record.output_tokens > 0:
            prev_cum = (
                self._output_token_prefix[-1][1]
                if self._output_token_prefix
                else self._output_prefix_offset
            )
            self._output_token_prefix.append(
                (record.timestamp, prev_cum + record.output_tokens)
            )
            self._total_output_tokens += record.output_tokens

    async def record(
        self, input_tokens: int, output_tokens: int, *, is_request: bool = True
    ) -> None:
        """Record usage for a completed request.

        Args:
            input_tokens: Number of input (prompt) tokens used.
            output_tokens: Number of output (completion) tokens used.
            is_request: Whether the record counts as a request toward the RPM limit.
        """
        async with self._lock:
            now = time.time()
            self._purge_expired(now)
            self._append_record(
                RequestRecord(
                    timestamp=now,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    is_request=is_request,
                )
            )

    # Unused but kept for tracking/debugging
    async def get_stats(self) -> UsageStats:
        """Return aggregated usage stats for the current sliding window.

        Returns:
            UsageStats with the number of requests, total input tokens, and
            total output tokens
        """
        async with self._lock:
            now = time.time()
            self._purge_expired(now)
            return UsageStats(
                requests=self._total_requests,
                input_tokens=self._total_input_tokens,
                output_tokens=self._total_output_tokens,
            )

    def _purge_expired(self, now: float) -> None:
        """Remove records that have aged out of the sliding window.

        To be called while holding self._lock to prevent race conditions.

        Args:
            now: Current timestamp from time.
        """
        if not self._is_index_synced():
            self._rebuild_index()

        cutoff = now - self._window_size_seconds
        while self._history and self._history[0].timestamp < cutoff:
            rec = self._history.popleft()
            self._indexed_history_len -= 1
            if rec.is_request:
                self._request_timestamps.popleft()
                self._total_requests -= 1
            if rec.input_tokens > 0:
                _, cum = self._input_token_prefix.popleft()
                self._total_input_tokens -= rec.input_tokens
                if not self._input_token_prefix:
                    self._input_prefix_offset = 0
                else:
                    self._input_prefix_offset = cum
            if rec.output_tokens > 0:
                _, cum = self._output_token_prefix.popleft()
                self._total_output_tokens -= rec.output_tokens
                if not self._output_token_prefix:
                    self._output_prefix_offset = 0
                else:
                    self._output_prefix_offset = cum

    def _wait_seconds_for_prefix_tpm(
        self,
        prefix_queue: deque[tuple[float, int]],
        prefix_offset: int,
        total_tokens: int,
        now: float,
        limit: int | None,
    ) -> float:
        """Compute TPM wait time in O(log W) using monotonic prefix sums."""
        if limit is None or not prefix_queue or total_tokens < limit:
            return 0.0
        # Need smallest index where cumulative expired tokens > total_tokens - limit.
        target = total_tokens - limit + prefix_offset
        idx = bisect.bisect_right(prefix_queue, target, key=_SECOND_ITEM)
        if idx < len(prefix_queue):
            return self._window_size_seconds - (now - prefix_queue[idx][0])
        return 0.0

    def _compute_wait_seconds_indexed(
        self,
        now: float,
        requests_per_minute: int | None,
        input_tokens_per_minute: int | None,
        output_tokens_per_minute: int | None,
    ) -> float:
        """Compute wait time in O(1) for RPM and O(log W) for TPM using synced index."""
        window = self._window_size_seconds
        wait_rpm = 0.0
        if (
            requests_per_minute is not None
            and len(self._request_timestamps) >= requests_per_minute
        ):
            pivot_ts = self._request_timestamps[
                len(self._request_timestamps) - requests_per_minute
            ]
            wait_rpm = window - (now - pivot_ts)

        wait_itpm = self._wait_seconds_for_prefix_tpm(
            self._input_token_prefix,
            self._input_prefix_offset,
            self._total_input_tokens,
            now,
            input_tokens_per_minute,
        )
        wait_otpm = self._wait_seconds_for_prefix_tpm(
            self._output_token_prefix,
            self._output_prefix_offset,
            self._total_output_tokens,
            now,
            output_tokens_per_minute,
        )
        return max(0.0, wait_rpm, wait_itpm, wait_otpm)


class RateLimiter:
    """Sliding window rate limiter for requests per minute and tokens per minute.

    Enforces up to three independent limits simultaneously:
    - Requests per minute (RPM)
    - Input tokens per minute (input TPM)
    - Output tokens per minute (output TPM)

    Before each request, call wait_if_needed() to sleep until all active
    limits have bandwidth.

    Token counts are consumed from the normalized output of
    RemoteInferenceEngine._extract_usage_from_response(), which maps to this
    format: prompt_tokens / completion_tokens:

    """

    def __init__(
        self,
        tracker: UsageTracker,
        requests_per_minute: int | None = None,
        input_tokens_per_minute: int | None = None,
        output_tokens_per_minute: int | None = None,
    ):
        """Initialize the rate limiter.

        Args:
            tracker: The UsageTracker instance that creates the sliding window.
            requests_per_minute: Maximum API calls allowed per minute.
            input_tokens_per_minute: Maximum input (prompt) tokens per minute.
            output_tokens_per_minute: Maximum output (completion) tokens per minute.
        """
        if requests_per_minute is not None and requests_per_minute < 1:
            raise ValueError("requests_per_minute must be greater than or equal to 1.")
        if input_tokens_per_minute is not None and input_tokens_per_minute < 1:
            raise ValueError(
                "input_tokens_per_minute must be greater than or equal to 1."
            )
        if output_tokens_per_minute is not None and output_tokens_per_minute < 1:
            raise ValueError(
                "output_tokens_per_minute must be greater than or equal to 1."
            )
        self._tracker = tracker
        self._requests_per_minute = requests_per_minute
        self._input_tokens_per_minute = input_tokens_per_minute
        self._output_tokens_per_minute = output_tokens_per_minute
        # Queue waiters to prevent synchronized wakeups in case of concurrent requests
        self._wait_queue_lock = asyncio.Lock()

    def has_limits(self) -> bool:
        """Return True if any of the rate limits are configured."""
        return any(
            [
                self._requests_per_minute is not None,
                self._input_tokens_per_minute is not None,
                self._output_tokens_per_minute is not None,
            ]
        )

    async def wait_if_needed(self) -> None:
        """Sleep until all configured rate limits have bandwidth.

        Computes the minimum wait time required to bring all active limits
        below their thresholds, then sleep for that duration. Waiters are
        serialized to prevent synchronized wakeups when many coroutines
        spawn on the limiter simultaneously. No action when no limits are
        configured.

        Once all limits have bandwidth, counts the caller's request right away,
        before it is sent, so requests still in flight, failed attempts and
        responses without usage all count toward the RPM limit.
        """
        if not self.has_limits():
            return

        async with self._wait_queue_lock:  # Queue waiters
            while True:
                async with (
                    self._tracker._lock
                ):  # Hold the lock to purge expired request
                    now = time.time()
                    self._tracker._purge_expired(now)
                    wait_seconds = self._compute_wait_seconds(
                        self._tracker._history, now
                    )
                    if wait_seconds <= 0:  # All limits have bandwidth
                        # Count the request now, under the same lock, so the
                        # next waiter sees it.
                        self._tracker._append_record(
                            RequestRecord(
                                timestamp=now, input_tokens=0, output_tokens=0
                            )
                        )
                        return
                await asyncio.sleep(wait_seconds)

    async def record_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Record token usage from a completed API request.

        Should be called immediately after the API response is received and
        its usage field is extracted, to count tokens even if later conversion
        subsequently fails.

        Args:
            input_tokens: Prompt tokens consumed (prompt_tokens from the
                normalized usage dict).
            output_tokens: Completion tokens generated (completion_tokens from the
                from the normalized usage dict).
        """
        # wait_if_needed() already counted the request when it was sent.
        await self._tracker.record(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            is_request=False,
        )

    def _wait_seconds_for_rpm(
        self, history: deque[RequestRecord], now: float, window: float
    ) -> float:
        """Return the seconds to wait due to the RPM limit, or 0.0 if None."""
        rpm = self._requests_per_minute
        if rpm is None or not history:
            return 0.0
        count = 0
        for record in reversed(history):
            if record.is_request:
                count += 1
                if count == rpm:
                    # Wait until the pivot entry expires: the entry that must leave
                    # the window for len(requests) to drop below requests_per_minute.
                    return window - (now - record.timestamp)
        return 0.0

    def _wait_seconds_for_tpm(
        self,
        history: deque[RequestRecord],
        now: float,
        window: float,
        limit: int | None,
        token_field: str,
    ) -> float:
        """Return the seconds to wait due to a token per minute limit, or 0.0 if None.

        Traverses the history from oldest to newest, accumulating tokens, and
        returns the time until the record that would free enough bandwidth exits
        the sliding window.

        Args:
            history: Already-purged deque of RequestRecord entries.
            now: Current timestamp.
            window: Window size in seconds.
            limit: The token per minute limit. Returns 0.0 if None.
            token_field: Attribute name on RequestRecord to read ("input_tokens" or
            "output_tokens").
        """
        if limit is None or not history:
            return 0.0
        is_input = token_field == "input_tokens"
        total = 0
        for record in history:
            total += record.input_tokens if is_input else record.output_tokens
        if total < limit:  # No need to wait
            return 0.0
        target = total - limit
        accumulated = 0
        for record in history:
            accumulated += record.input_tokens if is_input else record.output_tokens
            if accumulated > target:  # Accumulated enough that remaining < limit
                return window - (now - record.timestamp)
        return 0.0

    def _compute_wait_seconds(self, history: deque[RequestRecord], now: float) -> float:
        """Compute the number of seconds to wait before the next request.

        Checks each configured limit independently and returns the maximum
        required sleep across all of them.

        Args:
            history: The current (already purged) deque of RequestRecord entries.
            now: Current timestamp from time.time().

        Returns:
            Seconds to sleep. Always >= 0.0.
            (Returns 0 if no sleep is required.)
        """
        if history is self._tracker._history and self._tracker._is_index_synced():
            return self._tracker._compute_wait_seconds_indexed(
                now,
                self._requests_per_minute,
                self._input_tokens_per_minute,
                self._output_tokens_per_minute,
            )
        window = self._tracker._window_size_seconds
        wait_rpm = self._wait_seconds_for_rpm(history, now, window)
        wait_itpm = self._wait_seconds_for_tpm(
            history, now, window, self._input_tokens_per_minute, "input_tokens"
        )
        wait_otpm = self._wait_seconds_for_tpm(
            history, now, window, self._output_tokens_per_minute, "output_tokens"
        )
        # Return the maximum of all the three wait times
        return max(0.0, wait_rpm, wait_itpm, wait_otpm)
