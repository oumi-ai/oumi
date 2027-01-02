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
import time
from collections import deque

from oumi.core.async_utils import safe_asyncio_run


class AdaptiveSemaphore:
    """A semaphore that can dynamically adjust capacity while preserving waiters."""

    def __init__(self, initial_capacity: int):
        """Initialize the adaptive semaphore.

        Args:
            initial_capacity: The initial capacity of the semaphore.
        """
        if initial_capacity <= 0:
            raise ValueError("Initial capacity must be greater than 0.")

        self._max_capacity = initial_capacity
        self._current_capacity = initial_capacity
        self._waiters: deque = deque()
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        """Enter the context manager."""
        await self.acquire()
        return None

    async def __aexit__(self, exc_type, exc, tb):
        """Exit the context manager."""
        await self._release_async()

    def __repr__(self):
        """Return a string representation of the semaphore."""
        return (
            f"AdaptiveSemaphore(capacity={self._max_capacity}, "
            f"current_count={self._current_capacity})"
        )

    def locked(self):
        """Return True if the semaphore is locked."""
        return self._current_capacity <= 0

    async def acquire(self) -> bool:
        """Acquire a permit."""
        waiter_future = None
        async with self._lock:
            if self.locked():
                waiter_future = asyncio.get_running_loop().create_future()
                self._waiters.append(waiter_future)
            else:
                self._current_capacity -= 1
        if waiter_future is None:
            return True

        try:
            await waiter_future
        except asyncio.CancelledError:
            # A release may have handed this waiter a permit just before the
            # cancellation reached it. Give that permit back, or it is lost.
            if waiter_future.done() and not waiter_future.cancelled():
                await AdaptiveSemaphore._release_async(self)
            else:
                await self._remove_waiter_from_queue(waiter_future)
            raise

        return True

    async def _remove_waiter_from_queue(self, waiter: asyncio.Future):
        """Remove a waiter from the queue."""
        async with self._lock:
            try:
                self._waiters.remove(waiter)
            except ValueError:
                pass

    def _before_release_locked(self) -> None:
        """Hook executed under ``self._lock`` before releasing a permit."""

    def _on_capacity_adjusted_locked(
        self, old_capacity: int, new_capacity: int
    ) -> None:
        """Hook executed under ``self._lock`` before waking waiters on resize."""

    async def _release_async(self):
        """Release a permit."""
        async with self._lock:
            self._before_release_locked()
            self._current_capacity = min(self._current_capacity + 1, self._max_capacity)

            # Wake up the next waiter if any
            while self._waiters and self._current_capacity > 0:
                waiter = self._waiters.popleft()
                if not waiter.cancelled():
                    self._current_capacity -= 1
                    waiter.set_result(None)
                    break

    def release(self):
        """Release a permit."""
        safe_asyncio_run(self._release_async())

    async def adjust_capacity(self, new_capacity: int):
        """Adjust the semaphore capacity, handling waiters appropriately."""
        if new_capacity <= 0:
            raise ValueError("New capacity must be greater than 0.")

        async with self._lock:
            old_capacity = self._max_capacity
            capacity_change = new_capacity - old_capacity
            self._max_capacity = new_capacity
            # The count may go negative when the new capacity is below the
            # number of permits in use. Those permits are then owed: each
            # release pays one back before any waiter is admitted, so the number
            # of holders converges to the new capacity.
            self._current_capacity += capacity_change
            self._on_capacity_adjusted_locked(old_capacity, new_capacity)

            # If we increased capacity, wake up waiters
            if capacity_change > 0:
                woken = 0
                while (
                    self._waiters
                    and self._current_capacity > 0
                    and woken < capacity_change
                ):
                    waiter = self._waiters.popleft()
                    if not waiter.cancelled():
                        self._current_capacity -= 1
                        waiter.set_result(None)
                        woken += 1

            # If we decreased capacity below current usage, we don't forcibly
            # revoke permits, but no waiter is admitted until enough of them
            # are released.


class PoliteAdaptiveSemaphore(AdaptiveSemaphore):
    """A semaphore that enforces a politeness policy."""

    def __init__(self, capacity: int, politeness_policy: float):
        """A semaphore that enforces a politeness policy.

        Args:
            capacity: The maximum number of concurrent tasks.
            politeness_policy: The politeness policy in seconds.
        """
        self._politeness_policy = politeness_policy
        super().__init__(initial_capacity=capacity)
        self._queue: deque[float] = deque([-1] * capacity)

    def _get_wait_time(self) -> tuple[float, float]:
        """Calculates the time to wait after acquiring the semaphore.

        The wait time is negative if no wait is needed.

        Returns:
            The time to wait to acquire the semaphore, and the start time taken
            from the queue (-1 if there was none).
        """
        if len(self._queue) == 0:
            return -1, -1
        next_start_time = self._queue.popleft()
        if next_start_time == -1:
            return next_start_time, next_start_time
        return next_start_time - time.time(), next_start_time

    def _before_release_locked(self) -> None:
        while len(self._queue) >= self._max_capacity:
            self._queue.popleft()
        self._queue.append(time.time() + self._politeness_policy)

    def _on_capacity_adjusted_locked(
        self, old_capacity: int, new_capacity: int
    ) -> None:
        # If we decrease capacity, remove the oldest values from the queue before
        # any waiters are woken.
        if len(self._queue) > new_capacity:
            for _ in range(len(self._queue) - new_capacity):
                self._queue.popleft()
        # If we increase capacity, pad the queue with -1.
        elif len(self._queue) < new_capacity:
            for _ in range(new_capacity - len(self._queue)):
                self._queue.append(-1)

    async def acquire(self) -> bool:
        """Acquires the semaphore and waits for the politeness policy to be respected.

        If the queue is empty, no wait is needed.
        """
        await super().acquire()
        wait_time, start_time = self._get_wait_time()
        if wait_time > 0:
            try:
                await asyncio.sleep(wait_time)
            except asyncio.CancelledError:
                # The permit was taken before the wait. Put the start time back
                # and return the permit, or a cancelled task keeps it for good.
                self._queue.appendleft(start_time)
                await AdaptiveSemaphore._release_async(self)
                raise
        return True
