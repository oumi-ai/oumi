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

"""A client for the simulated-user service, in the stdlib so CI runs it.

The tool loop asks a separate user service, at ``$OUMI_USER_SERVICE_URL``, for
each user message. Both sides pin this contract:

- ``GET /loop_settings`` returns ``{"max_user_turns": int,
  "max_tokens_per_turn": int, "turn_limit_text": str}``.
- ``POST /next_user_turn`` takes ``{"session_id": str, "messages": [...],
  "metadata": {...}}`` and returns ``{"message": str | null}``. A null message
  means the user ended the conversation.
- An error answer is ``{"error": str}``.
"""

import http.client
import json
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import Any

# The service is on the node; a cluster's HTTP(S)_PROXY must not reroute it.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class UserServiceError(RuntimeError):
    """The user service answered with an error, or gave no answer after retries."""


def fetch_loop_settings(
    service_url: str, *, waits_s: Sequence[float] = (1.0, 2.0)
) -> dict[str, Any]:
    """Reads the run's loop settings from the user service."""
    return _call(
        urllib.request.Request(service_url + "/loop_settings"),
        timeout_s=60.0,
        waits_s=waits_s,
    )


def request_next_user_turn(
    service_url: str,
    *,
    session_id: str,
    messages: list[dict[str, Any]],
    metadata: dict[str, Any],
    waits_s: Sequence[float] = (1.0, 2.0),
) -> str | None:
    """Asks the user service for the next user message.

    None means the user ended the conversation.
    """
    body = {"session_id": session_id, "messages": messages, "metadata": metadata}
    request = urllib.request.Request(
        service_url + "/next_user_turn",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    return _call(request, timeout_s=300.0, waits_s=waits_s)["message"]


def _call(
    request: urllib.request.Request, *, timeout_s: float, waits_s: Sequence[float]
) -> dict[str, Any]:
    """Sends ``request`` and returns the service's JSON answer.

    No answer, meaning an unreachable service, a dropped connection or a timeout,
    is retried after each wait in ``waits_s``. An error answer raises at once,
    since the service already retried the user model.
    """
    waits = iter(waits_s)
    while True:
        try:
            with _OPENER.open(request, timeout=timeout_s) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            raise UserServiceError(
                f"The user service answered {error.code}: "
                f"{error.read().decode(errors='replace')}"
            ) from error
        except (
            urllib.error.URLError,
            http.client.IncompleteRead,
            ConnectionError,
            TimeoutError,
        ) as error:
            wait_s = next(waits, None)
            if wait_s is None:
                raise UserServiceError(
                    f"The user service gave no answer in {len(waits_s) + 1} tries."
                ) from error
            time.sleep(wait_s)
