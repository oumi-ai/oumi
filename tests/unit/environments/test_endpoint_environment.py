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
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests
from pydantic import JsonValue

from oumi.core.configs.params.environment_params import EnvironmentParams
from oumi.core.configs.params.tool_params import (
    ToolArgumentError,
    ToolError,
    ToolLookupError,
    ToolParams,
)
from oumi.core.registry import REGISTRY, RegistryType
from oumi.environments.base_environment import PartialStepError
from oumi.environments.endpoint_environment import (
    EndpointCallError,
    EndpointEnvironment,
    EndpointEnvironmentKwargs,
    EndpointProtocol,
    EndpointStatusError,
    JsonHttpProtocol,
    RemoteToolCall,
    RequestsJsonClient,
)
from oumi.environments.utils import parse_env_kwargs

_URL = "https://tools.example.com/call"


def _tool() -> ToolParams:
    return ToolParams(
        id="place_order",
        name="Place order",
        description="Places an order.",
        parameters={
            "type": "object",
            "properties": {"item": {"type": "string"}},
            "required": ["item"],
        },
        output_schema={
            "type": "object",
            "properties": {"status": {"type": "string"}},
            "required": ["status"],
        },
    )


class _RecordingProtocol:
    """Captures each call and returns a canned response."""

    def __init__(
        self, response: JsonValue = None, error: Exception | None = None
    ) -> None:
        self.response: JsonValue = {"status": "ok"} if response is None else response
        self.error = error
        self.calls: list[RemoteToolCall] = []

    def call(self, request: RemoteToolCall) -> JsonValue:
        self.calls.append(request)
        if self.error is not None:
            raise self.error
        return self.response


class _RecordingHttpClient:
    """Captures each posted body and returns a canned response."""

    def __init__(self, response: JsonValue = None) -> None:
        self.response: JsonValue = {"status": "ok"} if response is None else response
        self.posted: list[JsonValue] = []

    def post_json(self, payload: JsonValue) -> JsonValue:
        self.posted.append(payload)
        return self.response


def _environment(protocol: EndpointProtocol) -> EndpointEnvironment:
    return EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]), protocol
    )


def test_call_hands_the_identified_call_to_the_protocol():
    protocol = _RecordingProtocol()
    env = _environment(protocol)

    result = env.call(
        "place_order",
        {"item": "X"},
        call_id="row42:3:0:place_order",
        session_id="row42",
    )

    assert result.output == {"status": "ok"}
    assert protocol.calls == [
        RemoteToolCall(
            name="place_order",
            arguments={"item": "X"},
            call_id="row42:3:0:place_order",
            session_id="row42",
        )
    ]


def test_step_identifies_calls_when_the_caller_does_not():
    protocol = _RecordingProtocol()
    env = _environment(protocol)

    env.step([("place_order", {"item": "X"}), ("place_order", {"item": "Y"})])

    # Distinct calls in one conversation: same session, different call ids.
    assert protocol.calls[0].call_id != protocol.calls[1].call_id
    assert protocol.calls[0].session_id == protocol.calls[1].session_id


class _ConcurrencyProbe:
    """Waits on a barrier inside each call and records how many overlapped.

    A barrier makes the overlap deterministic: a call cannot get past it until
    ``parties`` calls have arrived, so the test cannot pass unless they really
    run at the same time, however slow the machine is.
    """

    def __init__(self, parties: int) -> None:
        self.barrier = threading.Barrier(parties, timeout=10)
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0
        self.seen: list[str] = []

    def call(self, request: RemoteToolCall) -> JsonValue:
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.seen.append(request.arguments["item"])
        self.barrier.wait()
        with self._lock:
            self.in_flight -= 1
        return {"status": request.arguments["item"]}


class _SleepingProbe:
    """Sleeps inside each call, for the path that is expected to serialize."""

    def __init__(self, delay: float = 0.01) -> None:
        self.delay = delay
        self._lock = threading.Lock()
        self.in_flight = 0
        self.peak = 0

    def call(self, request: RemoteToolCall) -> JsonValue:
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
        time.sleep(self.delay)
        with self._lock:
            self.in_flight -= 1
        return {"status": request.arguments["item"]}


def test_step_sends_one_call_at_a_time_by_default():
    protocol = _SleepingProbe()
    env = _environment(protocol)

    env.step([("place_order", {"item": str(i)}) for i in range(6)])

    assert protocol.peak == 1


def test_step_overlaps_calls_up_to_max_concurrency():
    """Eight calls, four workers: the batch runs four at a time, then four more."""
    protocol = _ConcurrencyProbe(parties=4)
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        protocol,
        max_concurrency=4,
    )

    env.step([("place_order", {"item": str(i)}) for i in range(8)])

    assert protocol.peak == 4
    # Every call was made, and none of them twice.
    assert sorted(protocol.seen) == [str(i) for i in range(8)]


def test_concurrent_step_keeps_results_in_input_order():
    protocol = _SleepingProbe()
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        protocol,
        max_concurrency=4,
    )

    results = env.step([("place_order", {"item": str(i)}) for i in range(8)])

    assert [result.output for result in results] == [
        {"status": str(i)} for i in range(8)
    ]


def test_concurrent_step_reports_a_failure_as_a_partial_step_error():
    protocol = _RecordingProtocol(error=ToolError("out of stock"))
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        protocol,
        max_concurrency=4,
    )

    with pytest.raises(PartialStepError, match="^out of stock$") as excinfo:
        env.step([("place_order", {"item": str(i)}) for i in range(4)])

    assert isinstance(excinfo.value.cause, ToolError)
    assert excinfo.value.results == {}


def test_concurrent_step_reports_the_results_it_already_has():
    """A failed batch must not throw away the calls that did succeed."""
    protocol = _RecordingProtocol()
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        protocol,
        max_concurrency=4,
    )
    original = protocol.call

    def fail_item_2(request):
        if request.arguments["item"] == "2":
            raise ToolError("out of stock")
        return original(request)

    protocol.call = fail_item_2

    with pytest.raises(PartialStepError, match="^out of stock$") as excinfo:
        env.step([("place_order", {"item": str(i)}) for i in range(4)])

    assert isinstance(excinfo.value.cause, ToolError)
    # Three of the four calls succeeded; the failed one is the missing index.
    assert sorted(excinfo.value.results) == [0, 1, 3]
    assert all(
        result.output == {"status": "ok"} for result in excinfo.value.results.values()
    )


def test_a_failed_concurrent_batch_sends_every_call_once():
    """The failure must not make the batch re-run the calls that succeeded.

    The synthesizer keeps ``PartialStepError.results`` and re-sends only the
    calls without one, so a tool with side effects still acts once per call.
    """
    protocol = _RecordingProtocol()
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        protocol,
        max_concurrency=4,
    )
    original = protocol.call
    lock = threading.Lock()
    attempts: dict[str, int] = {}

    def fail_the_first_attempt_at_item_0(request):
        item = request.arguments["item"]
        with lock:
            attempts[item] = attempts.get(item, 0) + 1
            should_fail = item == "0" and attempts[item] == 1
        if should_fail:
            raise ToolError("out of stock")
        return original(request)

    protocol.call = fail_the_first_attempt_at_item_0

    with pytest.raises(PartialStepError, match="^out of stock$") as excinfo:
        env.step([("place_order", {"item": str(i)}) for i in range(6)])

    # Only the call that never produced a result is sent again.
    assert [index for index in range(6) if index not in excinfo.value.results] == [0]
    env.step([("place_order", {"item": "0"})])

    # The failed call is retried once; every other call reaches the tool once.
    assert attempts == {"0": 2, "1": 1, "2": 1, "3": 1, "4": 1, "5": 1}


def test_a_failed_sequential_batch_raises_the_tools_own_error():
    """The default path keeps its old behavior: no wrapping, no partial results."""
    protocol = _RecordingProtocol(error=ToolError("out of stock"))
    env = _environment(protocol)

    with pytest.raises(ToolError, match="^out of stock$") as excinfo:
        env.step([("place_order", {"item": str(i)}) for i in range(4)])

    assert not isinstance(excinfo.value, PartialStepError)
    # Sequential stops at the failure, so nothing past it reaches the endpoint.
    assert len(protocol.calls) == 1


def test_step_of_an_empty_batch_touches_no_call():
    protocol = _RecordingProtocol()

    assert _environment(protocol).step([]) == []
    assert protocol.calls == []


def test_call_rejects_arguments_that_do_not_match_the_tool_schema():
    protocol = _RecordingProtocol()
    env = _environment(protocol)

    with pytest.raises(ToolArgumentError):
        env.call("place_order", {"item": 7}, call_id="c1", session_id="s1")
    assert protocol.calls == []


def test_call_rejects_an_unknown_tool():
    env = _environment(_RecordingProtocol())

    with pytest.raises(ToolLookupError):
        env.call("cancel_order", {"item": "X"}, call_id="c1", session_id="s1")


def test_call_reports_a_response_that_breaks_the_output_schema():
    env = _environment(_RecordingProtocol(response={"state": "ok"}))

    with pytest.raises(EndpointCallError, match="output schema"):
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")


def test_call_reports_a_protocol_failure_as_an_endpoint_error():
    env = _environment(_RecordingProtocol(error=TimeoutError("timed out")))

    with pytest.raises(EndpointCallError, match="timed out"):
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")


def test_an_endpoint_failure_is_not_a_tool_error():
    """The two lanes must stay distinguishable by type, not just by message."""
    assert not issubclass(EndpointCallError, ToolError)


def test_a_tool_error_from_the_protocol_passes_through_unchanged():
    env = _environment(_RecordingProtocol(error=ToolError("out of stock")))

    with pytest.raises(ToolError, match="^out of stock$") as excinfo:
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    # A refusal is the tool's answer, not an endpoint failure.
    assert not isinstance(excinfo.value, EndpointCallError)


def test_call_accepts_any_response_when_the_tool_declares_no_output_schema():
    tool = _tool()
    tool.output_schema = None
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[tool]),
        _RecordingProtocol(response=["anything"]),
    )

    assert env.call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    ).output == ["anything"]


@pytest.mark.parametrize(
    "kwargs",
    [
        EndpointEnvironmentKwargs(endpoint_url=""),
        EndpointEnvironmentKwargs(endpoint_url=_URL, timeout_seconds=0),
        EndpointEnvironmentKwargs(endpoint_url=_URL, timeout_seconds=-1),
        EndpointEnvironmentKwargs(endpoint_url=_URL, max_retries=-1),
        EndpointEnvironmentKwargs(endpoint_url=_URL, max_retries=True),
        EndpointEnvironmentKwargs(endpoint_url=_URL, max_retries=False),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            max_retries=1.5,  # type: ignore[arg-type]
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            max_retries="2",  # type: ignore[arg-type]
        ),
        EndpointEnvironmentKwargs(endpoint_url=_URL, max_concurrency=0),
        EndpointEnvironmentKwargs(endpoint_url=_URL, max_concurrency=-1),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            request_format="invalid",  # type: ignore[arg-type]
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"   ": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={" x-api-key": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key ": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x api key": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x:api-key": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key\n": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-\u2603": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": "KEY_A", "X-API-Key": "KEY_B"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"content-type": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"Content-Type": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"content-length": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"transfer-encoding": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"Host": "API_KEY"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": ""},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": "   "},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": "123_BAD"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": "FOO-BAR"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": "API_KEY\n"},
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env={"x-api-key": 123},  # type: ignore[dict-item]
        ),
        EndpointEnvironmentKwargs(
            endpoint_url=_URL,
            headers_from_env="not-a-mapping",  # type: ignore[arg-type]
        ),
    ],
)
def test_kwargs_reject_an_unusable_endpoint_configuration(kwargs):
    with pytest.raises(ValueError):
        kwargs.finalize_and_validate()


def test_kwargs_reject_non_identifier_env_var_without_echoing_value():
    kwargs = EndpointEnvironmentKwargs(
        endpoint_url=_URL,
        headers_from_env={"Authorization": "Bearer sk-literal-secret-123"},
    )

    with pytest.raises(ValueError, match="Authorization") as excinfo:
        kwargs.finalize_and_validate()

    assert "sk-literal-secret-123" not in str(excinfo.value)
    assert "Bearer" not in str(excinfo.value)


def test_kwargs_mutating_request_format_recomputes_default_max_retries():
    kwargs = EndpointEnvironmentKwargs(endpoint_url=_URL)
    assert kwargs.max_retries == 3

    kwargs.request_format = "arguments"
    kwargs.finalize_and_validate()

    assert kwargs.max_retries == 0


def test_kwargs_mutating_request_format_preserves_explicit_max_retries():
    kwargs = EndpointEnvironmentKwargs(endpoint_url=_URL, max_retries=2)

    kwargs.request_format = "arguments"
    kwargs.finalize_and_validate()

    assert kwargs.max_retries == 2


def test_kwargs_mutating_max_retries_to_bool_is_rejected():
    kwargs = EndpointEnvironmentKwargs(endpoint_url=_URL, request_format="arguments")
    kwargs.max_retries = False

    with pytest.raises(ValueError, match="max_retries must be an integer"):
        kwargs.finalize_and_validate()


def test_kwargs_reject_literal_headers_in_config():
    params = EnvironmentParams(
        id="env",
        env_type="endpoint",
        tools=[],
        env_kwargs={"endpoint_url": _URL, "headers": {"x-api-key": "literal-secret"}},
    )

    with pytest.raises(ValueError, match="unknown env_kwargs"):
        parse_env_kwargs(EndpointEnvironmentKwargs, params, env_label="E")


def test_environment_is_registered_under_endpoint():
    assert REGISTRY.get("endpoint", RegistryType.ENVIRONMENT) is EndpointEnvironment


def test_kwargs_parse_from_a_plain_json_config():
    params = EnvironmentParams(
        id="env",
        env_type="endpoint",
        tools=[],
        env_kwargs={"endpoint_url": _URL, "timeout_seconds": 5},
    )

    kwargs = parse_env_kwargs(EndpointEnvironmentKwargs, params, env_label="E")

    assert kwargs.endpoint_url == _URL
    assert kwargs.timeout_seconds == 5
    assert kwargs.request_format == "envelope"
    assert kwargs.headers_from_env == {}
    assert kwargs.max_retries == EndpointEnvironmentKwargs().max_retries


def test_kwargs_default_max_retries_depends_on_request_format():
    envelope_kwargs = EndpointEnvironmentKwargs(endpoint_url=_URL)
    arguments_kwargs = EndpointEnvironmentKwargs(
        endpoint_url=_URL, request_format="arguments"
    )
    explicit_arguments_kwargs = EndpointEnvironmentKwargs(
        endpoint_url=_URL, request_format="arguments", max_retries=2
    )

    assert envelope_kwargs.max_retries == 3
    assert arguments_kwargs.max_retries == 0
    assert explicit_arguments_kwargs.max_retries == 2


def test_json_http_protocol_sends_the_call_and_its_ids_as_one_body():
    client = _RecordingHttpClient()

    result = _environment(JsonHttpProtocol(client)).call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    )

    assert client.posted == [
        {
            "name": "place_order",
            "arguments": {"item": "X"},
            "call_id": "c1",
            "session_id": "s1",
        }
    ]
    assert result.output == {"status": "ok"}


def test_json_http_protocol_arguments_format_posts_validated_arguments():
    client = _RecordingHttpClient()

    result = _environment(JsonHttpProtocol(client, request_format="arguments")).call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    )

    assert client.posted == [{"item": "X"}]
    assert result.output == {"status": "ok"}


def test_json_http_protocol_rejects_unknown_request_format():
    with pytest.raises(ValueError, match="request_format"):
        JsonHttpProtocol(
            _RecordingHttpClient(),
            request_format="invalid",  # type: ignore[arg-type]
        )


def test_requests_json_client_sends_configured_headers(monkeypatch):
    sent: dict[str, object] = {}

    class _Response:
        ok = True

        def json(self) -> JsonValue:
            return {"status": "ok"}

    def fake_post(self, url, *, json, timeout):
        sent["api_key"] = self.headers.get("x-api-key")
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    client = RequestsJsonClient(
        _URL,
        timeout_seconds=5,
        headers={"x-api-key": "configured-key"},
    )

    client.post_json({"name": "place_order"})
    client.close()

    assert sent["api_key"] == "configured-key"


def test_from_params_posts_to_the_configured_endpoint(monkeypatch):
    sent: dict[str, object] = {}

    class _Response:
        ok = True

        def json(self) -> JsonValue:
            return {"status": "ok"}

    def fake_post(self, url, *, json, timeout):
        sent.update({"url": url, "json": json, "timeout": timeout})
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={"endpoint_url": _URL, "timeout_seconds": 7},
        )
    )

    result = env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert sent["url"] == _URL
    assert sent["timeout"] == 7
    assert sent["json"] == {
        "name": "place_order",
        "arguments": {"item": "X"},
        "call_id": "c1",
        "session_id": "s1",
    }
    assert result.output == {"status": "ok"}


def test_from_params_resolves_headers_from_env_and_posts_arguments(monkeypatch):
    monkeypatch.setenv("ENDPOINT_API_KEY", "secret-token")
    monkeypatch.setenv("ENDPOINT_TENANT", "tenant-42")
    sent: dict[str, object] = {}

    class _Response:
        ok = True

        def json(self) -> JsonValue:
            return {"status": "ok"}

    def fake_post(self, url, *, json, timeout):
        sent.update(
            {
                "url": url,
                "json": json,
                "timeout": timeout,
                "api_key": self.headers.get("x-api-key"),
                "tenant": self.headers.get("x-tenant-id"),
            }
        )
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": _URL,
                "headers_from_env": {
                    "x-api-key": "ENDPOINT_API_KEY",
                    "x-tenant-id": "ENDPOINT_TENANT",
                },
                "request_format": "arguments",
            },
        )
    )

    result = env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert sent == {
        "url": _URL,
        "json": {"item": "X"},
        "timeout": 30.0,
        "api_key": "secret-token",
        "tenant": "tenant-42",
    }
    assert result.output == {"status": "ok"}


@pytest.mark.parametrize("env_value", [None, "", "   "])
def test_from_params_fails_fast_when_header_env_var_is_missing(monkeypatch, env_value):
    if env_value is None:
        monkeypatch.delenv("MISSING_ENDPOINT_KEY", raising=False)
    else:
        monkeypatch.setenv("MISSING_ENDPOINT_KEY", env_value)

    with pytest.raises(ValueError, match="MISSING_ENDPOINT_KEY.*x-api-key"):
        EndpointEnvironment.from_params(
            EnvironmentParams(
                id="env",
                env_type="endpoint",
                tools=[_tool()],
                env_kwargs={
                    "endpoint_url": _URL,
                    "headers_from_env": {"x-api-key": "MISSING_ENDPOINT_KEY"},
                },
            )
        )


@pytest.mark.parametrize(
    "bad_value",
    [
        "sk-super-secret\n",
        "sk-super-secret\r\n",
        "sk-super-secret\ninjected",
        "sk-super-secret\u2603",
    ],
)
def test_from_params_rejects_invalid_header_env_values_without_leaking_secret(
    monkeypatch, bad_value
):
    monkeypatch.setenv("BAD_ENDPOINT_KEY", bad_value)

    with pytest.raises(ValueError, match="BAD_ENDPOINT_KEY.*x-api-key") as excinfo:
        EndpointEnvironment.from_params(
            EnvironmentParams(
                id="env",
                env_type="endpoint",
                tools=[_tool()],
                env_kwargs={
                    "endpoint_url": _URL,
                    "headers_from_env": {"x-api-key": "BAD_ENDPOINT_KEY"},
                },
            )
        )

    assert "sk-super-secret" not in str(excinfo.value)
    assert excinfo.value.__context__ is None


def test_from_params_strips_surrounding_whitespace_from_header_values(monkeypatch):
    monkeypatch.setenv("PADDED_ENDPOINT_KEY", "  trimmed-secret  ")
    sent: dict[str, object] = {}

    class _Response:
        ok = True

        def json(self) -> JsonValue:
            return {"status": "ok"}

    def fake_post(self, url, *, json, timeout):
        sent["api_key"] = self.headers.get("x-api-key")
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": _URL,
                "headers_from_env": {"x-api-key": "PADDED_ENDPOINT_KEY"},
            },
        )
    )

    env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert sent["api_key"] == "trimmed-secret"


def test_requests_json_client_includes_error_body_excerpt(monkeypatch):
    class _Response:
        ok = False
        status_code = 400
        text = '{\n  "error": "search_queries must not be empty"\n}'

    def fake_post(self, url, *, json, timeout):
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={"endpoint_url": _URL, "request_format": "arguments"},
        )
    )

    with pytest.raises(ToolError) as excinfo:
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert not isinstance(excinfo.value, EndpointCallError)
    assert str(excinfo.value) == (
        'Endpoint returned HTTP 400. Body: { "error": '
        '"search_queries must not be empty" }'
    )


def test_requests_json_client_truncates_long_error_body_excerpt(monkeypatch):
    long_body = "x" * 700

    class _Response:
        ok = False
        status_code = 502
        text = long_body

    def fake_post(self, url, *, json, timeout):
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    client = RequestsJsonClient(_URL, timeout_seconds=5, max_retries=0)

    with pytest.raises(EndpointStatusError) as excinfo:
        client.post_json({"item": "X"})
    client.close()

    message = str(excinfo.value)
    assert message == f"Endpoint returned HTTP 502. Body: {'x' * 500}..."


def test_requests_json_client_omits_body_label_when_error_body_is_empty(monkeypatch):
    class _Response:
        ok = False
        status_code = 422
        text = "   \n  "

    def fake_post(self, url, *, json, timeout):
        return _Response()

    monkeypatch.setattr(requests.Session, "post", fake_post)
    client = RequestsJsonClient(_URL, timeout_seconds=5, max_retries=0)

    with pytest.raises(EndpointStatusError) as excinfo:
        client.post_json({"item": "X"})
    client.close()

    assert str(excinfo.value) == "Endpoint returned HTTP 422."


# The environment fixes what a call means, never how it travels. These two
# protocols carry the same call over other wire formats, unchanged, and map
# their format's in-band tool failure to ToolError.


class _JsonRpcProtocol:
    """Sends a call as a self-contained JSON-RPC ``tools/call`` request."""

    def __init__(self, http_client: _RecordingHttpClient, result: dict | None = None):
        self._http_client = http_client
        self.result = result or {"structuredContent": {"status": "ok"}}

    def call(self, request: RemoteToolCall) -> JsonValue:
        self._http_client.post_json(
            {
                "jsonrpc": "2.0",
                "id": request.call_id,
                "method": "tools/call",
                "params": {"name": request.name, "arguments": request.arguments},
            }
        )
        # The envelope is the protocol's business; the environment sees the result.
        if self.result.get("isError"):
            raise ToolError(self.result["content"][0]["text"])
        return self.result["structuredContent"]


def test_a_json_rpc_protocol_carries_the_call_unchanged():
    client = _RecordingHttpClient()

    result = _environment(_JsonRpcProtocol(client)).call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    )

    assert client.posted == [
        {
            "jsonrpc": "2.0",
            "id": "c1",
            "method": "tools/call",
            "params": {"name": "place_order", "arguments": {"item": "X"}},
        }
    ]
    assert result.output == {"status": "ok"}


def test_a_json_rpc_protocol_reports_is_error_as_the_tools_refusal():
    protocol = _JsonRpcProtocol(
        _RecordingHttpClient(),
        result={"isError": True, "content": [{"type": "text", "text": "out of stock"}]},
    )

    with pytest.raises(ToolError, match="^out of stock$"):
        _environment(protocol).call(
            "place_order", {"item": "X"}, call_id="c1", session_id="s1"
        )


class _OperationProtocol:
    """Routes a call by looking its tool name up as an operation."""

    _OPERATIONS = {"place_order": {"method": "POST", "path": "/orders"}}

    def __init__(self, status_code: int = 200, body: dict | None = None) -> None:
        self.sent: list[dict] = []
        self.status_code = status_code
        self.body = body or {"status": "ok"}

    def call(self, request: RemoteToolCall) -> JsonValue:
        # The protocol picks the method and path; the client owns the origin.
        operation = self._OPERATIONS[request.name]
        self.sent.append(
            {
                "method": operation["method"],
                "path": operation["path"],
                "body": request.arguments,
            }
        )
        if self.status_code >= 400:
            raise ToolError(f"HTTP {self.status_code}: {self.body['error']}")
        return self.body


def test_an_operation_routing_protocol_picks_the_route_from_the_tool_name():
    protocol = _OperationProtocol()

    result = _environment(protocol).call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    )

    assert protocol.sent == [
        {"method": "POST", "path": "/orders", "body": {"item": "X"}}
    ]
    assert result.output == {"status": "ok"}


def test_an_operation_routing_protocol_reports_a_4xx_as_the_tools_refusal():
    protocol = _OperationProtocol(status_code=422, body={"error": "item unavailable"})

    with pytest.raises(ToolError, match="^HTTP 422: item unavailable$") as excinfo:
        _environment(protocol).call(
            "place_order", {"item": "X"}, call_id="c1", session_id="s1"
        )

    assert not isinstance(excinfo.value, EndpointCallError)


class _FlakyHandler(BaseHTTPRequestHandler):
    """Fails with a retryable status until ``failures`` is exhausted."""

    failures = 2
    received: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).received.append(json.loads(body))
        if len(type(self).received) <= type(self).failures:
            self.send_response(503)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        answer = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args: object) -> None:
        """Silence the default stderr request log."""


@pytest.fixture
def flaky_endpoint() -> Iterator[str]:
    """Run a server that answers 503 twice before succeeding."""
    _FlakyHandler.received = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FlakyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/tools"
    finally:
        server.shutdown()
        server.server_close()


def test_a_retried_call_resends_the_identical_body(flaky_endpoint):
    """What makes call_id useful: the endpoint can recognize the resend."""
    client = RequestsJsonClient(flaky_endpoint, timeout_seconds=5.0)

    result = _environment(JsonHttpProtocol(client)).call(
        "place_order", {"item": "X"}, call_id="c1", session_id="s1"
    )
    client.close()

    assert result.output == {"status": "ok"}
    assert len(_FlakyHandler.received) == 3
    # Every attempt carries the same ids, so a deduplicating endpoint acts once.
    assert all(body == _FlakyHandler.received[0] for body in _FlakyHandler.received)
    assert _FlakyHandler.received[0]["call_id"] == "c1"


def test_retries_can_be_turned_off(flaky_endpoint):
    client = RequestsJsonClient(flaky_endpoint, timeout_seconds=5.0, max_retries=0)

    with pytest.raises(EndpointCallError):
        _environment(JsonHttpProtocol(client)).call(
            "place_order", {"item": "X"}, call_id="c1", session_id="s1"
        )
    client.close()

    assert len(_FlakyHandler.received) == 1


def test_arguments_mode_defaults_to_no_retries(flaky_endpoint):
    """Without call_id/session_id, retries must stay off unless requested."""
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": flaky_endpoint,
                "timeout_seconds": 5.0,
                "request_format": "arguments",
            },
        )
    )

    with pytest.raises(EndpointCallError):
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert _FlakyHandler.received == [{"item": "X"}]


def test_arguments_mode_retries_when_max_retries_is_explicit(flaky_endpoint):
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": flaky_endpoint,
                "timeout_seconds": 5.0,
                "request_format": "arguments",
                "max_retries": 2,
            },
        )
    )

    result = env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert result.output == {"status": "ok"}
    assert _FlakyHandler.received == [{"item": "X"}] * 3


def test_envelope_mode_keeps_default_retries(flaky_endpoint):
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": flaky_endpoint,
                "timeout_seconds": 5.0,
            },
        )
    )

    result = env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert result.output == {"status": "ok"}
    assert len(_FlakyHandler.received) == 3
    assert _FlakyHandler.received[0]["call_id"] == "c1"


def test_envelope_mode_respects_explicit_zero_retries(flaky_endpoint):
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": flaky_endpoint,
                "timeout_seconds": 5.0,
                "max_retries": 0,
            },
        )
    )

    with pytest.raises(EndpointCallError):
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert len(_FlakyHandler.received) == 1


class _HeaderInspectingHandler(BaseHTTPRequestHandler):
    """Records received headers and JSON body over a real HTTP connection."""

    received_headers: list[dict[str, str]] = []
    received_bodies: list[dict] = []

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        type(self).received_headers.append(
            {k.lower(): v for k, v in self.headers.items()}
        )
        type(self).received_bodies.append(json.loads(body))
        answer = b'{"status": "ok"}'
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, *args: object) -> None:
        """Silence the default stderr request log."""


@pytest.fixture
def header_inspecting_endpoint() -> Iterator[str]:
    """Run a server that captures incoming HTTP headers and JSON request bodies."""
    _HeaderInspectingHandler.received_headers = []
    _HeaderInspectingHandler.received_bodies = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HeaderInspectingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/tools"
    finally:
        server.shutdown()
        server.server_close()


def test_from_params_sends_resolved_headers_over_real_http_and_keeps_json_content_type(
    monkeypatch, header_inspecting_endpoint
):
    monkeypatch.setenv("LIVE_ENDPOINT_KEY", "  wire-secret-token  ")
    env = EndpointEnvironment.from_params(
        EnvironmentParams(
            id="env",
            env_type="endpoint",
            tools=[_tool()],
            env_kwargs={
                "endpoint_url": header_inspecting_endpoint,
                "timeout_seconds": 5.0,
                "headers_from_env": {"x-api-key": "LIVE_ENDPOINT_KEY"},
                "request_format": "arguments",
            },
        )
    )

    result = env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert result.output == {"status": "ok"}
    assert _HeaderInspectingHandler.received_bodies == [{"item": "X"}]
    assert len(_HeaderInspectingHandler.received_headers) == 1
    headers = _HeaderInspectingHandler.received_headers[0]
    assert headers["x-api-key"] == "wire-secret-token"
    assert headers["content-type"] == "application/json"


class _StatusClient:
    """Answers every call with one non-2xx status."""

    def __init__(self, status_code: int) -> None:
        self._status_code = status_code

    def post_json(self, payload: JsonValue) -> JsonValue:
        raise EndpointStatusError(
            self._status_code, f"Endpoint returned HTTP {self._status_code}."
        )


@pytest.mark.parametrize("status_code", [400, 403, 404, 422])
def test_a_4xx_is_the_tool_rejecting_the_call(status_code):
    """The model can act on this, so it must not look like a broken endpoint."""
    env = _environment(JsonHttpProtocol(_StatusClient(status_code)))

    with pytest.raises(ToolError) as excinfo:
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")

    assert not isinstance(excinfo.value, EndpointCallError)


@pytest.mark.parametrize("status_code", [408, 429, 500, 503])
def test_a_transient_or_server_status_is_an_endpoint_failure(status_code):
    env = _environment(JsonHttpProtocol(_StatusClient(status_code)))

    with pytest.raises(EndpointCallError):
        env.call("place_order", {"item": "X"}, call_id="c1", session_id="s1")


def test_the_default_client_names_the_status_it_got(flaky_endpoint):
    """Without the status, the protocol cannot tell a refusal from a failure."""
    _FlakyHandler.failures = 99
    client = RequestsJsonClient(flaky_endpoint, timeout_seconds=5.0, max_retries=0)

    with pytest.raises(EndpointStatusError) as excinfo:
        client.post_json({"name": "place_order"})
    client.close()
    _FlakyHandler.failures = 2

    assert excinfo.value.status_code == 503


class _ConcurrentHandler(BaseHTTPRequestHandler):
    """Holds each request until four have arrived, then answers all of them."""

    parties = 4
    barrier: threading.Barrier
    received: list[dict] = []
    _lock = threading.Lock()
    in_flight = 0
    peak = 0

    def do_POST(self) -> None:  # noqa: N802 - name fixed by BaseHTTPRequestHandler
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        cls = type(self)
        with cls._lock:
            cls.received.append(body)
            cls.in_flight += 1
            cls.peak = max(cls.peak, cls.in_flight)
        # Only releases once four requests are being served at the same time.
        cls.barrier.wait()
        answer = json.dumps({"status": body["arguments"]["item"]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)
        with cls._lock:
            cls.in_flight -= 1

    def log_message(self, *args: object) -> None:
        """Silence the default stderr request log."""


@pytest.fixture
def concurrent_endpoint() -> Iterator[str]:
    """Run a server that proves four calls are being served at the same time."""
    _ConcurrentHandler.received = []
    _ConcurrentHandler.in_flight = 0
    _ConcurrentHandler.peak = 0
    _ConcurrentHandler.barrier = threading.Barrier(
        _ConcurrentHandler.parties, timeout=10
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), _ConcurrentHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/tools"
    finally:
        server.shutdown()
        server.server_close()


def test_the_real_client_sends_concurrent_calls_at_the_same_time(concurrent_endpoint):
    """The pool change is only exercised by a client that really opens sockets."""
    client = RequestsJsonClient(
        concurrent_endpoint, timeout_seconds=5.0, max_retries=0, max_concurrency=4
    )
    env = EndpointEnvironment(
        EnvironmentParams(id="env", env_type="endpoint", tools=[_tool()]),
        JsonHttpProtocol(client),
        max_concurrency=4,
    )

    results = env.step([("place_order", {"item": str(i)}) for i in range(4)])
    client.close()

    # The server could not answer until all four requests were in flight.
    assert _ConcurrentHandler.peak == 4
    assert [result.output for result in results] == [
        {"status": str(i)} for i in range(4)
    ]
