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

"""Environment that forwards tool calls to a remote HTTP endpoint."""

from __future__ import annotations

import os
import re
import uuid
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import jsonschema
import requests
from pydantic import JsonValue
from requests.adapters import DEFAULT_POOLSIZE, HTTPAdapter, Retry
from requests.exceptions import InvalidHeader
from requests.utils import check_header_validity

from oumi.core.configs.params.base_params import BaseParams
from oumi.core.configs.params.environment_params import EnvironmentParams
from oumi.core.configs.params.tool_params import ToolError, ToolLookupError, ToolParams
from oumi.core.registry import register_environment
from oumi.core.types.tool_call import ToolResult
from oumi.environments.base_environment import BaseEnvironment, PartialStepError
from oumi.environments.utils import parse_env_kwargs

_DEFAULT_TIMEOUT_SECONDS = 30.0
_DEFAULT_MAX_RETRIES = 3
_RETRY_BACKOFF_FACTOR = 0.5
_RETRY_STATUSES = (429, 500, 502, 503, 504)
# 408 and 429 are the endpoint asking to be tried again, not the tool refusing.
_TRANSIENT_CLIENT_STATUSES = (408, 429)
_VALID_REQUEST_FORMATS = ("envelope", "arguments")
_MAX_ERROR_BODY_CHARS = 500
_ENV_VAR_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_HEADER_NAME_RE = re.compile(r"[!#$%&'*+\-.^_`|~0-9A-Za-z]+")
_RESERVED_HEADERS = frozenset(
    {"content-type", "content-length", "transfer-encoding", "host"}
)


def _default_max_retries(request_format: str) -> int:
    """Return the default retry count for ``request_format``."""
    return 0 if request_format == "arguments" else _DEFAULT_MAX_RETRIES


def _is_valid_header_pair(header_name: str, value: str) -> bool:
    """Return whether ``(header_name, value)`` is valid for requests/HTTP."""
    try:
        check_header_validity((header_name, value))
        header_name.encode("latin-1")
        value.encode("latin-1")
    except (InvalidHeader, UnicodeEncodeError):
        return False
    return True


def _format_status_error(response: requests.Response) -> str:
    """Build an error message for a non-2xx response with a truncated body excerpt."""
    message = f"Endpoint returned HTTP {response.status_code}."
    raw_body = getattr(response, "text", None)
    if not isinstance(raw_body, str):
        return message
    excerpt = " ".join(raw_body.split())
    if not excerpt:
        return message
    if len(excerpt) > _MAX_ERROR_BODY_CHARS:
        excerpt = excerpt[:_MAX_ERROR_BODY_CHARS] + "..."
    return f"{message} Body: {excerpt}"


class EndpointStatusError(Exception):
    """Raised by a client when the endpoint answered with a non-2xx status.

    Carries the status so a protocol can tell the tool refusing the call apart
    from the endpoint failing to serve it. Clients raise this instead of their
    own HTTP error type, which is what keeps that decision in the protocol.
    """

    def __init__(self, status_code: int, message: str) -> None:
        """Name the status the endpoint answered with."""
        super().__init__(message)
        self.status_code = status_code


class EndpointCallError(Exception):
    """Raised when the endpoint cannot be reached or answers unusably.

    Deliberately not a :class:`ToolError`: the tool never answered, so a caller
    can tell an endpoint failure apart from a tool refusing the call and choose
    whether to retry it, fail the row, or tell the model something generic.
    """


@dataclass
class EndpointEnvironmentKwargs(BaseParams):
    """Type-specific kwargs for :class:`EndpointEnvironment`."""

    endpoint_url: str = ""
    """The endpoint every tool call is sent to."""

    timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS
    """How long to wait for the endpoint to answer one call."""

    max_retries: int | None = None
    """Retries for a connection failure or a retryable status.

    Defaults to 3 in ``"envelope"`` mode and 0 in ``"arguments"`` mode. In
    ``"envelope"`` mode a retry re-sends the identical body, so an endpoint
    deduplicating on ``{session_id}:{call_id}`` performs the side effect once.
    In ``"arguments"`` mode those ids are not sent, so retries are disabled by
    default unless set explicitly.
    """

    max_concurrency: int = 1
    """How many calls of one :meth:`EndpointEnvironment.step` batch run at once.

    Defaults to 1, which sends them one at a time and stops at the first
    failure. Raise it when the endpoint serves calls independently and the
    batch should not wait for their sum. Calls then reach the endpoint in no
    fixed order, and every call in the batch is sent even when an earlier one
    fails.
    """

    headers_from_env: dict[str, str] = field(default_factory=dict)
    """HTTP headers to send on every request, resolved from environment variables.

    Maps each HTTP header name to the environment variable holding its value,
    e.g. ``{"x-api-key": "MY_API_KEY"}``. Resolved when the environment is
    built; fails fast if any referenced variable is unset or empty. Literal
    secret values are not supported in config.
    """

    request_format: Literal["envelope", "arguments"] = "envelope"
    """JSON body shape posted to the endpoint for each tool call.

    ``"envelope"`` (default) wraps the call as
    ``{"name", "arguments", "call_id", "session_id"}`` so endpoints can route
    multiple tools and deduplicate retries. ``"arguments"`` posts the validated
    tool arguments directly as the request body.
    """

    def __post_init__(self) -> None:
        """Apply mode-dependent defaults while tracking explicit overrides."""
        self._max_retries_explicit: bool = self.max_retries is not None
        self._applied_default_max_retries: int | None = None
        if not self._max_retries_explicit:
            self._applied_default_max_retries = _default_max_retries(
                self.request_format
            )
            self.max_retries = self._applied_default_max_retries

    def __finalize_and_validate__(self) -> None:
        """Validate the endpoint configuration."""
        if not self.endpoint_url:
            raise ValueError("endpoint_url is required.")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")
        if self.request_format not in _VALID_REQUEST_FORMATS:
            raise ValueError(
                f"request_format must be one of {_VALID_REQUEST_FORMATS}, "
                f"got {self.request_format!r}."
            )
        if self.max_retries is None or (
            not self._max_retries_explicit
            and not isinstance(self.max_retries, bool)
            and self.max_retries == self._applied_default_max_retries
        ):
            self._applied_default_max_retries = _default_max_retries(
                self.request_format
            )
            self.max_retries = self._applied_default_max_retries
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int):
            raise ValueError("max_retries must be an integer.")
        if self.max_retries < 0:
            raise ValueError("max_retries cannot be negative.")
        if self.max_concurrency <= 0:
            raise ValueError("max_concurrency must be positive.")
        if not isinstance(self.headers_from_env, Mapping):
            raise ValueError("headers_from_env must be a mapping of str to str.")
        seen_headers: set[str] = set()
        for header_name, env_var in self.headers_from_env.items():
            if (
                not isinstance(header_name, str)
                or not header_name
                or header_name != header_name.strip()
                or not _HEADER_NAME_RE.fullmatch(header_name)
                or not _is_valid_header_pair(header_name, "")
            ):
                raise ValueError(
                    "headers_from_env contains an invalid HTTP header name."
                )
            lowered = header_name.lower()
            if lowered in _RESERVED_HEADERS:
                raise ValueError(
                    "headers_from_env cannot override reserved HTTP header "
                    f"'{header_name}'."
                )
            if lowered in seen_headers:
                raise ValueError(
                    "headers_from_env contains duplicate HTTP header "
                    f"'{header_name}' (header names are case-insensitive)."
                )
            seen_headers.add(lowered)
            if not isinstance(env_var, str) or not _ENV_VAR_NAME_RE.fullmatch(env_var):
                raise ValueError(
                    f"headers_from_env env var name for header '{header_name}' "
                    "must be a valid environment variable identifier matching "
                    "[A-Za-z_][A-Za-z0-9_]*."
                )

    def resolve_headers(self) -> dict[str, str]:
        """Resolve ``headers_from_env`` against the current process environment.

        Raises:
            ValueError: If any referenced environment variable is unset, empty,
                or contains an invalid HTTP header value.
        """
        missing: list[tuple[str, str]] = []
        resolved: dict[str, str] = {}
        for header_name, env_var in self.headers_from_env.items():
            raw_value = os.environ.get(env_var)
            if raw_value is None:
                missing.append((header_name, env_var))
                continue
            if "\r" in raw_value or "\n" in raw_value:
                raise ValueError(
                    f"Environment variable '{env_var}' for header '{header_name}' "
                    "contains an invalid HTTP header value."
                ) from None
            value = raw_value.strip()
            if not value:
                missing.append((header_name, env_var))
                continue
            if not _is_valid_header_pair(header_name, value):
                raise ValueError(
                    f"Environment variable '{env_var}' for header '{header_name}' "
                    "contains an invalid HTTP header value."
                ) from None
            resolved[header_name] = value
        if missing:
            details = ", ".join(
                f"{env_var} (for header '{header_name}')"
                for header_name, env_var in missing
            )
            raise ValueError(
                "Missing required environment variable(s) for endpoint headers: "
                f"{details}."
            )
        return resolved


@dataclass(frozen=True)
class RemoteToolCall:
    """One tool call to send, identified within its conversation."""

    name: str
    """Id of the tool being called."""

    arguments: dict[str, Any]
    """Arguments, already validated against the tool's schema."""

    call_id: str
    """Identifies this call. Stable across retries of the same call."""

    session_id: str
    """Identifies the conversation the call belongs to."""


class JsonHttpClient(Protocol):
    """POSTs a JSON body to one fixed endpoint and decodes the JSON answer.

    What :class:`JsonHttpProtocol` sends over. The client owns the URL, the
    credential, and the egress policy, so a protocol never chooses where a call
    goes or what it is allowed to reach. A protocol needing more than a JSON
    POST declares its own client rather than widening this one.
    """

    def post_json(self, payload: JsonValue) -> JsonValue:
        """POST ``payload`` and return the decoded response body."""


class EndpointProtocol(Protocol):
    """Turns one tool call into a request, and its answer into the tool's output.

    Implementations own the wire format: the shape of the request, and which
    answers count as the tool refusing rather than the endpoint failing.

    Raise :class:`ToolError` (or a subclass) when the tool itself refused the
    call — an in-band answer that reaches the model verbatim. Raise anything
    else when the endpoint could not answer at all.

    A protocol also brings the client that suits it. MCP over Streamable HTTP
    answers a call with either JSON or an event stream, so it declares its own
    client rather than reusing :class:`JsonHttpClient`. The client holds the
    connection, so releasing it is the job of whoever built it.

    Example:
        ::

            class McpProtocol:
                def __init__(self, mcp_client):
                    self._mcp_client = mcp_client

                def call(self, request):
                    result = self._mcp_client.call_tool(
                        name=request.name, arguments=request.arguments
                    )
                    if result.get("isError"):
                        raise ToolError(result["content"][0]["text"])
                    return result["structuredContent"]
    """

    def call(self, request: RemoteToolCall) -> JsonValue:
        """Execute one tool call and return the tool's output."""


class RequestsJsonClient:
    """Default client: a plain JSON POST with no egress policy of its own."""

    def __init__(
        self,
        url: str,
        timeout_seconds: float,
        max_retries: int = _DEFAULT_MAX_RETRIES,
        max_concurrency: int = 1,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        """Send every call to ``url``, waiting at most ``timeout_seconds``."""
        self._url = url
        self._timeout_seconds = timeout_seconds
        self._session = requests.Session()
        if headers:
            self._session.headers.update(headers)
        # urllib3 leaves POST out of allowed_methods because a resend can repeat
        # a side effect; the call's ids are what make resending safe here.
        adapter = HTTPAdapter(
            max_retries=Retry(
                total=max_retries,
                backoff_factor=_RETRY_BACKOFF_FACTOR,
                status_forcelist=_RETRY_STATUSES,
                allowed_methods=frozenset({"POST"}),
                # Hand back the exhausted response so the status reaches the
                # protocol, rather than urllib3 raising its own pool error.
                raise_on_status=False,
            ),
            # Keep at least requests' default pool so the default config still
            # reuses connections across threads; grow it so concurrent calls of
            # one batch can each hold a connection instead of opening one and
            # having urllib3 discard it once the pool is full.
            pool_maxsize=max(max_concurrency, DEFAULT_POOLSIZE),
        )
        self._session.mount("https://", adapter)
        self._session.mount("http://", adapter)

    def post_json(self, payload: JsonValue) -> JsonValue:
        """POST ``payload`` and return the decoded response body."""
        response = self._session.post(
            self._url, json=payload, timeout=self._timeout_seconds
        )
        if not response.ok:
            raise EndpointStatusError(
                response.status_code, _format_status_error(response)
            )
        return response.json()

    def close(self) -> None:
        """Release the pooled connections. Not part of :class:`JsonHttpClient`."""
        self._session.close()


class JsonHttpProtocol:
    """Sends each tool call as one JSON POST whose response body is the output.

    In ``"envelope"`` mode (default), the request carries the call's name and
    arguments alongside the ids identifying it. A retry resends the identical
    body, so an endpoint that deduplicates on ``{session_id}:{call_id}``
    performs a side effect once no matter how often it is re-sent.

    In ``"arguments"`` mode, the request body is the validated tool arguments
    dictionary directly, without an envelope or call ids.
    """

    def __init__(
        self,
        http_client: JsonHttpClient,
        request_format: Literal["envelope", "arguments"] = "envelope",
    ) -> None:
        """Send over ``http_client``, which owns the URL and the credential."""
        if request_format not in _VALID_REQUEST_FORMATS:
            raise ValueError(
                f"request_format must be one of {_VALID_REQUEST_FORMATS}, "
                f"got {request_format!r}."
            )
        self._http_client = http_client
        self._request_format = request_format

    def call(self, request: RemoteToolCall) -> JsonValue:
        """POST one call and return the response body as the tool's output.

        Raises:
            ToolError: If the endpoint answered 4xx, which is the tool rejecting
                the call rather than the endpoint failing to serve it.
            EndpointStatusError: For any other non-2xx status.
        """
        payload: JsonValue = (
            request.arguments
            if self._request_format == "arguments"
            else {
                "name": request.name,
                "arguments": request.arguments,
                "call_id": request.call_id,
                "session_id": request.session_id,
            }
        )
        try:
            return self._http_client.post_json(payload)
        except EndpointStatusError as error:
            if self._is_tool_refusal(error.status_code):
                raise ToolError(str(error)) from error
            raise

    @staticmethod
    def _is_tool_refusal(status_code: int) -> bool:
        """Whether this status is the tool rejecting the call."""
        return (
            400 <= status_code < 500 and status_code not in _TRANSIENT_CLIENT_STATUSES
        )


@register_environment("endpoint")
class EndpointEnvironment(BaseEnvironment):
    """Environment that executes each tool call against a remote endpoint.

    The endpoint owns the tool's behavior; this environment owns the contract:
    it validates arguments against the tool's schema, hands the call to a
    protocol, and validates the answer against the tool's ``output_schema``.
    The protocol owns the wire format, so a different one leaves this class
    untouched.

    Each call is identified by a caller-supplied ``session_id`` naming the
    conversation and a ``call_id`` naming the call within it, so a protocol can
    make retries deduplicable end to end.

    Shareable across samples, so the harness never closes it. Whoever builds
    the protocol's client owns releasing it.
    """

    tool_params_cls = ToolParams

    def __init__(
        self,
        params: EnvironmentParams,
        protocol: EndpointProtocol,
        max_concurrency: int = 1,
    ) -> None:
        """Bind the env to the protocol that reaches its endpoint."""
        self._params = params
        self._protocol = protocol
        self._max_concurrency = max_concurrency
        self._tools_by_id: dict[str, ToolParams] = {
            tool.id: tool for tool in params.tools
        }

    @classmethod
    def from_params(cls, params: EnvironmentParams) -> EndpointEnvironment:
        """Build the env from its configured kwargs, over a plain JSON POST."""
        kwargs = parse_env_kwargs(
            EndpointEnvironmentKwargs, params, env_label="EndpointEnvironment"
        )
        headers = kwargs.resolve_headers()
        assert kwargs.max_retries is not None
        client = RequestsJsonClient(
            kwargs.endpoint_url,
            kwargs.timeout_seconds,
            kwargs.max_retries,
            kwargs.max_concurrency,
            headers=headers or None,
        )
        return cls(
            params,
            JsonHttpProtocol(client, request_format=kwargs.request_format),
            kwargs.max_concurrency,
        )

    def step(self, calls: list[tuple[str, dict[str, Any]]]) -> list[ToolResult]:
        """Execute a batch of tool calls; results are returned in input order.

        Identifies the calls itself, treating the batch as one conversation.
        Callers holding stable ids for a conversation and its calls should use
        :meth:`call` so retries stay deduplicable end to end.

        With ``max_concurrency=1`` the batch stops at the first failure and
        that call's error is raised unwrapped. Above 1 every call has already
        been sent by the time one of them fails, so the failure is raised as a
        :class:`PartialStepError` carrying the calls that succeeded.

        Raises:
            PartialStepError: If a call fails while others already succeeded.
                It carries those results so the caller only re-sends the calls
                that never reached the endpoint.
        """
        if not calls:
            return []

        session_id = uuid.uuid4().hex
        call_ids = [uuid.uuid4().hex for _ in calls]

        def run_one(index: int) -> ToolResult:
            tool_id, arguments = calls[index]
            return self.call(
                tool_id, arguments, call_id=call_ids[index], session_id=session_id
            )

        workers = min(self._max_concurrency, len(calls))
        if workers == 1:
            # Sequential: nothing has been sent past the failure, so the caller
            # can see the original error and the default path is unchanged.
            return [run_one(index) for index in range(len(calls))]

        # Submit the whole batch up front: unlike the sequential path, every
        # call has reached the endpoint by the time the first failure surfaces.
        # Wait for the rest anyway, so the caller can keep the results it
        # already paid for instead of repeating those side effects.
        done: dict[int, ToolResult] = {}
        failure: BaseException | None = None
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_one, index) for index in range(len(calls))]
            for index, future in enumerate(futures):
                error = future.exception()
                if error is None:
                    done[index] = future.result()
                elif failure is None:
                    # Futures are enumerated in submission order, so this keeps
                    # the earliest failing call rather than the first thread to
                    # finish, which would vary between runs.
                    failure = error
        if failure is not None:
            raise PartialStepError(done, failure) from failure
        return [done[index] for index in range(len(calls))]

    def call(
        self,
        tool_id: str,
        arguments: dict[str, Any],
        *,
        call_id: str,
        session_id: str,
    ) -> ToolResult:
        """Execute one tool call against the endpoint.

        ``session_id`` names the conversation and ``call_id`` the call within it.
        Both come from the caller: this env is shared across samples, so it
        cannot know which conversation a call belongs to.

        Raises:
            ToolLookupError: If the environment does not serve ``tool_id``.
            ToolArgumentError: If ``arguments`` do not match the tool's schema.
            ToolError: As raised by the protocol, when the tool itself refused
                the call.
            EndpointCallError: If the endpoint is unreachable or its response
                does not match the tool's output schema.
        """
        tool = self._tools_by_id.get(tool_id)
        if tool is None:
            raise ToolLookupError(
                f"Tool '{tool_id}' not found in environment '{self._params.id}'. "
                f"Available tools: {sorted(self._tools_by_id)}"
            )
        tool.validate_arguments(arguments)

        request = RemoteToolCall(
            name=tool_id,
            arguments=arguments,
            call_id=call_id,
            session_id=session_id,
        )
        try:
            output = self._protocol.call(request)
        except ToolError:
            # The protocol speaks the wire format; its tool-level verdict is
            # already precise, so wrapping it would only blur the message.
            raise
        except Exception as error:
            raise EndpointCallError(
                f"Tool '{tool_id}' endpoint call failed: {error}"
            ) from error

        self._validate_output(tool, output)
        return ToolResult(output=output)

    @staticmethod
    def _validate_output(tool: ToolParams, output: JsonValue) -> None:
        """Check a response against the tool's output schema, if it declares one.

        Raises:
            EndpointCallError: If the response does not match the schema.
        """
        if tool.output_schema is None:
            return
        try:
            jsonschema.validate(output, tool.output_schema)
        except jsonschema.ValidationError as error:
            raise EndpointCallError(
                f"Tool '{tool.id}' endpoint response does not match its output "
                f"schema: {error.message}"
            ) from error
