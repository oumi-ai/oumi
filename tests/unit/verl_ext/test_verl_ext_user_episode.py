import json
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from oumi_verl_ext.user_episode import (
    UserServiceError,
    fetch_loop_settings,
    request_next_user_turn,
)


@pytest.fixture
def user_service():
    """A local user service that answers each request with its next script entry.

    A ``(status, body)`` entry answers, and a ``None`` body drops the connection
    after the headers. A ``None`` entry closes the connection without answering.
    """
    script = []
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _answer(self):
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else None
            requests.append((self.command, self.path, body))
            self.close_connection = True
            entry = script.pop(0)
            if entry is None:
                return
            status, answer = entry
            data = json.dumps(answer).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            if answer is not None:
                self.wfile.write(data)

        do_GET = do_POST = _answer

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    ).start()
    yield SimpleNamespace(
        url=f"http://127.0.0.1:{server.server_port}", script=script, requests=requests
    )
    server.shutdown()
    server.server_close()


_MESSAGES = [{"role": "user", "content": "Where is my order?"}]


def _request(service):
    return request_next_user_turn(
        service.url,
        session_id="s1",
        messages=_MESSAGES,
        metadata={"persona": "impatient"},
        waits_s=(0, 0),
    )


def test_request_retries_when_the_service_gives_no_answer_then_succeeds(
    user_service,
):
    user_service.script.extend([None, (200, None), (200, {"message": "hi"})])

    assert _request(user_service) == "hi"
    body = {
        "session_id": "s1",
        "messages": _MESSAGES,
        "metadata": {"persona": "impatient"},
    }
    assert user_service.requests == [("POST", "/next_user_turn", body)] * 3


def test_request_raises_after_three_unanswered_tries(user_service):
    user_service.script.extend([None, None, None])

    with pytest.raises(UserServiceError):
        _request(user_service)
    assert len(user_service.requests) == 3


def test_request_does_not_retry_an_error_answer(user_service):
    user_service.script.append((502, {"error": "the user model failed"}))

    with pytest.raises(UserServiceError, match="the user model failed"):
        _request(user_service)
    assert len(user_service.requests) == 1


def test_request_ignores_a_proxy_setting(user_service, monkeypatch):
    for name in ("HTTP_PROXY", "http_proxy"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    # urlopen caches its opener, so a regression to it would read the setting.
    monkeypatch.setattr(urllib.request, "_opener", None)
    user_service.script.append((200, {"message": "hi"}))

    assert _request(user_service) == "hi"


def test_request_reads_a_null_message_as_the_user_ending(user_service):
    user_service.script.append((200, {"message": None}))

    assert _request(user_service) is None


def test_fetch_loop_settings_reads_the_three_values(user_service):
    settings = {
        "max_user_turns": 3,
        "max_tokens_per_turn": 256,
        "turn_limit_text": "Turn limit reached.",
    }
    user_service.script.append((200, settings))

    assert fetch_loop_settings(user_service.url, waits_s=(0, 0)) == settings
    assert user_service.requests == [("GET", "/loop_settings", None)]
