import pytest

from oumi_verl_ext.user_episode import (
    USER_CLIENT_CLASS_ENV,
    answer_only,
    appended_tokens,
    load_user_client,
    room_left,
)


class _ScriptedClient:
    def loop_settings(self):
        return {"max_user_turns": 3}

    def next_user_turn(self, *, session_id, messages, metadata):
        return None


def test_load_user_client_builds_the_named_class_once(monkeypatch):
    monkeypatch.setenv(USER_CLIENT_CLASS_ENV, f"{__name__}._ScriptedClient")
    load_user_client.cache_clear()
    try:
        client = load_user_client()
        assert isinstance(client, _ScriptedClient)
        assert load_user_client() is client
    finally:
        load_user_client.cache_clear()


def test_appended_tokens_are_none_only_when_the_render_rewrites_history():
    assert appended_tokens([1, 2, 3], [1, 2, 3, 4, 5]) == [4, 5]
    assert appended_tokens([1, 2, 9], [1, 2, 3, 4]) is None


@pytest.mark.parametrize(
    ("prompt", "response", "expected"),
    [(100, 0, 600), (500, 100, 400), (900, 50, 50), (950, 100, 0)],
)
def test_room_left_is_the_tighter_of_the_two_budgets(prompt, response, expected):
    assert (
        room_left(
            sample_prompt_tokens=prompt,
            sample_response_tokens=response,
            total_budget=1000,
            response_budget=600,
        )
        == expected
    )


def test_answer_only_drops_reasoning_and_reads_a_calls_only_turn_as_empty():
    msgs = [
        {"role": "user", "content": "Where is my order?"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "assistant", "content": "<think>Look it up.</think>\n\nShipped."},
    ]

    assert answer_only(msgs) == [
        msgs[0],
        {**msgs[1], "content": ""},
        {"role": "assistant", "content": "Shipped."},
    ]


def test_answer_only_handles_omitted_content_key():
    msgs = [
        {"role": "assistant", "tool_calls": [{"id": "1"}]},
    ]
    assert answer_only(msgs) == [
        {**msgs[0], "content": ""},
    ]
