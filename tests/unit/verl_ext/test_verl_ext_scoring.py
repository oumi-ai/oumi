import asyncio
import types
from types import SimpleNamespace

import pytest

from oumi_verl_ext.scoring import patch_compute_score


def _patched_worker(worker_class):
    agent_loop_tq = types.ModuleType("agent_loop_tq")
    agent_loop_tq.__dict__.update(
        # Ray keeps the class it makes an actor of on the actor class.
        AgentLoopWorkerTQ=SimpleNamespace(__ray_actor_class__=worker_class),
        ray=SimpleNamespace(remote=lambda cls: cls),
    )
    patch_compute_score(agent_loop_tq)
    return agent_loop_tq.AgentLoopWorkerTQ()


def test_only_the_last_output_of_an_episode_is_scored():
    class AgentLoopWorkerTQ:
        async def _compute_score(self, outputs, kwargs):
            self.scored = (outputs, kwargs)

    worker = _patched_worker(AgentLoopWorkerTQ)
    outputs = ["first", "last"]

    asyncio.run(worker._compute_score(outputs, kwargs={"uid": "u"}))

    assert worker.scored == (["last"], {"uid": "u"})
    # The caller copies the reward to the earlier outputs and stores every row.
    assert outputs == ["first", "last"]


def _extra_fields_after_scoring(set_by_verl: dict, extra_info: dict) -> dict:
    class AgentLoopWorkerTQ:
        async def _compute_score(self, outputs, kwargs):
            outputs[-1].extra_fields.update(set_by_verl)

    outputs = [SimpleNamespace(extra_fields={}), SimpleNamespace(extra_fields={})]
    worker = _patched_worker(AgentLoopWorkerTQ)
    asyncio.run(worker._compute_score(outputs, kwargs={"extra_info": extra_info}))
    # The caller copies the last output's reward_extra_info to the earlier ones.
    return outputs[-1].extra_fields


def test_row_metadata_joins_what_the_reward_function_returned():
    extra_fields = _extra_fields_after_scoring(
        {"reward_extra_info": {"score": 1.0, "acc": 1.0, "judge": "correct"}},
        {"metadata": '{"answer": "4"}'},
    )

    assert extra_fields["reward_extra_info"] == {
        "score": 1.0,
        "acc": 1.0,
        "judge": "correct",
        "row_metadata": '{"answer": "4"}',
    }


def test_row_metadata_is_added_when_verl_sets_no_reward_extra_info():
    assert _extra_fields_after_scoring({}, {"metadata": '{"answer": "4"}'}) == {
        "reward_extra_info": {"row_metadata": '{"answer": "4"}'}
    }


@pytest.mark.parametrize(
    "extra_info",
    [
        {},
        # Parquet fills the field in when only some of the rows have it.
        {"metadata": None},
        # oumi's row for a conversation without metadata.
        {"metadata": "{}"},
        # verl can't average a dict into a validation metric.
        {"metadata": {"answer": "4"}},
    ],
)
def test_a_row_without_a_metadata_string_adds_nothing(extra_info):
    assert _extra_fields_after_scoring({}, extra_info) == {}
