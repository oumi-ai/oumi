import asyncio
import types
from types import SimpleNamespace

from oumi_verl_ext.scoring import patch_compute_score


def test_only_the_last_output_of_an_episode_is_scored():
    class AgentLoopWorkerTQ:
        async def _compute_score(self, outputs, kwargs):
            self.scored = (outputs, kwargs)

    agent_loop_tq = types.ModuleType("agent_loop_tq")
    agent_loop_tq.__dict__.update(
        # Ray keeps the class it makes an actor of on the actor class.
        AgentLoopWorkerTQ=SimpleNamespace(__ray_actor_class__=AgentLoopWorkerTQ),
        ray=SimpleNamespace(remote=lambda cls: cls),
    )
    patch_compute_score(agent_loop_tq)
    worker = agent_loop_tq.AgentLoopWorkerTQ()
    outputs = ["first", "last"]

    asyncio.run(worker._compute_score(outputs, kwargs={"uid": "u"}))

    assert worker.scored == (["last"], {"uid": "u"})
    # The caller copies the reward to the earlier outputs and stores every row.
    assert outputs == ["first", "last"]
