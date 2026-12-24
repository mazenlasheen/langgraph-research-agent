import sys
from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from research_agent.brain import RuleBrain
from research_agent.graph import build_graph
from research_agent.tools import build_tools


@pytest.fixture
def make_agent():
    """Build an agent with an in-memory checkpointer; no network and no API key."""

    def make(web="simulated", brain=None, checkpointer=None):
        return build_graph(brain or RuleBrain(), build_tools(web), checkpointer or InMemorySaver())

    return make


@pytest.fixture
def run():
    """Run one turn, returning the final state and the order in which nodes ran."""

    def _run(agent, question, thread="t"):
        config = {"configurable": {"thread_id": thread}}
        path = [
            node
            for step in agent.stream({"question": question}, config, stream_mode="updates")
            for node in step
        ]
        return agent.get_state(config).values, path

    return _run
