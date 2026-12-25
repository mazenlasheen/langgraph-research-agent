"""The LLM brain and model routing, driven by scripted chat models: no API key needed."""

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from research_agent.brain import LLMBrain
from research_agent.graph import MAX_ROUNDS
from research_agent.models import STEPS, DownModel, ModelRouter, models_from_env


class ScriptedModel(BaseChatModel):
    """Replies according to which tools it was given: a stand-in for a tool-calling LLM."""

    replies: dict
    tools: list = []

    @property
    def _llm_type(self):
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        names = [getattr(t, "name", None) or getattr(t, "__name__", "") for t in tools]
        return self.model_copy(update={"tools": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        step = {"Plan": "plan", "Gaps": "evaluate"}.get((self.tools or [""])[0]) or (
            "act" if self.tools else "write"
        )
        reply = self.replies[step]
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply.model_copy(update={"id": None}))])


def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "c1"}])


GOOD = {
    "plan": call("Plan", route="research", topic="OEE", sub_questions=["What is OEE?"]),
    "act": call("search_documents", query="OEE", sub_question_id=1),
    "evaluate": call("Gaps", unanswered=[]),
    "write": AIMessage("OEE measures productive time [1, 99]."),
}


def ask(make_agent, run, **overrides):
    model = ScriptedModel(replies={**GOOD, **overrides})
    brain = LLMBrain(ModelRouter({step: ["test:main"] for step in STEPS}, load=lambda name: model))
    state, path = run(make_agent(brain=brain), "What is OEE?")
    return state, path, state["messages"][-1].content


def test_invented_citations_are_removed(make_agent, run):
    _, path, text = ask(make_agent, run)
    assert path == ["planner", "researcher", "tools", "evaluator", "responder"]
    assert "productive time [1]." in text and "99" not in text and "Sources:\n[1]" in text


def test_uncited_answer_is_flagged(make_agent, run):
    _, _, text = ask(make_agent, run, write=AIMessage("OEE is great."))
    assert "cites no sources" in text


def test_llm_outage_falls_back_to_rules(make_agent, run):
    down = {step: ConnectionError("no route") for step in GOOD}
    _, _, text = ask(make_agent, run, **down)
    assert "Overall equipment effectiveness" in text
    assert "No model could handle 'plan'" in text


def test_unknown_tool_and_bad_arguments_do_not_crash(make_agent, run):
    for bad in (call("no_such_tool", query="x"), call("search_documents", query="OEE")):
        _, path, text = ask(make_agent, run, act=bad)
        assert path[-1] == "responder" and "failed" in text


def test_odd_sub_question_numbers_are_tolerated(make_agent, run):
    for number in ("1", 7):
        state, _, _ = ask(make_agent, run, act=call("search_documents", query="OEE", sub_question_id=number))
        assert state["evidence"][0]["sub_questions"] == ["What is OEE?"]


def test_model_that_never_calls_tools_cannot_loop_forever(make_agent, run):
    _, path, text = ask(make_agent, run, act=AIMessage("I already know this."))
    assert "tools" not in path and path.count("researcher") == MAX_ROUNDS
    assert "will not guess" in text


def routed(make_agent, run, chains, models):
    brain = LLMBrain(ModelRouter(chains, load=models.__getitem__))
    state, _ = run(make_agent(brain=brain), "What is OEE?")
    return state, [(c["step"], c["model"], bool(c["error"])) for c in state["calls"]]


def test_each_step_uses_its_own_model(make_agent, run):
    small, big = ScriptedModel(replies=GOOD), ScriptedModel(replies=GOOD)
    chains = {"plan": ["small"], "act": ["small"], "evaluate": ["small"], "write": ["big"]}
    _, calls = routed(make_agent, run, chains, {"small": small, "big": big})
    assert [model for _, model, _ in calls] == ["small", "small", "small", "big"]


def test_failover_and_failed_model_is_tried_last_afterwards(make_agent, run):
    chains = {step: ["dead", "backup"] for step in STEPS}
    models = {"dead": DownModel(), "backup": ScriptedModel(replies=GOOD)}
    state, calls = routed(make_agent, run, chains, models)
    assert calls[:2] == [("plan", "dead", True), ("plan", "backup", False)]
    assert [model for _, model, _ in calls[2:]] == ["backup"] * 3  # the outage is paid for once
    assert state["errors"] == []  # a model did the work, so there is nothing to disclose


def test_unusable_reply_triggers_failover(make_agent, run):
    bad = ScriptedModel(replies={**GOOD, "plan": AIMessage("no plan"), "write": AIMessage("  ")})
    chains = {step: ["bad", "backup"] for step in ("plan", "write")}
    state, calls = routed(make_agent, run, chains, {"bad": bad, "backup": ScriptedModel(replies=GOOD)})
    assert calls[:2] == [("plan", "bad", True), ("plan", "backup", False)]
    assert calls[-1] == ("write", "backup", False)


def test_steps_without_a_model_use_rules_quietly(make_agent, run):
    chains = {"write": ["big"]}
    state, calls = routed(make_agent, run, chains, {"big": ScriptedModel(replies=GOOD)})
    assert [model for _, model, _ in calls] == ["rules", "rules", "rules", "big"]
    assert state["errors"] == []


def test_models_are_read_from_the_environment(monkeypatch):
    for variable in STEPS.values():
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv("LLM_MODEL", "a:small")
    monkeypatch.setenv("WRITER_MODEL", "b:big, a:small")
    assert models_from_env() == {
        "plan": ["a:small"],
        "act": ["a:small"],
        "evaluate": ["a:small"],
        "write": ["b:big", "a:small"],
    }


def test_ollama_gets_a_json_schema_because_it_cannot_force_tool_calls(make_agent, run):
    seen = []

    class FakeOllama(ScriptedModel):
        @property
        def _llm_type(self):
            return "chat-ollama"

        def with_structured_output(self, schema, *, method, include_raw):
            seen.append(method)
            return super().with_structured_output(schema, include_raw=include_raw)

    _, calls = routed(make_agent, run, {s: ["o"] for s in STEPS}, {"o": FakeOllama(replies=GOOD)})
    assert seen == ["json_schema", "json_schema"]
    assert not any(failed for _, _, failed in calls)


def test_memory_route_on_the_first_turn_becomes_research(make_agent, run):
    memory = call("Plan", route="memory", topic="OEE", sub_questions=[])
    state, path, _ = ask(make_agent, run, plan=memory)
    assert state["sub_questions"] == ["What is OEE?"] and "tools" in path
    assert state["errors"] == []
