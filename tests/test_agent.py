"""End-to-end behaviour of the graph, using the rule-based brain."""

import re

from research_agent.graph import MAX_ROUNDS, create_agent


def answer(state):
    return state["messages"][-1].content


def test_multi_step_query_is_split_and_cited(make_agent, run):
    state, path = run(make_agent(), "Compare MES and WMS, and explain how they integrate with ERP")
    assert state["sub_questions"] == [
        "What is MES",
        "What is WMS",
        "explain how MES and WMS integrate with ERP",
    ]
    assert path == ["planner", "researcher", "tools", "evaluator", "responder"]
    # Definitions must come from the documents that define the terms, not ones that mention them.
    assert "- mes.md" in answer(state) and "- wms.md" in answer(state)
    assert "integration.md" in answer(state)


def test_every_citation_has_a_listed_source(make_agent, run):
    state, _ = run(make_agent(), "What is OEE and how does an MES help it?")
    body, sources = answer(state).split("Sources:")
    cited = set(re.findall(r"\[(\d+)\]", body))
    assert cited and cited == set(re.findall(r"^\[(\d+)\]", sources, re.M))


def test_loop_goes_to_the_web_when_documents_fall_short(make_agent, run):
    state, path = run(make_agent(), "What are the risks of AI agents in manufacturing?")
    assert path.count("researcher") == 2
    assert "https://example.com/ai-agent-risks" in answer(state)


def test_follow_up_uses_the_saved_topic(make_agent, run):
    agent = make_agent()
    run(agent, "What is OEE?")
    state, _ = run(agent, "How do I improve it?")
    assert state["sub_questions"] == ["How do I improve OEE"]
    assert "measure the losses first" in answer(state)


def test_recap_answers_from_memory_without_tools(make_agent, run):
    agent = make_agent()
    run(agent, "What is OEE?")
    state, path = run(agent, "Summarise our conversation so far")
    assert path == ["planner", "responder"]
    assert "What is OEE?" in answer(state)


def test_citation_numbers_are_stable_across_turns(make_agent, run):
    agent = make_agent()
    first, _ = run(agent, "What is OEE?")
    second, _ = run(agent, "What is a WMS?")
    before = {e["id"]: e["source"] for e in first["evidence"]}
    after = {e["id"]: e["source"] for e in second["evidence"]}
    assert before.items() <= after.items() and len(after) > len(before)


def test_threads_are_isolated(make_agent, run):
    agent = make_agent()
    run(agent, "What is OEE?", thread="a")
    state, _ = run(agent, "How do I improve it?", thread="b")
    assert state["sub_questions"] != ["How do I improve OEE"]


def test_state_survives_a_restart(tmp_path, run):
    db = tmp_path / "state.sqlite"
    run(create_agent(web="simulated", db=db, models={}), "What is OEE?")
    state, _ = run(create_agent(web="simulated", db=db, models={}), "How do I improve it?")
    assert state["sub_questions"] == ["How do I improve OEE"]


def test_web_outage_gives_a_partial_answer_and_says_so(make_agent, run):
    state, path = run(make_agent(web="down"), "What is OEE, and what is a digital twin?")
    assert path.count("researcher") == MAX_ROUNDS  # bounded, not an endless retry
    assert "Overall equipment effectiveness" in answer(state)
    assert "Not answered (no good source found): what is a digital twin" in answer(state)
    assert "web_search failed" in answer(state)


def test_errors_do_not_leak_into_the_next_turn(make_agent, run):
    agent = make_agent(web="down")
    run(agent, "What is a digital twin?")
    state, _ = run(agent, "What is OEE?")
    assert state["errors"] == [] and "failed" not in answer(state)


def test_no_evidence_means_no_answer(make_agent, run):
    state, _ = run(make_agent(web=lambda query: []), "Who won the 1987 Zorblax cup?")
    assert "will not guess" in answer(state)


def test_empty_and_vague_input_ask_for_clarification(make_agent, run):
    for question in ("", "   ", "how does it work?"):
        state, path = run(make_agent(), question)
        assert path == ["planner", "responder"]
        assert "What would you like me to research?" in answer(state)
