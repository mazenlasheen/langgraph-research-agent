"""The LangGraph graph: nodes, conditional edges and persistence.

    START -> planner -+-> researcher -+-> tools -> evaluator -+-> responder -> END
                      |       ^       |                |      |
                      |       |       +--(no calls)----+      |
                      |       +------(gaps, rounds left)------+
                      +--(answer from memory / clarify)--> responder
"""

import os
import re
import sqlite3
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, RemoveMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.prebuilt import ToolNode

from .brain import LLMBrain, RuleBrain
from .state import AgentState, Evidence, merge_evidence
from .tools import build_tools

MAX_ROUNDS = 3  # hard stop for the research loop, whatever the model decides


def _tool_error(error: Exception) -> str:
    """Turn a tool crash into a message that the agent can reason about."""
    return f"{type(error).__name__}: {error}"


class ResearchNodes:
    """The nodes. Each takes the state and returns only the fields that it changes."""

    def __init__(self, brain: LLMBrain | RuleBrain, tools: list[BaseTool]):
        self.brain = brain
        self.tools = tools
        self.fallback = RuleBrain()

    def _decide(self, step: str, state: AgentState, *args):
        """Ask the brain. If the LLM fails, use the rules instead and record that we did."""
        errors = list(state.get("errors", []))
        try:
            return getattr(self.brain, step)(state, *args), errors
        except Exception as exc:
            if isinstance(self.brain, RuleBrain):
                raise  # a bug in our own code: do not hide it
            errors.append(f"The LLM failed at '{step}' ({type(exc).__name__}), so rules were used.")
            return getattr(self.fallback, step)(state, *args), errors

    def planner(self, state: AgentState) -> dict:
        """Understand the question in context, reset working memory, choose a route."""
        question = (state.get("question") or "").strip()
        update = {
            "question": question,
            "messages": [HumanMessage(question)] if question else [],
            "scratch": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],
            "rounds": 0,
            "errors": [],
            "sub_questions": [],
            "gaps": [],
        }
        if not question:
            return {**update, "route": "clarify"}
        # `errors` still holds last turn's values here, so plan from a cleaned copy.
        plan, errors = self._decide("plan", {**state, "question": question, "errors": []})
        questions = plan.sub_questions if plan.route == "research" else []
        return {
            **update,
            "route": plan.route,
            "topic": plan.topic,
            "sub_questions": questions,
            "gaps": questions,
            "errors": errors,
        }

    def researcher(self, state: AgentState) -> dict:
        """Choose tool calls for the open sub-questions."""
        message, errors = self._decide("act", state, self.tools)
        return {"scratch": [message], "rounds": state["rounds"] + 1, "errors": errors}

    def evaluator(self, state: AgentState) -> dict:
        """File what the tools returned as evidence, then check what is still missing."""
        new, errors = self._collect(state)
        evidence = merge_evidence(state.get("evidence"), new)
        gaps, errors = self._decide("evaluate", {**state, "evidence": evidence, "errors": errors})
        return {"evidence": new, "gaps": gaps, "errors": errors}

    @staticmethod
    def _collect(state: AgentState) -> tuple[list[Evidence], list[str]]:
        """Read this round's tool results: passages from successes, notes from failures."""
        evidence, errors = [], list(state["errors"])
        last_call = max(i for i, m in enumerate(state["scratch"]) if isinstance(m, AIMessage))
        calls = {c["id"]: c for c in state["scratch"][last_call].tool_calls}
        for result in state["scratch"][last_call + 1 :]:
            if not isinstance(result, ToolMessage):
                continue
            if result.status == "error":
                note = f"{result.name} failed ({result.content})."
                if note not in errors:
                    errors.append(note)
                continue
            # The model fills in this number, so it can be a string or out of range.
            number = int(calls[result.tool_call_id]["args"]["sub_question_id"])
            questions = state["sub_questions"]
            question = questions[number - 1] if 1 <= number <= len(questions) else questions[0]
            for hit in result.artifact or []:
                evidence.append({**hit, "id": 0, "tool": result.name, "sub_questions": [question]})
        return evidence, errors

    def responder(self, state: AgentState) -> dict:
        """Write the answer, then check its citations in code before anyone sees it."""
        route, errors = state["route"], state["errors"]
        evidence = state.get("evidence", [])
        if route == "clarify":
            text = "What would you like me to research? A topic or a specific question works best."
        elif route == "research" and len(state["gaps"]) == len(state["sub_questions"]):
            # Nothing reliable was found. Say so, and never let a model fill the gap.
            text = "I could not find reliable sources for this, so I will not guess at an answer."
        else:
            draft, errors = self._decide("write", state)
            text = cite(draft, evidence)
            if state["gaps"]:
                text += "\n\nNot answered (no good source found): " + "; ".join(state["gaps"])
        if errors:
            text += "\n\nNote: " + " ".join(errors)
        return {"messages": [AIMessage(text)], "errors": errors}


def cite(draft: str, evidence: list[Evidence]) -> str:
    """Remove citations that match no evidence, and add the source list for the rest."""
    known = {e["id"]: e for e in evidence}
    used: set[int] = set()

    def check(match: re.Match) -> str:
        valid = [n for n in map(int, re.findall(r"\d+", match.group())) if n in known]
        used.update(valid)
        return "".join(f"[{n}]" for n in valid)

    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", check, draft).strip()
    if not used:
        return text + "\n\n(Warning: this answer cites no sources, so treat it as unverified.)"
    lines = [f"[{n}] {known[n]['title']} - {known[n]['source']}" for n in sorted(used)]
    return text + "\n\nSources:\n" + "\n".join(lines)


# --- Conditional edges -----------------------------------------------------------------


def after_planner(state: AgentState) -> str:
    return "researcher" if state["route"] == "research" else "responder"


def after_researcher(state: AgentState) -> str:
    return "tools" if state["scratch"][-1].tool_calls else "evaluator"


def after_evaluator(state: AgentState) -> str:
    return "researcher" if state["gaps"] and state["rounds"] < MAX_ROUNDS else "responder"


# --- Assembly --------------------------------------------------------------------------


def build_graph(brain, tools: list[BaseTool], checkpointer: BaseCheckpointSaver):
    nodes = ResearchNodes(brain, tools)
    graph = StateGraph(AgentState)
    graph.add_node("planner", nodes.planner)
    graph.add_node("researcher", nodes.researcher)
    graph.add_node("tools", ToolNode(tools, messages_key="scratch", handle_tool_errors=_tool_error))
    graph.add_node("evaluator", nodes.evaluator)
    graph.add_node("responder", nodes.responder)

    graph.add_edge(START, "planner")
    graph.add_conditional_edges("planner", after_planner, ["researcher", "responder"])
    graph.add_conditional_edges("researcher", after_researcher, ["tools", "evaluator"])
    graph.add_edge("tools", "evaluator")
    graph.add_conditional_edges("evaluator", after_evaluator, ["researcher", "responder"])
    graph.add_edge("responder", END)
    return graph.compile(checkpointer=checkpointer)


def create_agent(web: str | None = None, db: str | Path | None = None, llm: str | None = None):
    """Build the agent from arguments, or from the environment variables in .env.example."""
    llm = os.getenv("LLM_MODEL", "") if llm is None else llm
    if llm:
        from langchain.chat_models import init_chat_model

        brain = LLMBrain(init_chat_model(llm, temperature=0, timeout=60, max_retries=2))
    else:
        brain = RuleBrain()
    path = str(db or os.getenv("CHECKPOINT_DB") or "checkpoints.sqlite")
    saver = SqliteSaver(sqlite3.connect(path, check_same_thread=False))
    return build_graph(brain, build_tools(web or os.getenv("WEB_SEARCH") or "live"), saver)
