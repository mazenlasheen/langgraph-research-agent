"""Graph state: what the agent knows, and how node updates are merged into it."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

from .models import Call

Route = Literal["research", "memory", "clarify"]


class Evidence(TypedDict):
    """One retrieved passage. `id` is the number used for citations, e.g. [3]."""

    id: int
    source: str  # URL, or path#section for a local document
    title: str
    text: str
    tool: str
    sub_questions: list[str]  # every sub-question this passage was retrieved for


def merge_evidence(current: list[Evidence] | None, new: list[Evidence] | None) -> list[Evidence]:
    """Reducer: append new passages, de-duplicated by source.

    IDs are assigned here, once, and never reused. That keeps [3] pointing at the
    same source for the whole conversation, even when later turns add evidence.
    """
    merged = [dict(item) for item in current or []]
    by_source = {item["source"]: item for item in merged}
    for item in new or []:
        known = by_source.get(item["source"])
        if known:
            extra = [q for q in item["sub_questions"] if q not in known["sub_questions"]]
            known["sub_questions"] = known["sub_questions"] + extra
        else:
            added = {**item, "id": len(merged) + 1}
            merged.append(added)
            by_source[item["source"]] = added
    return merged


class AgentState(TypedDict, total=False):
    # --- Input for this turn ---
    question: str

    # --- Conversation memory: accumulates across turns ---
    messages: Annotated[list[AnyMessage], add_messages]
    evidence: Annotated[list[Evidence], merge_evidence]
    topic: str  # lets a follow-up such as "how does it work?" be resolved

    # --- Working memory: reset by the planner at the start of every turn ---
    route: Route
    sub_questions: list[str]
    gaps: list[str]  # sub-questions that still lack evidence
    rounds: int  # research rounds used so far
    errors: list[str]  # failures to disclose in the answer
    calls: list[Call]  # every model call this turn, for the run report
    scratch: Annotated[list[AnyMessage], add_messages]  # tool calls and results
