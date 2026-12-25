"""Command line interface. Prints each graph step as it happens."""

import argparse
import uuid

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage

from .graph import create_agent
from .models import report

HELP = "Commands: /sources  /history  /new  /quit"


def describe(node: str, update: dict) -> list[str]:
    """One or more trace lines for a node's state update."""
    if node == "planner":
        return [f"route = {update['route']}", *(f"sub-question: {q}" for q in update["sub_questions"])]
    if node == "researcher":
        calls = update["scratch"][-1].tool_calls
        return [f"call {c['name']}({c['args'].get('query')!r})" for c in calls] or ["no tool calls"]
    if node == "tools":
        results = [m for m in update["scratch"] if isinstance(m, ToolMessage)]
        return [
            f"{m.name}: " + (f"ERROR {m.content}" if m.status == "error" else f"{len(m.artifact or [])} results")
            for m in results
        ]
    if node == "evaluator":
        return [f"still missing: {g}" for g in update["gaps"]] or ["evidence is sufficient"]
    return ["answer ready"]


def ask(agent, thread: str, question: str) -> str:
    """Run one turn on a thread, printing the trace and run report. Returns the answer."""
    config = {"configurable": {"thread_id": thread}}
    answer, calls = "", []
    for step in agent.stream({"question": question}, config, stream_mode="updates"):
        for node, update in step.items():
            for line in describe(node, update):
                print(f"  [{node}] {line}", flush=True)
            if node == "responder":
                answer, calls = update["messages"][-1].content, update["calls"]
    print(f"\n{answer}\n")
    if calls:
        print(f"{report(calls)}\n")
    return answer


def show(agent, thread: str, what: str) -> None:
    state = agent.get_state({"configurable": {"thread_id": thread}}).values
    if what == "/sources":
        for e in state.get("evidence", []):
            print(f"[{e['id']}] {e['title']} - {e['source']} ({e['tool']})")
    else:
        for m in state.get("messages", []):
            print(f"{'agent' if isinstance(m, AIMessage) else 'you'}: {m.content}\n")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(prog="research_agent", description=__doc__)
    parser.add_argument("question", nargs="?", help="ask once and exit (leave out for a chat)")
    parser.add_argument("--thread", help="conversation ID; reuse one to continue it")
    parser.add_argument("--web", choices=["live", "simulated", "down"], help="web search backend")
    args = parser.parse_args()

    agent = create_agent(web=args.web)
    thread = args.thread or uuid.uuid4().hex[:8]
    print(f"Thread: {thread}")
    if args.question is not None:
        ask(agent, thread, args.question)
        return

    print(HELP)
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text == "/quit":
            break
        if text == "/new":
            thread = uuid.uuid4().hex[:8]
            print(f"Thread: {thread}")
        elif text in ("/sources", "/history"):
            show(agent, thread, text)
        elif text.startswith("/"):
            print(HELP)
        else:
            ask(agent, thread, text)
    print(f"\nContinue later with: python -m research_agent --thread {thread}")
