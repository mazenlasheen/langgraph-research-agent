"""Scripted demo: a multi-step query, memory across turns and restarts, and a tool failure.

    python demo.py            simulated web search, so every run gives the same result
    python demo.py --live     real web search
    python demo.py --pause    wait for Enter between scenes (handy when presenting)

It uses the LLM when LLM_MODEL is set, and the rule-based brain otherwise.
"""

import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from research_agent.cli import ask
from research_agent.graph import create_agent


def scene(title: str, question: str) -> None:
    if "--pause" in sys.argv:
        input("(press Enter)")
    print(f"{'=' * 78}\n{title}\n{'=' * 78}\nyou> {question}")


def main() -> None:
    load_dotenv()
    web = "live" if "--live" in sys.argv else "simulated"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        db = Path(folder) / "demo.sqlite"
        agent = create_agent(web=web, db=db)

        question = "Compare MES and WMS, and explain how they integrate with ERP"
        scene("1. Multi-step query: the planner splits it, the tools gather evidence", question)
        ask(agent, "demo", question)

        question = "What are the common problems with integrating them?"
        scene("2. Follow-up: 'them' is resolved from the saved state", question)
        ask(agent, "demo", question)

        question = "What are the risks of AI agents in manufacturing?"
        scene("3. Conditional loop: the documents fall short, so it goes to the web", question)
        ask(agent, "demo", question)

        agent = create_agent(web=web, db=db)  # a new agent object that shares only the file
        question = "Summarise our conversation so far"
        scene("4. Persistence: a new agent loads the same thread from SQLite", question)
        ask(agent, "demo", question)

        agent = create_agent(web="down", db=db)
        question = "What is OEE, and what is a digital twin?"
        scene("5. Error handling: web search is down, so it answers what it can", question)
        ask(agent, "demo-outage", question)


if __name__ == "__main__":
    main()
