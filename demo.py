"""Scripted demo: a multi-step query, memory across turns and restarts, and failures.

    python demo.py            simulated web search, so every run gives the same result
    python demo.py --live     real web search
    python demo.py --pause    wait for Enter between scenes (handy when presenting)

It uses the models set in .env, and the rule-based brain for any step without one.
"""

import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from research_agent.cli import ask
from research_agent.graph import create_agent
from research_agent.models import models_from_env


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
        scene("3. Choosing tools: the documents do not cover this, so it needs the web", question)
        ask(agent, "demo", question)

        agent = create_agent(web=web, db=db)  # a new agent object that shares only the file
        question = "Summarise our conversation so far"
        scene("4. Persistence: a new agent loads the same thread from SQLite", question)
        ask(agent, "demo", question)

        agent = create_agent(web="down", db=db)
        question = "What is OEE, and what is a digital twin?"
        scene("5. Error handling: web search is down, so it answers what it can", question)
        ask(agent, "demo-outage", question)

        # Put a dead model first in every chain. The next model takes over, or else the rules.
        models = {step: ["down:first-choice", *names] for step, names in models_from_env().items()}
        agent = create_agent(web=web, db=db, models=models)
        question = "What is an MES?"
        scene("6. Model failover: the first-choice model is down for every step", question)
        ask(agent, "demo-failover", question)


if __name__ == "__main__":
    main()
