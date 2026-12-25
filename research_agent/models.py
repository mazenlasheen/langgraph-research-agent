"""Model routing: which model handles which step, and what happens when one fails.

The four reasoning steps need different things. Planning and checking are short and
structured, so a small, cheap model does well; the final answer deserves a stronger one.
Each step therefore has its own list of models, tried in order until one gives a usable reply.
"""

import os
import time
from collections.abc import Callable
from typing import TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage

# Brain method -> the environment variable that sets its models.
STEPS = {
    "plan": "PLANNER_MODEL",
    "act": "RESEARCHER_MODEL",
    "evaluate": "EVALUATOR_MODEL",
    "write": "WRITER_MODEL",
}


class Call(TypedDict):
    """One attempt by one model. Together, a turn's calls make up the run report."""

    step: str
    model: str  # provider:model, or "rules"
    seconds: float
    tokens: int
    error: str  # empty when the call succeeded


class AllModelsFailed(Exception):
    """Every model listed for a step failed."""


class DownModel(BaseChatModel):
    """Always fails. Used to demonstrate failover, like the "down" web backend."""

    @property
    def _llm_type(self) -> str:
        return "down"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, *args, **kwargs):
        raise ConnectionError("simulated model outage")


def models_from_env() -> dict[str, list[str]]:
    """Read each step's models. Steps without their own setting use LLM_MODEL."""

    def names(variable: str) -> list[str]:
        return [name.strip() for name in os.getenv(variable, "").split(",") if name.strip()]

    return {step: names(variable) or names("LLM_MODEL") for step, variable in STEPS.items()}


def load_model(name: str) -> BaseChatModel:
    if name.startswith("down:"):
        return DownModel()
    from langchain.chat_models import init_chat_model

    if name.startswith("ollama:"):
        # Local models are slower, and Ollama's default context is too short for the evidence.
        return init_chat_model(name, temperature=0, num_ctx=8192, client_kwargs={"timeout": 300})
    return init_chat_model(name, temperature=0, timeout=60, max_retries=1)


class ModelRouter:
    """Runs a step on the first of its models that gives a usable reply."""

    def __init__(self, models: dict[str, list[str]], load: Callable[[str], BaseChatModel] = load_model):
        unique = {name for names in models.values() for name in names}
        loaded = {name: load(name) for name in sorted(unique)}
        self.chains = {step: [(n, loaded[n]) for n in names] for step, names in models.items()}

    def handles(self, step: str) -> bool:
        return bool(self.chains.get(step))

    def run(self, step: str, log: list[Call], use: Callable[[BaseChatModel], tuple[AIMessage, object]]):
        """Return `use(model)`'s result from the first model for which it does not raise.

        `use` returns the raw reply (for its token count) and the parsed result. It raises if
        the reply is unusable, so a malformed plan triggers failover just like a dead server.
        Every attempt is appended to `log`.
        """
        # A model that already failed this turn goes last, so an outage is paid for only once.
        failed = {call["model"] for call in log if call["error"]}
        for name, model in sorted(self.chains[step], key=lambda pair: pair[0] in failed):
            started, tokens, error = time.perf_counter(), 0, ""
            try:
                reply, result = use(model)
                tokens = (reply.usage_metadata or {}).get("total_tokens", 0)
            except Exception as exc:
                error = type(exc).__name__
            seconds = round(time.perf_counter() - started, 2)
            log.append(Call(step=step, model=name, seconds=seconds, tokens=tokens, error=error))
            if not error:
                return result
        raise AllModelsFailed(", ".join(name for name, _ in self.chains[step]))


def report(calls: list[Call]) -> str:
    """The run report: which model did what, how long it took and what it used."""
    lines = ["Run report"]
    for c in calls:
        name = c["model"] if len(c["model"]) <= 32 else "..." + c["model"][-29:]
        outcome = f"FAILED ({c['error']})" if c["error"] else f"{c['tokens']} tokens"
        lines.append(f"  {c['step']:<9} {name:<32} {c['seconds']:>6.2f}s  {outcome}")
    total = sum(c["tokens"] for c in calls)
    lines.append(f"  {'total':<42} {sum(c['seconds'] for c in calls):>6.2f}s  {total} tokens")
    return "\n".join(lines)
