# LangGraph Research Assistant

An agent that takes a research question, splits it into sub-questions, gathers evidence with
tools, checks whether that evidence is enough, and answers with sources. It remembers the
conversation, including after a restart.

- **Five nodes, three conditional edges:** planner, researcher, tools, evaluator, responder
- **Two tools:** `search_documents` (local files, BM25) and `web_search` (live, no key needed)
- **Persistent state:** a SQLite checkpoint for each conversation thread
- **Checked citations:** source numbers are validated in code, and invented ones are removed
- **Runs without an API key:** add an LLM for better planning and writing

The design, diagram and trade-offs are in [WRITEUP.md](WRITEUP.md).

## Setup

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To use an LLM, copy `.env.example` to `.env`, then set `LLM_MODEL` and the API key. Any model
with tool calling works, including OpenAI-compatible and local ones. Providers other than
OpenAI's API format also need their LangChain package, such as `langchain-anthropic`.

## Run

```bash
python demo.py                                    # scripted demo, repeatable
python -m research_agent                          # chat
python -m research_agent "What is OEE?"           # one question
python -m research_agent --thread my-topic        # start or continue a named conversation
python -m research_agent --web down "What is a digital twin?"   # simulate an outage
python -m pytest                                  # tests: no network or key needed
```

In the chat, `/sources` lists the evidence, `/history` shows the conversation, `/new` starts a
new thread and `/quit` exits.

The demo covers a multi-step query, a follow-up that depends on saved state, a search that moves
from documents to the web, a restart, and a tool outage. It uses simulated web results, which are
labelled as such. Add `--live` for real search.

## Example

```text
you> What are the risks of AI agents in manufacturing?
  [planner] route = research
  [researcher] call search_documents('What are the risks of AI agents in manufacturing')
  [evaluator] still missing: What are the risks of AI agents in manufacturing
  [researcher] call web_search('What are the risks of AI agents in manufacturing')
  [evaluator] evidence is sufficient
  [responder] answer ready
```

(Shortened.) The documents did not cover the question, so the evaluator sent it back for a web search.

## Files

| Path | Purpose |
| --- | --- |
| `research_agent/state.py` | State fields, and the reducer that merges evidence |
| `research_agent/graph.py` | Nodes, conditional edges, citation check, persistence |
| `research_agent/brain.py` | Decisions: `LLMBrain`, and `RuleBrain` for no-key use and fallback |
| `research_agent/tools.py` | The two tools and the web search backends |
| `research_agent/text.py` | Tokenising and BM25 ranking |
| `research_agent/cli.py` | Command line chat with a step-by-step trace |
| `data/docs/` | Sample documents. Add your own `.md` or `.txt` files here |
| `tests/` | Graph, LLM and tool tests |
