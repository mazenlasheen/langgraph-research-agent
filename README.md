# LangGraph Research Assistant

**[Watch the demo video](docs/demo.mp4)** (2 min 26 s, no sound): all six demo scenes on a local Qwen 27B
model, with simulated web results and long model waits shortened.

An agent that takes a research question, splits it into sub-questions, gathers evidence with
tools, checks whether that evidence is enough, and answers with sources. It remembers the
conversation, including after a restart.

- **Five nodes, three conditional edges:** planner, researcher, tools, evaluator, responder
- **Two tools:** `search_documents` (local files, BM25) and `web_search` (live, no key needed)
- **Persistent state:** a SQLite checkpoint for each conversation thread
- **A model for each step, with failover:** cheap models for planning, a stronger one for writing,
  and a run report showing which model did what
- **Checked citations:** source numbers are validated in code, and invented ones are removed
- **Runs without an API key:** rules make the decisions until you add a model

The design, diagram and trade-offs are in [WRITEUP.md](WRITEUP.md).

## Setup

Needs Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

To use an LLM, copy `.env.example` to `.env`, then set `LLM_MODEL` and the API key. OpenAI, Groq
and local Ollama models work as installed, if the model supports tool calling. Other providers
need their LangChain package, such as `langchain-anthropic`. For Ollama, make sure it is running first.

### Choosing a model for each step

```bash
LLM_MODEL=ollama:your-local-model                                 # planner, researcher, evaluator
WRITER_MODEL=openai:your-strong-model, ollama:your-local-model    # writer, with a backup
```

If a model is down, or its reply is unusable, the next in the list takes over. If they all fail,
rules handle that step and the answer says so. A run report follows every answer. In this one, from
scene 6 of the demo, a local Qwen model takes over from a dead first choice:

```text
Run report
  plan      down:first-choice                  0.00s  FAILED (ConnectionError)
  plan      ...oth/Qwen3.8-27B-GGUF:UD-IQ3_S   3.57s  527 tokens
  act       ...oth/Qwen3.8-27B-GGUF:UD-IQ3_S   5.03s  863 tokens
  evaluate  ...oth/Qwen3.8-27B-GGUF:UD-IQ3_S   8.91s  1080 tokens
  write     ...oth/Qwen3.8-27B-GGUF:UD-IQ3_S   9.65s  1047 tokens
  total                                       27.16s  3517 tokens
```

`down:anything` is a built-in model that always fails, for trying this out.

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
from documents to the web, a restart, a tool outage and a model outage. It uses simulated web results, which are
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
| `research_agent/models.py` | Model routing, failover and the run report |
| `research_agent/tools.py` | The two tools and the web search backends |
| `research_agent/text.py` | Tokenising and BM25 ranking |
| `research_agent/cli.py` | Command line chat with a step-by-step trace |
| `data/docs/` | Sample documents. Add your own `.md` or `.txt` files here |
| `tests/` | Graph, LLM and tool tests |
