# Write-up

## Architecture

```mermaid
flowchart TD
    S([START]) --> P[planner]
    P -->|research| R[researcher]
    P -->|answer from memory, or clarify| W[responder]
    R -->|tool calls| T[tools]
    R -->|no tool calls| E[evaluator]
    T --> E
    E -->|gaps, and rounds left| R
    E -->|enough evidence, or 3 rounds used| W
    W --> F([END])
    DB[(SQLite checkpoints)] -.->|state saved after every step| P
```

| Node | Job |
| --- | --- |
| planner | Resolves follow-ups, picks a route, splits the question into sub-questions |
| researcher | Chooses tool calls for the sub-questions that are still open |
| tools | Runs the calls; a failure becomes a message instead of a crash |
| evaluator | Stores results as evidence and lists what is still missing |
| responder | Writes the answer; code then checks the citations and adds the sources |

State has two lifetimes. Messages, evidence and the topic build up over the conversation. The plan,
tool calls, gaps and errors are working memory, which the planner resets on every turn.

## The twist: a model for each step, with failover

This comes from my work on multi-model agents and decentralised AI inference, where providers differ
in cost and can disappear without warning. An agent should not depend on one model.

The graph already separates four decisions, so each can have its own list of models. Planning and
checking are short, structured tasks that suit a small or local model, while the final answer can use a
stronger one. If a model is down or its reply is unusable, the next takes over, and the failed model is
tried last for the rest of that turn. A run report shows the model, time and tokens for every step.

The trade-offs are more configuration, and answers that can vary with the model that served them. The
report makes that visible. Choosing models is manual for now, not learned from results. Models also
differ in behaviour. A local Qwen model chose "answer from memory" for a first question that it thought
it knew, so code now rules that route out until there is a conversation to remember.

## Design decisions and trade-offs

**A fixed graph instead of one free-running agent.** A single agent with tools is shorter to write.
Separate nodes make each decision visible and testable, and guarantee that evidence is checked before
an answer is written. The cost is more LLM calls: at least four for a researched question.

**Code enforces what must always hold.** The model decides what to search for and whether evidence is
enough. Code limits the loop to three rounds, removes citations that match no evidence, and refuses to
answer when nothing was found. This proves that a cited source exists, not that it supports the
sentence.

**Two interchangeable brains.** `LLMBrain` uses chat models. `RuleBrain` uses rules and quotes
sentences from the sources. The rules let a reviewer run the project without a key, keep the tests
repeatable, and take over if every model fails, which the answer then discloses. They are clearly weaker:
they handle common phrasings, cannot combine sources, and match words rather than meaning.

**BM25 instead of a vector database.** For a handful of documents it needs no embedding model or extra
service, and its ranking is easy to explain. It misses synonyms, so a larger library would need
embeddings or hybrid search.

**SQLite checkpoints.** Conversations survive a restart with no server to run. SQLite suits one
process; several workers would need the Postgres checkpointer.

## Error handling

- **A tool fails:** the error goes back to the researcher, which tries again within the round limit.
  The answer covers what it can, then names the failure and the unanswered part.
- **A model fails:** the next in the list takes over. If all fail, rules are used and the answer says so.
- **Nothing is found:** the agent says so and does not guess.
- **Empty or vague input:** the agent asks what to research, without calling any tool.

## A challenge, and how it was solved

Live search returned zero results for a common topic, with no error. The logs showed that the search
engines were blocking the requests (HTTP 403 and 429), but the `ddgs` library reported "No results
found", the same as for a query with no matches. The agent was therefore presenting an outage as if no
information existed, which is a misleading thing for a research tool to say.

The fix was to stop trusting an empty reply from that source. The tool now falls back to Wikipedia's
official API, and only that API can confirm an empty result. If it fails too, the tool raises
`SearchUnavailable`, and the answer discloses the outage. Two tests cover this behaviour.

## With more time

1. **Measure quality:** a set of questions with known answers, to score routing, retrieval and citations.
2. **Check support:** test that each cited passage actually backs its sentence.
3. **Read full pages:** web evidence is currently a search snippet or an article introduction.
4. **Add human approval:** use LangGraph's `interrupt` to let a person edit the plan before research.
5. **Compare models per step:** the LLM path has been run with a local 27B Qwen model through Ollama,
   but not yet with hosted models. Real scores would show where a cheap model is good enough.
6. **Trim long conversations:** evidence is never removed, so a very long thread needs summarising.
