# langgraph-agent-lab

A small LangGraph agent that researches a question with three tools, gates its one
side-effecting action behind human approval, and compacts its own history without dropping
user constraints. It is an evaluation harness first: the question is what happens to
correctness when a publish call can time out *after* the server has already committed.

The agent is deliberately small so the failure handling is visible. The interesting part is
not the research loop; it is the three places where an agent can look correct and still be
wrong.

## Quickstart

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -e ".[dev]"

# no API key needed: uses the deterministic local planner
python -m agent.graph "How tall is the Eiffel Tower including the antennas? Use the official tower source, and do not use Wikipedia." -y --offline

pytest -q
python eval/run_eval.py --trials 200
```

`-y` auto-approves the publish gate. Without it, the CLI stops at an `interrupt()` and asks
before writing.

To use a real OpenAI-compatible model, copy `.env.example` to `.env` and set:

```dotenv
OPENAI_API_KEY=...
OPENAI_BASE_URL=https://openrouter.ai/api/v1
AGENT_MODEL=openai/gpt-4o-mini
```

With no key, `load_settings()` sets `offline=True` and the graph uses `HeuristicPlanner`, a
deterministic policy over the local corpus. That keeps the checked-in evaluation
reproducible and network-free. It also means the model is not what is being measured below;
the graph and retry policy are. Rerun with a key to measure planner quality.

## The three failure modes

1. **Timeout after success.** The publish service can commit the write and then fail the
   response. The client cannot tell that case apart from a write that never landed. Blind
   retry therefore creates duplicate effects; fixed retry rules avoid duplicates but turn
   the ambiguity into a silent failure. The `verify` policy reads the idempotency ledger
   before retrying. See `src/agent/policy.py` and `src/agent/tools/flaky_api.py`.

2. **Constraint loss under compaction.** A rolling message window drops "do not use
   Wikipedia" after a few tool turns. The summary must pin user constraints explicitly (and
   keep them in a state field), or the agent will violate them while sounding confident.
   See `src/agent/memory.py`. Constraints are extracted at intake and only from human
   messages: a tool log that echoes the question must not be able to invent a constraint.

3. **Planner tool-selection errors.** The planner can return a correct answer through an
   incomplete tool path. In the checked-in set, `t05` searches but never opens the primary
   source; the facts are still right, so `pass@1` hides the miss. That is why the harness
   reports exact tool-sequence accuracy and joint pass alongside answer accuracy.

## Architecture

```
START
  │
intake            extract user constraints from human messages
  │
planner ──► search ───────┐
  │      ──► fetch ────────┤
  │      ──► approval ──► publish ──┤
  │              └──────► decline ──┼──► END
  └──────► synthesize ──────────────┘
                 ▲
                 │
              memory ◄── after every tool call
                 │
                 └──► planner
```

- `intake` pins constraints before the first tool call, so the first search is already
  filtered.
- `planner` is a node with conditional edges to `search`, `fetch`, `approval`, or
  `synthesize`. The step budget is enforced in the node, so a looping planner still
  terminates.
- `approval` calls `interrupt()` and resumes through `Command(resume="approve")`. The
  checkpointer is `SqliteSaver`, so the pause survives a process restart.
- `publish` derives a semantic key (`task_id:publish:seq`) and delegates to one of three
  retry policies. The ledger, not the HTTP response, is the source of truth after an
  ambiguous timeout.
- `memory` compacts when the estimated token count crosses the budget. It emits
  `RemoveMessage`s for old turns and a summary system message with a `PINNED CONSTRAINTS`
  block. The constraints also live in `AgentState.constraints`, so a second compaction does
  not need the original user message.

## Evaluation

Checked-in results are from `eval/results.md` (5 starter tasks, offline planner, fixed
seeds). The harness is built for 25 tasks; add rows to `eval/tasks.jsonl`.

### Task-level

| Metric | Value |
|---|---|
| pass@1 (answer facts + constraints) | 100.0% (5/5) |
| Tool-call accuracy (exact sequence) | 80.0% (4/5) |
| Joint pass (both) | 80.0% (4/5) |
| Mean latency per task | 26 ms |
| Mean tokens per task | 135 (estimated) |
| Estimated model cost per task | $0.000000 |

| Task | pass@1 | tools exact | actual tools | failure mode |
|---|---|---|---|---|
| t01 | yes | yes | `search, fetch` | pass |
| t02 | yes | yes | `search, publish` | pass |
| t03 | yes | yes | `search, fetch` | pass |
| t04 | yes | yes | `search, fetch` | pass |
| t05 | yes | no | `search` | extra_or_missing_tool |

### Retry-policy ablation

200 independent one-action publish tasks per policy, 30% injected failures split evenly
between 429 rate limits, timeouts before the write, and timeouts after the write commits. A
task succeeds when the ledger holds the effect and the agent reports success.

| Policy | Effect landed | Task success (reported) | False negatives | Duplicate effects | Attempts/task | Verify reads/task | Mean latency |
|---|---|---|---|---|---|---|---|
| `blind` | 100.0% | 99.5% | 0.5% | 0.100/task | 1.40 | 0.00 | 17.6 ms |
| `fixed` | 90.0% | 80.5% | 9.5% | 0.000/task | 1.15 | 0.00 | 21.1 ms |
| `verify` | 100.0% | 100.0% | 0.0% | 0.000/task | 1.26 | 0.21 | 22.1 ms |

**Headline:** verify-before-retry reduced duplicate side effects from 0.100 to 0.000 per task
(100% reduction) and removed all silent failures, at a cost of 0.21 ledger reads per task.

`fixed` is the instructive row: it has zero duplicates, but 9.5% of tasks committed the
effect while the agent reported failure. Avoiding a duplicate is not the same as being
correct. The full write-up is in [`FINDINGS.md`](FINDINGS.md).

### Adding tasks

Append one JSON object per line to `eval/tasks.jsonl`:

```json
{"id": "t06", "question": "...", "expected_tools": ["search", "fetch"], "expected_facts": ["..."], "forbidden_sources": ["wikipedia"], "side_effect": false, "notes": "..."}
```

- `expected_facts`: literal, case-insensitive substrings; all must appear in the answer.
- `expected_tools`: the exact ordered tool sequence.
- `forbidden_sources`: matched against each evidence item's `source` and `url`.
- `side_effect`: `true` for tasks that require `publish`.

A useful 25-task set: 10 direct lookups, 7 multi-hop questions, 4 constraint questions, and
4 side-effecting or approval tasks. Run `python eval/run_eval.py --limit 3` while iterating,
then the full set.

## What the tests pin down

| File | Behavior |
|---|---|
| `tests/test_flaky.py` | timeout-after leaves a ledger row; timeout-before does not; verify recovers with one read and zero duplicates; fixed never retries a timeout; verify abstains after four pre-effect timeouts |
| `tests/test_memory.py` | constraints survive compaction but not a naive last-four window; `RemoveMessage` ids exclude kept turns; tool logs cannot invent constraints; known constraints survive a second compaction |
| `tests/test_graph.py` | happy path obeys the Wikipedia ban; a publish ban produces no side effect; a looping planner stops at the step budget; disabled approval skips the gate; state is checkpointed |
| `tests/test_resume.py` | `interrupt()` survives a new SQLite connection and process-like restart; approve publishes exactly once without repeating search; reject leaves no ledger row |
| `tests/test_eval.py` | graders are order-sensitive and exact; failure attribution prefers causal order; the ablation reproduces the duplicate trade-off |

28 tests, no network, no API key.

## Repo layout

```
.
├── src/agent/
│   ├── config.py          env-driven Settings
│   ├── graph.py           StateGraph, nodes, CLI
│   ├── llm.py             LLM planner + deterministic HeuristicPlanner
│   ├── memory.py          compaction, constraint extraction, memory node
│   ├── policy.py          blind / fixed / verify publish policies
│   ├── state.py           AgentState TypedDict with reducers
│   ├── data/corpus.jsonl  10-document local corpus
│   └── tools/
│       ├── search.py      deterministic lexical search
│       ├── fetch.py       doc:// and optional HTTP fetch
│       └── flaky_api.py   failure injection + SQLite effect ledger
├── eval/
│   ├── tasks.jsonl        5 starter tasks
│   ├── run_eval.py        task eval + retry ablation
│   └── results.md         generated report
├── tests/
└── pyproject.toml
```

## Design notes

- The idempotency key is semantic, not per-request. `blind` appends a fresh UUID, which is
  why it can write twice. `fixed` and `verify` reuse the key, which is why the ledger can
  answer "did this already happen?".
- A timeout is not an error to retry; it is a question to resolve. `verify` treats the
  ledger as authoritative.
- `interrupt()` is placed before the side effect, not inside it. The approval node is
  idempotent: on resume it re-executes and returns the decision without re-publishing.
- Compaction is tested against the failure it prevents, not just for "summary exists".

## Limitations

- The checked-in task set is 5 tasks, not 25. The numbers are a working baseline, not a
  benchmark claim. Add the remaining rows and rerun.
- The offline planner is a fixture. It makes the retry comparison clean, but it does not
  measure LLM planner quality.
- The flaky service is in-process with seeded failures, so latency is not network latency.
- SQLite is a single-writer store. Fine for this harness, wrong for concurrent production
  publishes; the ledger would move to Postgres with an outbox.
- The publish endpoint has no authentication or real transport. It exists to make the
  failure semantics testable.
- `verify` assumes the ledger read succeeds. If the read itself fails, the safe behavior is
  to abort, not to fall back to a retry; that path is not exercised here.

## License

MIT
