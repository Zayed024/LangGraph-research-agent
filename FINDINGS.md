# Retry policy is a correctness decision, not a performance knob

*Notes from a controlled LangGraph harness. 2026-11-18.*

## Setup

The agent plans over three tools (`search`, `fetch`, `publish`), checkpoints to SQLite, gates
`publish` behind `interrupt()`, and compacts history with pinned constraints. The publish
service fails 30% of the time, split evenly between 429 rate limits, timeouts before the
write, and timeouts after the write commits. That third case is the interesting one: from
the client, it is indistinguishable from a write that never happened.

I ran 200 independent one-action publish tasks per policy with a fixed seed. Policies:
**blind** (new idempotency key per attempt, retry everything), **fixed** (stable key, retry
429 only), and **verify** (stable key, read the ledger after an ambiguous timeout before
deciding). The planner is deterministic, so the numbers isolate graph behavior, not model
variance.

## Failure mode 1: timeout after success

| Policy | Effect landed | Task success | False negatives | Duplicates/task | Attempts/task | Verify reads/task |
|---|---|---|---|---|---|---|
| blind | 100.0% | 99.5% | 0.5% | 0.100 | 1.40 | 0.00 |
| fixed | 90.0% | 80.5% | 9.5% | 0.000 | 1.15 | 0.00 |
| verify | 100.0% | 100.0% | 0.0% | 0.000 | 1.26 | 0.21 |

Blind retry lands the effect every time, but writes 0.100 duplicate rows per task. Fixed
rules produce zero duplicates but only 80.5% reported success: 9.5% of tasks committed and
were reported as failures. Verify gets 100% reported success, zero duplicates, and costs
0.21 ledger reads per task. The extra read is cheaper than the duplicate; the fixed policy
trades a visible retry for a silent inconsistency.

Blind's duplicate rate is not a tail risk: one ambiguous timeout is enough, and the ledger
read must use the semantic key or it cannot see the first write.

## Failure mode 2: constraint loss under compaction

With a four-message rolling window, "do not use Wikipedia" disappears after four tool turns;
the agent then answers from Wikipedia. The fix: extract constraints at intake, keep them in
state, and pin them into every summary (`PINNED CONSTRAINTS`). Tests assert both directions.

A bug found while building this: extracting constraints from every message let a search log
that echoed the question create a new, longer constraint ("do not use Wikipedia.') -> 2
hits..."). Extraction now reads only human messages. The lesson: constraint scrapers need a
trusted message role, not a string search over the transcript.

## Failure mode 3: planner tool selection

`t05` asks the agent to quote the WHO sodium fact sheet. The heuristic planner searches,
decides it has enough, and skips `fetch`. The answer is correct, so pass@1 is 100%, but tool
accuracy is 80% and joint pass is 80%. Reporting only answer accuracy would hide a policy
that never opens the source of record. In production that is the difference between "the
answer looked right" and "the answer came from the primary source."

## What I would do next

- Hand-label 25 tasks with ambiguity and refusal cases; report per-mode counts with
  confidence intervals.
- Rerun with a real provider and compare planner accuracy. The heuristic is a floor.
- Derive idempotency keys from task plus payload hash, add ledger TTL, and use an outbox.
- Move the ledger to Postgres before concurrency; SQLite is fine here, wrong for production.

Verify-before-retry removed 0.10 duplicate effects per task and all silent failures, for 0.21
extra reads. That cost is small enough that blind retry has no defensible case for
non-idempotent tools.
