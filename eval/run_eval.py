from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from langchain_core.messages import HumanMessage, get_buffer_string

from agent.config import Settings, load_settings
from agent.graph import build_graph, open_checkpointer
from agent.memory import estimate_tokens
from agent.policy import POLICIES, run_publish
from agent.tools.flaky_api import EffectStore, FlakyClient

EVAL_DIR = Path(__file__).resolve().parent
REPO_ROOT = EVAL_DIR.parent
DEFAULT_TASKS = EVAL_DIR / "tasks.jsonl"
DEFAULT_OUT = EVAL_DIR / "results.md"


@dataclass
class TaskResult:
    task_id: str
    question: str
    passed: bool
    facts_ok: bool
    tool_exact: bool
    actual_tools: list[str]
    expected_tools: list[str]
    missing_facts: list[str]
    forbidden_hits: list[str]
    failure_mode: str
    latency_ms: float
    tokens: int
    duplicates: int
    side_effect_expected: bool
    answer: str = ""
    error: str | None = None


@dataclass
class AblationRow:
    policy: str
    effect_achieved_rate: float
    reported_success_rate: float
    false_negative_rate: float
    duplicate_rate: float
    attempts_per_task: float
    verify_calls_per_task: float
    latency_ms: float


def load_tasks(path: Path) -> list[dict]:
    tasks = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    return tasks


def normalise(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


def grade_answer(answer: str, facts: list[str]) -> tuple[bool, list[str]]:
    haystack = normalise(answer)
    missing = [fact for fact in facts if normalise(fact) not in haystack]
    return not missing, missing


def grade_tools(actual: list[str], expected: list[str]) -> bool:
    return actual == expected


def find_forbidden(evidence: list[dict], answer: str, forbidden: list[str]) -> list[str]:
    haystack = " ".join(
        f"{item.get('source', '')} {item.get('url', '')}" for item in evidence
    ).lower()
    return [term for term in forbidden if term.lower() in haystack]


def attribute_failure(
    *,
    passed: bool,
    facts_ok: bool,
    tool_exact: bool,
    evidence: list[dict],
    duplicates: int,
    forbidden_hits: list[str],
    max_steps: int,
    steps: int,
) -> str:
    if passed and tool_exact:
        return "pass"
    if forbidden_hits:
        return "constraint_violation"
    if not facts_ok:
        if not evidence:
            return "no_evidence"
        if steps >= max_steps:
            return "step_budget_exhausted"
        if duplicates:
            return "duplicate_side_effect"
        if not tool_exact:
            return "tool_selection_error"
        return "evidence_gap"
    return "extra_or_missing_tool"


def run_task(
    task: dict,
    settings: Settings,
    *,
    run_id: str,
    task_index: int,
    checkpointer,
    store: EffectStore,
) -> TaskResult:
    task_settings = settings
    if not settings.llm_available:
        task_settings = settings.with_offline(True)

    client = FlakyClient(
        store,
        failure_rate=settings.flaky_rate,
        seed=settings.flaky_seed + task_index,
    )
    graph = build_graph(task_settings, checkpointer=checkpointer, store=store, client=client)
    thread_id = f"{run_id}-{task['id']}"
    config = {"configurable": {"thread_id": thread_id, "auto_approve": True}}
    state = {
        "question": task["question"],
        "task_id": task["id"],
        "messages": [HumanMessage(content=task["question"])],
        "constraints": [],
        "evidence": [],
        "tool_calls": [],
        "failures": [],
        "steps": 0,
        "publish_attempts": 0,
        "duplicate_effects": 0,
        "retry_policy": settings.retry_policy,
    }

    started = time.perf_counter()
    error: str | None = None
    try:
        result = graph.invoke(state, config)
    except Exception as exc:  # noqa: BLE001 - recorded as a task-level failure
        error = f"{type(exc).__name__}: {exc}"
        result = {}
    latency_ms = round((time.perf_counter() - started) * 1000.0, 2)

    answer = str(result.get("final_answer") or "")
    evidence = result.get("evidence", [])
    calls = result.get("tool_calls", [])
    actual_tools = [str(call.get("tool")) for call in calls]
    facts_ok, missing = grade_answer(answer, task.get("expected_facts", []))
    forbidden_hits = find_forbidden(evidence, answer, task.get("forbidden_sources", []))
    passed = facts_ok and not forbidden_hits and error is None
    tool_exact = grade_tools(actual_tools, task.get("expected_tools", []))
    messages = result.get("messages", [])
    tokens = estimate_tokens(get_buffer_string(messages)) if messages else 0
    duplicates = int(result.get("duplicate_effects", 0))
    steps = int(result.get("steps", 0))

    mode = attribute_failure(
        passed=passed,
        facts_ok=facts_ok,
        tool_exact=tool_exact,
        evidence=evidence,
        duplicates=duplicates,
        forbidden_hits=forbidden_hits,
        max_steps=settings.max_steps,
        steps=steps,
    )
    if error is not None:
        mode = "exception"

    return TaskResult(
        task_id=task["id"],
        question=task["question"],
        passed=passed,
        facts_ok=facts_ok,
        tool_exact=tool_exact,
        actual_tools=actual_tools,
        expected_tools=task.get("expected_tools", []),
        missing_facts=missing,
        forbidden_hits=forbidden_hits,
        failure_mode=mode,
        latency_ms=latency_ms,
        tokens=tokens,
        duplicates=duplicates,
        side_effect_expected=bool(task.get("side_effect")),
        answer=answer[:600],
        error=error,
    )


def run_ablation(
    *,
    trials: int,
    failure_rate: float,
    seed: int,
    store_path: Path,
) -> list[AblationRow]:
    store = EffectStore(store_path)
    rows: list[AblationRow] = []
    try:
        for policy in POLICIES:
            achieved = 0
            reported = 0
            false_negatives = 0
            duplicates = 0
            attempts = 0
            verify_calls = 0
            latencies: list[float] = []

            for index in range(trials):
                client = FlakyClient(store, failure_rate=failure_rate, seed=seed + index)
                semantic_key = f"abl-{policy}-{index}"
                result = run_publish(
                    policy,
                    client,
                    semantic_key=semantic_key,
                    payload={"trial": index},
                    max_attempts=4,
                )
                effect_count = store.count_semantic(semantic_key)
                landed = effect_count >= 1
                achieved += int(landed)
                reported += int(result.ok)
                false_negatives += int(landed and not result.ok)
                duplicates += max(0, effect_count - 1)
                attempts += result.attempts
                verify_calls += result.verify_calls
                latencies.append(result.latency_ms)

            rows.append(
                AblationRow(
                    policy=policy,
                    effect_achieved_rate=achieved / trials,
                    reported_success_rate=reported / trials,
                    false_negative_rate=false_negatives / trials,
                    duplicate_rate=duplicates / trials,
                    attempts_per_task=attempts / trials,
                    verify_calls_per_task=verify_calls / trials,
                    latency_ms=mean(latencies),
                )
            )
    finally:
        store.close()
    return rows


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:  # noqa: BLE001
        return "uncommitted"


def _fmt_pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def render_results(
    *,
    tasks: list[dict],
    results: list[TaskResult],
    ablation: list[AblationRow],
    settings: Settings,
    trials: int,
    run_id: str,
) -> str:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    provider = (
        f"{settings.model} via {settings.base_url or 'default OpenAI endpoint'}"
        if settings.llm_available
        else "local deterministic provider (HeuristicPlanner; no API calls)"
    )
    n = len(results)
    pass_rate = sum(r.passed for r in results) / n if n else 0.0
    tool_rate = sum(r.tool_exact for r in results) / n if n else 0.0
    joint_rate = sum(r.passed and r.tool_exact for r in results) / n if n else 0.0
    mean_latency = mean([r.latency_ms for r in results]) if results else 0.0
    mean_tokens = mean([r.tokens for r in results]) if results else 0.0
    total_cost = (
        sum(r.tokens for r in results)
        * (settings.price_in_per_mtok + settings.price_out_per_mtok)
        / 2
        / 1_000_000
    )

    lines: list[str] = []
    lines.append("# Evaluation results")
    lines.append("")
    lines.append(f"Generated by `python eval/run_eval.py` on {now}. Run id `{run_id}`.")
    lines.append("")
    lines.append(f"- Provider: {provider}")
    lines.append(f"- Tasks: n={n} from `eval/tasks.jsonl` (starter set; add your own rows)")
    lines.append(f"- Retry policy for task runs: `{settings.retry_policy}`")
    lines.append(f"- Failure injection: {settings.flaky_rate:.0%}, seed base {settings.flaky_seed}")
    lines.append(f"- Git: `{_git_sha()}`")
    lines.append("")
    lines.append("## Task-level summary")
    lines.append("")
    lines.append("| Metric | Value |")
    lines.append("|---|---|")
    lines.append(f"| pass@1 (answer facts + constraints) | {_fmt_pct(pass_rate)} |")
    lines.append(f"| Tool-call accuracy (exact sequence) | {_fmt_pct(tool_rate)} |")
    lines.append(f"| Joint pass (both) | {_fmt_pct(joint_rate)} |")
    lines.append(f"| Mean latency per task | {mean_latency:.0f} ms |")
    lines.append(f"| Mean tokens per task | {mean_tokens:.0f} (estimated) |")
    lines.append(f"| Estimated model cost per task | ${total_cost / n:.6f} |" if n else "| Estimated model cost | n/a |")
    lines.append("")
    lines.append("## Per-task breakdown")
    lines.append("")
    lines.append(
        "| Task | pass@1 | tools exact | actual tools | expected tools | failure mode | duplicates | latency (ms) | tokens |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for result in results:
        lines.append(
            f"| {result.task_id} | {'yes' if result.passed else 'no'} | "
            f"{'yes' if result.tool_exact else 'no'} | "
            f"`{', '.join(result.actual_tools) or '-'}` | "
            f"`{', '.join(result.expected_tools) or '-'}` | "
            f"{result.failure_mode} | {result.duplicates} | "
            f"{result.latency_ms:.0f} | {result.tokens} |"
        )
    lines.append("")
    misses = [r for r in results if r.failure_mode != "pass"]
    if misses:
        lines.append("### Miss detail")
        lines.append("")
        for result in misses:
            detail = []
            if result.missing_facts:
                detail.append(f"missing facts: {', '.join(result.missing_facts)}")
            if result.forbidden_hits:
                detail.append(f"forbidden sources: {', '.join(result.forbidden_hits)}")
            if result.error:
                detail.append(f"error: {result.error}")
            lines.append(f"- **{result.task_id}** ({result.failure_mode}): {'; '.join(detail) or 'tool path only'}")
        lines.append("")

    lines.append("## Ablation: retry policy against the flaky publish tool")
    lines.append("")
    lines.append(
        f"Each policy ran {trials} independent one-action publish tasks against the same seeded "
        f"failure model ({settings.flaky_rate:.0%} failure rate; equal thirds rate-limit, "
        "pre-effect timeout, post-effect timeout). A duplicate is a second ledger row for one "
        "semantic key. A task counts as successful when the ledger holds the effect and the agent "
        "reports success."
    )
    lines.append("")
    lines.append(
        "| Policy | Effect landed | Task success (reported) | False negatives | Duplicate effects | Attempts/task | Verify calls/task | Mean latency (ms) |"
    )
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in ablation:
        lines.append(
            f"| `{row.policy}` | {_fmt_pct(row.effect_achieved_rate)} | "
            f"{_fmt_pct(row.reported_success_rate)} | {_fmt_pct(row.false_negative_rate)} | "
            f"{row.duplicate_rate:.3f}/task | {row.attempts_per_task:.2f} | "
            f"{row.verify_calls_per_task:.2f} | {row.latency_ms:.1f} |"
        )
    lines.append("")

    by_policy = {row.policy: row for row in ablation}
    if "blind" in by_policy and "verify" in by_policy:
        blind = by_policy["blind"]
        verify = by_policy["verify"]
        reduction = (
            (blind.duplicate_rate - verify.duplicate_rate) / blind.duplicate_rate * 100
            if blind.duplicate_rate
            else 0.0
        )
        extra = verify.verify_calls_per_task
        lines.append(
            f"**Headline:** verify-before-retry reduced duplicate side effects by "
            f"{reduction:.1f}% relative to blind retry "
            f"({blind.duplicate_rate:.3f} -> {verify.duplicate_rate:.3f} per task), "
            f"at a cost of {extra:.2f} extra state reads per task."
        )
        if "fixed" in by_policy:
            fixed = by_policy["fixed"]
            lines.append("")
            lines.append(
                f"Fixed rules avoided duplicates ({fixed.duplicate_rate:.3f}/task) but left "
                f"{_fmt_pct(fixed.false_negative_rate)} of trials where the effect landed while the "
                "agent reported failure. That is the trade the verify policy removes."
            )
        lines.append("")

    mode_counts: dict[str, int] = {}
    for result in results:
        mode_counts[result.failure_mode] = mode_counts.get(result.failure_mode, 0) + 1
    lines.append("## Failure mode counts")
    lines.append("")
    lines.append("| Mode | Tasks |")
    lines.append("|---|---|")
    for mode, count in sorted(mode_counts.items(), key=lambda pair: (-pair[1], pair[0])):
        lines.append(f"| {mode} | {count} |")
    lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append(
        "- Tokens are estimated as characters/4 unless a provider reports usage; cost uses "
        "`AGENT_PRICE_IN`/`AGENT_PRICE_OUT` and is zero for the local provider."
    )
    lines.append(
        "- Latency here measures graph execution, not network latency to a real model. "
        "It is meaningful as a comparison between policies, not as an absolute SLA."
    )
    lines.append(
        "- `pass@1` requires every expected fact and no forbidden source in the retrieved evidence; "
        "tool-call accuracy requires the exact tool sequence."
    )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the agent evaluation and write results.md")
    parser.add_argument("--tasks", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=0, help="run only the first N tasks")
    parser.add_argument("--trials", type=int, default=200, help="publish attempts per ablation policy")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--keep-artifacts", action="store_true")
    args = parser.parse_args(argv)

    settings = load_settings()
    if not settings.llm_available:
        print("[eval] no API key: using the deterministic local planner")
    else:
        print(f"[eval] provider: {settings.model} at {settings.base_url or 'default endpoint'}")

    tasks = load_tasks(args.tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    if not tasks:
        raise SystemExit("no tasks found")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:4]
    artifact_dir = EVAL_DIR / "artifacts" / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)

    checkpointer, conn = open_checkpointer(artifact_dir / "checkpoints.sqlite")
    store = EffectStore(artifact_dir / "effects.sqlite")

    results: list[TaskResult] = []
    try:
        for index, task in enumerate(tasks):
            print(f"[eval] {task['id']}: {task['question'][:70]}")
            result = run_task(
                task,
                settings,
                run_id=run_id,
                task_index=index,
                checkpointer=checkpointer,
                store=store,
            )
            print(
                f"       pass={result.passed} tools_exact={result.tool_exact} "
                f"mode={result.failure_mode} latency={result.latency_ms:.0f}ms"
            )
            results.append(result)
    finally:
        conn.close()
        store.close()

    ablation = run_ablation(
        trials=args.trials,
        failure_rate=settings.flaky_rate,
        seed=args.seed,
        store_path=artifact_dir / "ablation.sqlite",
    )

    report = render_results(
        tasks=tasks,
        results=results,
        ablation=ablation,
        settings=settings,
        trials=args.trials,
        run_id=run_id,
    )
    args.out.write_text(report, encoding="utf-8")
    print(f"\n[eval] wrote {args.out}")

    if not args.keep_artifacts:
        shutil.rmtree(artifact_dir, ignore_errors=True)

    return 0 if all(result.passed for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
