from __future__ import annotations

import argparse
import json
import sqlite3
import time
import uuid
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from agent.config import Settings, load_settings
from agent.llm import PlannerDecision, PlannerView, make_planner, offline_synthesize
from agent.memory import (
    extract_constraints,
    forbidden_sources,
    make_memory_node,
    merge_constraints,
    publish_forbidden,
)
from agent.policy import run_publish
from agent.state import AgentState
from agent.tools.fetch import fetch
from agent.tools.flaky_api import EffectStore, FlakyClient
from agent.tools.search import search


def open_checkpointer(path: str | Path) -> tuple[SqliteSaver, sqlite3.Connection]:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver, conn


def _last_result(state: dict) -> str:
    calls = state.get("tool_calls", [])
    if calls:
        last = calls[-1]
        return f"{last.get('tool')} ok={last.get('ok')} error={last.get('error')}"
    failures = state.get("failures", [])
    if failures:
        return str(failures[-1].get("kind"))
    return ""


def _view(state: dict, settings: Settings) -> PlannerView:
    return PlannerView(
        question=state.get("question", ""),
        constraints=state.get("constraints", []),
        evidence=state.get("evidence", []),
        tool_calls=state.get("tool_calls", []),
        last_result=_last_result(state),
        publish_done=bool(state.get("publish_done")),
        steps_left=max(0, settings.max_steps - state.get("steps", 0)),
    )


def build_graph(
    settings: Settings | None = None,
    *,
    checkpointer=None,
    planner=None,
    store: EffectStore | None = None,
    synthesizer=None,
    client: FlakyClient | None = None,
):
    settings = settings or load_settings()
    store = store or EffectStore(settings.effects_db_path)
    planner = planner or make_planner(settings)
    synthesizer = synthesizer or getattr(planner, "synthesize", offline_synthesize)
    client = client or FlakyClient(store, failure_rate=settings.flaky_rate, seed=settings.flaky_seed)
    memory_node = make_memory_node(settings)

    def intake_node(state: dict, config: RunnableConfig) -> dict:
        found = extract_constraints(state.get("messages", []))
        return {"constraints": merge_constraints(state.get("constraints", []), found)}

    def planner_node(state: dict, config: RunnableConfig) -> dict:
        steps = state.get("steps", 0)
        if steps >= settings.max_steps:
            decision = PlannerDecision(action="synthesize", rationale="step budget exhausted")
        else:
            decision = planner.decide(_view(state, settings))
        return {
            "pending_action": decision.model_dump(),
            "steps": steps + 1,
            "messages": [
                AIMessage(
                    content=f"plan: {decision.action} ({decision.rationale})",
                    name="planner",
                )
            ],
        }

    def search_node(state: dict, config: RunnableConfig) -> dict:
        action = state.get("pending_action") or {}
        query = action.get("query") or state.get("question", "")
        blocked = forbidden_sources(state.get("constraints", []))
        started = time.perf_counter()
        hits = search(query, k=3, forbidden=blocked)
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        existing = {item.get("url") for item in state.get("evidence", [])}
        new_evidence = [hit.to_evidence("search") for hit in hits if hit.url not in existing]
        record = {
            "tool": "search",
            "args": {"query": query, "blocked": blocked},
            "ok": bool(hits),
            "attempts": 1,
            "verify_calls": 0,
            "latency_ms": latency_ms,
            "error": None if hits else "no hits",
        }
        failures = []
        if not hits:
            failures.append(
                {"kind": "empty_search", "tool": "search", "detail": query, "recovered": False}
            )
        titles = ", ".join(hit.title for hit in hits) or "none"
        return {
            "tool_calls": [record],
            "evidence": new_evidence,
            "failures": failures,
            "messages": [
                AIMessage(content=f"search({query!r}) -> {len(hits)} hits: {titles}", name="search")
            ],
        }

    def fetch_node(state: dict, config: RunnableConfig) -> dict:
        action = state.get("pending_action") or {}
        url = action.get("url") or next(
            (item.get("url", "") for item in state.get("evidence", []) if item.get("url")), ""
        )
        started = time.perf_counter()
        doc = fetch(url, allow_network=settings.allow_network) if url else None
        latency_ms = round((time.perf_counter() - started) * 1000.0, 3)

        ok = bool(doc and doc.ok)
        record = {
            "tool": "fetch",
            "args": {"url": url},
            "ok": ok,
            "attempts": 1,
            "verify_calls": 0,
            "latency_ms": latency_ms,
            "error": None if ok else (doc.error if doc else "no url"),
        }
        failures = []
        evidence = []
        if doc and doc.ok:
            existing = {item.get("url") for item in state.get("evidence", [])}
            if doc.url not in existing:
                evidence.append(doc.to_evidence())
        else:
            failures.append(
                {
                    "kind": "fetch_failed",
                    "tool": "fetch",
                    "detail": record["error"] or "unknown",
                    "recovered": False,
                }
            )
        return {
            "tool_calls": [record],
            "evidence": evidence,
            "failures": failures,
            "messages": [
                AIMessage(content=f"fetch({url!r}) -> ok={ok} error={record['error']}", name="fetch")
            ],
        }

    def approval_node(state: dict, config: RunnableConfig) -> dict:
        configurable = config.get("configurable", {}) if config else {}
        auto = not settings.require_approval or bool(
            configurable.get("auto_approve", settings.auto_approve)
        )
        action = state.get("pending_action") or {}
        if auto:
            return {"approved": True}
        decision = interrupt(
            {
                "kind": "publish_approval",
                "action": action,
                "evidence": [item.get("title") for item in state.get("evidence", [])],
                "service": "flaky-publish-api",
            }
        )
        approved = str(decision).strip().lower() in {"approve", "approved", "yes", "y"}
        return {"approved": approved}

    def publish_node(state: dict, config: RunnableConfig) -> dict:
        seq = state.get("publish_attempts", 0)
        task_key = state.get("task_id") or "task"
        semantic_key = f"{task_key}:publish:{seq}"
        evidence = state.get("evidence", [])
        payload = {
            "title": state.get("question", "")[:120],
            "sources": [item.get("source") for item in evidence],
            "body": " ".join(str(item.get("text", "")) for item in evidence)[:1200],
        }

        policy = state.get("retry_policy") or settings.retry_policy
        result = run_publish(
            policy,
            client,
            semantic_key=semantic_key,
            payload=payload,
            thread_id=state.get("task_id", ""),
        )
        duplicates = max(0, store.count_semantic(semantic_key) - 1)

        record = {
            "tool": "publish",
            "args": {"semantic_key": semantic_key, "sources": payload["sources"]},
            "ok": result.ok,
            "attempts": result.attempts,
            "verify_calls": result.verify_calls,
            "latency_ms": result.latency_ms,
            "error": result.last_error,
        }
        failures = []
        if result.last_error and result.ok:
            failures.append(
                {
                    "kind": result.last_error,
                    "tool": "publish",
                    "detail": f"recovered by {policy} policy",
                    "recovered": True,
                }
            )
        if not result.ok:
            failures.append(
                {
                    "kind": "publish_abstained",
                    "tool": "publish",
                    "detail": result.last_error or "unknown",
                    "recovered": False,
                }
            )
        if duplicates:
            failures.append(
                {
                    "kind": "duplicate_effect",
                    "tool": "publish",
                    "detail": f"{duplicates} duplicate row(s) for {semantic_key}",
                    "recovered": False,
                }
            )

        return {
            "tool_calls": [record],
            "failures": failures,
            "publish_done": True,
            "publish_attempts": seq + 1,
            "duplicate_effects": state.get("duplicate_effects", 0) + duplicates,
            "messages": [
                AIMessage(
                    content=(
                        f"publish -> ok={result.ok} attempts={result.attempts} "
                        f"verify_calls={result.verify_calls} duplicates={duplicates}"
                    ),
                    name="publish",
                )
            ],
        }

    def decline_node(state: dict, config: RunnableConfig) -> dict:
        return {
            "final_answer": "Publishing was declined by the operator. No side effect was sent.",
            "publish_done": True,
        }

    def synthesize_node(state: dict, config: RunnableConfig) -> dict:
        answer = synthesizer(_view(state, settings))
        return {
            "final_answer": answer,
            "messages": [AIMessage(content="final answer synthesized", name="synthesizer")],
        }

    builder = StateGraph(AgentState)
    builder.add_node("intake", intake_node)
    builder.add_node("planner", planner_node)
    builder.add_node("search", search_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("approval", approval_node)
    builder.add_node("publish", publish_node)
    builder.add_node("decline", decline_node)
    builder.add_node("memory", memory_node)
    builder.add_node("synthesize", synthesize_node)

    builder.add_edge(START, "intake")
    builder.add_edge("intake", "planner")
    builder.add_conditional_edges(
        "planner",
        _planner_route,
        {
            "search": "search",
            "fetch": "fetch",
            "publish": "approval",
            "synthesize": "synthesize",
        },
    )
    builder.add_edge("search", "memory")
    builder.add_edge("fetch", "memory")
    builder.add_edge("publish", "memory")
    builder.add_edge("memory", "planner")
    builder.add_conditional_edges(
        "approval",
        lambda state: "publish" if state.get("approved") else "decline",
        {"publish": "publish", "decline": "decline"},
    )
    builder.add_edge("decline", END)
    builder.add_edge("synthesize", END)

    return builder.compile(checkpointer=checkpointer)


def _planner_route(state: dict) -> str:
    action = (state.get("pending_action") or {}).get("action", "synthesize")
    if publish_forbidden(state.get("constraints", [])) and action == "publish":
        return "synthesize"
    if action in {"search", "fetch", "publish", "synthesize"}:
        return action
    return "synthesize"


def _print_interrupt(payload) -> None:
    value = getattr(payload, "value", payload)
    print("\n[HITL] publish approval requested:")
    print(json.dumps(value, indent=2, default=str)[:1400])


def _ask_approval(auto: bool) -> str:
    if auto:
        return "approve"
    try:
        raw = input("Approve publish? [y/N] ").strip().lower()
    except EOFError:
        return "reject"
    return "approve" if raw in {"y", "yes", "approve"} else "reject"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the research agent once.")
    parser.add_argument("question", nargs="?", help="the question to research")
    parser.add_argument("--thread", default=None, help="thread id for resuming a session")
    parser.add_argument("--offline", action="store_true", help="force the deterministic local planner")
    parser.add_argument("-y", "--yes", action="store_true", help="auto-approve the publish gate")
    parser.add_argument("--policy", choices=["blind", "fixed", "verify"], default=None)
    args = parser.parse_args(argv)

    settings = load_settings()
    if args.offline:
        settings = settings.with_offline(True)
    if args.policy:
        from dataclasses import replace

        settings = replace(settings, retry_policy=args.policy)

    question = args.question or input("Question: ").strip()
    thread_id = args.thread or f"cli-{uuid.uuid4().hex[:8]}"
    task_id = thread_id

    saver, conn = open_checkpointer(settings.db_path)
    store = EffectStore(settings.effects_db_path)
    graph = build_graph(settings, checkpointer=saver, store=store)

    config = {"configurable": {"thread_id": thread_id, "auto_approve": args.yes}}
    state = {
        "question": question,
        "task_id": task_id,
        "messages": [HumanMessage(content=question)],
        "constraints": [],
        "evidence": [],
        "tool_calls": [],
        "failures": [],
        "steps": 0,
        "publish_attempts": 0,
        "duplicate_effects": 0,
        "retry_policy": settings.retry_policy,
    }

    result = graph.invoke(state, config)
    for _ in range(5):
        if "__interrupt__" not in result:
            break
        for pending in result["__interrupt__"]:
            _print_interrupt(pending)
        decision = _ask_approval(args.yes)
        result = graph.invoke(Command(resume=decision), config)

    print("\n" + (result.get("final_answer") or "(no final answer)"))
    print("\ntrace:")
    for call in result.get("tool_calls", []):
        print(
            f"  {call.get('tool'):8s} ok={call.get('ok')} attempts={call.get('attempts')} "
            f"verify_calls={call.get('verify_calls')} error={call.get('error')}"
        )
    print(f"thread_id: {thread_id}")
    print(f"policy: {settings.retry_policy}  compactions: {result.get('compactions', 0)}")

    conn.close()
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
