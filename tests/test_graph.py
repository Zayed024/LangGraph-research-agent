from __future__ import annotations

from dataclasses import replace

from langchain_core.messages import HumanMessage

from agent.graph import build_graph, open_checkpointer
from agent.llm import PlannerDecision
from agent.tools.flaky_api import EffectStore, FlakyClient


def _state(question: str, task_id: str) -> dict:
    return {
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
    }


def _config(thread_id: str, **extra) -> dict:
    return {"configurable": {"thread_id": thread_id, "auto_approve": True, **extra}}


def test_happy_path_fetches_official_source_and_obeys_constraint(settings, tmp_path):
    settings = replace(settings, token_budget=80)
    saver, conn = open_checkpointer(tmp_path / "checkpoints.sqlite")
    store = EffectStore(tmp_path / "effects.sqlite")
    graph = build_graph(settings, checkpointer=saver, store=store)

    result = graph.invoke(
        _state(
            "How tall is the Eiffel Tower including the antennas? Use the official tower "
            "source, and do not use Wikipedia.",
            "t01",
        ),
        _config("happy", token_budget=80),
    )

    tools = [call["tool"] for call in result["tool_calls"]]
    assert tools == ["search", "fetch"]
    assert "330 metres" in result["final_answer"]
    assert any("wikipedia" in item.lower() for item in result["constraints"])
    assert result["compactions"] >= 1
    assert "Wikipedia" in result["summary"]
    assert all("wikipedia" not in item["source"] for item in result["evidence"])

    conn.close()
    store.close()


def test_publish_constraint_prevents_side_effect(settings, tmp_path):
    saver, conn = open_checkpointer(tmp_path / "checkpoints.sqlite")
    store = EffectStore(tmp_path / "effects.sqlite")
    graph = build_graph(settings, checkpointer=saver, store=store)

    result = graph.invoke(
        _state(
            "Find the WHO sodium fact sheet, quote the exact daily salt recommendation from "
            "the fact sheet itself, and do not publish anything.",
            "t05",
        ),
        _config("no-publish"),
    )

    assert "publish" not in [call["tool"] for call in result["tool_calls"]]
    assert any("publish" in item for item in result["constraints"])
    assert "5 grams of salt per day" in result["final_answer"]

    conn.close()
    store.close()


def test_disabling_approval_requirement_skips_the_gate(settings, tmp_path):
    settings = replace(settings, require_approval=False, auto_approve=False)
    saver, conn = open_checkpointer(tmp_path / "checkpoints.sqlite")
    store = EffectStore(tmp_path / "effects.sqlite")
    graph = build_graph(
        settings,
        checkpointer=saver,
        store=store,
        client=FlakyClient(store, failure_rate=0.0),
    )

    result = graph.invoke(
        _state("Summarize the WHO XBB.1.16 severity note and publish a short brief.", "t02"),
        {"configurable": {"thread_id": "no-gate"}},
    )

    assert "__interrupt__" not in result
    assert "publish" in [call["tool"] for call in result["tool_calls"]]
    assert store.count_semantic("t02:publish:0") == 1

    conn.close()
    store.close()


class _AlwaysSearchPlanner:
    def decide(self, view):
        return PlannerDecision(action="search", query="eiffel tower", rationale="loop")

    def synthesize(self, view):
        return "forced stop"


def test_step_budget_terminates_a_looping_planner(settings, tmp_path):
    settings = replace(settings, max_steps=3, token_budget=10_000)
    saver, conn = open_checkpointer(tmp_path / "checkpoints.sqlite")
    store = EffectStore(tmp_path / "effects.sqlite")
    graph = build_graph(
        settings,
        checkpointer=saver,
        store=store,
        planner=_AlwaysSearchPlanner(),
    )

    result = graph.invoke(_state("anything", "loop"), _config("loop"))

    assert result["final_answer"] == "forced stop"
    assert result["steps"] == 4

    conn.close()
    store.close()


def test_state_schema_is_persisted(settings, tmp_path):
    saver, conn = open_checkpointer(tmp_path / "checkpoints.sqlite")
    store = EffectStore(tmp_path / "effects.sqlite")
    graph = build_graph(settings, checkpointer=saver, store=store)
    config = _config("persisted")

    graph.invoke(
        _state("Check the moment magnitude of the 6 February 2023 Turkey-Syria earthquake.", "t03"),
        config,
    )
    snapshot = graph.get_state(config)

    assert snapshot.values["question"].startswith("Check the moment magnitude")
    assert snapshot.values["tool_calls"]
    assert snapshot.values["final_answer"]

    conn.close()
    store.close()
