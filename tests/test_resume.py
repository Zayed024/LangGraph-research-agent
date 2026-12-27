from __future__ import annotations

from dataclasses import replace

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from agent.graph import build_graph, open_checkpointer
from agent.tools.flaky_api import EffectStore

PUBLISH_QUESTION = "What did WHO say about the severity of XBB.1.16, and publish a three-line brief."


def _state(question: str) -> dict:
    return {
        "question": question,
        "task_id": "t02",
        "messages": [HumanMessage(content=question)],
        "constraints": [],
        "evidence": [],
        "tool_calls": [],
        "failures": [],
        "steps": 0,
        "publish_attempts": 0,
        "duplicate_effects": 0,
    }


def test_interrupt_survives_process_restart_and_resumes_once(settings, tmp_path):
    settings = replace(settings, require_approval=True, auto_approve=False)
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    effects_path = tmp_path / "effects.sqlite"
    config = {"configurable": {"thread_id": "resume-thread", "auto_approve": False}}

    # --- first "process": run until the human-in-the-loop interrupt -----------
    saver1, conn1 = open_checkpointer(checkpoint_path)
    store1 = EffectStore(effects_path)
    graph1 = build_graph(settings, checkpointer=saver1, store=store1)

    first = graph1.invoke(_state(PUBLISH_QUESTION), config)

    assert "__interrupt__" in first
    assert [call["tool"] for call in first["tool_calls"]] == ["search"]
    assert store1.count_semantic("t02:publish:0") == 0

    conn1.close()
    store1.close()

    # --- second "process": new saver, new store, same thread ------------------
    saver2, conn2 = open_checkpointer(checkpoint_path)
    store2 = EffectStore(effects_path)
    graph2 = build_graph(settings, checkpointer=saver2, store=store2)

    final = graph2.invoke(Command(resume="approve"), config)

    tools = [call["tool"] for call in final["tool_calls"]]
    assert tools == ["search", "publish"]
    assert final["publish_done"] is True
    assert final["duplicate_effects"] == 0
    assert store2.count_semantic("t02:publish:0") == 1
    assert final["final_answer"]
    assert "XBB.1.16" in final["final_answer"]

    conn2.close()
    store2.close()


def test_rejecting_the_interrupt_leaves_no_side_effect(settings, tmp_path):
    settings = replace(settings, require_approval=True, auto_approve=False)
    checkpoint_path = tmp_path / "checkpoints.sqlite"
    effects_path = tmp_path / "effects.sqlite"
    config = {"configurable": {"thread_id": "reject-thread", "auto_approve": False}}

    saver, conn = open_checkpointer(checkpoint_path)
    store = EffectStore(effects_path)
    graph = build_graph(settings, checkpointer=saver, store=store)

    first = graph.invoke(_state(PUBLISH_QUESTION), config)
    assert "__interrupt__" in first

    final = graph.invoke(Command(resume="reject"), config)

    assert "declined" in final["final_answer"].lower()
    assert "publish" not in [call["tool"] for call in final["tool_calls"]]
    assert store.count_semantic("t02:publish:0") == 0

    conn.close()
    store.close()
