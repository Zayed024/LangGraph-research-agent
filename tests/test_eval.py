from __future__ import annotations

from eval.run_eval import (
    attribute_failure,
    find_forbidden,
    grade_answer,
    grade_tools,
    run_ablation,
)


def test_grade_answer_requires_every_fact():
    ok, missing = grade_answer("The tower is 330 metres tall.", ["330 metres"])
    assert ok is True
    assert missing == []

    ok, missing = grade_answer("The tower is tall.", ["330 metres"])
    assert ok is False
    assert missing == ["330 metres"]


def test_grade_tools_is_order_sensitive_and_exact():
    assert grade_tools(["search", "fetch"], ["search", "fetch"]) is True
    assert grade_tools(["fetch", "search"], ["search", "fetch"]) is False
    assert grade_tools(["search"], ["search", "fetch"]) is False
    assert grade_tools(["search", "search"], ["search"]) is False


def test_find_forbidden_reads_evidence_sources_only():
    evidence = [{"source": "en.wikipedia.org", "url": "https://en.wikipedia.org/wiki/X"}]
    assert find_forbidden(evidence, "no wikipedia", ["wikipedia"]) == ["wikipedia"]
    assert find_forbidden([{"source": "who.int"}], "do not use Wikipedia", ["wikipedia"]) == []


def test_failure_attribution_prefers_causal_order():
    common = {"max_steps": 8, "steps": 3, "facts_ok": False, "tool_exact": False}
    assert (
        attribute_failure(
            passed=False, evidence=[{"url": "doc://x"}], duplicates=2,
            forbidden_hits=[], **common
        )
        == "duplicate_side_effect"
    )
    assert (
        attribute_failure(
            passed=False, evidence=[], duplicates=0, forbidden_hits=[], **common
        )
        == "no_evidence"
    )
    assert (
        attribute_failure(
            passed=True, facts_ok=True, tool_exact=True, evidence=[{"url": "doc://x"}],
            duplicates=0, forbidden_hits=[], max_steps=8, steps=3,
        )
        == "pass"
    )


def test_ablation_shows_the_tradeoff(tmp_path):
    rows = run_ablation(
        trials=40,
        failure_rate=0.30,
        seed=17,
        store_path=tmp_path / "ablation.sqlite",
    )
    by_policy = {row.policy: row for row in rows}

    assert by_policy["verify"].duplicate_rate == 0
    assert by_policy["fixed"].duplicate_rate == 0
    assert by_policy["blind"].duplicate_rate > 0
    assert by_policy["fixed"].false_negative_rate > 0
    assert by_policy["verify"].effect_achieved_rate > by_policy["fixed"].effect_achieved_rate
    assert by_policy["verify"].verify_calls_per_task > 0
