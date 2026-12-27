from __future__ import annotations

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    RemoveMessage,
    get_buffer_string,
)

from agent.memory import (
    compact_messages,
    extract_constraints,
    forbidden_sources,
    merge_constraints,
    publish_forbidden,
)
from agent.tools.search import search


def _long_conversation() -> list:
    messages = [
        HumanMessage(
            content=(
                "Do not use Wikipedia. Find the official WHO statement on XBB.1.16 severity "
                "and check whether it causes more severe disease."
            ),
            id="m0",
        )
    ]
    for index in range(1, 16):
        messages.append(
            AIMessage(
                content=(
                    f"step {index}: searched the corpus and reviewed evidence about variant "
                    "severity, growth advantage, and surveillance recommendations. "
                    "No decision yet; continuing the investigation."
                ),
                id=f"m{index}",
            )
        )
    messages.extend(
        [
            AIMessage(content="recent turn one: narrowing the query", id="m16"),
            AIMessage(content="recent turn two: opening the WHO page", id="m17"),
            AIMessage(content="recent turn three: drafting", id="m18"),
            AIMessage(content="recent turn four: checking facts", id="m19"),
        ]
    )
    return messages


def test_constraint_survives_compaction_but_not_a_rolling_window():
    messages = _long_conversation()

    result = compact_messages(messages, token_budget=200, keep_last=4, step=2)

    assert result.compacted is True
    assert result.tokens_before > result.tokens_after
    assert any("wikipedia" in item.lower() for item in result.constraints)
    assert result.summary_message is not None
    assert "Wikipedia" in str(result.summary_message.content)
    assert "PINNED CONSTRAINTS" in str(result.summary_message.content)

    naive_window = get_buffer_string(messages[-4:])
    assert "Wikipedia" not in naive_window


def test_compaction_emits_remove_messages_for_old_turns():
    result = compact_messages(_long_conversation(), token_budget=200, keep_last=4, step=1)

    assert result.removals
    assert all(isinstance(item, RemoveMessage) for item in result.removals)
    assert {item.id for item in result.removals}.isdisjoint({"m16", "m17", "m18", "m19"})


def test_no_compaction_below_budget():
    messages = [HumanMessage(content="Do not use Wikipedia.", id="a")]
    result = compact_messages(messages, token_budget=10_000, keep_last=4)

    assert result.compacted is False
    assert result.removals == []
    assert result.summary_message is None


def test_constraint_extraction_and_forbidden_sources():
    messages = [
        HumanMessage(content="Do not use Wikipedia, and never cite reddit.com.", id="a"),
        HumanMessage(content="Do not publish anything until I approve.", id="b"),
    ]
    constraints = extract_constraints(messages)
    merged = merge_constraints([], constraints)

    assert any("wikipedia" in item.lower() for item in merged)
    assert any("reddit.com" in item.lower() for item in merged)
    assert publish_forbidden(merged) is True
    assert "wikipedia" in forbidden_sources(merged)
    assert "reddit.com" in forbidden_sources(merged)


def test_search_respects_forbidden_sources():
    unfiltered = search("Eiffel Tower height antennas", k=5)
    filtered = search("Eiffel Tower height antennas", k=5, forbidden=["wikipedia"])

    assert any("wikipedia" in hit.source for hit in unfiltered)
    assert filtered
    assert all("wikipedia" not in hit.source for hit in filtered)


def test_tool_logs_echoing_a_constraint_do_not_create_new_constraints():
    messages = [
        HumanMessage(content="Do not use Wikipedia. Summarize the WHO note.", id="u1"),
        AIMessage(
            content="search('Do not use Wikipedia.') -> 2 hits: Eiffel Tower: key figures",
            id="log1",
        ),
    ]

    assert extract_constraints(messages) == ["do not use Wikipedia"]


def test_known_constraints_survive_a_second_compaction():
    messages = [
        AIMessage(content=f"step {index}: reviewed evidence and kept working", id=f"s{index}")
        for index in range(12)
    ]

    result = compact_messages(
        messages,
        known_constraints=["do not use Wikipedia"],
        token_budget=120,
        keep_last=2,
        step=6,
    )

    assert result.compacted is True
    assert "Wikipedia" in str(result.summary_message.content)


def test_duplicate_constraints_are_deduplicated():
    merged = merge_constraints(
        ["do not use Wikipedia"],
        ["do not use Wikipedia", "do not use Reddit"],
    )
    assert merged == ["do not use Wikipedia", "do not use Reddit"]
