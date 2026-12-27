from __future__ import annotations

import re
from dataclasses import dataclass

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    get_buffer_string,
)
from langchain_core.runnables import RunnableConfig

from agent.config import Settings

SOURCE_WORDS = ("wikipedia", "reddit", "twitter", "facebook", "tiktok", "quora")
DOMAIN_RE = re.compile(r"[a-z0-9-]+(?:\.[a-z]{2,})+", re.IGNORECASE)
NEGATION_RE = re.compile(
    r"\b(?:do not|don't|never|avoid|must not)\s+(?:use|cite|consult|rely on|include)\s+"
    r"([^;,\n]{1,80}?)(?=\.(?:\s|$)|[;,\n]|$)",
    re.IGNORECASE,
)
ALT_NEGATION_RE = re.compile(r"\bnot\s+(Wikipedia|Reddit|Twitter|Facebook|TikTok|Quora)\b", re.IGNORECASE)
PUBLISH_NEGATION_RE = re.compile(r"\b(?:do not|don't|never|must not)\s+publish\b", re.IGNORECASE)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate: ~4 characters per token, minimum 1."""
    return max(1, len(text) // 4)


def extract_constraints(messages: list[BaseMessage]) -> list[str]:
    """Extract user-stated prohibitions.

    Only human messages are scanned. Planner and tool log messages echo the
    question, and scraping those turns a quoted constraint into a new, longer
    bogus constraint on the next pass.
    """
    constraints: list[str] = []
    for message in messages:
        if not isinstance(message, HumanMessage):
            continue
        text = str(message.content)
        for match in NEGATION_RE.finditer(text):
            clause = match.group(1).strip().rstrip(".!?").strip()
            if clause:
                constraints.append(f"do not use {clause}")
        for match in ALT_NEGATION_RE.finditer(text):
            constraints.append(f"do not use {match.group(1)}")
        if PUBLISH_NEGATION_RE.search(text):
            constraints.append("do not publish")
    return constraints


def merge_constraints(existing: list[str], new: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for item in [*existing, *new]:
        key = item.strip().lower()
        if key and key not in seen:
            seen.add(key)
            merged.append(item.strip())
    return merged


def forbidden_sources(constraints: list[str]) -> list[str]:
    """Turn 'do not use X' constraints into substrings searched against a hit."""
    blocked: set[str] = set()
    for constraint in constraints:
        lower = constraint.lower()
        if not lower.startswith(("do not", "don't", "never", "avoid", "must not")):
            continue
        for domain in DOMAIN_RE.findall(lower):
            blocked.add(domain)
        for source in SOURCE_WORDS:
            if source in lower:
                blocked.add(source)
    return sorted(blocked)


def publish_forbidden(constraints: list[str]) -> bool:
    return any("publish" in item.lower() and "not" in item.lower() for item in constraints)


def summarise_messages(messages: list[BaseMessage], prior_summary: str = "", max_chars: int = 900) -> str:
    """Extractive summary: one line per message, deduplicated.

    Deterministic on purpose. The test for constraint survival must not depend
    on a model's output. In an API run the graph can pass a model-backed
    summarizer instead; the pinned-constraint block is always prepended.
    """
    lines: list[str] = []
    seen: set[str] = set()
    if prior_summary:
        for line in prior_summary.splitlines():
            key = line.strip().lower()
            if key and key not in seen:
                seen.add(key)
                lines.append(line.strip())
    for message in messages:
        text = " ".join(str(message.content).split())
        if not text:
            continue
        sentence = re.split(r"(?<=[.!?])\s+", text)[0]
        line = f"- {message.type}: {sentence[:180]}"
        key = line.lower()
        if key not in seen:
            seen.add(key)
            lines.append(line)
    return "\n".join(lines)[-max_chars:]


@dataclass
class Compaction:
    compacted: bool
    removals: list[RemoveMessage]
    summary_message: SystemMessage | None
    summary: str
    tokens_before: int
    tokens_after: int
    constraints: list[str]


def compact_messages(
    messages: list[BaseMessage],
    *,
    prior_summary: str = "",
    known_constraints: list[str] | None = None,
    token_budget: int = 900,
    keep_last: int = 4,
    step: int = 0,
) -> Compaction:
    constraints = merge_constraints(known_constraints or [], extract_constraints(messages))
    buffer = get_buffer_string(messages)
    tokens_before = estimate_tokens(buffer)

    if tokens_before <= token_budget or len(messages) <= keep_last:
        return Compaction(
            compacted=False,
            removals=[],
            summary_message=None,
            summary=prior_summary,
            tokens_before=tokens_before,
            tokens_after=tokens_before,
            constraints=constraints,
        )

    old, recent = messages[:-keep_last], messages[-keep_last:]
    body = summarise_messages(old, prior_summary)

    pinned = "\n".join(f"- {item}" for item in merge_constraints([], constraints))
    if pinned:
        body = f"PINNED CONSTRAINTS (never drop):\n{pinned}\n\nCONVERSATION SUMMARY:\n{body}"
    else:
        body = f"CONVERSATION SUMMARY:\n{body}"

    summary_message = SystemMessage(content=body, id=f"summary-{step}")
    tokens_after = estimate_tokens(get_buffer_string([*recent, summary_message]))
    removals = [RemoveMessage(id=m.id) for m in old if getattr(m, "id", None)]

    return Compaction(
        compacted=True,
        removals=removals,
        summary_message=summary_message,
        summary=body,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        constraints=constraints,
    )


def make_memory_node(settings: Settings):
    def memory_node(state: dict, config: RunnableConfig) -> dict:
        configurable = config.get("configurable", {}) if config else {}
        token_budget = int(configurable.get("token_budget", settings.token_budget))
        keep_last = int(configurable.get("keep_last_messages", settings.keep_last_messages))
        messages = state.get("messages", [])
        result = compact_messages(
            messages,
            prior_summary=state.get("summary", ""),
            known_constraints=state.get("constraints", []),
            token_budget=token_budget,
            keep_last=keep_last,
            step=state.get("steps", 0),
        )
        merged = merge_constraints(state.get("constraints", []), result.constraints)
        update: dict = {
            "constraints": merged,
            "tokens_used": result.tokens_after,
        }
        if result.compacted:
            update["messages"] = [*result.removals, result.summary_message]
            update["summary"] = result.summary
            update["compactions"] = state.get("compactions", 0) + 1
        return update

    return memory_node
