from __future__ import annotations

import operator
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages

Action = Literal["search", "fetch", "publish", "synthesize"]


class PlanStep(TypedDict, total=False):
    action: Action
    query: str
    url: str
    rationale: str


class ToolCallRecord(TypedDict, total=False):
    tool: str
    args: dict[str, Any]
    ok: bool
    attempts: int
    verify_calls: int
    latency_ms: float
    error: str | None


class EvidenceItem(TypedDict, total=False):
    doc_id: str
    title: str
    url: str
    source: str
    text: str
    retrieved_by: str


class FailureRecord(TypedDict, total=False):
    kind: str
    tool: str
    detail: str
    recovered: bool


class AgentState(TypedDict, total=False):
    """State persisted by the checkpointer between turns.

    ``messages`` and the append-only lists use reducers so tool nodes running on
    different turns never overwrite each other. Everything else is a plain
    last-write-wins field.
    """

    question: str
    task_id: str
    messages: Annotated[list[AnyMessage], add_messages]
    pending_action: PlanStep | None
    tool_calls: Annotated[list[ToolCallRecord], operator.add]
    evidence: Annotated[list[EvidenceItem], operator.add]
    failures: Annotated[list[FailureRecord], operator.add]
    constraints: list[str]
    summary: str
    steps: int
    compactions: int
    tokens_used: int
    approved: bool
    publish_done: bool
    publish_attempts: int
    duplicate_effects: int
    final_answer: str | None
    retry_policy: str
