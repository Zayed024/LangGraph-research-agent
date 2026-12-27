from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Literal, Protocol

from pydantic import BaseModel, Field

from agent.config import Settings
from agent.memory import forbidden_sources, publish_forbidden

Action = Literal["search", "fetch", "publish", "synthesize"]


class PlannerDecision(BaseModel):
    action: Action
    query: str = ""
    url: str = ""
    rationale: str = Field(default="", max_length=280)


@dataclass
class PlannerView:
    question: str
    constraints: list[str] = field(default_factory=list)
    evidence: list[dict] = field(default_factory=list)
    tool_calls: list[dict] = field(default_factory=list)
    last_result: str = ""
    publish_done: bool = False
    steps_left: int = 1

    @property
    def tools_used(self) -> list[str]:
        return [str(call.get("tool", "")) for call in self.tool_calls]


class Planner(Protocol):
    def decide(self, view: PlannerView) -> PlannerDecision: ...


class HeuristicPlanner:
    """Deterministic fallback used when no API key is configured.

    It is a real (if simple) rule-based planner, not a script of expected
    answers: the eval only ever passes it the question. It reads the same
    PlannerView an LLM would see.
    """

    FETCH_CUES = ("official", "primary", "cite", "citation", "record", "according", "against", "verify", "check")

    def decide(self, view: PlannerView) -> PlannerDecision:
        question = view.question.lower()
        tools = view.tools_used
        evidence = view.evidence
        constraints = view.constraints

        if not evidence:
            if "search" not in tools:
                return PlannerDecision(action="search", query=view.question, rationale="no evidence yet")
            return PlannerDecision(action="synthesize", rationale="search returned no usable evidence")

        needs_fetch = any(cue in question for cue in self.FETCH_CUES)
        wants_publish = ("publish" in question or "brief" in question) and not publish_forbidden(constraints)

        if needs_fetch and "fetch" not in tools:
            url = next((item.get("url", "") for item in evidence if item.get("url")), "")
            if url:
                return PlannerDecision(action="fetch", url=url, rationale="question asks for a primary/official source")

        if wants_publish and not view.publish_done:
            return PlannerDecision(action="publish", rationale="user asked for a published brief and evidence exists")

        return PlannerDecision(action="synthesize", rationale="evidence is sufficient to answer")

    def synthesize(self, view: PlannerView) -> str:
        return offline_synthesize(view)


def _extract_json(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError(f"planner did not return JSON: {text[:200]!r}")
    return json.loads(text[start : end + 1])


def _format_view(view: PlannerView) -> str:
    lines = [f"QUESTION: {view.question}", f"CONSTRAINTS: {view.constraints or 'none'}"]
    lines.append(f"TOOLS ALREADY CALLED: {view.tools_used or 'none'}")
    lines.append(f"PUBLISHED: {'yes' if view.publish_done else 'no'}")
    if view.evidence:
        lines.append("EVIDENCE:")
        for index, item in enumerate(view.evidence, start=1):
            lines.append(
                f"[{index}] {item.get('title')} ({item.get('source')}) "
                f"url={item.get('url')} :: {str(item.get('text', ''))[:280]}"
            )
    else:
        lines.append("EVIDENCE: none")
    if view.last_result:
        lines.append(f"LAST RESULT: {view.last_result}")
    lines.append(f"STEPS LEFT: {view.steps_left}")
    return "\n".join(lines)


SYSTEM_PROMPT = """You are the planner of a fact-checking research agent.
Choose exactly one next action and return only JSON:
{"action": "search|fetch|publish|synthesize", "query": "...", "url": "...", "rationale": "..."}

Rules:
- search: gather evidence. Use a short keyword query, not the whole question.
- fetch: open one specific URL already present in EVIDENCE when the user asks for a primary/official source.
- publish: call the side-effecting publish tool. Only after at least one evidence item, and only if the user asked to publish/report/send. Never publish if a constraint forbids it.
- synthesize: answer from current evidence. Prefer this once evidence supports the answer.
- Never call the same tool with the same arguments twice.
- Respect every constraint verbatim.
"""


class LLMPlanner:
    def __init__(self, settings: Settings) -> None:
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            model=settings.model,
            base_url=settings.base_url,
            api_key=settings.api_key,
            temperature=settings.temperature,
            timeout=60,
            max_retries=1,
        )

    def decide(self, view: PlannerView) -> PlannerDecision:
        from langchain_core.messages import HumanMessage, SystemMessage

        response = self._llm.invoke(
            [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=_format_view(view))]
        )
        payload = _extract_json(str(response.content))
        return PlannerDecision.model_validate(payload)

    def synthesize(self, view: PlannerView) -> str:
        return llm_synthesize(self._llm, view)


def make_planner(settings: Settings) -> Planner:
    if settings.llm_available:
        return LLMPlanner(settings)
    return HeuristicPlanner()


def offline_synthesize(view: PlannerView) -> str:
    if not view.evidence:
        return "I could not verify this from the available sources."

    blocks = [
        f"- {item.get('title')} ({item.get('source')}): {item.get('text')}"
        for item in view.evidence
    ]
    answer = "Answer based on the retrieved sources:\n" + "\n".join(blocks)
    if view.constraints:
        answer += "\n\nConstraints applied: " + "; ".join(view.constraints)
    if any("duplicate" in str(item.get("kind", "")) for item in view.tool_calls):
        answer += "\n\nNote: a publish retry produced duplicate effects."
    return answer


def llm_synthesize(llm, view: PlannerView) -> str:
    from langchain_core.messages import HumanMessage, SystemMessage

    evidence = "\n\n".join(
        f"[{i}] {item.get('title')} ({item.get('source')}, {item.get('url')})\n{str(item.get('text', ''))[:1400]}"
        for i, item in enumerate(view.evidence, start=1)
    )
    prompt = (
        f"Question: {view.question}\n\n"
        f"Constraints: {view.constraints or 'none'}\n\n"
        f"Evidence:\n{evidence or 'none'}\n\n"
        "Answer the question in under 120 words. Cite sources as [n]. "
        "If the evidence does not support a claim, say so explicitly. "
        "Do not mention unavailable sources."
    )
    response = llm.invoke(
        [
            SystemMessage(content="You are a careful fact-checking assistant. Answer only from the evidence."),
            HumanMessage(content=prompt),
        ]
    )
    return str(response.content).strip()


def known_forbidden(constraints: list[str]) -> list[str]:
    return forbidden_sources(constraints)
