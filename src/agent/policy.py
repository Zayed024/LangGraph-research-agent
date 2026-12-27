from __future__ import annotations

import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from agent.tools.flaky_api import FailureKind, FlakyClient, FlakyError

PolicyName = Literal["blind", "fixed", "verify"]
POLICIES: tuple[str, ...] = ("blind", "fixed", "verify")


@dataclass
class PolicyResult:
    ok: bool
    attempts: int
    verify_calls: int
    duplicates: int
    last_error: str | None
    latency_ms: float
    idempotency_key: str
    verified: bool = False


def _duplicates(client: FlakyClient, semantic_key: str) -> int:
    return max(0, client.store.count_semantic(semantic_key) - 1)


def run_publish(
    policy: PolicyName | str,
    client: FlakyClient,
    *,
    semantic_key: str,
    payload: dict[str, Any],
    thread_id: str = "",
    max_attempts: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> PolicyResult:
    """Execute one publish under a retry policy.

    blind  - retry every error with a fresh request id. No verification.
    fixed  - stable request id, retry only 429, never retry timeouts.
    verify - classify -> read the effect ledger -> retry only if absent.
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy: {policy!r}")

    started = time.perf_counter()
    attempts = 0
    verify_calls = 0
    last_error: str | None = None
    ok = False
    verified = False
    stable_key = semantic_key

    for _ in range(max_attempts):
        if policy == "blind":
            key = f"{semantic_key}:{uuid.uuid4().hex[:8]}"
        else:
            key = stable_key

        attempts += 1
        try:
            client.publish(key, semantic_key, payload, thread_id=thread_id)
            ok = True
            break
        except FlakyError as exc:
            last_error = exc.kind.value

            if policy == "blind":
                continue

            if policy == "fixed":
                if exc.kind is FailureKind.RATE_LIMIT:
                    sleep(max(exc.retry_after_ms, 1) / 1000.0)
                    continue
                break

            # verify policy
            if exc.kind is FailureKind.RATE_LIMIT:
                sleep(max(exc.retry_after_ms, 1) / 1000.0)
                continue

            verify_calls += 1
            if client.store.exists(key):
                ok = True
                verified = True
                break
            # The ledger says the effect is absent, so replaying the same
            # idempotency key is safe.
            continue

    if not ok and policy == "verify":
        verify_calls += 1
        if client.store.exists(stable_key):
            ok = True
            verified = True

    latency_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return PolicyResult(
        ok=ok,
        attempts=attempts,
        verify_calls=verify_calls,
        duplicates=_duplicates(client, semantic_key),
        last_error=last_error,
        latency_ms=latency_ms,
        idempotency_key=stable_key,
        verified=verified,
    )
