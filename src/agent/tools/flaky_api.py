from __future__ import annotations

import json
import random
import sqlite3
import threading
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class FailureKind(str, Enum):
    RATE_LIMIT = "rate_limit"
    TIMEOUT_BEFORE_EFFECT = "timeout_before_effect"
    TIMEOUT_AFTER_EFFECT = "timeout_after_effect"


class FlakyError(RuntimeError):
    def __init__(
        self,
        kind: FailureKind,
        message: str,
        *,
        retryable: bool,
        effect_applied: bool,
        retry_after_ms: int = 0,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.effect_applied = effect_applied
        self.retry_after_ms = retry_after_ms


@dataclass(frozen=True)
class PublishResult:
    applied: bool
    idempotency_key: str
    semantic_key: str
    latency_ms: float


class EffectStore:
    """SQLite-backed side-effect ledger.

    ``semantic_key`` identifies the real-world action ("publish brief for task
    t02"); ``idem_key`` identifies one delivery attempt. Duplicate effects are
    rows that share a semantic key.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS effects (
                idem_key     TEXT PRIMARY KEY,
                semantic_key TEXT NOT NULL,
                thread_id    TEXT,
                payload      TEXT,
                created_at   TEXT NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_effects_semantic ON effects(semantic_key)")
        self._conn.commit()

    def apply(self, idem_key: str, semantic_key: str, thread_id: str, payload: dict[str, Any]) -> bool:
        """Insert the effect once. Returns True only when this call inserted it."""
        with self._lock:
            cursor = self._conn.execute(
                "INSERT OR IGNORE INTO effects (idem_key, semantic_key, thread_id, payload, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    idem_key,
                    semantic_key,
                    thread_id,
                    json.dumps(payload, sort_keys=True),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            self._conn.commit()
            return cursor.rowcount > 0

    def exists(self, idem_key: str) -> bool:
        with self._lock:
            row = self._conn.execute("SELECT 1 FROM effects WHERE idem_key = ? LIMIT 1", (idem_key,)).fetchone()
            return row is not None

    def count_semantic(self, semantic_key: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM effects WHERE semantic_key = ?", (semantic_key,)
            ).fetchone()
            return int(row[0]) if row else 0

    def keys_for(self, semantic_key: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT idem_key FROM effects WHERE semantic_key = ? ORDER BY created_at", (semantic_key,)
            ).fetchall()
            return [str(row[0]) for row in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class FlakyClient:
    """A publish endpoint that fails ~30% of the time.

    Failure mix (equal thirds of the configured rate):
      * HTTP 429 rate limit, before the effect
      * timeout, before the effect
      * timeout, after the effect committed (the interesting one)

    ``script`` forces a deterministic sequence of outcomes for tests. Entries
    are ``FailureKind`` or the string ``"ok"``.
    """

    def __init__(
        self,
        store: EffectStore,
        *,
        failure_rate: float = 0.30,
        seed: int = 7,
        script: Iterable[FailureKind | str] | None = None,
        base_latency_ms: float = 4.0,
        timeout_latency_ms: float = 30.0,
        rate_limit_latency_ms: float = 15.0,
    ) -> None:
        self.store = store
        self.failure_rate = failure_rate
        self._rng = random.Random(seed)
        self._script: list[str] | None = (
            [item.value if isinstance(item, FailureKind) else str(item) for item in script]
            if script is not None
            else None
        )
        self.base_latency_ms = base_latency_ms
        self.timeout_latency_ms = timeout_latency_ms
        self.rate_limit_latency_ms = rate_limit_latency_ms
        self.calls = 0

    def _next_kind(self) -> str:
        if self._script is not None:
            return self._script.pop(0) if self._script else "ok"
        roll = self._rng.random()
        third = self.failure_rate / 3.0
        if roll < third:
            return FailureKind.RATE_LIMIT.value
        if roll < 2 * third:
            return FailureKind.TIMEOUT_BEFORE_EFFECT.value
        if roll < self.failure_rate:
            return FailureKind.TIMEOUT_AFTER_EFFECT.value
        return "ok"

    def publish(
        self,
        idempotency_key: str,
        semantic_key: str,
        payload: dict[str, Any],
        thread_id: str = "",
    ) -> PublishResult:
        self.calls += 1
        started = time.perf_counter()
        time.sleep(self.base_latency_ms / 1000.0)
        kind = self._next_kind()

        if kind == FailureKind.RATE_LIMIT.value:
            time.sleep(self.rate_limit_latency_ms / 1000.0)
            raise FlakyError(
                FailureKind.RATE_LIMIT,
                "429 Too Many Requests",
                retryable=True,
                effect_applied=False,
                retry_after_ms=40,
            )

        if kind == FailureKind.TIMEOUT_BEFORE_EFFECT.value:
            time.sleep(self.timeout_latency_ms / 1000.0)
            raise FlakyError(
                FailureKind.TIMEOUT_BEFORE_EFFECT,
                "read timeout after 30s (request likely not applied)",
                retryable=True,
                effect_applied=False,
            )

        applied = self.store.apply(idempotency_key, semantic_key, thread_id, payload)

        if kind == FailureKind.TIMEOUT_AFTER_EFFECT.value:
            time.sleep(self.timeout_latency_ms / 1000.0)
            raise FlakyError(
                FailureKind.TIMEOUT_AFTER_EFFECT,
                "read timeout after 30s (request may have been applied)",
                retryable=True,
                effect_applied=True,
            )

        return PublishResult(
            applied=applied,
            idempotency_key=idempotency_key,
            semantic_key=semantic_key,
            latency_ms=round((time.perf_counter() - started) * 1000.0, 3),
        )
