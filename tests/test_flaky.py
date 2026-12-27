from __future__ import annotations

import pytest

from agent.policy import run_publish
from agent.tools.flaky_api import EffectStore, FailureKind, FlakyClient, FlakyError


def _client(tmp_path, script) -> tuple[FlakyClient, EffectStore]:
    store = EffectStore(tmp_path / "effects.sqlite")
    client = FlakyClient(
        store,
        script=script,
        base_latency_ms=0,
        timeout_latency_ms=0,
        rate_limit_latency_ms=0,
    )
    return client, store


def test_timeout_after_effect_leaves_the_effect_behind(tmp_path):
    client, store = _client(tmp_path, [FailureKind.TIMEOUT_AFTER_EFFECT])

    with pytest.raises(FlakyError) as excinfo:
        client.publish("key-1", "semantic-1", {"body": "hello"})

    assert excinfo.value.kind is FailureKind.TIMEOUT_AFTER_EFFECT
    assert excinfo.value.effect_applied is True
    assert store.count_semantic("semantic-1") == 1
    assert store.exists("key-1") is True


def test_timeout_before_effect_leaves_no_effect(tmp_path):
    client, store = _client(tmp_path, [FailureKind.TIMEOUT_BEFORE_EFFECT])

    with pytest.raises(FlakyError):
        client.publish("key-1", "semantic-1", {"body": "hello"})

    assert store.count_semantic("semantic-1") == 0


def test_verify_recovers_without_duplicating(tmp_path):
    client, store = _client(tmp_path, [FailureKind.TIMEOUT_AFTER_EFFECT])

    result = run_publish(
        "verify",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        sleep=lambda _: None,
    )

    assert result.ok is True
    assert result.verified is True
    assert result.verify_calls == 1
    assert result.duplicates == 0
    assert store.count_semantic("semantic-1") == 1


def test_verify_retries_after_a_pre_effect_timeout(tmp_path):
    client, store = _client(
        tmp_path,
        [FailureKind.TIMEOUT_BEFORE_EFFECT, "ok"],
    )

    result = run_publish(
        "verify",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        sleep=lambda _: None,
    )

    assert result.ok is True
    assert result.attempts == 2
    assert result.duplicates == 0
    assert store.count_semantic("semantic-1") == 1


def test_blind_retry_duplicates_the_side_effect(tmp_path):
    client, store = _client(
        tmp_path,
        [FailureKind.TIMEOUT_AFTER_EFFECT, "ok"],
    )

    result = run_publish(
        "blind",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        sleep=lambda _: None,
    )

    assert result.ok is True
    assert result.duplicates == 1
    assert store.count_semantic("semantic-1") == 2


def test_fixed_rules_never_retry_timeouts(tmp_path):
    client, store = _client(tmp_path, [FailureKind.TIMEOUT_AFTER_EFFECT])

    result = run_publish(
        "fixed",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        sleep=lambda _: None,
    )

    assert result.ok is False
    assert result.last_error == FailureKind.TIMEOUT_AFTER_EFFECT.value
    assert store.count_semantic("semantic-1") == 1
    assert result.duplicates == 0


def test_fixed_rules_retry_rate_limits(tmp_path):
    client, store = _client(tmp_path, [FailureKind.RATE_LIMIT, "ok"])

    result = run_publish(
        "fixed",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        sleep=lambda _: None,
    )

    assert result.ok is True
    assert result.attempts == 2
    assert store.count_semantic("semantic-1") == 1


def test_verify_abstains_after_max_attempts(tmp_path):
    client, store = _client(
        tmp_path,
        [FailureKind.TIMEOUT_BEFORE_EFFECT] * 4,
    )

    result = run_publish(
        "verify",
        client,
        semantic_key="semantic-1",
        payload={"body": "hello"},
        max_attempts=4,
        sleep=lambda _: None,
    )

    assert result.ok is False
    assert store.count_semantic("semantic-1") == 0
