from __future__ import annotations

import pytest

from agent.config import load_settings


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENT_OFFLINE", "1")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("AGENT_DB_PATH", str(tmp_path / "checkpoints.sqlite"))
    monkeypatch.setenv("AGENT_EFFECTS_DB_PATH", str(tmp_path / "effects.sqlite"))
    monkeypatch.setenv("AGENT_TOKEN_BUDGET", "260")
    monkeypatch.setenv("AGENT_MAX_STEPS", "6")
    monkeypatch.setenv("AGENT_FLAKY_RATE", "0.30")
    monkeypatch.setenv("AGENT_FLAKY_SEED", "7")
    monkeypatch.setenv("AGENT_RETRY_POLICY", "verify")
    return load_settings()
