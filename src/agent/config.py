from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is declared
    load_dotenv = None

PACKAGE_DIR = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_DIR / "data"


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    model: str = "openai/gpt-4o-mini"
    base_url: str | None = None
    api_key: str | None = None
    temperature: float = 0.0
    max_steps: int = 8
    token_budget: int = 900
    keep_last_messages: int = 4
    require_approval: bool = True
    auto_approve: bool = False
    retry_policy: str = "verify"
    flaky_rate: float = 0.30
    flaky_seed: int = 7
    allow_network: bool = False
    offline: bool = False
    db_path: Path = Path(".agent/checkpoints.sqlite")
    effects_db_path: Path = Path(".agent/effects.sqlite")
    price_in_per_mtok: float = 0.0
    price_out_per_mtok: float = 0.0

    @property
    def llm_available(self) -> bool:
        return not self.offline and bool(self.api_key)

    def with_offline(self, offline: bool = True) -> Settings:
        return replace(self, offline=offline)


def load_settings() -> Settings:
    if load_dotenv is not None:
        load_dotenv(override=False)

    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("AGENT_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("AGENT_API_KEY")
    offline = _bool("AGENT_OFFLINE", False)
    if not api_key:
        offline = True

    return Settings(
        model=os.getenv("AGENT_MODEL", "openai/gpt-4o-mini"),
        base_url=base_url,
        api_key=api_key,
        temperature=_float("AGENT_TEMPERATURE", 0.0),
        max_steps=_int("AGENT_MAX_STEPS", 8),
        token_budget=_int("AGENT_TOKEN_BUDGET", 900),
        keep_last_messages=_int("AGENT_KEEP_LAST_MESSAGES", 4),
        require_approval=_bool("AGENT_REQUIRE_APPROVAL", True),
        auto_approve=_bool("AGENT_AUTO_APPROVE", False),
        retry_policy=os.getenv("AGENT_RETRY_POLICY", "verify"),
        flaky_rate=_float("AGENT_FLAKY_RATE", 0.30),
        flaky_seed=_int("AGENT_FLAKY_SEED", 7),
        allow_network=_bool("AGENT_ALLOW_NETWORK", False),
        offline=offline,
        db_path=Path(os.getenv("AGENT_DB_PATH", ".agent/checkpoints.sqlite")),
        effects_db_path=Path(os.getenv("AGENT_EFFECTS_DB_PATH", ".agent/effects.sqlite")),
        price_in_per_mtok=_float("AGENT_PRICE_IN", 0.0),
        price_out_per_mtok=_float("AGENT_PRICE_OUT", 0.0),
    )
