"""Bittensor Synapse protocol definitions for BrierNet two-phase Commit-Reveal rounds.

Inherits from `bittensor.Synapse` when the Bittensor SDK is installed, and falls back to
Pydantic `BaseModel` cleanly so unit tests, backtests, and lightweight nodes run anywhere.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

try:
    import bittensor as bt  # type: ignore

    _BaseSynapse = bt.Synapse
    BITTENSOR_AVAILABLE = True
except Exception:  # pragma: no cover - optional runtime dependency

    class _BaseSynapse(BaseModel):  # type: ignore[no-redef]
        dendrite: Any = None

    BITTENSOR_AVAILABLE = False


class CalibrationTask(BaseModel):
    """Canonical prediction-market or perp-regime calibration task."""

    task_id: str
    source: str  # "polymarket" | "hyperliquid_funding" | "hyperliquid_vol"
    asset_or_slug: str
    question: str
    task_type: str = "binary"  # "binary" | "quantile"
    market_prob: float = Field(ge=0.0, le=1.0, default=0.5)
    volume_24h_usd: float = Field(ge=0.0, default=0.0)
    mark_price: float = 0.0
    funding_rate_hourly: float = 0.0
    baseline_quantiles: list[float] = Field(default_factory=list)
    commit_deadline: int = 0
    reveal_deadline: int = 0
    resolve_time: int = 0
    drand_round: int = 0


class CalibrationCommitSynapse(_BaseSynapse):
    """Phase 1 (Commit): Validator broadcasts tasks; miner returns SHA-256 commitments only."""

    epoch: int = 0
    tasks: list[dict] = Field(default_factory=list)
    commit_deadline: int = 0
    drand_round: int = 0

    # Miner response: task_id -> "0x..." SHA-256 commitment
    commitments: dict[str, str] = Field(default_factory=dict)
    miner_version: str = ""

    def deserialize(self) -> dict[str, str]:
        return self.commitments


class CalibrationRevealSynapse(_BaseSynapse):
    """Phase 2 (Reveal): After commit_deadline, miner reveals payloads + salts for verification."""

    epoch: int = 0
    task_ids: list[str] = Field(default_factory=list)
    reveal_deadline: int = 0
    drand_round: int = 0

    # Miner response: task_id -> {"payload": {...}, "salt": "..."}
    reveals: dict[str, dict] = Field(default_factory=dict)

    def deserialize(self) -> dict[str, dict]:
        return self.reveals
