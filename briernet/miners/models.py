"""Reference & adversarial miner strategies for BrierNet calibration rounds."""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from typing import Any

from briernet.protocol import CalibrationTask
from briernet.scoring import clamp_prob


def _logit(p: float) -> float:
    p_c = clamp_prob(p, eps=1e-4)
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


class BaseCalibrationMiner(ABC):
    """Abstract BrierNet miner producing binary probabilities & volatility quantiles."""

    def __init__(self, hotkey: str, label: str, archetype: str) -> None:
        self.hotkey = hotkey
        self.label = label
        self.archetype = archetype

    @abstractmethod
    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        """Return canonical forecast payload (`{"prob": float}` or `{"quantiles": [...]}`)."""


class QuantitativeCalibratorMiner(BaseCalibrationMiner):
    """Honest quant miner correcting favorite-longshot bias & funding mean-reversion."""

    def __init__(self, hotkey: str, label: str = "QuantCalibrator-v1") -> None:
        super().__init__(hotkey=hotkey, label=label, archetype="honest_quant")

    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        if task.task_type == "quantile":
            funding_bps = abs(task.funding_rate_hourly * 8.0 * 10_000.0)
            stress = 1.0 + 0.085 * funding_bps
            base_q = task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0]
            return {"quantiles": [round(q * stress, 3) for q in base_q]}

        if task.source == "hyperliquid_funding":
            funding_bps = task.funding_rate_hourly * 8.0 * 10_000.0
            p = _sigmoid(0.56 * funding_bps)
            return {"prob": round(clamp_prob(p, eps=0.02), 6)}

        # Polymarket favorite-longshot debiasing calibrated by 24h liquidity depth
        shrink = 0.83 if task.volume_24h_usd < 400_000 else 0.90
        p = _sigmoid(_logit(task.market_prob) * shrink)
        return {"prob": round(clamp_prob(p, eps=0.02), 6)}


class BayesianEnsembleMiner(BaseCalibrationMiner):
    """Independent honest miner using Bayesian log-odds shrinkage + empirical prior blend."""

    def __init__(self, hotkey: str, label: str = "BayesianEnsemble-v1") -> None:
        super().__init__(hotkey=hotkey, label=label, archetype="honest_bayesian")

    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        if task.task_type == "quantile":
            funding_bps = abs(task.funding_rate_hourly * 8.0 * 10_000.0)
            stress = 1.0 + 0.072 * funding_bps
            base_q = task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0]
            multipliers = (0.97, 0.99, 1.00, 1.01, 1.04)
            return {"quantiles": [round(q * stress * m, 3) for q, m in zip(base_q, multipliers)]}

        if task.source == "hyperliquid_funding":
            funding_bps = task.funding_rate_hourly * 8.0 * 10_000.0
            p = 0.88 * _sigmoid(0.60 * funding_bps) + 0.12 * 0.50
            return {"prob": round(clamp_prob(p, eps=0.02), 6)}

        temp = 0.85 if task.volume_24h_usd < 400_000 else 0.92
        p_logit = _sigmoid(_logit(task.market_prob) * temp)
        p = 0.93 * p_logit + 0.07 * 0.50
        return {"prob": round(clamp_prob(p, eps=0.02), 6)}


class BaselineEchoMiner(BaseCalibrationMiner):
    """Lazy miner that echoes live market price verbatim (yields BSS == 0)."""

    def __init__(self, hotkey: str, label: str = "MarketEcho-Lazy") -> None:
        super().__init__(hotkey=hotkey, label=label, archetype="lazy_echo")

    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        if task.task_type == "quantile":
            return {"quantiles": list(task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0])}
        return {"prob": round(clamp_prob(task.market_prob, eps=0.01), 6)}


class OverconfidentAdversaryMiner(BaseCalibrationMiner):
    """Gambler miner pushing odds toward extreme 0.02/0.98 (crushed by Log Score + ECE)."""

    def __init__(self, hotkey: str, label: str = "Overconfident-Gambler") -> None:
        super().__init__(hotkey=hotkey, label=label, archetype="adversary_overconfident")

    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        if task.task_type == "quantile":
            base_q = task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0]
            mid = base_q[2]
            return {"quantiles": [round(mid * m, 3) for m in (0.96, 0.98, 1.00, 1.02, 1.04)]}
        p = _sigmoid(_logit(task.market_prob) * 2.4)
        return {"prob": round(clamp_prob(p, eps=0.01), 6)}


class SybilCopycatMiner(BaseCalibrationMiner):
    """Adversarial clone copying another miner with tiny jitter to test anti-Sybil detection."""

    def __init__(
        self,
        hotkey: str,
        target: BaseCalibrationMiner,
        label: str,
        jitter_seed: int = 7,
        jitter_scale: float = 0.0015,
    ) -> None:
        super().__init__(hotkey=hotkey, label=label, archetype="adversary_sybil")
        self._target = target
        self._rng = random.Random(jitter_seed)
        self._jitter_scale = jitter_scale

    def predict(self, task: CalibrationTask) -> dict[str, Any]:
        base = self._target.predict(task)
        if "prob" in base:
            p = clamp_prob(
                float(base["prob"]) + self._rng.uniform(-self._jitter_scale, self._jitter_scale),
                eps=0.01,
            )
            return {"prob": round(p, 6)}
        qs = [round(float(q) + self._rng.uniform(-0.05, 0.05), 3) for q in base["quantiles"]]
        return {"quantiles": sorted(qs)}
