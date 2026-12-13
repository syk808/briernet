"""Strictly proper epoch-level scoring rules, calibration metrics, and task-aligned anti-Sybil penalties.

Incentive mechanism design for BrierNet (Bittensor Track 1 Subnet):
1. Binary events (Polymarket / Perp funding-flip):
   - Epoch-aggregated Brier Score & strictly proper Epoch Brier Skill Score:
       BSS_epoch = 1 - mean(BS_miner) / max(mean(BS_market), eps)
   - Clipped Log Score delta relative to live market baseline (bounded at epoch level)
   - Expected Calibration Error (ECE) over resolved forecasts
2. Continuous distribution events (Hyperliquid realized volatility / funding quantiles):
   - Epoch-aggregated Pinball-loss Quantile CRPS across (q10, q25, q50, q75, q90)
   - Explicit crossing penalty for non-monotonic quantile forecasts
3. Missing / Invalid Reveal Penalties:
   - Missing or malformed reveals incur explicit worst-case Brier/CRPS loss rather than
     being silently dropped, preventing selective-reveal cherry-picking.
4. Task-ID-Aligned Anti-Sybil Residual Correlation Penalty:
   - Aligns residuals by `task_id` intersection (covers BOTH binary and normalized quantile tasks),
     preventing missing-task misalignment bypasses.
   - Detects both exact clones and noisy clones (cosine >= 0.96 & mean L1 <= 0.015 across >= 4 tasks)
     and applies `1 / k^1.25` dampening combined with zero-floor power-law weight normalization
     (`w_i ~ s_i^p`, eliminating the softmax-floor Sybil exploit).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field

PROB_EPS: float = 1e-3
BASELINE_BS_FLOOR: float = 1e-4
QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)


def clamp_prob(p: float, eps: float = PROB_EPS) -> float:
    """Clamp a probability safely inside [eps, 1 - eps]."""
    if not isinstance(p, (int, float)) or isinstance(p, bool) or not math.isfinite(p):
        raise ValueError(f"Non-finite probability: {p!r}")
    return max(eps, min(1.0 - eps, float(p)))


def brier_score(prob: float, outcome: int) -> float:
    """Strictly proper Brier score in [0, 1] (lower is better)."""
    if outcome not in (0, 1):
        raise ValueError(f"Binary outcome must be 0 or 1, got {outcome}")
    p = clamp_prob(prob, eps=0.0)
    return (p - float(outcome)) ** 2


def log_score(prob: float, outcome: int, eps: float = PROB_EPS) -> float:
    """Clipped logarithmic proper scoring rule in [ln(eps), 0] (higher is better)."""
    if outcome not in (0, 1):
        raise ValueError(f"Binary outcome must be 0 or 1, got {outcome}")
    p = clamp_prob(prob, eps=eps)
    return math.log(p) if outcome == 1 else math.log(1.0 - p)


def brier_skill_score(prob: float, market_prob: float, outcome: int) -> float:
    """Single-forecast Brier Skill Score helper (use epoch aggregation in `score_epoch_miners`)."""
    bs_miner = brier_score(prob, outcome)
    bs_market = brier_score(market_prob, outcome)
    denom = max(bs_market, BASELINE_BS_FLOOR)
    return max(-1.0, min(1.0, 1.0 - (bs_miner / denom)))


def quantile_crps(
    quantiles: Sequence[float],
    realized_value: float,
    levels: Sequence[float] = QUANTILE_LEVELS,
) -> float:
    """Proper Continuous Ranked Probability Score (CRPS) via pinball loss quadrature."""
    if len(quantiles) != len(levels) or len(quantiles) == 0:
        raise ValueError(f"Expected {len(levels)} quantiles, got {len(quantiles)}")
    if not isinstance(realized_value, (int, float)) or isinstance(realized_value, bool) or not math.isfinite(realized_value):
        raise ValueError("realized_value must be finite")

    vals: list[float] = []
    for q in quantiles:
        if not isinstance(q, (int, float)) or isinstance(q, bool) or not math.isfinite(q):
            raise ValueError(f"Non-finite quantile value: {q!r}")
        vals.append(float(q))

    crossing_penalty = 0.0
    for i in range(1, len(vals)):
        if vals[i] < vals[i - 1]:
            crossing_penalty += abs(vals[i - 1] - vals[i])

    ordered = sorted(vals)
    total_pinball = 0.0
    for tau, q in zip(levels, ordered):
        err = float(realized_value) - q
        pinball = max(tau * err, (tau - 1.0) * err)
        total_pinball += 2.0 * pinball
    return (total_pinball / len(levels)) + crossing_penalty


def expected_calibration_error(
    predictions: Sequence[float],
    outcomes: Sequence[int],
    n_bins: int = 5,
) -> float:
    """Expected Calibration Error (ECE) in [0, 1] (lower is better; 5 bins reduces small-sample variance)."""
    if len(predictions) != len(outcomes):
        raise ValueError("predictions and outcomes length mismatch")
    n = len(predictions)
    if n == 0:
        return 0.0
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p_raw, y in zip(predictions, outcomes):
        p = clamp_prob(p_raw, eps=0.0)
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, y))

    ece = 0.0
    for bucket in bins:
        if not bucket:
            continue
        avg_conf = sum(p for p, _ in bucket) / len(bucket)
        avg_acc = sum(float(y) for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_conf - avg_acc)
    return ece


def residual_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Cosine similarity between two aligned forecast residual vectors."""
    if len(vec_a) != len(vec_b) or len(vec_a) == 0:
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a < 1e-9 or norm_b < 1e-9:
        # Both echoing market baseline (handled separately by low skill score, not Sybil)
        return 0.0
    return max(-1.0, min(1.0, dot / (norm_a * norm_b)))


def compute_sybil_penalties(
    residuals_by_hotkey: dict[str, dict[str, float]],
    similarity_threshold: float = 0.965,
    l1_threshold: float = 0.014,
    min_shared_tasks: int = 4,
) -> dict[str, float]:
    """Compute multiplicative anti-Sybil factors in (0, 1] per miner hotkey using task-ID alignment.

    Aligns each pair `(hk_i, hk_j)` on their intersecting `task_id` keys so dropping 1 different
    task per clone cannot evade detection. Detects exact AND jittered clones (`cosine >= 0.965`
    and `mean_L1 <= 0.014` on non-trivial residuals) across both binary and normalized quantile tasks.
    """
    hotkeys = list(residuals_by_hotkey.keys())
    penalties: dict[str, float] = {hk: 1.0 for hk in hotkeys}
    if len(hotkeys) <= 1:
        return penalties

    for i, hk_i in enumerate(hotkeys):
        map_i = residuals_by_hotkey[hk_i]
        if len(map_i) < min_shared_tasks:
            continue
        cluster_mates = 1
        for j, hk_j in enumerate(hotkeys):
            if i == j:
                continue
            map_j = residuals_by_hotkey[hk_j]
            shared = [tid for tid in map_i.keys() if tid in map_j]
            if len(shared) < min_shared_tasks:
                continue
            vec_i = [map_i[tid] for tid in shared]
            vec_j = [map_j[tid] for tid in shared]

            mag_i = sum(abs(x) for x in vec_i) / len(shared)
            mag_j = sum(abs(x) for x in vec_j) / len(shared)
            l1 = sum(abs(a - b) for a, b in zip(vec_i, vec_j)) / len(shared)

            # Near-baseline echo bots (exact or tiny-jitter) cluster together by L1 proximity
            if mag_i < 0.012 and mag_j < 0.012:
                if l1 <= l1_threshold:
                    cluster_mates += 1
                continue

            sim = residual_cosine_similarity(vec_i, vec_j)
            if sim >= similarity_threshold and l1 <= l1_threshold:
                cluster_mates += 1
        if cluster_mates > 1:
            penalties[hk_i] = 1.0 / (float(cluster_mates) ** 1.25)
    return penalties


@dataclass
class MinerEpochMetrics:
    hotkey: str
    tasks_scored: int = 0
    commit_valid_rate: float = 1.0
    avg_brier: float = 0.25
    avg_bss: float = 0.0
    avg_log_skill: float = 0.0
    avg_crps_skill: float = 0.0
    ece: float = 0.0
    sybil_multiplier: float = 1.0
    composite_score: float = 0.0
    weight: float = 0.0
    residuals: dict[str, float] = field(default_factory=dict)


def score_epoch_miners(
    binary_records: dict[str, list[tuple[str, float, float, int]]],
    quantile_records: dict[str, list[tuple[str, Sequence[float], Sequence[float], float]]] | None = None,
    commit_validity: dict[str, float] | None = None,
    missing_binary_counts: dict[str, int] | None = None,
    missing_quantile_counts: dict[str, int] | None = None,
    sharpness_exponent: float = 2.5,
) -> dict[str, MinerEpochMetrics]:
    """Compute strictly proper epoch-level rewards, task-aligned anti-Sybil penalties, and Yuma weights.

    Args:
        binary_records: hotkey -> list of `(task_id, miner_prob, market_prob, outcome_0_or_1)`
        quantile_records: hotkey -> list of `(task_id, miner_quantiles, baseline_quantiles, realized_val)`
        commit_validity: hotkey -> fraction of valid Commit-Reveal proofs in [0, 1]
        missing_binary_counts: hotkey -> number of missing/invalid binary reveals penalized at worst-case loss
        missing_quantile_counts: hotkey -> number of missing/invalid quantile reveals penalized at 2x baseline CRPS
        sharpness_exponent: zero-floor power-law exponent (p >= 1) eliminating softmax-floor Sybil exploit.
    """
    quantile_records = quantile_records or {}
    commit_validity = commit_validity or {}
    missing_binary_counts = missing_binary_counts or {}
    missing_quantile_counts = missing_quantile_counts or {}

    all_hotkeys = sorted(
        set(binary_records.keys())
        | set(quantile_records.keys())
        | set(commit_validity.keys())
    )
    if not all_hotkeys:
        return {}

    residuals_map: dict[str, dict[str, float]] = {}
    metrics: dict[str, MinerEpochMetrics] = {}

    for hk in all_hotkeys:
        b_recs = binary_records.get(hk, [])
        q_recs = quantile_records.get(hk, [])
        miss_b = max(0, int(missing_binary_counts.get(hk, 0)))
        miss_q = max(0, int(missing_quantile_counts.get(hk, 0)))
        cv = max(0.0, min(1.0, float(commit_validity.get(hk, 1.0))))

        res_dict: dict[str, float] = {}
        for tid, p, m, _ in b_recs:
            res_dict[tid] = clamp_prob(p) - clamp_prob(m)
        for tid, mq, bq, _ in q_recs:
            # Normalize median quantile residual by baseline median so it shares scale with binary residuals
            denom = max(abs(float(bq[2])), 1.0)
            res_dict[tid] = (float(mq[2]) - float(bq[2])) / denom
        residuals_map[hk] = res_dict

        total_b = len(b_recs) + miss_b
        if total_b > 0:
            # Missing/invalid binary reveals incur true worst-case Brier (1.0) & clipped Log Score
            # (ln(PROB_EPS) ~= -6.908), strictly dominating any possible revealed forecast and
            # eliminating selective-reveal cherry-picking even on losing 95%+ bets.
            worst_log = math.log(PROB_EPS)
            sum_bs_miner = sum(brier_score(p, y) for _, p, _, y in b_recs) + (1.0 * miss_b)
            sum_bs_mkt = sum(brier_score(m, y) for _, _, m, y in b_recs) + (0.25 * miss_b)
            avg_brier = sum_bs_miner / total_b
            avg_market_brier = sum_bs_mkt / total_b
            avg_bss = max(-1.0, min(1.0, 1.0 - avg_brier / max(avg_market_brier, BASELINE_BS_FLOOR)))

            sum_ls_miner = sum(log_score(p, y) for _, p, _, y in b_recs) + (worst_log * miss_b)
            sum_ls_mkt = sum(log_score(m, y) for _, _, m, y in b_recs) + (-0.693 * miss_b)
            avg_log = max(-1.0, min(1.0, ((sum_ls_miner - sum_ls_mkt) / total_b) / 0.25))
            ece = expected_calibration_error([p for _, p, _, _ in b_recs], [y for _, _, _, y in b_recs])
        else:
            avg_brier, avg_bss, avg_log, ece = 0.25, 0.0, 0.0, 0.0

        total_q = len(q_recs) + miss_q
        if total_q > 0:
            sum_cm = sum(quantile_crps(mq, rv) for _, mq, _, rv in q_recs)
            sum_cb = sum(quantile_crps(bq, rv) for _, _, bq, rv in q_recs)
            avg_base_unit = (sum_cb / len(q_recs)) if q_recs else 10.0
            sum_cm += 2.0 * avg_base_unit * miss_q
            sum_cb += avg_base_unit * miss_q
            avg_crps_skill = max(-1.0, min(1.0, 1.0 - sum_cm / max(sum_cb, 1e-4)))
        else:
            avg_crps_skill = 0.0

        metrics[hk] = MinerEpochMetrics(
            hotkey=hk,
            tasks_scored=len(b_recs) + len(q_recs),
            commit_valid_rate=cv,
            avg_brier=avg_brier,
            avg_bss=avg_bss,
            avg_log_skill=avg_log,
            avg_crps_skill=avg_crps_skill,
            ece=ece,
            residuals=res_dict,
        )

    sybil_mults = compute_sybil_penalties(residuals_map)

    # Strictly proper epoch-level reward: gates base_accuracy strictly on positive skill_blend
    # so zero-skill market-echo bots (exact or noisy) cannot farm baseline emission via Sybil clones.
    for hk, m in metrics.items():
        m.sybil_multiplier = sybil_mults.get(hk, 1.0)
        base_accuracy = max(0.0, 1.0 - 2.0 * m.avg_brier)
        skill_blend = 0.45 * m.avg_bss + 0.35 * m.avg_log_skill + 0.20 * m.avg_crps_skill
        if skill_blend <= 0.0:
            raw = 0.0
        else:
            skill_gate = min(1.0, skill_blend / 0.008)
            raw = 0.25 * base_accuracy * skill_gate + 0.75 * skill_blend - 0.06 * m.ece
        m.composite_score = max(0.0, raw) * m.commit_valid_rate * m.sybil_multiplier

    # Zero-floor power-law normalization into Yuma weights.
    # Never hands out uniform 1/N emission on settled epochs where all miners had <=0 skill
    # (prevents Sybil/echo rings from farming high-variance epochs).
    positive = {hk: m.composite_score for hk, m in metrics.items() if m.composite_score > 0.0}
    has_settled_tasks = any(
        (m.tasks_scored > 0)
        or (missing_binary_counts.get(hk, 0) > 0)
        or (missing_quantile_counts.get(hk, 0) > 0)
        for hk, m in metrics.items()
    )
    if not positive:
        if not has_settled_tasks:
            # Liveness-only round (0 settled tasks): weight strictly by Commit-Reveal integrity
            liveness = {
                hk: m.commit_valid_rate * m.sybil_multiplier
                for hk, m in metrics.items()
                if m.commit_valid_rate > 0.0
            }
            tot_live = sum(liveness.values())
            if tot_live > 0.0:
                for hk, val in liveness.items():
                    metrics[hk].weight = val / tot_live
        return metrics

    p_exp = max(1.0, float(sharpness_exponent))
    powered = {
        hk: ((m.composite_score ** p_exp) if m.composite_score > 0.0 else 0.0)
        for hk, m in metrics.items()
    }
    total_pow = sum(powered.values())
    for hk, m in metrics.items():
        m.weight = powered[hk] / total_pow if total_pow > 0.0 else 0.0

    return metrics


def weights_to_u16(weights: dict[str, float]) -> dict[str, int]:
    """Convert normalized float weights into Bittensor Subtensor `uint16` weights (max 65535)."""
    if not weights:
        return {}
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0.0:
        return {hk: 0 for hk in weights}
    u16_map: dict[str, int] = {}
    for hk, w in weights.items():
        scaled = int(round((max(0.0, w) / total) * 65535))
        u16_map[hk] = max(0, min(65535, scaled))
    return u16_map
