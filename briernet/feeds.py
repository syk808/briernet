"""Live market ingestion for Polymarket Gamma API & Hyperliquid Info API,
plus deterministic replay task generation for backtesting & incentive stress tests.
"""

from __future__ import annotations

import json
import math
import random
import time
from collections.abc import Sequence

import httpx

from briernet.protocol import CalibrationTask

POLYMARKET_GAMMA_URL = "https://gamma-api.polymarket.com/markets"
HYPERLIQUID_INFO_URL = "https://api.hyperliquid.xyz/info"


def fetch_live_polymarket_tasks(
    limit: int = 8,
    epoch: int = 1,
    timeout: float = 10.0,
) -> list[CalibrationTask]:
    """Fetch active, high-volume liquid binary markets from Polymarket Gamma API."""
    now = int(time.time())
    params = {
        "active": "true",
        "closed": "false",
        "limit": str(max(limit * 3, 20)),
        "order": "volume24hr",
        "ascending": "false",
    }
    with httpx.Client(timeout=timeout) as client:
        resp = client.get(POLYMARKET_GAMMA_URL, params=params)
        resp.raise_for_status()
        rows = resp.json()

    tasks: list[CalibrationTask] = []
    for row in rows:
        if len(tasks) >= limit:
            break
        raw_prices = row.get("outcomePrices")
        if isinstance(raw_prices, str):
            try:
                prices = json.loads(raw_prices)
            except json.JSONDecodeError:
                continue
        elif isinstance(raw_prices, list):
            prices = raw_prices
        else:
            continue
        if not prices or len(prices) < 2:
            continue
        try:
            yes_prob = float(prices[0])
        except (TypeError, ValueError):
            continue
        # Keep non-trivial active markets (exclude already-decided <3% or >97%)
        if yes_prob < 0.03 or yes_prob > 0.97:
            continue

        vol_24h = float(row.get("volume24hr") or 0.0)
        market_id = str(row.get("id") or row.get("slug") or len(tasks))
        question = str(row.get("question") or "").strip()
        if not question:
            continue

        tasks.append(
            CalibrationTask(
                task_id=f"pm-{epoch}-{market_id}",
                source="polymarket",
                asset_or_slug=str(row.get("slug") or market_id),
                question=question,
                task_type="binary",
                market_prob=round(yes_prob, 6),
                volume_24h_usd=round(vol_24h, 2),
                commit_deadline=now + 300,
                reveal_deadline=now + 600,
                resolve_time=now + 86_400,
                drand_round=epoch * 1000 + len(tasks),
            )
        )
    return tasks


def fetch_live_hyperliquid_tasks(
    coins: tuple[str, ...] = ("BTC", "ETH", "SOL", "HYPE"),
    epoch: int = 1,
    timeout: float = 10.0,
) -> list[CalibrationTask]:
    """Fetch live Hyperliquid perp funding rates & mark prices to build funding-flip & vol tasks."""
    now = int(time.time())
    with httpx.Client(timeout=timeout) as client:
        resp = client.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
        resp.raise_for_status()
        data = resp.json()

    universe = data[0].get("universe", [])
    ctxs = data[1]
    coin_idx: dict[str, int] = {str(u.get("name")): i for i, u in enumerate(universe)}

    tasks: list[CalibrationTask] = []
    for coin in coins:
        idx = coin_idx.get(coin)
        if idx is None or idx >= len(ctxs):
            continue
        ctx = ctxs[idx]
        mark_px = float(ctx.get("markPx") or 0.0)
        funding = float(ctx.get("funding") or 0.0)
        day_vol = float(ctx.get("dayNtlVlm") or 0.0)
        if mark_px <= 0.0:
            continue

        # Market-implied probability that next 8h funding stays positive based on logistic of current funding
        funding_bps_8h = funding * 8.0 * 10_000.0
        implied_pos_prob = 1.0 / (1.0 + math.exp(-0.9 * funding_bps_8h))
        implied_pos_prob = max(0.08, min(0.92, implied_pos_prob))

        tasks.append(
            CalibrationTask(
                task_id=f"hl-fund-{epoch}-{coin}",
                source="hyperliquid_funding",
                asset_or_slug=coin,
                question=f"Will {coin} 8h Hyperliquid funding close positive (current {funding_bps_8h:+.2f} bps/8h)?",
                task_type="binary",
                market_prob=round(implied_pos_prob, 6),
                volume_24h_usd=round(day_vol, 2),
                mark_price=round(mark_px, 4),
                funding_rate_hourly=funding,
                commit_deadline=now + 300,
                reveal_deadline=now + 600,
                resolve_time=now + 28_800,
                drand_round=epoch * 1000 + 100 + len(tasks),
            )
        )

        # Continuous quantile CRPS task: 8h realized volatility (annualized %)
        base_vol = 42.0 if coin == "BTC" else (55.0 if coin == "ETH" else 78.0)
        baseline_q = [round(base_vol * m, 2) for m in (0.60, 0.80, 1.00, 1.25, 1.60)]
        tasks.append(
            CalibrationTask(
                task_id=f"hl-vol-{epoch}-{coin}",
                source="hyperliquid_vol",
                asset_or_slug=coin,
                question=f"Predict {coin} next-8h realized volatility quantiles (q10..q90, annualized %).",
                task_type="quantile",
                market_prob=0.5,
                volume_24h_usd=round(day_vol, 2),
                mark_price=round(mark_px, 4),
                funding_rate_hourly=funding,
                baseline_quantiles=baseline_q,
                commit_deadline=now + 300,
                reveal_deadline=now + 600,
                resolve_time=now + 28_800,
                drand_round=epoch * 1000 + 200 + len(tasks),
            )
        )
    return tasks


def _logit(p: float) -> float:
    p_c = max(1e-4, min(1.0 - 1e-4, p))
    return math.log(p_c / (1.0 - p_c))


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def generate_benchmark_epoch(
    epoch: int,
    n_binary: int = 24,
    n_quantile: int = 6,
    seed: int = 20261213,
) -> tuple[list[CalibrationTask], dict[str, int], dict[str, float]]:
    """Generate a reproducible calibration benchmark with realistic market microstructure biases:
    - Polymarket favorite-longshot bias (retail overprices extreme tails <15% and >85%)
    - Hyperliquid funding-rate mean reversion (extreme funding mean-reverts toward neutral)
    - Realized volatility regime clustering (heavy-tailed lognormal distribution)
    """
    rng = random.Random(seed + epoch * 997)
    base_ts = 1_797_000_000 + epoch * 3_600
    tasks: list[CalibrationTask] = []
    binary_outcomes: dict[str, int] = {}
    quantile_realized: dict[str, float] = {}

    tickers = ["NVDA", "BTC", "ETH", "SOL", "AAPL", "TSLA", "HYPE", "FED-CUT"]

    for i in range(n_binary):
        is_pm = i % 2 == 0
        sym = tickers[i % len(tickers)]
        if is_pm:
            # True probability drawn from Beta-like spread; market exhibits favorite-longshot distortion
            true_p = rng.uniform(0.08, 0.92)
            # Favorite-longshot distortion: market compresses toward extremes (over-reacts in tails)
            vol_usd = rng.uniform(40_000.0, 2_500_000.0)
            # Lower volume => stronger retail bias
            bias_strength = 0.22 if vol_usd < 400_000 else 0.11
            mkt_logit = _logit(true_p) * (1.0 + bias_strength) + rng.gauss(0.0, 0.10)
            mkt_p = max(0.04, min(0.96, _sigmoid(mkt_logit)))
            tid = f"sim-pm-e{epoch}-{i}"
            question = f"[Replay] {sym} event #{i + 1} settles YES"
            funding = 0.0
            source = "polymarket"
        else:
            # Hyperliquid funding sign-flip: extreme funding mean-reverts toward 50% faster than naive extrapolation
            funding_bps = rng.gauss(0.0, 2.2)
            funding = funding_bps / (8.0 * 10_000.0)
            mkt_p = max(0.08, min(0.92, _sigmoid(0.95 * funding_bps)))
            # True probability has mean reversion damping (0.55 instead of 0.95)
            true_p = max(0.06, min(0.94, _sigmoid(0.55 * funding_bps + rng.gauss(0.0, 0.15))))
            vol_usd = rng.uniform(5_000_000.0, 450_000_000.0)
            tid = f"sim-hl-e{epoch}-{i}"
            question = f"[Replay] {sym} 8h funding stays positive ({funding_bps:+.2f} bps)"
            source = "hyperliquid_funding"

        outcome = 1 if rng.random() < true_p else 0
        binary_outcomes[tid] = outcome
        tasks.append(
            CalibrationTask(
                task_id=tid,
                source=source,
                asset_or_slug=sym,
                question=question,
                task_type="binary",
                market_prob=round(mkt_p, 6),
                volume_24h_usd=round(vol_usd, 2),
                funding_rate_hourly=funding,
                commit_deadline=base_ts + 300,
                reveal_deadline=base_ts + 600,
                resolve_time=base_ts + 3_600,
                drand_round=epoch * 1000 + i,
            )
        )

    for j in range(n_quantile):
        sym = tickers[j % 4]
        base_vol = 42.0 if sym == "BTC" else (55.0 if sym == "ETH" else 74.0)
        # Funding stress amplifies true volatility regime
        funding_bps = rng.gauss(0.0, 2.8)
        funding = funding_bps / (8.0 * 10_000.0)
        stress_mult = 1.0 + 0.09 * abs(funding_bps)
        true_center = base_vol * stress_mult
        realized = max(10.0, true_center * math.exp(rng.gauss(0.0, 0.24)))
        baseline_q = [round(base_vol * m, 2) for m in (0.60, 0.80, 1.00, 1.25, 1.60)]
        tid = f"sim-vol-e{epoch}-{j}"
        quantile_realized[tid] = round(realized, 3)
        tasks.append(
            CalibrationTask(
                task_id=tid,
                source="hyperliquid_vol",
                asset_or_slug=sym,
                question=f"[Replay] {sym} 8h realized vol quantiles (funding {funding_bps:+.2f} bps)",
                task_type="quantile",
                market_prob=0.5,
                volume_24h_usd=120_000_000.0,
                funding_rate_hourly=funding,
                baseline_quantiles=baseline_q,
                commit_deadline=base_ts + 300,
                reveal_deadline=base_ts + 600,
                resolve_time=base_ts + 3_600,
                drand_round=epoch * 1000 + 500 + j,
            )
        )

    return tasks, binary_outcomes, quantile_realized


def resolve_pending_outcomes(
    tasks: Sequence[CalibrationTask],
    now: int | None = None,
    timeout: float = 8.0,
) -> tuple[dict[str, int], dict[str, float]]:
    """Poll Polymarket Gamma & Hyperliquid Info APIs for settled task outcomes.

    - Polymarket binary tasks resolve when Gamma reports `closed=true` and `outcomePrices[0]`
      has settled to `>= 0.99` (YES=1) or `<= 0.01` (NO=0).
    - Hyperliquid funding tasks resolve once `now >= task.resolve_time` using live funding sign.
    - Hyperliquid vol quantile tasks resolve once `now >= task.resolve_time` using annualized
      log-return volatility proxy from entry `mark_price` to settlement `markPx`.
    """
    ts = int(time.time()) if now is None else int(now)
    binary_outcomes: dict[str, int] = {}
    quantile_realized: dict[str, float] = {}

    pm_tasks = [t for t in tasks if t.source == "polymarket"]
    hl_due = [t for t in tasks if t.source in ("hyperliquid_funding", "hyperliquid_vol") and ts >= t.resolve_time]

    if pm_tasks:
        try:
            with httpx.Client(timeout=timeout) as client:
                for t in pm_tasks:
                    try:
                        resp = client.get(POLYMARKET_GAMMA_URL, params={"slug": t.asset_or_slug, "limit": "1"})
                        resp.raise_for_status()
                        rows = resp.json()
                        if not rows or not rows[0].get("closed"):
                            continue
                        raw_prices = rows[0].get("outcomePrices")
                        prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
                        if not isinstance(prices, list) or not prices:
                            continue
                        yes_px = float(prices[0])
                        if yes_px >= 0.99:
                            binary_outcomes[t.task_id] = 1
                        elif yes_px <= 0.01:
                            binary_outcomes[t.task_id] = 0
                    except Exception:
                        continue
        except Exception:
            pass

    if hl_due:
        try:
            with httpx.Client(timeout=timeout) as client:
                resp = client.post(HYPERLIQUID_INFO_URL, json={"type": "metaAndAssetCtxs"})
                resp.raise_for_status()
                data = resp.json()
            universe = data[0].get("universe", [])
            ctxs = data[1]
            coin_idx = {str(u.get("name")): i for i, u in enumerate(universe)}
            for t in hl_due:
                idx = coin_idx.get(t.asset_or_slug)
                if idx is None or idx >= len(ctxs):
                    continue
                ctx = ctxs[idx]
                if t.source == "hyperliquid_funding":
                    funding = float(ctx.get("funding") or 0.0)
                    binary_outcomes[t.task_id] = 1 if funding >= 0.0 else 0
                elif t.source == "hyperliquid_vol" and t.mark_price > 0.0:
                    curr_mark = float(ctx.get("markPx") or 0.0)
                    if curr_mark > 0.0:
                        log_ret = abs(math.log(curr_mark / t.mark_price))
                        # Annualize 8h move (sqrt(365 * 3) ~= 33.09) as realized-vol proxy (%)
                        ann_vol = max(5.0, min(300.0, log_ret * math.sqrt(365.0 * 3.0) * 100.0))
                        quantile_realized[t.task_id] = round(ann_vol, 3)
        except Exception:
            pass

    return binary_outcomes, quantile_realized
