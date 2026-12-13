"""BrierNet Bittensor Validator Neuron with Full Commit-Reveal Loop, Weight Setting & 0G Audit Export.

End-to-end validator lifecycle:
1. Fetches live Polymarket + Hyperliquid tasks (with resilient fallback).
2. Phase 1 (Commit): Broadcasts `CalibrationCommitSynapse` to active subnet axons and stamps
   `committed_at` on receipt.
3. Waits for `commit_deadline` cutoff so no peer can inspect commitments before sealing.
4. Phase 2 (Reveal): Broadcasts `CalibrationRevealSynapse`, strictly validates SHA-256 preimage,
   `drand_round`, timing bounds, and numeric payload schemas (immune to NaN / malformed payloads).
5. Queues each Commit-Reveal round until live Polymarket / Hyperliquid outcomes settle via
   `resolve_pending_outcomes`, evaluates resolved epochs with strictly proper scoring (BSS +
   Log Score + CRPS - ECE), penalizes missing/invalid reveals at worst-case loss, applies
   task-aligned anti-Sybil dampening & decaying EMA, anchors the SHA-256 audit bundle for
   0G Galileo (16602), and submits weights via `subtensor.set_weights` (which auto-routes
   through Bittensor Commit-Reveal weights when enabled on-chain).
"""

from __future__ import annotations

import argparse
import logging
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from briernet.commit_reveal import (
    CommitEnvelope,
    RevealEnvelope,
    build_epoch_audit_bundle,
    verify_commit_reveal,
)
from briernet.feeds import (
    fetch_live_hyperliquid_tasks,
    fetch_live_polymarket_tasks,
    resolve_pending_outcomes,
)
from briernet.og_bridge import write_og_storage_artifact
from briernet.protocol import (
    BITTENSOR_AVAILABLE,
    CalibrationCommitSynapse,
    CalibrationRevealSynapse,
    CalibrationTask,
)
from briernet.scoring import (
    MinerEpochMetrics,
    score_epoch_miners,
    weights_to_u16,
)

logger = logging.getLogger("briernet.validator")


def _validate_binary_payload(payload: Any) -> float | None:
    if not isinstance(payload, dict) or "prob" not in payload:
        return None
    raw = payload["prob"]
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        return None
    val = float(raw)
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        return None
    return val


def _validate_quantile_payload(payload: Any) -> list[float] | None:
    if not isinstance(payload, dict) or "quantiles" not in payload:
        return None
    raw = payload["quantiles"]
    if not isinstance(raw, list) or len(raw) != 5:
        return None
    cleaned: list[float] = []
    for item in raw:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            return None
        val = float(item)
        if not math.isfinite(val):
            return None
        cleaned.append(val)
    return cleaned


def _parse_drand_round(raw_entry: Any, default_round: int) -> int:
    """Safely parse miner-supplied `drand_round`, returning sentinel `-1` on malformed input."""
    if not isinstance(raw_entry, dict):
        return -1
    if "drand_round" not in raw_entry:
        return int(default_round)
    val = raw_entry["drand_round"]
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return -1
    if isinstance(val, float) and (not math.isfinite(val) or not val.is_integer()):
        return -1
    return int(val)


def build_reveal_envelopes(
    epoch: int,
    tasks: Sequence[CalibrationTask],
    hotkeys: Sequence[str],
    reveal_responses: Sequence[Any],
    reveal_ts: int,
) -> dict[str, dict[str, RevealEnvelope]]:
    """Parse untrusted miner reveal synapses into `RevealEnvelope`s without crashing the epoch."""
    reveals_by_hk: dict[str, dict[str, RevealEnvelope]] = {}
    for hk, resp in zip(hotkeys, reveal_responses):
        r_map = getattr(resp, "reveals", None)
        if not isinstance(r_map, dict) or not r_map:
            continue
        parsed: dict[str, RevealEnvelope] = {}
        for t in tasks:
            if t.task_id not in r_map:
                continue
            entry = r_map[t.task_id]
            is_dict = isinstance(entry, dict)
            payload = entry.get("payload", {}) if is_dict and isinstance(entry.get("payload"), dict) else {}
            salt_raw = entry.get("salt", "") if is_dict else ""
            salt = salt_raw if isinstance(salt_raw, str) else ""
            parsed[t.task_id] = RevealEnvelope(
                hotkey=hk,
                task_id=t.task_id,
                epoch=epoch,
                payload=payload,
                salt=salt,
                revealed_at=reveal_ts,
                drand_round=_parse_drand_round(entry, t.drand_round),
            )
        if parsed:
            reveals_by_hk[hk] = parsed
    return reveals_by_hk


class BrierNetValidatorEngine:
    """Core validator state machine shared between live Subtensor runs and offline backtests."""

    def __init__(self, netuid: int = 1, ema_alpha: float = 0.35) -> None:
        self.netuid = netuid
        self.ema_alpha = ema_alpha
        self.ema_scores: dict[str, float] = {}

    def evaluate_epoch(
        self,
        epoch: int,
        tasks: Sequence[CalibrationTask],
        commits_by_hotkey: dict[str, dict[str, CommitEnvelope]],
        reveals_by_hotkey: dict[str, dict[str, RevealEnvelope]],
        binary_outcomes: dict[str, int],
        quantile_realized: dict[str, float],
    ) -> tuple[dict[str, MinerEpochMetrics], dict[str, int], dict]:
        """Verify Commit-Reveal proofs & schemas, score miners, decay EMA, and build 0G audit bundle."""
        active_hotkeys = sorted(set(commits_by_hotkey.keys()) | set(reveals_by_hotkey.keys()))

        binary_records: dict[str, list[tuple[str, float, float, int]]] = {hk: [] for hk in active_hotkeys}
        quantile_records: dict[str, list[tuple[str, Sequence[float], Sequence[float], float]]] = {
            hk: [] for hk in active_hotkeys
        }
        missing_binary_counts: dict[str, int] = {hk: 0 for hk in active_hotkeys}
        missing_quantile_counts: dict[str, int] = {hk: 0 for hk in active_hotkeys}
        commit_validity: dict[str, float] = {}

        for hk in active_hotkeys:
            c_map = commits_by_hotkey.get(hk, {})
            r_map = reveals_by_hotkey.get(hk, {})
            valid_count = 0
            total_tasks = max(1, len(tasks))

            for task in tasks:
                c_env = c_map.get(task.task_id)
                r_env = r_map.get(task.task_id)
                is_binary_scored = task.task_type == "binary" and task.task_id in binary_outcomes
                is_quantile_scored = (
                    task.task_type == "quantile"
                    and task.task_id in quantile_realized
                    and len(task.baseline_quantiles) == 5
                )

                if c_env is None or r_env is None:
                    if is_binary_scored:
                        missing_binary_counts[hk] += 1
                    elif is_quantile_scored:
                        missing_quantile_counts[hk] += 1
                    continue

                check = verify_commit_reveal(
                    commit=c_env,
                    reveal=r_env,
                    commit_deadline=task.commit_deadline,
                    reveal_deadline=task.reveal_deadline,
                    expected_drand_round=task.drand_round,
                )
                if not check.valid:
                    if is_binary_scored:
                        missing_binary_counts[hk] += 1
                    elif is_quantile_scored:
                        missing_quantile_counts[hk] += 1
                    continue

                # Strict payload schema validation BEFORE crediting valid_count
                if task.task_type == "binary":
                    prob = _validate_binary_payload(r_env.payload)
                    if prob is None:
                        if is_binary_scored:
                            missing_binary_counts[hk] += 1
                        continue
                    valid_count += 1
                    if is_binary_scored:
                        binary_records[hk].append(
                            (task.task_id, prob, task.market_prob, binary_outcomes[task.task_id])
                        )
                elif task.task_type == "quantile":
                    qs = _validate_quantile_payload(r_env.payload)
                    if qs is None:
                        if is_quantile_scored:
                            missing_quantile_counts[hk] += 1
                        continue
                    valid_count += 1
                    if is_quantile_scored:
                        quantile_records[hk].append(
                            (task.task_id, qs, task.baseline_quantiles, quantile_realized[task.task_id])
                        )

            commit_validity[hk] = valid_count / total_tasks

        metrics = score_epoch_miners(
            binary_records=binary_records,
            quantile_records=quantile_records,
            commit_validity=commit_validity,
            missing_binary_counts=missing_binary_counts,
            missing_quantile_counts=missing_quantile_counts,
        )

        # Rolling EMA smoothing over raw `composite_score` BEFORE power-law normalization:
        # - Eliminates single-epoch Bernoulli variance spikes where a lucky noisy bot could
        #   temporarily dominate a 24-task epoch if weights were normalized before EMA.
        # - New hotkeys warm up from `0.0` (prevents hotkey-rotation wash attacks).
        # - Offline hotkeys decay strictly toward `0.0` each epoch rather than freezing.
        known_hotkeys = set(self.ema_scores.keys()) | set(metrics.keys())
        for hk in known_hotkeys:
            prev = self.ema_scores.get(hk, 0.0)
            curr = metrics[hk].composite_score if hk in metrics else 0.0
            self.ema_scores[hk] = self.ema_alpha * curr + (1.0 - self.ema_alpha) * prev

        active_ema = {hk: max(0.0, self.ema_scores.get(hk, 0.0)) for hk in metrics}
        powered = {hk: (val**2.5 if val > 0.0 else 0.0) for hk, val in active_ema.items()}
        total_pow = sum(powered.values())
        if total_pow > 0.0:
            for hk, m in metrics.items():
                m.weight = powered[hk] / total_pow

        u16_weights = weights_to_u16({hk: m.weight for hk, m in metrics.items()})

        audit_bundle = build_epoch_audit_bundle(
            epoch=epoch,
            netuid=self.netuid,
            tasks=[
                {
                    "task_id": t.task_id,
                    "source": t.source,
                    "market_prob": t.market_prob,
                    "outcome": binary_outcomes.get(t.task_id, quantile_realized.get(t.task_id)),
                }
                for t in tasks
            ],
            scores=[
                {
                    "hotkey": hk,
                    "avg_brier": round(m.avg_brier, 6),
                    "avg_bss": round(m.avg_bss, 6),
                    "ece": round(m.ece, 6),
                    "sybil_multiplier": round(m.sybil_multiplier, 4),
                    "commit_valid_rate": round(m.commit_valid_rate, 4),
                    "composite_score": round(m.composite_score, 6),
                    "weight": round(m.weight, 6),
                }
                for hk, m in sorted(metrics.items())
            ],
            weights_u16=u16_weights,
        )
        return metrics, u16_weights, audit_bundle


def _submit_subtensor_weights(
    subtensor: Any,
    wallet: Any,
    netuid: int,
    metagraph: Any,
    u16_weights: dict[str, int],
) -> None:
    """Submit normalized weights via `subtensor.set_weights` (auto-routes Commit-Reveal if enabled)."""
    uids: list[int] = []
    weights: list[float] = []
    for hk, w_u16 in u16_weights.items():
        if hk in metagraph.hotkeys and w_u16 > 0:
            uids.append(metagraph.hotkeys.index(hk))
            weights.append(float(w_u16) / 65535.0)
    if not uids:
        logger.warning("No positive weights to submit for netuid=%d", netuid)
        return

    try:
        cr_mode = bool(
            hasattr(subtensor, "commit_reveal_enabled") and subtensor.commit_reveal_enabled(netuid=netuid)
        )
        ok, msg = subtensor.set_weights(
            wallet=wallet,
            netuid=netuid,
            uids=uids,
            weights=weights,
            wait_for_inclusion=False,
        )
        mode_label = "Commit-Reveal" if cr_mode else "direct"
        logger.info("Submitted %s weights on netuid=%d: ok=%s msg=%s", mode_label, netuid, ok, msg)
    except Exception as exc:
        logger.warning("Subtensor weight submission failed (will retry next epoch): %s", exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BrierNet Bittensor Validator Neuron")
    parser.add_argument("--netuid", type=int, default=711)
    parser.add_argument("--network", type=str, default="test")
    parser.add_argument("--wallet-name", type=str, default="briernet_validator")
    parser.add_argument("--wallet-hotkey", type=str, default="default")
    parser.add_argument("--commit-window-sec", type=int, default=60)
    parser.add_argument("--reveal-window-sec", type=int, default=60)
    parser.add_argument("--audit-dir", type=str, default="artifacts/og_storage")
    parser.add_argument(
        "--score-liveness-only",
        action="store_true",
        help="Anchor & submit Commit-Reveal liveness weights immediately without waiting for market settlement",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.dry_run or not BITTENSOR_AVAILABLE:
        from briernet.simulator import run_full_benchmark

        run_full_benchmark(include_live_feeds=True)
        return

    import bittensor as bt  # type: ignore

    wallet_cls = getattr(bt, "Wallet", bt.wallet)
    subtensor_cls = getattr(bt, "Subtensor", bt.subtensor)
    dendrite_cls = getattr(bt, "Dendrite", bt.dendrite)

    wallet = wallet_cls(name=args.wallet_name, hotkey=args.wallet_hotkey)
    subtensor = subtensor_cls(network=args.network)
    metagraph = subtensor.metagraph(netuid=args.netuid)
    dendrite = dendrite_cls(wallet=wallet)
    engine = BrierNetValidatorEngine(netuid=args.netuid)
    audit_path = Path(args.audit_dir)

    logger.info(
        "Validator initialized on netuid=%d network=%s peers=%d",
        args.netuid,
        args.network,
        len(metagraph.axons),
    )

    epoch = 1
    # Pending Commit-Reveal rounds waiting for live Polymarket/Hyperliquid settlement
    pending_epochs: list[
        tuple[int, list[CalibrationTask], dict[str, dict[str, CommitEnvelope]], dict[str, dict[str, RevealEnvelope]]]
    ] = []
    while True:
        try:
            metagraph.sync(subtensor=subtensor)
            now = int(time.time())
            commit_deadline = now + args.commit_window_sec
            reveal_deadline = commit_deadline + args.reveal_window_sec

            tasks: list[CalibrationTask] = []
            try:
                tasks.extend(fetch_live_polymarket_tasks(limit=6, epoch=epoch))
            except Exception as exc:
                logger.warning("Polymarket feed error: %s", exc)
            try:
                tasks.extend(fetch_live_hyperliquid_tasks(epoch=epoch))
            except Exception as exc:
                logger.warning("Hyperliquid feed error: %s", exc)

            if not tasks:
                logger.warning("Epoch %d fetched 0 live tasks; retrying in 60s", epoch)
                time.sleep(60)
                continue

            # Synchronize deadlines across all tasks and synapse headers
            for t in tasks:
                t.commit_deadline = commit_deadline
                t.reveal_deadline = reveal_deadline

            axons = list(metagraph.axons)
            hotkeys = list(metagraph.hotkeys)

            # Phase 1: Broadcast Commit synapse
            commit_syn = CalibrationCommitSynapse(
                epoch=epoch,
                tasks=[t.model_dump() for t in tasks],
                commit_deadline=commit_deadline,
                drand_round=epoch * 1000,
            )
            commit_responses = dendrite.query(
                axons=axons, synapse=commit_syn, deserialize=False, timeout=20.0
            )
            commit_ts = int(time.time())
            commits_by_hk: dict[str, dict[str, CommitEnvelope]] = {}
            for hk, resp in zip(hotkeys, commit_responses):
                c_map = getattr(resp, "commitments", None) or {}
                if not c_map:
                    continue
                commits_by_hk[hk] = {
                    t.task_id: CommitEnvelope(
                        hotkey=hk,
                        task_id=t.task_id,
                        epoch=epoch,
                        commitment=str(c_map[t.task_id]),
                        committed_at=commit_ts,
                        drand_round=t.drand_round,
                    )
                    for t in tasks
                    if t.task_id in c_map
                }

            # Wait strictly until commit_deadline before requesting Phase 2 Reveals
            wait_sec = max(1, commit_deadline - int(time.time()) + 1)
            time.sleep(wait_sec)

            # Phase 2: Broadcast Reveal synapse
            reveal_syn = CalibrationRevealSynapse(
                epoch=epoch,
                task_ids=[t.task_id for t in tasks],
                reveal_deadline=reveal_deadline,
                drand_round=epoch * 1000,
            )
            reveal_responses = dendrite.query(
                axons=axons, synapse=reveal_syn, deserialize=False, timeout=20.0
            )
            reveal_ts = int(time.time())
            reveals_by_hk = build_reveal_envelopes(
                epoch=epoch,
                tasks=tasks,
                hotkeys=hotkeys,
                reveal_responses=reveal_responses,
                reveal_ts=reveal_ts,
            )

            if args.score_liveness_only:
                _, u16_weights, bundle = engine.evaluate_epoch(
                    epoch=epoch,
                    tasks=tasks,
                    commits_by_hotkey=commits_by_hk,
                    reveals_by_hotkey=reveals_by_hk,
                    binary_outcomes={},
                    quantile_realized={},
                )
                saved_path = write_og_storage_artifact(bundle, audit_path)
                logger.info(
                    "Epoch %d liveness-only scored (%d commits, %d reveals); 0G bundle -> %s",
                    epoch,
                    len(commits_by_hk),
                    len(reveals_by_hk),
                    saved_path,
                )
                _submit_subtensor_weights(subtensor, wallet, args.netuid, metagraph, u16_weights)
            else:
                pending_epochs.append((epoch, tasks, commits_by_hk, reveals_by_hk))
                still_pending = []
                for p_ep, p_tasks, p_commits, p_reveals in pending_epochs:
                    bin_out, q_out = resolve_pending_outcomes(p_tasks, now=reveal_ts)
                    resolved_count = len(bin_out) + len(q_out)
                    earliest_hl_resolve = min(
                        (t.resolve_time for t in p_tasks if t.source.startswith("hyperliquid")),
                        default=reveal_ts,
                    )
                    if resolved_count > 0 and (resolved_count == len(p_tasks) or reveal_ts >= earliest_hl_resolve):
                        _, u16_weights, bundle = engine.evaluate_epoch(
                            epoch=p_ep,
                            tasks=p_tasks,
                            commits_by_hotkey=p_commits,
                            reveals_by_hotkey=p_reveals,
                            binary_outcomes=bin_out,
                            quantile_realized=q_out,
                        )
                        saved_path = write_og_storage_artifact(bundle, audit_path)
                        logger.info(
                            "Settled Epoch %d (%d/%d tasks resolved); 0G bundle -> %s",
                            p_ep,
                            resolved_count,
                            len(p_tasks),
                            saved_path,
                        )
                        _submit_subtensor_weights(subtensor, wallet, args.netuid, metagraph, u16_weights)
                    else:
                        still_pending.append((p_ep, p_tasks, p_commits, p_reveals))
                pending_epochs = still_pending[-48:]
                logger.info(
                    "Epoch %d Commit-Reveal sealed (%d commits, %d reveals); %d epoch(s) awaiting settlement",
                    epoch,
                    len(commits_by_hk),
                    len(reveals_by_hk),
                    len(pending_epochs),
                )
            epoch += 1
            time.sleep(60)
        except KeyboardInterrupt:
            break
        except Exception as exc:
            logger.exception("Validator epoch %d error: %s", epoch, exc)
            time.sleep(30)


if __name__ == "__main__":
    main()
