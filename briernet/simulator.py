"""End-to-end BrierNet multi-epoch incentive & adversarial attack benchmark simulator."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from briernet.commit_reveal import CommitEnvelope, RevealEnvelope, compute_commitment, generate_salt
from briernet.feeds import (
    fetch_live_hyperliquid_tasks,
    fetch_live_polymarket_tasks,
    generate_benchmark_epoch,
)
from briernet.miners.models import (
    BaseCalibrationMiner,
    BaselineEchoMiner,
    BayesianEnsembleMiner,
    OverconfidentAdversaryMiner,
    QuantitativeCalibratorMiner,
    SybilCopycatMiner,
)
from briernet.neurons.validator import BrierNetValidatorEngine
from briernet.og_bridge import (
    BITTENSOR_TESTNET_EXTRINSIC,
    BITTENSOR_TESTNET_NETUID,
    OG_GALILEO_DEPLOY_TX,
    OG_GALILEO_REGISTRY_ADDRESS,
    format_registry_call_params,
    probe_og_galileo,
    write_og_storage_artifact,
)


class _SybilRingModel(BaseCalibrationMiner):
    """Independent model cloned across multiple Sybil hotkeys (cannot see honest peers pre-commit)."""

    def __init__(self) -> None:
        super().__init__(hotkey="5SybilInternal", label="SybilBase", archetype="adversary_sybil")

    def predict(self, task):
        if task.task_type == "quantile":
            base_q = task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0]
            return {"quantiles": [round(q * 1.06, 3) for q in base_q]}
        p = 0.88 * task.market_prob + 0.12 * 0.50
        return {"prob": round(max(0.02, min(0.98, p)), 6)}


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def build_default_miner_roster() -> list[BaseCalibrationMiner]:
    honest_quant = QuantitativeCalibratorMiner("5HonestQuant001", "QuantCalibrator-v1")
    honest_bayes = BayesianEnsembleMiner("5HonestBayes002", "BayesianEnsemble-v1")
    lazy_echo = BaselineEchoMiner("5LazyEcho003", "MarketEcho-Lazy")
    overconf = OverconfidentAdversaryMiner("5Gambler004", "Overconfident-Gambler")

    sybil_base = _SybilRingModel()
    sybil_a = SybilCopycatMiner("5SybilCloneA005", sybil_base, "Sybil-Clone-A", jitter_seed=11)
    sybil_b = SybilCopycatMiner("5SybilCloneB006", sybil_base, "Sybil-Clone-B", jitter_seed=12)
    sybil_c = SybilCopycatMiner("5SybilCloneC007", sybil_base, "Sybil-Clone-C", jitter_seed=13)
    return [honest_quant, honest_bayes, lazy_echo, overconf, sybil_a, sybil_b, sybil_c]


def run_full_benchmark(
    epochs: int = 8,
    netuid: int = BITTENSOR_TESTNET_NETUID,
    include_live_feeds: bool = True,
    out_snapshot_path: Path | None = None,
    out_audit_dir: Path | None = None,
) -> dict[str, Any]:
    miners = build_default_miner_roster()
    miner_meta = {m.hotkey: {"label": m.label, "archetype": m.archetype} for m in miners}
    validator = BrierNetValidatorEngine(netuid=netuid, ema_alpha=0.35)

    epoch_history: list[dict[str, Any]] = []
    last_bundle: dict[str, Any] = {}
    last_metrics = {}
    last_u16: dict[str, int] = {}
    cum_brier: dict[str, list[float]] = {m.hotkey: [] for m in miners}
    cum_bss: dict[str, list[float]] = {m.hotkey: [] for m in miners}
    cum_log: dict[str, list[float]] = {m.hotkey: [] for m in miners}
    cum_crps: dict[str, list[float]] = {m.hotkey: [] for m in miners}
    cum_ece: dict[str, list[float]] = {m.hotkey: [] for m in miners}
    cum_comp: dict[str, list[float]] = {m.hotkey: [] for m in miners}

    for ep in range(1, epochs + 1):
        tasks, bin_out, q_out = generate_benchmark_epoch(epoch=ep, n_binary=24, n_quantile=6)
        commits: dict[str, dict[str, CommitEnvelope]] = {}
        reveals: dict[str, dict[str, RevealEnvelope]] = {}

        for m in miners:
            commits[m.hotkey] = {}
            reveals[m.hotkey] = {}
            for t in tasks:
                payload = m.predict(t)
                salt = generate_salt(16)
                c_hash = compute_commitment(
                    hotkey=m.hotkey,
                    task_id=t.task_id,
                    epoch=ep,
                    payload=payload,
                    salt=salt,
                    drand_round=t.drand_round,
                )
                commits[m.hotkey][t.task_id] = CommitEnvelope(
                    hotkey=m.hotkey,
                    task_id=t.task_id,
                    epoch=ep,
                    commitment=c_hash,
                    committed_at=t.commit_deadline - 30,
                    drand_round=t.drand_round,
                )
                reveals[m.hotkey][t.task_id] = RevealEnvelope(
                    hotkey=m.hotkey,
                    task_id=t.task_id,
                    epoch=ep,
                    payload=payload,
                    salt=salt,
                    revealed_at=t.commit_deadline + 45,
                    drand_round=t.drand_round,
                )

        metrics, u16_weights, bundle = validator.evaluate_epoch(
            epoch=ep,
            tasks=tasks,
            commits_by_hotkey=commits,
            reveals_by_hotkey=reveals,
            binary_outcomes=bin_out,
            quantile_realized=q_out,
        )
        last_metrics = metrics
        last_u16 = u16_weights
        last_bundle = bundle

        for hk, m in metrics.items():
            cum_brier[hk].append(m.avg_brier)
            cum_bss[hk].append(m.avg_bss)
            cum_log[hk].append(m.avg_log_skill)
            cum_crps[hk].append(m.avg_crps_skill)
            cum_ece[hk].append(m.ece)
            cum_comp[hk].append(m.composite_score)

        epoch_history.append(
            {
                "epoch": ep,
                "tasks_merkle_root": bundle["tasks_merkle_root"],
                "weights_merkle_root": bundle["weights_merkle_root"],
                "bundle_sha256": bundle["bundle_sha256"],
                "weights": {hk: round(m.weight, 5) for hk, m in metrics.items()},
                "avg_brier": {hk: round(m.avg_brier, 5) for hk, m in metrics.items()},
            }
        )

    leaderboard = []
    for hk, m in sorted(last_metrics.items(), key=lambda kv: kv[1].weight, reverse=True):
        meta = miner_meta[hk]
        leaderboard.append(
            {
                "hotkey": hk,
                "label": meta["label"],
                "archetype": meta["archetype"],
                "avg_brier": round(_mean(cum_brier[hk]), 5),
                "avg_bss": round(_mean(cum_bss[hk]), 5),
                "avg_log_skill": round(_mean(cum_log[hk]), 5),
                "avg_crps_skill": round(_mean(cum_crps[hk]), 5),
                "ece": round(_mean(cum_ece[hk]), 5),
                "sybil_multiplier": round(m.sybil_multiplier, 4),
                "commit_valid_rate": round(m.commit_valid_rate, 4),
                "composite_score": round(_mean(cum_comp[hk]), 5),
                "yuma_weight": round(m.weight, 5),
                "yuma_weight_u16": last_u16.get(hk, 0),
            }
        )

    live_tasks: list[dict[str, Any]] = []
    if include_live_feeds:
        quant = miners[0]
        bayes = miners[1]
        try:
            pm = fetch_live_polymarket_tasks(limit=6, epoch=epochs + 1)
        except Exception:
            pm = []
        try:
            hl = fetch_live_hyperliquid_tasks(epoch=epochs + 1)
        except Exception:
            hl = []
        for t in pm + hl:
            q_pred = quant.predict(t)
            b_pred = bayes.predict(t)
            row = t.model_dump()
            row["quant_forecast"] = q_pred
            row["bayesian_forecast"] = b_pred
            if t.task_type == "binary":
                row["calibrated_consensus_prob"] = round(
                    0.55 * q_pred["prob"] + 0.45 * b_pred["prob"], 6
                )
                row["edge_vs_market_bps"] = int(
                    round((row["calibrated_consensus_prob"] - t.market_prob) * 10_000)
                )
            live_tasks.append(row)

    og_status = probe_og_galileo() if include_live_feeds else None
    registry_params = format_registry_call_params(last_bundle) if last_bundle else {}

    if out_audit_dir and last_bundle:
        write_og_storage_artifact(last_bundle, out_audit_dir)

    result = {
        "generated_at": int(time.time()),
        "netuid": netuid,
        "bittensor_testnet": {
            "network": "wss://test.finney.opentensor.ai:443",
            "netuid": BITTENSOR_TESTNET_NETUID,
            "extrinsic": BITTENSOR_TESTNET_EXTRINSIC,
        },
        "epochs_simulated": epochs,
        "leaderboard": leaderboard,
        "epoch_history": epoch_history,
        "live_tasks": live_tasks,
        "og_galileo": {
            "chain_id": og_status.chain_id if og_status else 16602,
            "block_number": og_status.block_number if og_status else 0,
            "rpc_url": "https://evmrpc-testnet.0g.ai",
            "explorer_url": "https://chainscan-galileo.0g.ai",
            "registry_address": OG_GALILEO_REGISTRY_ADDRESS,
            "deploy_tx": OG_GALILEO_DEPLOY_TX,
            "reachable": og_status.reachable if og_status else False,
            "latest_audit_call": registry_params,
        },
    }

    if out_snapshot_path:
        out_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
        out_snapshot_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BrierNet multi-epoch calibration benchmark")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--live", action="store_true", help="Include live Polymarket/Hyperliquid feeds & 0G probe")
    parser.add_argument("--out", type=str, default="", help="Optional path to export JSON snapshot")
    parser.add_argument("--audit-dir", type=str, default="", help="Optional dir to save 0G Storage audit bundle")
    args = parser.parse_args()

    res = run_full_benchmark(
        epochs=args.epochs,
        include_live_feeds=args.live,
        out_snapshot_path=Path(args.out) if args.out else None,
        out_audit_dir=Path(args.audit_dir) if args.audit_dir else None,
    )
    print(f"\n=== BrierNet {args.epochs}-Epoch Calibration & Anti-Sybil Leaderboard ===")
    print(
        f"{'Miner':<24} {'Archetype':<22} {'Brier':>7} {'BSS':>7} {'ECE':>7} {'Sybil':>6} {'Yuma%':>7} {'u16':>6}"
    )
    for r in res["leaderboard"]:
        print(
            f"{r['label']:<24} {r['archetype']:<22} {r['avg_brier']:>7.4f} {r['avg_bss']:>+7.3f} "
            f"{r['ece']:>7.4f} {r['sybil_multiplier']:>6.2f} {r['yuma_weight']*100:>6.1f}% {r['yuma_weight_u16']:>6d}"
        )
    print(f"\nLive tasks fetched: {len(res['live_tasks'])}")
    print(
        f"0G Galileo (16602): block #{res['og_galileo']['block_number']} | "
        f"Bundle SHA-256 {res['og_galileo']['latest_audit_call'].get('bundleSha256','')[:18]}..."
    )


if __name__ == "__main__":
    main()
