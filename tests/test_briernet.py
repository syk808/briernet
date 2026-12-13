"""Comprehensive unit, incentive-property, Commit-Reveal, Merkle parity, and attack-resistance tests for BrierNet."""

from __future__ import annotations

import hashlib
import inspect
import math
import random
from types import SimpleNamespace
from typing import Tuple  # noqa: UP035 - exact match check for Bittensor Axon.attach

from briernet.commit_reveal import (
    CommitEnvelope,
    RevealEnvelope,
    build_epoch_audit_bundle,
    compute_commitment,
    compute_merkle_root,
    generate_merkle_proof,
    verify_commit_reveal,
    verify_merkle_proof,
)
from briernet.feeds import generate_benchmark_epoch
from briernet.miners.models import (
    BaseCalibrationMiner,
    BaselineEchoMiner,
    BayesianEnsembleMiner,
    QuantitativeCalibratorMiner,
)
from briernet.neurons.miner import BrierNetMinerNode, make_validator_blacklists
from briernet.neurons.validator import BrierNetValidatorEngine, build_reveal_envelopes
from briernet.og_bridge import format_registry_call_params, write_og_storage_artifact
from briernet.protocol import (
    CalibrationCommitSynapse,
    CalibrationRevealSynapse,
    CalibrationTask,
)
from briernet.scoring import (
    brier_score,
    brier_skill_score,
    compute_sybil_penalties,
    expected_calibration_error,
    log_score,
    quantile_crps,
    score_epoch_miners,
    weights_to_u16,
)
from briernet.simulator import run_full_benchmark


def test_proper_scoring_rules_properties():
    assert brier_score(1.0, 1) == 0.0
    assert brier_score(0.0, 1) == 1.0
    assert math.isclose(brier_score(0.5, 1), 0.25)

    assert math.isclose(brier_skill_score(0.65, 0.65, 1), 0.0, abs_tol=1e-9)
    assert brier_skill_score(0.80, 0.60, 1) > 0.0
    assert brier_skill_score(0.40, 0.60, 1) < 0.0

    assert log_score(0.999, 0) < log_score(0.75, 0) - 4.0

    assert math.isclose(quantile_crps([50.0, 50.0, 50.0, 50.0, 50.0], 50.0), 0.0)
    monotonic_crps = quantile_crps([30.0, 40.0, 50.0, 60.0, 70.0], 52.0)
    crossed_crps = quantile_crps([70.0, 40.0, 50.0, 60.0, 30.0], 52.0)
    assert crossed_crps > monotonic_crps + 20.0

    assert math.isclose(expected_calibration_error([0.05, 0.95], [0, 1]), 0.05, abs_tol=1e-9)


def test_commit_reveal_cryptographic_verification_and_timing():
    payload = {"prob": 0.6125}
    salt = "deadbeef01234567"
    c_hash = compute_commitment("5MinerA", "pm-1", 3, payload, salt, drand_round=3001)

    valid_commit = CommitEnvelope("5MinerA", "pm-1", 3, c_hash, committed_at=100, drand_round=3001)
    valid_reveal = RevealEnvelope("5MinerA", "pm-1", 3, payload, salt, revealed_at=250, drand_round=3001)
    res = verify_commit_reveal(
        valid_commit, valid_reveal, commit_deadline=200, reveal_deadline=400, expected_drand_round=3001
    )
    assert res.valid and res.reason == "ok"

    tampered = RevealEnvelope("5MinerA", "pm-1", 3, {"prob": 0.62}, salt, revealed_at=250, drand_round=3001)
    assert not verify_commit_reveal(valid_commit, tampered, 200, 400, expected_drand_round=3001).valid

    late_commit = CommitEnvelope("5MinerA", "pm-1", 3, c_hash, committed_at=201, drand_round=3001)
    assert verify_commit_reveal(late_commit, valid_reveal, 200, 400).reason == "late_commit"

    early_reveal = RevealEnvelope("5MinerA", "pm-1", 3, payload, salt, revealed_at=199, drand_round=3001)
    assert verify_commit_reveal(valid_commit, early_reveal, 200, 400).reason == "premature_reveal_before_cutoff"

    late_reveal = RevealEnvelope("5MinerA", "pm-1", 3, payload, salt, revealed_at=401, drand_round=3001)
    assert verify_commit_reveal(valid_commit, late_reveal, 200, 400).reason == "late_reveal"

    # Expected drand round enforcement
    assert (
        verify_commit_reveal(valid_commit, valid_reveal, 200, 400, expected_drand_round=9999).reason
        == "unexpected_drand_round"
    )

    # NaN payload rejected cleanly (cannot serialize strict canonical JSON)
    nan_reveal = RevealEnvelope("5MinerA", "pm-1", 3, {"prob": float("nan")}, salt, revealed_at=250, drand_round=3001)
    assert verify_commit_reveal(valid_commit, nan_reveal, 200, 400).reason == "non_canonical_or_nan_payload"


def test_sybil_cloning_drop_one_task_and_noisy_jitter_negative_ev():
    # Each Sybil clone drops a different task AND adds +-0.008 jitter.
    # Task-ID-aligned intersection must still cluster and crush all 3 clones.
    base = {
        "t1": 0.08,
        "t2": -0.07,
        "t3": 0.09,
        "t4": -0.06,
        "t5": 0.05,
        "t6": -0.08,
        "t7": 0.07,
    }
    residuals = {
        "honest_1": {"t1": 0.03, "t2": 0.04, "t3": -0.05, "t4": 0.02, "t5": -0.04, "t6": 0.06, "t7": -0.02},
        "honest_2": {"t1": -0.06, "t2": -0.02, "t3": 0.04, "t4": 0.07, "t5": 0.03, "t6": -0.01, "t7": -0.05},
        "sybil_a": {k: v + (0.007 if i % 2 == 0 else -0.007) for i, (k, v) in enumerate(base.items()) if k != "t1"},
        "sybil_b": {k: v + (-0.006 if i % 2 == 0 else 0.006) for i, (k, v) in enumerate(base.items()) if k != "t2"},
        "sybil_c": {k: v + (0.004 if i % 2 == 0 else -0.005) for i, (k, v) in enumerate(base.items()) if k != "t3"},
    }
    penalties = compute_sybil_penalties(residuals)
    assert penalties["honest_1"] == 1.0
    assert penalties["honest_2"] == 1.0
    assert penalties["sybil_a"] < 0.30
    assert penalties["sybil_b"] < 0.30
    assert penalties["sybil_c"] < 0.30
    assert penalties["sybil_a"] + penalties["sybil_b"] + penalties["sybil_c"] < 1.0

    # Quantile-only Sybil cloning must also be detected via normalized median residuals
    q_recs = {
        "honest_q": [
            (f"q{i}", [30.0, 40.0, 50.0 + i * 2.0, 62.0, 75.0], [30.0, 40.0, 50.0, 60.0, 70.0], 52.0)
            for i in range(5)
        ],
        "sybil_q1": [
            (f"q{i}", [30.0, 40.0, 55.0 + (3.0 if i % 2 == 0 else -4.0), 65.0, 78.0], [30.0, 40.0, 50.0, 60.0, 70.0], 52.0)
            for i in range(5)
        ],
        "sybil_q2": [
            (f"q{i}", [30.0, 40.0, 55.1 + (3.0 if i % 2 == 0 else -4.0), 65.1, 78.1], [30.0, 40.0, 50.0, 60.0, 70.0], 52.0)
            for i in range(5)
        ],
    }
    q_metrics = score_epoch_miners(binary_records={}, quantile_records=q_recs)
    assert q_metrics["honest_q"].sybil_multiplier == 1.0
    assert q_metrics["sybil_q1"].sybil_multiplier < 0.50
    assert q_metrics["sybil_q2"].sybil_multiplier < 0.50


def test_validator_rejects_malformed_and_nan_reveals_without_crashing():
    engine = BrierNetValidatorEngine(netuid=1)
    bin_task = CalibrationTask(
        task_id="pm-bad-1",
        source="polymarket",
        asset_or_slug="test-bin",
        question="Binary test?",
        task_type="binary",
        market_prob=0.55,
        commit_deadline=100,
        reveal_deadline=200,
        drand_round=77,
    )
    q_task = CalibrationTask(
        task_id="hl-bad-1",
        source="hyperliquid_vol",
        asset_or_slug="BTC",
        question="Quantile test?",
        task_type="quantile",
        market_prob=0.5,
        baseline_quantiles=[25.0, 35.0, 45.0, 58.0, 75.0],
        commit_deadline=100,
        reveal_deadline=200,
        drand_round=78,
    )

    bad_payloads = [
        ("5BadStr", {"prob": "not-a-float"}, {"quantiles": "hello"}),
        ("5BadNone", {"prob": None}, {"quantiles": [1.0, 2.0]}),
        ("5BadBool", {"prob": True}, {"quantiles": [True, 2.0, 3.0, 4.0, 5.0]}),
        ("5BadRange", {"prob": 1.5}, {"quantiles": [10.0, 20.0, 30.0, 40.0, 50.0]}),
    ]

    commits = {}
    reveals = {}
    for hk, bp, qp in bad_payloads:
        salt = "aa11bb22cc33dd44"
        cb = compute_commitment(hk, bin_task.task_id, 1, bp, salt, drand_round=77)
        cq = compute_commitment(hk, q_task.task_id, 1, qp, salt, drand_round=78)
        commits[hk] = {
            bin_task.task_id: CommitEnvelope(hk, bin_task.task_id, 1, cb, committed_at=50, drand_round=77),
            q_task.task_id: CommitEnvelope(hk, q_task.task_id, 1, cq, committed_at=50, drand_round=78),
        }
        reveals[hk] = {
            bin_task.task_id: RevealEnvelope(hk, bin_task.task_id, 1, bp, salt, revealed_at=150, drand_round=77),
            q_task.task_id: RevealEnvelope(hk, q_task.task_id, 1, qp, salt, revealed_at=150, drand_round=78),
        }

    # Also test a NaN reveal whose commitment cannot even match strict canonical JSON
    commits["5BadNaN"] = {
        bin_task.task_id: CommitEnvelope("5BadNaN", bin_task.task_id, 1, "0x" + "11" * 32, committed_at=50, drand_round=77)
    }
    reveals["5BadNaN"] = {
        bin_task.task_id: RevealEnvelope("5BadNaN", bin_task.task_id, 1, {"prob": float("nan")}, "salt", revealed_at=150, drand_round=77)
    }

    metrics, u16, _ = engine.evaluate_epoch(
        epoch=1,
        tasks=[bin_task, q_task],
        commits_by_hotkey=commits,
        reveals_by_hotkey=reveals,
        binary_outcomes={bin_task.task_id: 1},
        quantile_realized={q_task.task_id: 44.0},
    )
    for hk in ("5BadStr", "5BadNone", "5BadBool", "5BadNaN"):
        assert metrics[hk].commit_valid_rate == 0.0
        assert metrics[hk].weight == 0.0
        assert u16[hk] == 0


def test_selective_reveal_refusal_penalized_strictly_worse():
    # Miner who withholds 2 losing binary reveals must NOT beat an honest miner who reveals all 6
    honest_recs = [
        ("t1", 0.75, 0.55, 1),
        ("t2", 0.75, 0.55, 1),
        ("t3", 0.75, 0.55, 1),
        ("t4", 0.75, 0.55, 1),
        ("t5", 0.62, 0.55, 0),
        ("t6", 0.62, 0.55, 0),
    ]
    cherry_recs = honest_recs[:4]  # refuses to reveal t5, t6

    metrics = score_epoch_miners(
        binary_records={"honest": honest_recs, "cherry": cherry_recs},
        commit_validity={"honest": 1.0, "cherry": 4.0 / 6.0},
        missing_binary_counts={"honest": 0, "cherry": 2},
    )
    assert metrics["honest"].avg_brier < metrics["cherry"].avg_brier
    assert metrics["honest"].composite_score > 0.0
    assert metrics["cherry"].composite_score == 0.0
    assert metrics["honest"].weight == 1.0
    assert metrics["cherry"].weight == 0.0


def test_miner_cutoff_multi_validator_isolation_and_idempotent_reveal():
    now = [1_000]
    miner = BrierNetMinerNode(QuantitativeCalibratorMiner("5MinerNode1"), clock=lambda: now[0])
    task = CalibrationTask(
        task_id="pm-iso-1",
        source="polymarket",
        asset_or_slug="nvda",
        question="Will NVDA beat?",
        market_prob=0.62,
        commit_deadline=1_200,
        reveal_deadline=1_500,
        drand_round=501,
    )

    # Validator A & B send commits concurrently (plus a malformed dict that must be ignored safely)
    syn_a = CalibrationCommitSynapse(
        epoch=4,
        tasks=[task.model_dump(), {"broken": "task"}],
        commit_deadline=1_200,
        drand_round=501,
    )
    syn_a.dendrite = SimpleNamespace(hotkey="5ValidatorA")
    res_a = miner.handle_commit(syn_a)
    assert "pm-iso-1" in res_a.commitments

    syn_b = CalibrationCommitSynapse(epoch=4, tasks=[task.model_dump()], commit_deadline=1_200, drand_round=501)
    syn_b.dendrite = SimpleNamespace(hotkey="5ValidatorB")
    res_b = miner.handle_commit(syn_b)
    assert "pm-iso-1" in res_b.commitments
    assert res_a.commitments["pm-iso-1"] != res_b.commitments["pm-iso-1"]  # isolated salts

    # Premature reveal BEFORE commit_deadline (1199 < 1200) MUST return empty
    now[0] = 1_199
    early_rev = CalibrationRevealSynapse(epoch=4, task_ids=["pm-iso-1"], reveal_deadline=1_500, drand_round=501)
    early_rev.dendrite = SimpleNamespace(hotkey="5ValidatorA")
    assert miner.handle_reveal(early_rev).reveals == {}

    # After commit_deadline, repeated reveals are idempotent (not destroyed by .pop())
    now[0] = 1_250
    rev_a1 = CalibrationRevealSynapse(epoch=4, task_ids=["pm-iso-1"], reveal_deadline=1_500, drand_round=501)
    rev_a1.dendrite = SimpleNamespace(hotkey="5ValidatorA")
    out_a1 = miner.handle_reveal(rev_a1).reveals

    rev_a2 = CalibrationRevealSynapse(epoch=4, task_ids=["pm-iso-1"], reveal_deadline=1_500, drand_round=501)
    rev_a2.dendrite = SimpleNamespace(hotkey="5ValidatorA")
    out_a2 = miner.handle_reveal(rev_a2).reveals
    assert out_a1 == out_a2 and "pm-iso-1" in out_a1

    # Verify commitment cryptographic match for both isolated validators
    rev_b = CalibrationRevealSynapse(epoch=4, task_ids=["pm-iso-1"], reveal_deadline=1_500, drand_round=501)
    rev_b.dendrite = SimpleNamespace(hotkey="5ValidatorB")
    out_b = miner.handle_reveal(rev_b).reveals
    assert out_a1["pm-iso-1"]["salt"] != out_b["pm-iso-1"]["salt"]

    for val_commit, val_reveal in ((res_a.commitments["pm-iso-1"], out_a1["pm-iso-1"]), (res_b.commitments["pm-iso-1"], out_b["pm-iso-1"])):
        chk = verify_commit_reveal(
            CommitEnvelope("5MinerNode1", "pm-iso-1", 4, val_commit, committed_at=1_000, drand_round=501),
            RevealEnvelope("5MinerNode1", "pm-iso-1", 4, val_reveal["payload"], val_reveal["salt"], revealed_at=1_250, drand_round=501),
            commit_deadline=1_200,
            reveal_deadline=1_500,
            expected_drand_round=501,
        )
        assert chk.valid


def test_merkle_proof_odd_promotion_matches_solidity_golden_root():
    # Exact 3 leaves used in `contracts/test/BrierNetAuditRegistry.t.sol`
    leaves = [
        '{"hotkey":"5HonestQuant001","weight_u16":32000}',
        '{"hotkey":"5HonestBayes002","weight_u16":25000}',
        '{"hotkey":"5LazyEcho003","weight_u16":8535}',
    ]
    h0 = hashlib.sha256(b"\x00" + leaves[0].encode("utf-8")).digest()
    h1 = hashlib.sha256(b"\x00" + leaves[1].encode("utf-8")).digest()
    h2 = hashlib.sha256(b"\x00" + leaves[2].encode("utf-8")).digest()
    n01 = hashlib.sha256(b"\x01" + h0 + h1).digest()
    expected_root = "0x" + hashlib.sha256(b"\x01" + n01 + h2).hexdigest()

    root = compute_merkle_root(leaves)
    assert root == expected_root

    # Leaf 1 proof matches Solidity: [h0 (left => bit0=1), h2 (right => bit1=0)] => sideFlags = 1
    r1, p1, f1 = generate_merkle_proof(leaves, 1)
    assert r1 == expected_root and len(p1) == 2 and f1 == 1
    assert verify_merkle_proof(r1, leaves[1], p1, f1)
    assert not verify_merkle_proof(r1, leaves[1], p1, 5)  # high-bit replay rejected
    assert not verify_merkle_proof("0x" + "00" * 32, leaves[1], p1, f1)  # zero root rejected

    # Odd-promoted leaf 2 proof matches Solidity: [n01 (left => bit0=1)], length 1 => sideFlags = 1
    r2, p2, f2 = generate_merkle_proof(leaves, 2)
    assert r2 == expected_root and len(p2) == 1 and f2 == 1
    assert verify_merkle_proof(r2, leaves[2], p2, f2)
    assert not verify_merkle_proof(r2, leaves[2], p2, 3)

    # Single-leaf proof (empty proof, sideFlags = 0)
    task_leaves = ['{"market_prob":0.5,"outcome":1,"task_id":"t1"}']
    rt, pt, ft = generate_merkle_proof(task_leaves, 0)
    assert pt == [] and ft == 0
    assert verify_merkle_proof(rt, task_leaves[0], pt, ft)
    assert not verify_merkle_proof(rt, task_leaves[0], pt, 1)


def test_og_storage_artifact_sha256_matches_bundle_digest(tmp_path):
    u16 = weights_to_u16({"hk1": 0.6, "hk2": 0.4})
    assert u16["hk1"] + u16["hk2"] in (65534, 65535, 65536)

    bundle = build_epoch_audit_bundle(
        epoch=5,
        netuid=1,
        tasks=[{"task_id": "t1", "market_prob": 0.5, "outcome": 1}],
        scores=[{"hotkey": "hk1", "avg_brier": 0.14}],
        weights_u16=u16,
    )
    assert bundle["tasks_merkle_root"].startswith("0x")
    assert bundle["weights_merkle_root"].startswith("0x")
    assert bundle["bundle_sha256"].startswith("0x") and len(bundle["bundle_sha256"]) == 66

    saved_path = write_og_storage_artifact(bundle, tmp_path)
    file_digest = "0x" + hashlib.sha256(saved_path.read_bytes()).hexdigest()
    assert file_digest == bundle["bundle_sha256"]

    call_params = format_registry_call_params(bundle)
    assert call_params["bundleSha256"] == bundle["bundle_sha256"]
    assert call_params["netuid"] == 1 and call_params["epochId"] == 5


def test_ema_new_hotkey_warmup_and_offline_decay():
    engine = BrierNetValidatorEngine(netuid=1, ema_alpha=0.5)
    task = CalibrationTask(
        task_id="t-ema",
        source="polymarket",
        asset_or_slug="btc",
        question="BTC up?",
        market_prob=0.5,
        commit_deadline=100,
        reveal_deadline=200,
        drand_round=1,
    )

    def _pair(hk: str, prob: float, ep: int):
        salt = f"salt{ep}{hk}"
        c = compute_commitment(hk, task.task_id, ep, {"prob": prob}, salt, drand_round=1)
        return (
            {task.task_id: CommitEnvelope(hk, task.task_id, ep, c, committed_at=50, drand_round=1)},
            {task.task_id: RevealEnvelope(hk, task.task_id, ep, {"prob": prob}, salt, revealed_at=150, drand_round=1)},
        )

    c1a, r1a = _pair("5A", 0.80, 1)
    c1b, r1b = _pair("5B", 0.70, 1)
    engine.evaluate_epoch(1, [task], {"5A": c1a, "5B": c1b}, {"5A": r1a, "5B": r1b}, {"t-ema": 1}, {})
    ema_b_ep1 = engine.ema_scores["5B"]
    assert ema_b_ep1 > 0.0

    # Epoch 2: 5B goes offline -> EMA must decay strictly (by 1 - alpha = 0.5x)
    c2a, r2a = _pair("5A", 0.80, 2)
    engine.evaluate_epoch(2, [task], {"5A": c2a}, {"5A": r2a}, {"t-ema": 1}, {})
    assert math.isclose(engine.ema_scores["5B"], ema_b_ep1 * 0.5, rel_tol=1e-6)

    # Epoch 3: newcomer 5C enters -> starts EMA from 0.0 (capped at <= alpha * 1.0)
    c3a, r3a = _pair("5A", 0.80, 3)
    c3c, r3c = _pair("5C", 0.90, 3)
    engine.evaluate_epoch(3, [task], {"5A": c3a, "5C": c3c}, {"5A": r3a, "5C": r3c}, {"t-ema": 1}, {})
    assert engine.ema_scores["5C"] <= 0.5 + 1e-9


def test_multi_epoch_benchmark_honest_miners_dominate_adversaries():
    res = run_full_benchmark(epochs=8, include_live_feeds=False)
    lb = {r["label"]: r for r in res["leaderboard"]}

    top2 = [r["label"] for r in res["leaderboard"][:2]]
    assert set(top2) == {"QuantCalibrator-v1", "BayesianEnsemble-v1"}

    assert lb["QuantCalibrator-v1"]["yuma_weight"] > lb["MarketEcho-Lazy"]["yuma_weight"] * 2.0
    assert lb["QuantCalibrator-v1"]["yuma_weight"] > lb["Overconfident-Gambler"]["yuma_weight"] * 5.0

    sybil_combined = (
        lb["Sybil-Clone-A"]["yuma_weight"]
        + lb["Sybil-Clone-B"]["yuma_weight"]
        + lb["Sybil-Clone-C"]["yuma_weight"]
    )
    assert lb["Sybil-Clone-A"]["sybil_multiplier"] < 0.30
    assert sybil_combined < lb["QuantCalibrator-v1"]["yuma_weight"] * 0.15

    total_w = sum(r["yuma_weight"] for r in res["leaderboard"])
    assert math.isclose(total_w, 1.0, abs_tol=1e-3)
    for r in res["leaderboard"]:
        assert 0 <= r["yuma_weight_u16"] <= 65535


def test_bittensor_axon_attach_signatures():
    """Verify exact signature & typing.Tuple[bool, str] parity with bittensor.core.axon.Axon.attach."""
    miner = BrierNetMinerNode(QuantitativeCalibratorMiner("5MinerSigCheck"))
    fake_meta = SimpleNamespace(hotkeys=["5AuthVal", "5NoPermit"], validator_permit=[True, False])
    bl_commit, bl_reveal = make_validator_blacklists(fake_meta)

    sig_c = inspect.signature(miner.handle_commit)
    sig_r = inspect.signature(miner.handle_reveal)
    assert sig_c.parameters["synapse"].annotation is CalibrationCommitSynapse
    assert sig_r.parameters["synapse"].annotation is CalibrationRevealSynapse

    expected_bl_c = inspect.Signature(
        [
            inspect.Parameter(
                "synapse", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=CalibrationCommitSynapse
            )
        ],
        return_annotation=Tuple[bool, str],  # noqa: UP006
    )
    expected_bl_r = inspect.Signature(
        [
            inspect.Parameter(
                "synapse", inspect.Parameter.POSITIONAL_OR_KEYWORD, annotation=CalibrationRevealSynapse
            )
        ],
        return_annotation=Tuple[bool, str],  # noqa: UP006
    )
    assert inspect.signature(bl_commit) == expected_bl_c
    assert inspect.signature(bl_reveal) == expected_bl_r

    # Functional permit verification
    syn_ok = CalibrationCommitSynapse(epoch=1, dendrite=SimpleNamespace(hotkey="5AuthVal"))
    syn_no = CalibrationCommitSynapse(epoch=1, dendrite=SimpleNamespace(hotkey="5NoPermit"))
    syn_unreg = CalibrationRevealSynapse(epoch=1, dendrite=SimpleNamespace(hotkey="5Unknown"))
    assert bl_commit(syn_ok)[0] is False
    assert bl_commit(syn_no)[0] is True
    assert bl_reveal(syn_unreg)[0] is True


def test_zero_skill_echo_sybil_farming_exact_and_noisy_crushed():
    """10 exact OR 10 noisy (+-0.005) zero-skill market-echo Sybil clones cannot steal emission."""

    class _NoisyEchoMiner(BaseCalibrationMiner):
        def __init__(self, hk: str, seed: int) -> None:
            super().__init__(hotkey=hk, label=hk, archetype="lazy_echo")
            self._rng = random.Random(seed)

        def predict(self, task: CalibrationTask):
            if task.task_type == "quantile":
                base = task.baseline_quantiles or [25.0, 35.0, 45.0, 58.0, 75.0]
                return {"quantiles": [round(q * (1.0 + self._rng.uniform(-0.004, 0.004)), 3) for q in base]}
            p = max(0.02, min(0.98, task.market_prob + self._rng.uniform(-0.005, 0.005)))
            return {"prob": round(p, 6)}

    for mode in ("exact", "noisy"):
        honest = [
            QuantitativeCalibratorMiner("5HonestQ"),
            BayesianEnsembleMiner("5HonestB"),
        ]
        if mode == "exact":
            echoes: list[BaseCalibrationMiner] = [BaselineEchoMiner(f"5Echo{i}") for i in range(10)]
        else:
            echoes = [_NoisyEchoMiner(f"5NoisyEcho{i}", seed=700 + i) for i in range(10)]

        engine = BrierNetValidatorEngine(netuid=1, ema_alpha=0.35)
        last_metrics = {}
        for ep in range(1, 9):
            tasks, bin_out, q_out = generate_benchmark_epoch(epoch=ep, n_binary=24, n_quantile=6)
            commits = {}
            reveals = {}
            for m in honest + echoes:
                commits[m.hotkey] = {}
                reveals[m.hotkey] = {}
                for t in tasks:
                    payload = m.predict(t)
                    salt = f"s{ep}{m.hotkey}{t.task_id}"
                    c = compute_commitment(m.hotkey, t.task_id, ep, payload, salt, drand_round=t.drand_round)
                    commits[m.hotkey][t.task_id] = CommitEnvelope(
                        m.hotkey, t.task_id, ep, c, committed_at=t.commit_deadline - 10, drand_round=t.drand_round
                    )
                    reveals[m.hotkey][t.task_id] = RevealEnvelope(
                        m.hotkey, t.task_id, ep, payload, salt, revealed_at=t.commit_deadline + 10, drand_round=t.drand_round
                    )
            last_metrics, _, _ = engine.evaluate_epoch(ep, tasks, commits, reveals, bin_out, q_out)

        echo_total = sum(last_metrics[m.hotkey].weight for m in echoes)
        honest_total = last_metrics["5HonestQ"].weight + last_metrics["5HonestB"].weight
        assert honest_total > 0.98, f"{mode}: honest_total={honest_total}"
        assert echo_total < 0.02, f"{mode}: echo_total={echo_total}"


def test_selective_reveal_losing_95_percent_bet_cannot_profit():
    """Withholding a single losing 0.95 bet (y=0) among 21 tasks is strictly worse than revealing it."""
    normal = [(f"t{i}", 0.72, 0.55, 1 if i % 4 != 0 else 0) for i in range(20)]
    losing_bet = ("t_loss", 0.95, 0.55, 0)

    metrics = score_epoch_miners(
        binary_records={"honest": normal + [losing_bet], "withholder": normal},
        commit_validity={"honest": 1.0, "withholder": 20.0 / 21.0},
        missing_binary_counts={"honest": 0, "withholder": 1},
    )
    assert metrics["honest"].avg_brier < metrics["withholder"].avg_brier
    assert metrics["honest"].avg_log_skill > metrics["withholder"].avg_log_skill
    assert metrics["honest"].composite_score >= metrics["withholder"].composite_score


def test_build_reveal_envelopes_immune_to_malicious_drand_round():
    """Malformed drand_round values (None, str, bool, NaN) never crash the validator epoch."""
    task = CalibrationTask(
        task_id="pm-dos-1",
        source="polymarket",
        asset_or_slug="btc",
        question="BTC > 100k?",
        market_prob=0.55,
        commit_deadline=100,
        reveal_deadline=200,
        drand_round=88,
    )
    salt = "0123456789abcdef"
    good_payload = {"prob": 0.60}
    good_c = compute_commitment("5Good", task.task_id, 1, good_payload, salt, drand_round=88)

    hotkeys = ["5Good", "5BadNone", "5BadStr", "5BadBool", "5BadNaN", "5BadType"]
    responses = [
        SimpleNamespace(reveals={"pm-dos-1": {"payload": good_payload, "salt": salt, "drand_round": 88}}),
        SimpleNamespace(reveals={"pm-dos-1": {"payload": {"prob": 0.5}, "salt": "x", "drand_round": None}}),
        SimpleNamespace(reveals={"pm-dos-1": {"payload": {"prob": 0.5}, "salt": "x", "drand_round": "bad"}}),
        SimpleNamespace(reveals={"pm-dos-1": {"payload": {"prob": 0.5}, "salt": "x", "drand_round": True}}),
        SimpleNamespace(reveals={"pm-dos-1": {"payload": {"prob": 0.5}, "salt": "x", "drand_round": float("nan")}}),
        SimpleNamespace(reveals={"pm-dos-1": "not-even-a-dict"}),
    ]
    reveals = build_reveal_envelopes(epoch=1, tasks=[task], hotkeys=hotkeys, reveal_responses=responses, reveal_ts=150)
    assert reveals["5Good"]["pm-dos-1"].drand_round == 88
    for bad_hk in ("5BadNone", "5BadStr", "5BadBool", "5BadNaN", "5BadType"):
        assert reveals[bad_hk]["pm-dos-1"].drand_round == -1

    # End-to-end evaluate_epoch accepts 5Good and rejects all 5 bad peers without crashing
    commits = {
        "5Good": {"pm-dos-1": CommitEnvelope("5Good", "pm-dos-1", 1, good_c, committed_at=50, drand_round=88)},
        **{
            hk: {"pm-dos-1": CommitEnvelope(hk, "pm-dos-1", 1, "0x" + "aa" * 32, committed_at=50, drand_round=88)}
            for hk in ("5BadNone", "5BadStr", "5BadBool", "5BadNaN", "5BadType")
        },
    }
    engine = BrierNetValidatorEngine(netuid=1)
    metrics, u16, _ = engine.evaluate_epoch(1, [task], commits, reveals, {"pm-dos-1": 1}, {})
    assert metrics["5Good"].commit_valid_rate == 1.0 and u16["5Good"] == 65535
    for bad_hk in ("5BadNone", "5BadStr", "5BadBool", "5BadNaN", "5BadType"):
        assert metrics[bad_hk].commit_valid_rate == 0.0 and u16[bad_hk] == 0
