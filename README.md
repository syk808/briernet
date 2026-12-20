# BrierNet — Bittensor Calibration & Tail-Risk Subnet (+ 0G Galileo Audit Bridge)

**Live Interactive Dashboard**: https://syk808.github.io/briernet/
**Primary Track**: 2026 Bittensor Global Hackathon — Track 1 (Build a Subnet) — **Live & Active on Bittensor Testnet (`wss://test.finney.opentensor.ai:443`) as `NetUID 711`** (subnet extrinsic `8652833-5`; **4 live UIDs** — UID 0 validator + UIDs 1–3 miners via `8652838-7`, `8701952-6`, `8701953-9`; **emission live** via `start_call` at `FirstEmissionBlockNumber = 8701955`, tx `0x0d3d921d6d1a007be1a0b985fa149c8c4da455420d00d063464d489f763cf482`; **drand CRv4 timelocked Yuma weights committed** via `commit_timelocked_weights` extrinsic `8701974-6`, tx `0xb47e25b2bb414aebdd01ac604ce459179c6f505795c2d26912f1df2567915037`, drand reveal round `34988951`, weights `[33432, 31852, 251]` across UIDs `[1, 2, 3]`)
**Modular Audit Bridge**: 0G Bridge by AKINDO — Live & Exact-Match Verified on **0G Galileo Testnet (`16602`)**: [`0xf60c1725c854cb5C7a113BB63801631a715e42bA`](https://chainscan-galileo.0g.ai/address/0xf60c1725c854cb5C7a113BB63801631a715e42bA) ([deploy tx](https://chainscan-galileo.0g.ai/tx/0x98cbcf15e052d25f7595b6c78e7c0d340873f61af10cdccd668ebd854c0aff73))

BrierNet is a Bittensor subnet whose miners compete to produce **calibrated, manipulation-resistant probability distributions and volatility quantiles** for live **Polymarket** prediction markets and **Hyperliquid** perpetual futures regimes, anchored into an immutable SHA-256 Merkle audit registry on **0G Galileo Testnet (`16602`)**.

## Incentive Mechanism & Anti-Gaming Proofs

BrierNet closes four classic forecasting-subnet exploits by design:

1. **Two-Phase Cryptographic Commit-Reveal & Settlement Queue (`briernet/commit_reveal.py`, `briernet/neurons/miner.py`, `briernet/neurons/validator.py`, `briernet/feeds.py`)**:
   - Miners seal `sha256("briernet-commit-v1|hotkey|task_id|epoch|drand_round|canonical_payload|salt")` prior to `commit_deadline`, enforce cutoff locally inside `handle_reveal`, isolate concurrent validators by `(validator_hotkey, epoch, task_id)`, and expose exact Bittensor `Axon.attach`-compatible typed signatures.
   - Validators reject malformed/NaN payloads or spoofed `drand_round` values without aborting the epoch, penalize missing binary reveals at true worst-case loss (`Brier = 1.0`, `Log = ln(1e-3)`), queue live Commit-Reveal rounds until Polymarket/Hyperliquid markets settle (`resolve_pending_outcomes`), and submit weights via `subtensor.set_weights` (auto-routing through Bittensor Commit-Reveal weights when enabled on-chain).
2. **Strictly Proper Epoch-Level Scoring + EMA-Before-Power-Law (`briernet/scoring.py`, `briernet/neurons/validator.py`)**:
   - Avoids the **Per-Task BSS Ratio Jensen Exploit** by computing epoch-aggregated **Brier Skill Score**, epoch-aggregated clipped **Log Score delta** (bounded to `[-1, 1]`), **Pinball-Loss Quantile CRPS** (`q10..q90`, with explicit crossing penalty), and 5-bin epoch **Expected Calibration Error (ECE)**, gating base accuracy strictly on positive `skill_blend` and smoothing raw composite scores via EMA before power-law normalization.
3. **Zero-Floor Power-Law Yuma Weights + Task-Aligned Anti-Sybil Detection**:
   - Avoids the **Softmax-Floor Sybil Exploit** and **Zero-Skill Echo Sybil Farming** by combining skill-gated zero-floor power-law weights (`w_i ~ ema_i^2.5`) with task-ID-aligned residual clustering (`cosine >= 0.965` and `L1 <= 0.014`, plus near-baseline L1 echo clustering) across `>= 4` shared binary and normalized quantile tasks (`1 / k^1.25` cluster dampening).
   - Cloning a model across `k` hotkeys monotonically crushes combined cluster share as `k / k^(1.25 * p) = k^-2.125 -> 0`; exact and noisy (`±0.005`) zero-skill echo rings earn `~0.0%`.
   - *Security boundary*: Commit-Reveal prevents peers from seeing honest forecasts before sealing (mitigating blind griefing); live Subtensor validator permits, Axon blacklists, and stake-weighted registration raise the economic cost of Sybil flooding.
4. **Cross-Chain Verifiable 0G Audit Trail (`contracts/BrierNetAuditRegistry.sol`, `briernet/og_bridge.py`)**:
   - Every scored epoch produces domain-separated odd-promoted SHA-256 Merkle roots (`0x00 || leaf`, `0x01 || left || right`, immune to CVE-2012-2459 odd-leaf duplication and high-bit `sideFlags` replay) and a canonical JSON audit artifact (`sha256(file_bytes) == bundle_sha256`, ready for 0G Storage upload) verifiable on-chain on **0G Galileo Testnet (`16602`)**.

## Verified 8-Epoch Benchmark Results

- Honest independent models (`QuantCalibrator-v1` `50.6%` + `BayesianEnsemble-v1` `48.2%`) capture **98.8%** of Yuma Consensus weights.
- 3-hotkey Sybil copycat ring (`Sybil-Clone-A/B/C`) is detected (`0.25x` multiplier) and crushed to **1.2% combined** (`u16 = 253 / 252 / 250`).
- Lazy market echo (`MarketEcho-Lazy`, `BSS = +0.000`) and overconfident tail gambler (`Overconfident-Gambler`, `BSS = -0.208`) are both driven to **0.0%** (`u16 = 0`).
- 10 exact OR 10 noisy (`±0.005`) zero-skill market-echo Sybil clones earn **`< 2%` combined** (`~0.0%` verified in `pytest`).

## Quickstart

```bash
# 1. Install & run linter + full unit / Commit-Reveal / anti-Sybil / Merkle parity test suite
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
ruff check briernet tests
pytest -v

# 2. Run 8-epoch benchmark with live Polymarket Gamma + Hyperliquid Info + 0G Galileo probe
briernet-sim --epochs 8 --live --out docs/data/briernet_live_snapshot.json --audit-dir artifacts/og_storage

# 3. Run Solidity SHA-256 Merkle Registry tests (0G Galileo 16602)
cd contracts && forge test -vv
```

## Testnet Deployment Commands (Bittensor Testnet + 0G Galileo)

```bash
# A) Bittensor Testnet (wss://test.finney.opentensor.ai:443 — Live NetUID 711)
pip install -e ".[bittensor]"
# Start miner & validator pointing to live NetUID 711 (or your own registered NetUID):
briernet-miner --network test --netuid 711 --wallet-name briernet_owner --wallet-hotkey miner1
briernet-validator --network test --netuid 711 --wallet-name briernet_owner --wallet-hotkey validator

# B) 0G Galileo Testnet (Chain ID 16602, RPC https://evmrpc-testnet.0g.ai)
# Claim free 0G testnet tokens at https://faucet.0g.ai, then deploy:
cd contracts && PRIVATE_KEY=0x<TESTNET_KEY> forge script script/DeployAuditRegistry.s.sol:DeployAuditRegistry --rpc-url og_galileo --broadcast
```
