"""BrierNet Bittensor Miner Neuron (authenticated two-phase Commit-Reveal over Axon).

Security properties:
- Keys pending commitments by `(validator_hotkey, epoch, task_id)` so concurrent validators
  cannot overwrite salts or interfere with each other.
- Enforces `now >= commit_deadline` inside `handle_reveal` so no peer can steal plaintext
  forecasts before cutoff.
- Never destroys pending state via `.pop()` on reveal (retries/multi-read safe), pruning
  expired entries strictly after `reveal_deadline + retention_buffer`.
- Binds Axon `blacklist_fn` verifying registered validator permits on Subtensor.
"""

import argparse
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Tuple  # noqa: UP035 - Bittensor Axon.attach checks exact typing.Tuple[bool, str]

from pydantic import ValidationError

from briernet.commit_reveal import compute_commitment, generate_salt
from briernet.miners.models import (
    BaseCalibrationMiner,
    BayesianEnsembleMiner,
    QuantitativeCalibratorMiner,
)
from briernet.protocol import (
    BITTENSOR_AVAILABLE,
    CalibrationCommitSynapse,
    CalibrationRevealSynapse,
    CalibrationTask,
)

logger = logging.getLogger("briernet.miner")

MAX_TASKS_PER_ROUND = 64
RETENTION_BUFFER_SEC = 3_600


@dataclass(frozen=True)
class _PendingForecast:
    payload: dict
    salt: str
    drand_round: int
    commit_deadline: int
    reveal_deadline: int


def _caller_hotkey(synapse: object) -> str:
    dendrite = getattr(synapse, "dendrite", None)
    hk = getattr(dendrite, "hotkey", None) if dendrite is not None else None
    return str(hk) if hk else "local-validator"


def make_validator_blacklists(metagraph: object):
    """Build separate typed blacklist functions matching Bittensor Axon.attach exact signature checks.

    `bittensor.core.axon.Axon.attach` asserts exact parameter annotation equality with each
    Synapse class and `return_annotation == typing.Tuple[bool, str]`.
    """

    def _check_permit(synapse: object) -> Tuple[bool, str]:  # noqa: UP006
        caller = _caller_hotkey(synapse)
        hotkeys = getattr(metagraph, "hotkeys", [])
        if caller not in hotkeys:
            return True, f"Unregistered hotkey {caller}"
        uid = hotkeys.index(caller)
        permits = getattr(metagraph, "validator_permit", [])
        if uid >= len(permits) or not bool(permits[uid]):
            return True, f"Caller uid={uid} lacks validator permit"
        return False, "Authorized validator"

    def blacklist_commit(synapse: CalibrationCommitSynapse) -> Tuple[bool, str]:  # noqa: UP006
        return _check_permit(synapse)

    def blacklist_reveal(synapse: CalibrationRevealSynapse) -> Tuple[bool, str]:  # noqa: UP006
        return _check_permit(synapse)

    return blacklist_commit, blacklist_reveal


class BrierNetMinerNode:
    """Stateful two-phase Commit-Reveal miner serving authenticated validator synapses."""

    def __init__(
        self,
        strategy: BaseCalibrationMiner,
        clock: Callable[[], int] | None = None,
    ) -> None:
        self.strategy = strategy
        self._clock = clock or (lambda: int(time.time()))
        # (validator_hotkey, epoch, task_id) -> _PendingForecast
        self._pending: dict[tuple[str, int, str], _PendingForecast] = {}

    def _prune_expired(self, now: int) -> None:
        expired = [
            key
            for key, entry in self._pending.items()
            if entry.reveal_deadline > 0 and now > entry.reveal_deadline + RETENTION_BUFFER_SEC
        ]
        for key in expired:
            self._pending.pop(key, None)

    def handle_commit(self, synapse: CalibrationCommitSynapse) -> CalibrationCommitSynapse:
        now = self._clock()
        self._prune_expired(now)

        caller = _caller_hotkey(synapse)
        commitments: dict[str, str] = {}

        for raw_task in synapse.tasks[:MAX_TASKS_PER_ROUND]:
            try:
                task = CalibrationTask(**raw_task) if isinstance(raw_task, dict) else raw_task
            except (ValidationError, TypeError):
                continue

            commit_deadline = int(task.commit_deadline or synapse.commit_deadline)
            reveal_deadline = int(task.reveal_deadline or (commit_deadline + 300))
            if commit_deadline > 0 and now > commit_deadline:
                continue

            key = (caller, int(synapse.epoch), task.task_id)
            # Idempotent re-query returns existing commitment without mutating salt
            existing = self._pending.get(key)
            if existing is not None:
                commit_hex = compute_commitment(
                    hotkey=self.strategy.hotkey,
                    task_id=task.task_id,
                    epoch=synapse.epoch,
                    payload=existing.payload,
                    salt=existing.salt,
                    drand_round=existing.drand_round,
                )
                commitments[task.task_id] = commit_hex
                continue

            payload = self.strategy.predict(task)
            salt = generate_salt(16)
            drand_round = int(task.drand_round or synapse.drand_round)
            commit_hex = compute_commitment(
                hotkey=self.strategy.hotkey,
                task_id=task.task_id,
                epoch=synapse.epoch,
                payload=payload,
                salt=salt,
                drand_round=drand_round,
            )
            self._pending[key] = _PendingForecast(
                payload=payload,
                salt=salt,
                drand_round=drand_round,
                commit_deadline=commit_deadline,
                reveal_deadline=reveal_deadline,
            )
            commitments[task.task_id] = commit_hex

        synapse.commitments = commitments
        synapse.miner_version = "briernet-0.1.0"
        return synapse

    def handle_reveal(self, synapse: CalibrationRevealSynapse) -> CalibrationRevealSynapse:
        now = self._clock()
        caller = _caller_hotkey(synapse)
        reveals: dict[str, dict] = {}

        for tid in synapse.task_ids[:MAX_TASKS_PER_ROUND]:
            entry = self._pending.get((caller, int(synapse.epoch), str(tid)))
            if entry is None:
                continue
            # Refuse premature reveal before commit_deadline to prevent pre-cutoff forecast theft
            if entry.commit_deadline > 0 and now < entry.commit_deadline:
                continue
            reveals[str(tid)] = {
                "payload": entry.payload,
                "salt": entry.salt,
                "drand_round": entry.drand_round,
            }

        synapse.reveals = reveals
        return synapse


def main() -> None:
    parser = argparse.ArgumentParser(description="Run BrierNet Bittensor Miner Neuron")
    parser.add_argument("--netuid", type=int, default=711, help="Bittensor Subnet NetUID")
    parser.add_argument("--network", type=str, default="test", help="Subtensor network (test|finney|local)")
    parser.add_argument("--wallet-name", type=str, default="briernet_miner")
    parser.add_argument("--wallet-hotkey", type=str, default="default")
    parser.add_argument("--axon-port", type=int, default=8091)
    parser.add_argument("--strategy", choices=["quant", "bayesian"], default="quant")
    parser.add_argument("--dry-run", action="store_true", help="Run local Commit-Reveal self-check")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.dry_run or not BITTENSOR_AVAILABLE:
        fake_now = [1_800_000_000]
        hotkey = f"5DryRunMiner_{args.strategy}"
        strat: BaseCalibrationMiner = (
            QuantitativeCalibratorMiner(hotkey)
            if args.strategy == "quant"
            else BayesianEnsembleMiner(hotkey)
        )
        node = BrierNetMinerNode(strat, clock=lambda: fake_now[0])
        sample_task = CalibrationTask(
            task_id="pm-dry-1",
            source="polymarket",
            asset_or_slug="nvda-close",
            question="Will NVDA close >= $145?",
            market_prob=0.61,
            volume_24h_usd=250_000.0,
            commit_deadline=fake_now[0] + 300,
            reveal_deadline=fake_now[0] + 600,
            drand_round=1001,
        )
        c_syn = node.handle_commit(
            CalibrationCommitSynapse(
                epoch=1,
                tasks=[sample_task.model_dump()],
                commit_deadline=sample_task.commit_deadline,
                drand_round=1001,
            )
        )
        # Advance clock past commit_deadline before reveal
        fake_now[0] += 310
        r_syn = node.handle_reveal(
            CalibrationRevealSynapse(epoch=1, task_ids=["pm-dry-1"], drand_round=1001)
        )
        logger.info("Dry-run Commit: %s", c_syn.commitments)
        logger.info("Dry-run Reveal: %s", r_syn.reveals)
        return

    import bittensor as bt  # type: ignore

    wallet_cls = getattr(bt, "Wallet", bt.wallet)
    subtensor_cls = getattr(bt, "Subtensor", bt.subtensor)
    axon_cls = getattr(bt, "Axon", bt.axon)

    wallet = wallet_cls(name=args.wallet_name, hotkey=args.wallet_hotkey)
    subtensor = subtensor_cls(network=args.network)
    metagraph = subtensor.metagraph(netuid=args.netuid)
    hotkey = wallet.hotkey.ss58_address
    strat = (
        QuantitativeCalibratorMiner(hotkey)
        if args.strategy == "quant"
        else BayesianEnsembleMiner(hotkey)
    )
    node = BrierNetMinerNode(strat)

    blacklist_commit, blacklist_reveal = make_validator_blacklists(metagraph)

    axon = axon_cls(wallet=wallet, port=args.axon_port)
    axon.attach(forward_fn=node.handle_commit, blacklist_fn=blacklist_commit).attach(
        forward_fn=node.handle_reveal, blacklist_fn=blacklist_reveal
    )
    axon.serve(netuid=args.netuid, subtensor=subtensor)
    axon.start()
    logger.info("BrierNet Miner serving netuid=%d network=%s hotkey=%s", args.netuid, args.network, hotkey)

    try:
        while True:
            time.sleep(60)
            metagraph.sync(subtensor=subtensor)
    except KeyboardInterrupt:
        axon.stop()


if __name__ == "__main__":
    main()
