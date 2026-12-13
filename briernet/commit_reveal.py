"""Cryptographic Commit-Reveal & Domain-Separated SHA-256 Merkle Audit primitives for BrierNet.

Prevents forecast copying between miners AND binds every scored epoch into a deterministic
SHA-256 Merkle root verifiable on-chain in `contracts/BrierNetAuditRegistry.sol` (0G Galileo 16602).

Merkle tree construction uses odd-node promotion (no odd-leaf self-duplication, immune to
CVE-2012-2459 phantom-leaf attacks) and domain separation (`0x00 || leaf`, `0x01 || left || right`).
"""

from __future__ import annotations

import hashlib
import json
import secrets
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

COMMIT_DOMAIN = "briernet-commit-v1"


def canonical_json(obj: Any) -> str:
    """Deterministic strict-JSON serialization (rejects NaN/Infinity)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def generate_salt(n_bytes: int = 16) -> str:
    """Generate a cryptographically secure hex salt for Commit-Reveal."""
    return secrets.token_hex(n_bytes)


def compute_commitment(
    hotkey: str,
    task_id: str,
    epoch: int,
    payload: dict[str, Any],
    salt: str,
    drand_round: int = 0,
) -> str:
    """Compute SHA-256 hex commitment over a miner's forecast payload.

    commitment = sha256("briernet-commit-v1|{hotkey}|{task_id}|{epoch}|{drand_round}|{canonical_payload}|{salt}")
    """
    preimage = "|".join(
        [
            COMMIT_DOMAIN,
            hotkey.strip(),
            task_id.strip(),
            str(int(epoch)),
            str(int(drand_round)),
            canonical_json(payload),
            salt.strip(),
        ]
    )
    return "0x" + hashlib.sha256(preimage.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CommitEnvelope:
    hotkey: str
    task_id: str
    epoch: int
    commitment: str
    committed_at: int
    drand_round: int = 0


@dataclass(frozen=True)
class RevealEnvelope:
    hotkey: str
    task_id: str
    epoch: int
    payload: dict[str, Any]
    salt: str
    revealed_at: int
    drand_round: int = 0


@dataclass(frozen=True)
class CommitRevealVerification:
    valid: bool
    reason: str
    expected_commitment: str


def verify_commit_reveal(
    commit: CommitEnvelope,
    reveal: RevealEnvelope,
    commit_deadline: int,
    reveal_deadline: int,
    expected_drand_round: int | None = None,
) -> CommitRevealVerification:
    """Strictly verify timing windows, identity/drand binding, and SHA-256 preimage match."""
    if commit.hotkey != reveal.hotkey or commit.task_id != reveal.task_id or commit.epoch != reveal.epoch:
        return CommitRevealVerification(False, "envelope_identity_mismatch", "")
    if commit.drand_round != reveal.drand_round:
        return CommitRevealVerification(False, "drand_round_mismatch", "")
    if expected_drand_round is not None and commit.drand_round != int(expected_drand_round):
        return CommitRevealVerification(False, "unexpected_drand_round", "")
    if commit.committed_at > commit_deadline:
        return CommitRevealVerification(False, "late_commit", "")
    if reveal.revealed_at < commit_deadline:
        return CommitRevealVerification(False, "premature_reveal_before_cutoff", "")
    if reveal.revealed_at > reveal_deadline:
        return CommitRevealVerification(False, "late_reveal", "")

    try:
        expected = compute_commitment(
            hotkey=reveal.hotkey,
            task_id=reveal.task_id,
            epoch=reveal.epoch,
            payload=reveal.payload,
            salt=reveal.salt,
            drand_round=reveal.drand_round,
        )
    except (TypeError, ValueError):
        return CommitRevealVerification(False, "non_canonical_or_nan_payload", "")

    if expected.lower() != commit.commitment.lower():
        return CommitRevealVerification(False, "commitment_hash_mismatch", expected)
    return CommitRevealVerification(True, "ok", expected)


def sha256_bytes(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()


def _hash_leaf(canonical_leaf: str) -> bytes:
    return sha256_bytes(b"\x00" + canonical_leaf.encode("utf-8"))


def _hash_node(left: bytes, right: bytes) -> bytes:
    return sha256_bytes(b"\x01" + left + right)


def compute_merkle_root(leaves_canonical: Sequence[str]) -> str:
    """Compute a deterministic domain-separated SHA-256 Merkle root using odd-node promotion."""
    if not leaves_canonical:
        return "0x" + ("00" * 32)
    level: list[bytes] = [_hash_leaf(leaf) for leaf in leaves_canonical]
    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                next_level.append(_hash_node(level[i], level[i + 1]))
            else:
                # Odd-node promotion (no self-duplication -> prevents phantom leaf index forgery)
                next_level.append(level[i])
        level = next_level
    return "0x" + level[0].hex()


def generate_merkle_proof(leaves_canonical: Sequence[str], index: int) -> tuple[str, list[str], int]:
    """Generate `(root_hex, proof_hex_list, side_flags)` for leaf `index`.

    Matches `BrierNetAuditRegistry.verifyMerkleProof(root, canonicalLeaf, proof, sideFlags)`:
    - bit `k` of `side_flags` == 0 => sibling `proof[k]` is on the RIGHT (`H(0x01 || cur || sib)`).
    - bit `k` of `side_flags` == 1 => sibling `proof[k]` is on the LEFT (`H(0x01 || sib || cur)`).
    """
    if not leaves_canonical or index < 0 or index >= len(leaves_canonical):
        raise ValueError(f"Invalid Merkle leaf index {index} for {len(leaves_canonical)} leaves")

    level: list[bytes] = [_hash_leaf(leaf) for leaf in leaves_canonical]
    proof: list[str] = []
    side_flags = 0
    step = 0
    pos = index

    while len(level) > 1:
        next_level: list[bytes] = []
        for i in range(0, len(level), 2):
            if i + 1 < len(level):
                if pos == i:
                    proof.append("0x" + level[i + 1].hex())
                    # sibling on RIGHT => bit = 0
                    step += 1
                    pos = i // 2
                elif pos == i + 1:
                    proof.append("0x" + level[i].hex())
                    # sibling on LEFT => bit = 1
                    side_flags |= 1 << step
                    step += 1
                    pos = i // 2
                next_level.append(_hash_node(level[i], level[i + 1]))
            else:
                if pos == i:
                    pos = i // 2
                next_level.append(level[i])
        level = next_level

    return "0x" + level[0].hex(), proof, side_flags


def verify_merkle_proof(root: str, canonical_leaf: str, proof: Sequence[str], side_flags: int) -> bool:
    """Pure-Python verifier matching `BrierNetAuditRegistry.verifyMerkleProof` bit-for-bit."""
    if not root or root == "0x" + ("00" * 32) or side_flags < 0:
        return False
    if (side_flags >> len(proof)) != 0:
        return False
    cur = _hash_leaf(canonical_leaf)
    flags = side_flags
    for sib_hex in proof:
        sib = bytes.fromhex(sib_hex[2:] if sib_hex.startswith("0x") else sib_hex)
        if (flags & 1) == 0:
            cur = _hash_node(cur, sib)
        else:
            cur = _hash_node(sib, cur)
        flags >>= 1
    return ("0x" + cur.hex()).lower() == root.lower()


def build_epoch_audit_bundle(
    epoch: int,
    netuid: int,
    tasks: Sequence[dict[str, Any]],
    scores: Sequence[dict[str, Any]],
    weights_u16: dict[str, int],
) -> dict[str, Any]:
    """Build a canonical epoch audit bundle with SHA-256 Merkle roots & content digest."""
    task_leaves = [canonical_json(t) for t in tasks]
    weight_leaves = [
        canonical_json({"hotkey": hk, "weight_u16": int(w)})
        for hk, w in sorted(weights_u16.items())
    ]
    tasks_root = compute_merkle_root(task_leaves)
    weights_root = compute_merkle_root(weight_leaves)

    body = {
        "schema": "briernet-epoch-audit-v1",
        "epoch": int(epoch),
        "netuid": int(netuid),
        "tasks_merkle_root": tasks_root,
        "weights_merkle_root": weights_root,
        "tasks": list(tasks),
        "scores": list(scores),
        "weights_u16": {k: int(v) for k, v in sorted(weights_u16.items())},
    }
    bundle_digest = "0x" + hashlib.sha256(canonical_json(body).encode("utf-8")).hexdigest()
    body["bundle_sha256"] = bundle_digest
    return body
