"""0G Galileo Testnet (Chain ID 16602) Audit & Storage Bridge for BrierNet.

Packages every scored Bittensor epoch into a canonical content-addressed JSON audit
artifact (`sha256(file_bytes) == bundle_sha256`, ready to upload to 0G Storage) and
formats exact calldata arguments for `BrierNetAuditRegistry.recordEpochAudit(...)` on
0G Galileo Testnet (`https://evmrpc-testnet.0g.ai`, Chain ID 16602).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from briernet.commit_reveal import canonical_json

OG_GALILEO_CHAIN_ID = 16602
OG_GALILEO_RPC_URL = "https://evmrpc-testnet.0g.ai"
OG_GALILEO_EXPLORER_URL = "https://chainscan-galileo.0g.ai"
OG_GALILEO_REGISTRY_ADDRESS = "0xf60c1725c854cb5C7a113BB63801631a715e42bA"
OG_GALILEO_DEPLOY_TX = "0x98cbcf15e052d25f7595b6c78e7c0d340873f61af10cdccd668ebd854c0aff73"
BITTENSOR_TESTNET_NETUID = 711
BITTENSOR_TESTNET_EXTRINSIC = "8652833-5"


@dataclass(frozen=True)
class OgGalileoStatus:
    chain_id: int
    block_number: int
    rpc_url: str
    explorer_url: str
    reachable: bool


def probe_og_galileo(rpc_url: str = OG_GALILEO_RPC_URL, timeout: float = 8.0) -> OgGalileoStatus:
    """Read-only JSON-RPC health & block-height check on 0G Galileo Testnet (16602)."""
    try:
        with httpx.Client(timeout=timeout) as client:
            r1 = client.post(
                rpc_url, json={"jsonrpc": "2.0", "id": 1, "method": "eth_chainId", "params": []}
            )
            r2 = client.post(
                rpc_url, json={"jsonrpc": "2.0", "id": 2, "method": "eth_blockNumber", "params": []}
            )
            cid = int(r1.json()["result"], 16)
            blk = int(r2.json()["result"], 16)
            return OgGalileoStatus(
                chain_id=cid,
                block_number=blk,
                rpc_url=rpc_url,
                explorer_url=OG_GALILEO_EXPLORER_URL,
                reachable=(cid == OG_GALILEO_CHAIN_ID),
            )
    except Exception:
        return OgGalileoStatus(
            chain_id=OG_GALILEO_CHAIN_ID,
            block_number=0,
            rpc_url=rpc_url,
            explorer_url=OG_GALILEO_EXPLORER_URL,
            reachable=False,
        )


def write_og_storage_artifact(audit_bundle: dict[str, Any], out_dir: Path) -> Path:
    """Persist the exact canonical JSON body so `sha256(file_bytes) == bundle_sha256`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epoch = int(audit_bundle["epoch"])
    digest = str(audit_bundle["bundle_sha256"])
    body = {k: v for k, v in audit_bundle.items() if k != "bundle_sha256"}
    out_path = out_dir / f"epoch_{epoch:04d}_{digest[2:14]}.json"
    out_path.write_text(canonical_json(body), encoding="utf-8")
    return out_path


def format_registry_call_params(audit_bundle: dict[str, Any]) -> dict[str, Any]:
    """Build exact parameter mapping for `BrierNetAuditRegistry.recordEpochAudit(...)`."""
    scores = audit_bundle.get("scores", [])
    avg_brier = (
        sum(float(s.get("avg_brier", 0.25)) for s in scores) / len(scores) if scores else 0.25
    )
    return {
        "netuid": int(audit_bundle["netuid"]),
        "epochId": int(audit_bundle["epoch"]),
        "tasksMerkleRoot": str(audit_bundle["tasks_merkle_root"]),
        "weightsMerkleRoot": str(audit_bundle["weights_merkle_root"]),
        "bundleSha256": str(audit_bundle["bundle_sha256"]),
        "avgBrierE6": int(round(avg_brier * 1_000_000)),
        "minerCount": len(scores),
    }
