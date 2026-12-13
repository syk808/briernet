// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title BrierNetAuditRegistry
/// @notice Immutable on-chain Epoch Audit & Content-Digest Registry for BrierNet
///         (Bittensor Decentralized Calibration & Tail-Risk Subnet) on 0G Galileo Testnet (16602).
/// @dev Anchors domain-separated SHA-256 Merkle roots (odd-node promotion, no self-duplication)
///      of verified Commit-Reveal forecasts, Brier/CRPS scores, and Bittensor Yuma Consensus uint16
///      weights. Verifies inclusion proofs against anchored roots via EVM SHA-256 precompile (0x02).
contract BrierNetAuditRegistry {
    struct EpochAudit {
        bytes32 tasksMerkleRoot;
        bytes32 weightsMerkleRoot;
        bytes32 bundleSha256;
        // Packed metadata word: [avgBrierE6:32 | minerCount:16 | recordedAt:48 | submitter:160]
        uint256 packedMeta;
    }

    address public immutable owner;
    mapping(address => bool) public isValidator;
    mapping(uint256 => mapping(uint256 => EpochAudit)) public audits;
    mapping(uint256 => uint256) public latestEpoch;

    event ValidatorUpdated(address indexed validator, bool authorized);
    event EpochAuditRecorded(
        uint256 indexed netuid,
        uint256 indexed epochId,
        bytes32 tasksMerkleRoot,
        bytes32 weightsMerkleRoot,
        bytes32 bundleSha256,
        uint256 avgBrierE6,
        uint256 minerCount,
        address indexed submitter
    );

    error Unauthorized();
    error InvalidParams();
    error EpochAlreadyRecorded();

    constructor() {
        owner = msg.sender;
    }

    function setValidator(address validator, bool authorized) external {
        if (msg.sender != owner) revert Unauthorized();
        if (validator == address(0)) revert InvalidParams();
        isValidator[validator] = authorized;
        emit ValidatorUpdated(validator, authorized);
    }

    /// @notice Record an immutable Bittensor epoch calibration audit & SHA-256 bundle digest.
    function recordEpochAudit(
        uint256 netuid,
        uint256 epochId,
        bytes32 tasksMerkleRoot,
        bytes32 weightsMerkleRoot,
        bytes32 bundleSha256,
        uint256 avgBrierE6,
        uint256 minerCount
    ) external {
        if (msg.sender != owner && !isValidator[msg.sender]) revert Unauthorized();
        if (
            tasksMerkleRoot == bytes32(0) ||
            weightsMerkleRoot == bytes32(0) ||
            bundleSha256 == bytes32(0) ||
            avgBrierE6 > 1_000_000 ||
            minerCount == 0 ||
            minerCount > 65_535
        ) revert InvalidParams();

        EpochAudit storage slot = audits[netuid][epochId];
        if (slot.packedMeta != 0) revert EpochAlreadyRecorded();

        slot.tasksMerkleRoot = tasksMerkleRoot;
        slot.weightsMerkleRoot = weightsMerkleRoot;
        slot.bundleSha256 = bundleSha256;
        slot.packedMeta =
            (avgBrierE6 << 224) |
            (minerCount << 208) |
            (uint256(uint48(block.timestamp)) << 160) |
            uint256(uint160(msg.sender));

        if (epochId > latestEpoch[netuid]) {
            latestEpoch[netuid] = epochId;
        }

        emit EpochAuditRecorded(
            netuid,
            epochId,
            tasksMerkleRoot,
            weightsMerkleRoot,
            bundleSha256,
            avgBrierE6,
            minerCount,
            msg.sender
        );
    }

    /// @notice Verify a domain-separated SHA-256 Merkle inclusion proof against an anchored epoch root.
    /// @dev Leaf = sha256(0x00 || canonicalLeaf); node = sha256(0x01 || left || right).
    ///      `sideFlags` bit `i` = 0 if sibling `proof[i]` is on the right, 1 if on the left.
    ///      Enforces `root != 0 && proof.length < 256 && (sideFlags >> proof.length) == 0`.
    function verifyEpochInclusion(
        uint256 netuid,
        uint256 epochId,
        bool isWeight,
        bytes calldata canonicalLeaf,
        bytes32[] calldata proof,
        uint256 sideFlags
    ) external view returns (bool) {
        EpochAudit storage a = audits[netuid][epochId];
        bytes32 root = isWeight ? a.weightsMerkleRoot : a.tasksMerkleRoot;
        if (root == bytes32(0) || proof.length >= 256 || (sideFlags >> proof.length) != 0) {
            return false;
        }

        bytes32 computed;
        assembly {
            let ptr := mload(0x40)
            mstore8(ptr, 0x00)
            calldatacopy(add(ptr, 1), canonicalLeaf.offset, canonicalLeaf.length)
            if iszero(staticcall(gas(), 0x02, ptr, add(canonicalLeaf.length, 1), 0x00, 0x20)) {
                revert(0, 0)
            }
            computed := mload(0x00)

            mstore8(ptr, 0x01)
            let flags := sideFlags
            let end := add(proof.offset, shl(5, proof.length))
            for { let p := proof.offset } lt(p, end) { p := add(p, 0x20) } {
                let sib := calldataload(p)
                switch and(flags, 1)
                case 0 {
                    mstore(add(ptr, 1), computed)
                    mstore(add(ptr, 33), sib)
                }
                default {
                    mstore(add(ptr, 1), sib)
                    mstore(add(ptr, 33), computed)
                }
                if iszero(staticcall(gas(), 0x02, ptr, 0x41, 0x00, 0x20)) {
                    revert(0, 0)
                }
                computed := mload(0x00)
                flags := shr(1, flags)
            }
        }
        return computed == root;
    }
}
