// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title BrierNetAuditRegistry
/// @notice Immutable on-chain Epoch Audit & Content-Digest Registry for BrierNet
///         (Bittensor Decentralized Calibration & Tail-Risk Subnet) on 0G Galileo Testnet (16602).
/// @dev Anchors domain-separated SHA-256 Merkle roots (using odd-node promotion, no self-duplication)
///      of verified Commit-Reveal forecasts, Brier/CRPS scores, and Bittensor Yuma Consensus uint16
///      weights. Downstream DeFi protocols can verify inclusion on-chain via `verifyMerkleProof`.
contract BrierNetAuditRegistry {
    struct EpochAudit {
        bytes32 tasksMerkleRoot;
        bytes32 weightsMerkleRoot;
        bytes32 bundleSha256;
        uint32 avgBrierE6;
        uint16 minerCount;
        uint64 recordedAt;
        address submitter;
    }

    address public owner;
    mapping(address => bool) public isValidator;
    mapping(uint16 => mapping(uint64 => EpochAudit)) public audits;
    mapping(uint16 => uint64) public latestEpoch;

    event ValidatorUpdated(address indexed validator, bool authorized);
    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);
    event EpochAuditRecorded(
        uint16 indexed netuid,
        uint64 indexed epochId,
        bytes32 tasksMerkleRoot,
        bytes32 weightsMerkleRoot,
        bytes32 bundleSha256,
        uint32 avgBrierE6,
        uint16 minerCount,
        address indexed submitter
    );

    error OnlyOwner();
    error OnlyValidator();
    error ZeroAddress();
    error ZeroRoot();
    error InvalidBrierScore();
    error InvalidMinerCount();
    error EpochAlreadyRecorded(uint16 netuid, uint64 epochId);

    modifier onlyOwner() {
        if (msg.sender != owner) revert OnlyOwner();
        _;
    }

    modifier onlyValidator() {
        if (!isValidator[msg.sender]) revert OnlyValidator();
        _;
    }

    constructor(address initialOwner) {
        if (initialOwner == address(0)) revert ZeroAddress();
        owner = initialOwner;
        isValidator[initialOwner] = true;
        emit OwnershipTransferred(address(0), initialOwner);
        emit ValidatorUpdated(initialOwner, true);
    }

    function setValidator(address validator, bool authorized) external onlyOwner {
        if (validator == address(0)) revert ZeroAddress();
        isValidator[validator] = authorized;
        emit ValidatorUpdated(validator, authorized);
    }

    function transferOwnership(address newOwner) external onlyOwner {
        if (newOwner == address(0)) revert ZeroAddress();
        address prev = owner;
        owner = newOwner;
        emit OwnershipTransferred(prev, newOwner);
    }

    /// @notice Record an immutable Bittensor epoch calibration audit & SHA-256 bundle digest.
    /// @dev Unified `(netuid, epochId, ...)` parameter ordering matches storage, events, and view functions.
    function recordEpochAudit(
        uint16 netuid,
        uint64 epochId,
        bytes32 tasksMerkleRoot,
        bytes32 weightsMerkleRoot,
        bytes32 bundleSha256,
        uint32 avgBrierE6,
        uint16 minerCount
    ) external onlyValidator {
        if (tasksMerkleRoot == bytes32(0) || weightsMerkleRoot == bytes32(0) || bundleSha256 == bytes32(0)) {
            revert ZeroRoot();
        }
        if (avgBrierE6 > 1_000_000) revert InvalidBrierScore();
        if (minerCount == 0) revert InvalidMinerCount();
        if (audits[netuid][epochId].recordedAt != 0) {
            revert EpochAlreadyRecorded(netuid, epochId);
        }

        audits[netuid][epochId] = EpochAudit({
            tasksMerkleRoot: tasksMerkleRoot,
            weightsMerkleRoot: weightsMerkleRoot,
            bundleSha256: bundleSha256,
            avgBrierE6: avgBrierE6,
            minerCount: minerCount,
            recordedAt: uint64(block.timestamp),
            submitter: msg.sender
        });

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

    /// @notice Verify a domain-separated SHA-256 Merkle inclusion proof matching `briernet/commit_reveal.py`.
    /// @dev Leaf hash = sha256(0x00 || canonicalLeaf); internal node = sha256(0x01 || left || right).
    ///      `sideFlags` bit `i` = 0 if sibling `proof[i]` is on the right, 1 if on the left.
    ///      Enforces `(sideFlags >> proof.length) == 0` so unused high bits cannot forge replay indices.
    function verifyMerkleProof(
        bytes32 root,
        bytes calldata canonicalLeaf,
        bytes32[] calldata proof,
        uint256 sideFlags
    ) public pure returns (bool) {
        if (root == bytes32(0)) return false;
        if (proof.length >= 256 || (sideFlags >> proof.length) != 0) return false;

        bytes32 computed = sha256(abi.encodePacked(bytes1(0x00), canonicalLeaf));
        uint256 flags = sideFlags;
        for (uint256 i = 0; i < proof.length; i++) {
            if ((flags & 1) == 0) {
                computed = sha256(abi.encodePacked(bytes1(0x01), computed, proof[i]));
            } else {
                computed = sha256(abi.encodePacked(bytes1(0x01), proof[i], computed));
            }
            flags >>= 1;
        }
        return computed == root;
    }

    function verifyTaskInclusion(
        uint16 netuid,
        uint64 epochId,
        bytes calldata canonicalTaskLeaf,
        bytes32[] calldata proof,
        uint256 sideFlags
    ) external view returns (bool) {
        return verifyMerkleProof(audits[netuid][epochId].tasksMerkleRoot, canonicalTaskLeaf, proof, sideFlags);
    }

    function verifyWeightInclusion(
        uint16 netuid,
        uint64 epochId,
        bytes calldata canonicalWeightLeaf,
        bytes32[] calldata proof,
        uint256 sideFlags
    ) external view returns (bool) {
        return verifyMerkleProof(audits[netuid][epochId].weightsMerkleRoot, canonicalWeightLeaf, proof, sideFlags);
    }
}
