// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {BrierNetAuditRegistry} from "../BrierNetAuditRegistry.sol";

interface Vm {
    function prank(address msgSender) external;
    function expectRevert(bytes4 selector) external;
}

contract BrierNetAuditRegistryTest {
    Vm internal constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    BrierNetAuditRegistry internal registry;
    address internal constant VALIDATOR = address(0x1111);
    address internal constant ATTACKER = address(0x2222);

    function setUp() public {
        registry = new BrierNetAuditRegistry();
        registry.setValidator(VALIDATOR, true);
    }

    function test_RecordAuditAndVerifyOddPromotedSha256MerkleProofs() public {
        // 3-leaf odd-promoted Merkle tree matching `briernet/commit_reveal.py`:
        // level 0: [h0, h1, h2]
        // level 1: [H(0x01 || h0 || h1), h2]  (h2 promoted directly; NO self-duplication)
        // level 2: [H(0x01 || n01 || h2)]
        bytes memory leaf0 = bytes('{"hotkey":"5HonestQuant001","weight_u16":32000}');
        bytes memory leaf1 = bytes('{"hotkey":"5HonestBayes002","weight_u16":25000}');
        bytes memory leaf2 = bytes('{"hotkey":"5LazyEcho003","weight_u16":8535}');

        bytes32 h0 = sha256(abi.encodePacked(bytes1(0x00), leaf0));
        bytes32 h1 = sha256(abi.encodePacked(bytes1(0x00), leaf1));
        bytes32 h2 = sha256(abi.encodePacked(bytes1(0x00), leaf2));

        bytes32 n01 = sha256(abi.encodePacked(bytes1(0x01), h0, h1));
        bytes32 weightsRoot = sha256(abi.encodePacked(bytes1(0x01), n01, h2));

        bytes memory task0 = bytes('{"market_prob":0.5,"outcome":1,"task_id":"t1"}');
        bytes32 tasksRoot = sha256(abi.encodePacked(bytes1(0x00), task0));
        bytes32 bundleDigest = sha256("briernet-epoch-8-bundle");

        vm.prank(VALIDATOR);
        registry.recordEpochAudit(1, 8, tasksRoot, weightsRoot, bundleDigest, 148_250, 7);
        require(registry.latestEpoch(1) == 8, "latestEpoch mismatch");
        (, bytes32 storedWeightsRoot, , uint256 packedMeta) = registry.audits(1, 8);
        require(storedWeightsRoot == weightsRoot, "stored root mismatch");
        require((packedMeta >> 224) == 148_250, "packed avgBrierE6 mismatch");
        require(((packedMeta >> 208) & 0xFFFF) == 7, "packed minerCount mismatch");
        require(address(uint160(packedMeta)) == VALIDATOR, "packed submitter mismatch");

        // Leaf 1 proof: [h0 (left => bit0=1), h2 (right => bit1=0)] => sideFlags = 1
        bytes32[] memory proof1 = new bytes32[](2);
        proof1[0] = h0;
        proof1[1] = h2;
        require(registry.verifyEpochInclusion(1, 8, true, leaf1, proof1, 1), "valid proof1 rejected");

        // High-bit index replay forgery (sideFlags = 5 = 0b101 for length-2 proof) MUST fail!
        require(!registry.verifyEpochInclusion(1, 8, true, leaf1, proof1, 5), "high-bit replay accepted");

        // Odd-promoted leaf 2 proof: [n01 (left => bit0=1)], length 1 => sideFlags = 1
        bytes32[] memory proof2 = new bytes32[](1);
        proof2[0] = n01;
        require(registry.verifyEpochInclusion(1, 8, true, leaf2, proof2, 1), "valid promoted leaf2 rejected");
        require(!registry.verifyEpochInclusion(1, 8, true, leaf2, proof2, 3), "high-bit leaf2 accepted");

        // Single-leaf task inclusion (empty proof, sideFlags = 0)
        bytes32[] memory emptyProof = new bytes32[](0);
        require(registry.verifyEpochInclusion(1, 8, false, task0, emptyProof, 0), "valid task0 rejected");
        require(!registry.verifyEpochInclusion(1, 8, false, task0, emptyProof, 1), "non-zero flag accepted");

        // Unrecorded epoch (zero root) directly rejected
        require(!registry.verifyEpochInclusion(1, 999, true, leaf1, proof1, 1), "zero root accepted");

        // Tampered leaf rejected
        bytes memory badLeaf = bytes('{"hotkey":"5HonestBayes002","weight_u16":65535}');
        require(!registry.verifyEpochInclusion(1, 8, true, badLeaf, proof1, 1), "tampered leaf accepted");
    }

    function test_RejectDuplicateEpochAndUnauthorizedSubmitter() public {
        bytes32 r = sha256("root");

        vm.prank(ATTACKER);
        vm.expectRevert(BrierNetAuditRegistry.Unauthorized.selector);
        registry.recordEpochAudit(1, 1, r, r, r, 150_000, 5);

        registry.recordEpochAudit(1, 1, r, r, r, 150_000, 5);

        vm.expectRevert(BrierNetAuditRegistry.EpochAlreadyRecorded.selector);
        registry.recordEpochAudit(1, 1, r, r, r, 150_000, 5);
    }

    function test_RejectInvalidParameters() public {
        bytes32 r = sha256("root");

        vm.expectRevert(BrierNetAuditRegistry.InvalidParams.selector);
        registry.recordEpochAudit(1, 2, bytes32(0), r, r, 150_000, 5);

        vm.expectRevert(BrierNetAuditRegistry.InvalidParams.selector);
        registry.recordEpochAudit(1, 2, r, r, r, 1_000_001, 5);

        vm.expectRevert(BrierNetAuditRegistry.InvalidParams.selector);
        registry.recordEpochAudit(1, 2, r, r, r, 150_000, 0);
    }
}
