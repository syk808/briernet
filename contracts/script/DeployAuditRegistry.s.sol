// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

import {BrierNetAuditRegistry} from "../BrierNetAuditRegistry.sol";

interface VmScript {
    function envUint(string calldata name) external view returns (uint256);
    function addr(uint256 privateKey) external pure returns (address);
    function startBroadcast(uint256 privateKey) external;
    function stopBroadcast() external;
}

/// @title DeployAuditRegistry
/// @notice Deploys `BrierNetAuditRegistry` to 0G Galileo Testnet (Chain ID 16602).
contract DeployAuditRegistry {
    VmScript internal constant vm = VmScript(address(uint160(uint256(keccak256("hevm cheat code")))));

    function run() external returns (address deployed) {
        uint256 key = vm.envUint("PRIVATE_KEY");
        address owner = vm.addr(key);
        vm.startBroadcast(key);
        BrierNetAuditRegistry registry = new BrierNetAuditRegistry(owner);
        vm.stopBroadcast();
        return address(registry);
    }
}
