// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract ExternalNotification {
    uint256 public lastPing;

    function notify(address target) external {
        (bool ok, ) = target.call(abi.encodeWithSignature("ping()"));
        require(ok, "notification failed");
        lastPing = block.number;
    }
}
