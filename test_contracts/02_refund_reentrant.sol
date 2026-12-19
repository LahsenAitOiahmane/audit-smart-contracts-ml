// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract RefundPool {
    mapping(address => uint256) public refunds;

    function fundRefund(address recipient) external payable {
        refunds[recipient] += msg.value;
    }

    function claimRefund() external {
        uint256 amount = refunds[msg.sender];
        require(amount > 0, "empty");
        (bool paid, ) = payable(msg.sender).call{value: amount}("");
        require(paid, "refund failed");
        refunds[msg.sender] = 0;
    }
}
