// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

interface IWithdrawalHook {
    function onWithdrawal(address account, uint256 amount) external;
}

contract HookedLedger {
    mapping(address => uint256) public credits;
    IWithdrawalHook public hook;

    constructor(address hookAddress) {
        hook = IWithdrawalHook(hookAddress);
    }

    function addCredit(address account, uint256 amount) external {
        credits[account] += amount;
    }

    function recordWithdrawal() external {
        uint256 amount = credits[msg.sender];
        require(amount > 0, "empty");
        hook.onWithdrawal(msg.sender, amount);
        credits[msg.sender] = 0;
    }
}
