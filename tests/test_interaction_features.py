"""Check that interaction-kind and write-order features preserve key distinctions."""
from scripts_b.interaction_features import feature_rows


def test_send_and_value_call_have_distinct_write_order_features():
    source = b'''
    pragma solidity ^0.8.0;
    contract Sample {
        mapping(address => uint) balances;
        function refund() public {
            balances[msg.sender] = 1;
            payable(msg.sender).send(1);
            balances[msg.sender] = 0;
        }
        function withdraw() public {
            (bool ok,) = msg.sender.call{value: 1}("");
            balances[msg.sender] = 0;
        }
    }
    '''
    rows = {fn.name: vector for fn, vector in feature_rows(source)}
    refund, withdraw = rows['refund'][19:], rows['withdraw'][19:]
    assert len(refund) == len(withdraw) == 11
    assert refund[3] == 1 and refund[6] == 1 and refund[9] == 1
    assert refund[0] == refund[7] == refund[8] == 0
    assert withdraw[0] == withdraw[5] == withdraw[7] == withdraw[8] == 1
    assert withdraw[3] == withdraw[9] == 0
