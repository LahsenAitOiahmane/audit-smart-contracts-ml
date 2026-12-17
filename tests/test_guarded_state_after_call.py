"""Check the feature distinguishes an exposed callback from a guarded one."""
from scripts_b.guarded_state_after_call import guarded_mapping_after_call


def test_checked_mapping_written_after_call_is_found():
    source = b'''
    contract Wallet {
        mapping(address => uint) public count;
        function withdraw() public {
            require(count[msg.sender] < 3);
            msg.sender.call.value(1)();
            count[msg.sender] += 1;
        }
    }
    '''
    assert [(hit['function'], hit['mapping']) for hit in guarded_mapping_after_call(source)] == [
        ('withdraw', 'count')]


def test_reentrancy_modifier_suppresses_lexical_alert():
    source = b'''
    contract Wallet {
        mapping(address => uint) public count;
        bool locked;
        modifier noReentrancy() { require(!locked); locked = true; _; locked = false; }
        function withdraw() public noReentrancy {
            require(count[msg.sender] < 3);
            msg.sender.call.value(1)();
            count[msg.sender] += 1;
        }
    }
    '''
    assert guarded_mapping_after_call(source) == []
