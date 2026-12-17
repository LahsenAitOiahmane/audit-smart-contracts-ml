"""Guard the call-path review aid against the observed lexical traps."""
from scripts_b.interprocedural_triage import evidence_rows


def test_helper_external_call_before_state_mutation_is_visible():
    source = b'''
    contract C {
        uint balance;
        function pay() internal { msg.sender.call.value(1)(); }
        function clear() internal { balance = 0; }
        function withdraw() public { pay(); clear(); }
    }
    '''
    rows = evidence_rows(source)
    assert any(row['function'] == 'withdraw' and row['call_target'] == 'pay'
               and row['write_target'] == 'clear' for row in rows)


def test_local_assignment_and_super_transfer_are_not_external_state_path():
    source = b'''
    contract Parent { function transfer(address to, uint value) public returns (bool) { return true; } }
    contract C is Parent {
        uint balance;
        function benign() public { uint i = 0; msg.sender.transfer(1); i += 1; }
        function inherited(address to) public { super.transfer(to, 1); balance = 0; }
    }
    '''
    assert not evidence_rows(source)
