"""Evidence for a checked mapping updated after a gas-forwarding call."""
import re

from scripts_b.solidity_functions import extract_functions
from scripts_b.interprocedural_triage import without_comments

MAPPING = re.compile(r'\bmapping\s*\([^;]*\)\s*(?:(?:public|private|internal|external)\s+)?([A-Za-z_]\w*)\s*;')
HIGH_GAS_CALL = re.compile(r'\.\s*(?:call|delegatecall)\b')
CONDITION = re.compile(r'\b(?:if|require)\s*\(')
REENTRANCY_GUARD = re.compile(r'\b(?:noReentrancy|nonReentrant|reentrancyGuard|mutex)\b', re.I)


def conditions_before(code):
    for match in CONDITION.finditer(code):
        depth = 1
        offset = match.end()
        for pos in range(offset, len(code)):
            if code[pos] == '(':
                depth += 1
            elif code[pos] == ')':
                depth -= 1
                if depth == 0:
                    yield code[offset:pos]
                    break


def guarded_mapping_after_call(source: bytes):
    """Count functions with a checked mapping written after .call/.delegatecall.

    This is lexical evidence only: no branch reachability or alias analysis.
    """
    hits = []
    for fn in extract_functions(source):
        if REENTRANCY_GUARD.search(fn.code.split('{', 1)[0]):
            continue
        mappings = set(MAPPING.findall(fn.state_declarations))
        if not mappings:
            continue
        code = without_comments(fn.code)
        for call in HIGH_GAS_CALL.finditer(code):
            before, after = code[:call.start()], code[call.end():]
            for name in mappings:
                access = re.compile(r'\b' + re.escape(name) + r'\s*\[[^;\n]*?\]')
                write = re.compile(access.pattern + r'\s*(?:\+\+|--|\+=|-=|(?<![=!<>])=(?!=))')
                if not write.search(after):
                    continue
                if any(access.search(condition) for condition in conditions_before(before)):
                    hits.append({'contract': fn.contract, 'function': fn.name, 'mapping': name,
                                 'call_line': fn.start_line + code.count('\n', 0, call.start())})
                    break
            else:
                continue
            break
    return hits
