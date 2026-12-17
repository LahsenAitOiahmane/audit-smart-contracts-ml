"""Conservative within-contract call-order evidence for manual review."""
import re

from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import CALL

IDENTIFIER = re.compile(r'\b[A-Za-z_]\w*\b')
INITIALIZER = re.compile(r'(?<![<>=!])=(?!=|>)')


def without_comments(code):
    code = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group().count('\n') + ' ',
                  code, flags=re.S)
    return re.sub(r'//[^\n]*', ' ', code)


def state_names(declarations):
    names = set()
    for declaration in declarations.split(';'):
        initializer = INITIALIZER.search(declaration)
        prefix = declaration[:initializer.start()] if initializer else declaration
        identifiers = IDENTIFIER.findall(prefix)
        if identifiers:
            names.add(identifiers[-1])
    return names


def state_write_positions(body, names):
    writes = []
    for name in names:
        target = r'\b' + re.escape(name) + r'\b(?:\s*\[[^;\n]*?\]|\s*\.\s*[A-Za-z_]\w*)*'
        assign = re.compile(target + r'\s*(?:\+\+|--|\+=|-=|\*=|/=|(?<![=!<>])=(?!=))')
        delete = re.compile(r'\bdelete\s+' + target)
        mutate = re.compile(target + r'\s*\.\s*(?:push|pop)\s*\(')
        writes.extend((m.start(), name) for pattern in (assign, delete, mutate)
                      for m in pattern.finditer(body))
    return sorted(set(writes))


def evidence_rows(source):
    functions = extract_functions(source)
    by_contract = {}
    for index, fn in enumerate(functions):
        by_contract.setdefault(fn.contract, {}).setdefault(fn.name, []).append(index)
    bodies = []
    direct_calls = []
    direct_writes = []
    for fn in functions:
        code = without_comments(fn.code)
        start = code.find('{')
        body = code[start + 1:] if start >= 0 else ''
        bodies.append(body)
        direct_calls.append([(m.start(), m.group()) for m in CALL.finditer(body)
                             if not re.search(r'\bsuper\s*$', body[max(0, m.start() - 12):m.start()])])
        direct_writes.append(state_write_positions(body, state_names(fn.state_declarations)))
    rows = []
    for index, fn in enumerate(functions):
        body = bodies[index]
        calls = [(pos, 'direct', name) for pos, name in direct_calls[index]]
        writes = [(pos, 'direct', name) for pos, name in direct_writes[index]]
        for name, targets in by_contract[fn.contract].items():
            if len(targets) != 1:
                continue  # overloaded call targets need a semantic resolver
            target = targets[0]
            if target == index:
                continue  # recursive edges need a separate analysis
            pattern = re.compile(r'(?<![.\w])' + re.escape(name) + r'\s*\(')
            for match in pattern.finditer(body):
                if direct_calls[target]:
                    calls.append((match.start(), 'helper', name))
                if direct_writes[target]:
                    writes.append((match.start(), 'helper', name))
        for call_pos, call_kind, call_target in calls:
            for write_pos, write_kind, write_target in writes:
                if write_pos <= call_pos:
                    continue
                call_line = fn.start_line + fn.code.count('\n', 0, fn.code.find('{') + 1) + body.count('\n', 0, call_pos)
                write_line = fn.start_line + fn.code.count('\n', 0, fn.code.find('{') + 1) + body.count('\n', 0, write_pos)
                rows.append({'contract': fn.contract, 'function': fn.name,
                             'call_line': call_line, 'call_kind': call_kind,
                             'call_target': call_target, 'write_line': write_line,
                             'write_kind': write_kind, 'write_target': write_target})
    return rows
