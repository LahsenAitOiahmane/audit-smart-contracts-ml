"""Approximate within-contract call relationships for research features."""
import re

import numpy as np

from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import ASSIGNMENT, CALL, features, remove_comments

EXTRA_NAMES = ('n_contract_creations', 'n_typed_callbacks', 'n_local_calls',
               'n_direct_risky_helpers', 'n_creation_helpers', 'risky_within_two_hops',
               'n_writes_after_risky_helper', 'guard_in_caller')
NEW = re.compile(r'\bnew\s+[A-Za-z_]\w*\b')
TYPED = re.compile(r'\b[A-Z][A-Za-z_0-9]*\s*\([^;{}]*?\)\s*\.\s*[A-Za-z_]\w*\s*\(')
GUARD = re.compile(r'\b(?:nonReentrant|mutex|locked|reentrancyGuard|onlyOwner)\b', re.I)


def feature_rows(source: bytes):
    """Return (function, numeric features) pairs; no runtime reachability claim."""
    functions = extract_functions(source)
    by_contract = {}
    for index, fn in enumerate(functions):
        by_contract.setdefault(fn.contract, {}).setdefault(fn.name, []).append(index)
    bodies, direct, creations, callbacks, local_calls = [], [], [], [], []
    for index, fn in enumerate(functions):
        code = remove_comments(fn.code)
        body = code.split('{', 1)[-1]
        bodies.append(body)
        creations.append(len(NEW.findall(body)))
        callbacks.append(len(TYPED.findall(body)))
        direct.append(bool(CALL.search(body) or creations[-1] or callbacks[-1]))
        calls = []
        for name, targets in by_contract[fn.contract].items():
            if name == fn.name:
                continue
            for match in re.finditer(r'\b' + re.escape(name) + r'\s*\(', body):
                for target in targets:
                    calls.append((match.start(), target))
        local_calls.append(calls)
    reachable = direct.copy()
    for _ in range(2):
        reachable = [direct[i] or any(reachable[target] for _, target in calls)
                     for i, calls in enumerate(local_calls)]
    rows = []
    for i, fn in enumerate(functions):
        base = features(fn.state_declarations + '\n' + fn.code)
        helpers = local_calls[i]
        risky_positions = [position for position, target in helpers if reachable[target]]
        writes = [match.start() for match in ASSIGNMENT.finditer(bodies[i])]
        extra = [creations[i], callbacks[i], len(helpers),
                 sum(direct[target] for _, target in helpers),
                 sum(creations[target] > 0 for _, target in helpers),
                 int(reachable[i]),
                 sum(any(position < write for position in risky_positions) for write in writes),
                 int(bool(GUARD.search(fn.code)))]
        rows.append((fn, np.r_[base, np.asarray(extra, dtype=np.float32)]))
    return rows
