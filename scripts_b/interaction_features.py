"""Research features for interaction kind and lexical write order."""
import re

import numpy as np

from scripts_b.call_graph_features import EXTRA_NAMES as CALL_GRAPH_NAMES
from scripts_b.call_graph_features import feature_rows as call_graph_rows
from scripts_b.external_exposure import exposure_rows
from scripts_b.source_structure import ASSIGNMENT, remove_comments

EXTRA_NAMES = CALL_GRAPH_NAMES + (
    'direct_call', 'direct_delegatecall', 'direct_staticcall',
    'direct_send', 'direct_transfer', 'direct_call_with_value',
    'send_transfer_before_assignment', 'other_call_before_assignment',
    'mapping_write_after_other_call', 'send_transfer_only',
    'high_level_only_exposure',
)
CALL_KIND = re.compile(r'\.(call|delegatecall|staticcall|send|transfer)\b')
CALL_VALUE = re.compile(r'\.call\s*(?:\{\s*value\s*:|\.value\s*\()')
MAPPING = re.compile(r'\bmapping\s*\([^;]*?\)\s*'
                     r'(?:(?:public|private|internal|constant)\s+)*([A-Za-z_]\w*)\s*[;=]')


def feature_rows(source: bytes):
    """Return augmented (function, numeric features) pairs, without control-flow claims."""
    base = call_graph_rows(source)
    exposed = exposure_rows(source)
    if [(fn.contract, fn.name, fn.start_line) for fn, _ in base] != [
            (fn.contract, fn.name, fn.start_line) for fn, _ in exposed]:
        raise ValueError('Function order changed between feature extractors')
    rows = []
    for (fn, vector), (_, expanded_exposure) in zip(base, exposed):
        body = remove_comments(fn.code).split('{', 1)[-1]
        calls = [(match.group(1), match.start()) for match in CALL_KIND.finditer(body)]
        kinds = [sum(kind == wanted for kind, _ in calls)
                 for wanted in ('call', 'delegatecall', 'staticcall', 'send', 'transfer')]
        writes = [match.start() for match in ASSIGNMENT.finditer(body)]
        send_positions = [position for kind, position in calls if kind in ('send', 'transfer')]
        other_positions = [position for kind, position in calls if kind not in ('send', 'transfer')]
        mapping_names = set(MAPPING.findall(fn.state_declarations))
        mapping_writes = []
        for name in mapping_names:
            pattern = (r'\b' + re.escape(name) +
                       r'\s*\[[^\]\n]*\]\s*(?:\+\+|--|\+=|-=|(?<![=!<>])=(?!=))')
            mapping_writes.extend(match.start() for match in re.finditer(pattern, body))
        extra = [*kinds, len(CALL_VALUE.findall(body)),
                 sum(any(write > position for write in writes) for position in send_positions),
                 sum(any(write > position for write in writes) for position in other_positions),
                 sum(any(position < write for position in other_positions) for write in mapping_writes),
                 int(bool(calls) and not other_positions and vector[11] == 0 and vector[12] == 0),
                 int(bool(expanded_exposure) and vector[16] == 0)]
        rows.append((fn, np.r_[vector, np.asarray(extra, dtype=np.float32)]))
    return rows
