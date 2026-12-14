"""Conservative lexical Solidity features for research, not a Solidity parser."""
import re
import numpy as np

FEATURE_NAMES = [
    'n_functions', 'n_external_calls', 'n_value_calls', 'n_delegatecalls',
    'n_send_transfer', 'n_assignments', 'n_functions_call_then_write',
    'n_functions_write_then_call', 'n_mapping_write_after_call',
    'n_mapping_write_before_call', 'n_guard_markers',
]
CALL = re.compile(r'\.(?:call|delegatecall|staticcall|send|transfer)\b')
ASSIGNMENT = re.compile(r'\b[A-Za-z_]\w*(?:\s*\[[^\]\n]*\])?\s*(?:\+\+|--|\+=|-=|(?<![=!<>])=(?!=))')
FUNCTION = re.compile(r'\bfunction\b[^{};]*\{', re.S)


def remove_comments(text):
    text = re.sub(r'/\*.*?\*/', ' ', text, flags=re.S)
    return re.sub(r'//[^\n]*', ' ', text)


def function_bodies(text):
    for match in FUNCTION.finditer(text):
        depth = 1
        pos = match.end()
        start = pos
        while pos < len(text) and depth:
            if text[pos] == '{':
                depth += 1
            elif text[pos] == '}':
                depth -= 1
            pos += 1
        if depth == 0:
            yield text[start:pos-1]


def features(source):
    text = remove_comments(source)
    mappings = set(re.findall(r'\bmapping\s*\([^;]*?\)\s*(?:public|private|internal)?\s*(\w+)\s*;', text))
    bodies = list(function_bodies(text))
    calls = list(CALL.finditer(text))
    values = [len(bodies), len(calls),
              len(re.findall(r'\.call\s*(?:\{|\.value\s*\()', text)),
              len(re.findall(r'\.delegatecall\b', text)),
              len(re.findall(r'\.(?:send|transfer)\b', text)),
              len(ASSIGNMENT.findall(text)), 0, 0, 0, 0,
              len(re.findall(r'\b(?:nonReentrant|mutex|locked|reentrancyGuard)\b', text, re.I))]
    for body in bodies:
        call_positions = [m.start() for m in CALL.finditer(body)]
        write_positions = [m.start() for m in ASSIGNMENT.finditer(body)]
        if not call_positions or not write_positions:
            continue
        if any(w > c for c in call_positions for w in write_positions):
            values[6] += 1
        if any(w < c for c in call_positions for w in write_positions):
            values[7] += 1
        for name in mappings:
            pattern = re.compile(r'\b' + re.escape(name) + r'\s*\[[^\]\n]*\]\s*(?:\+\+|--|\+=|-=|(?<![=!<>])=(?!=))')
            for write in pattern.finditer(body):
                values[8] += int(any(write.start() > c for c in call_positions))
                values[9] += int(any(write.start() < c for c in call_positions))
    return np.asarray(values, dtype=np.float32)


def screen_source(source):
    if not source.strip():
        raise ValueError('Le code source Solidity est vide.')
    vector = features(source)
    return {'signal': bool(vector[8] > 0),
            'mapping_writes_after_external_call': int(vector[8]),
            'mapping_writes_before_external_call': int(vector[9]),
            'external_calls': int(vector[1]),
            'method': 'lexical source screening',
            'validation': 'RSD: F1 0.689; independent Fuerst definite-label benchmark: F1 0.444, balanced accuracy 0.500',
            'interpretation': 'Potential pattern for review, not a proof of reentrancy or safety.'}
