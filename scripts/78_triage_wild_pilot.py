"""Create auditable static evidence for the unlabeled Wild development pilot.

This is a review aid. Neither lexical signals nor model scores are labels.
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.protocols import fingerprint, save_json
from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import CALL, ASSIGNMENT

OUT = ROOT / 'experiments/annotation_pilot_v1'
CACHE = ROOT / '.tools/annotation_pilot_v1_sources'
MAPPING = re.compile(r'\bmapping\s*\([^;]*?\)\s*(?:(?:public|private|internal|external)\s+)?(\w+)\s*;')


def inspect_function(fn):
    code = re.sub(r'/\*.*?\*/', lambda m: '\n' * m.group().count('\n') + ' ',
                  fn.code, flags=re.S)
    code = re.sub(r'//[^\n]*', ' ', code)
    calls = list(CALL.finditer(code))
    writes = list(ASSIGNMENT.finditer(code))
    mappings = set(MAPPING.findall(fn.state_declarations))
    mapping_writes = []
    for name in mappings:
        pattern = re.compile(r'\b' + re.escape(name) +
                             r'\s*\[[^\]\n]*\]\s*(?:\+\+|--|\+=|-=|(?<![=!<>])=(?!=))')
        mapping_writes.extend(pattern.finditer(code))
    after = [(call, write) for call in calls for write in mapping_writes
             if write.start() > call.end()]
    any_after = [(call, write) for call in calls for write in writes
                 if write.start() > call.end()]
    call_lines = sorted({fn.start_line + code.count('\n', 0, m.start()) for m in calls})
    after_lines = sorted({fn.start_line + code.count('\n', 0, write.start())
                          for _, write in after})
    any_after_lines = sorted({fn.start_line + code.count('\n', 0, write.start())
                              for _, write in any_after})
    return {'contract': fn.contract, 'function': fn.name,
            'start_line': fn.start_line, 'call_lines': ';'.join(map(str, call_lines)),
            'mapping_write_after_call_lines': ';'.join(map(str, after_lines)),
            'assignment_after_call_lines': ';'.join(map(str, any_after_lines)),
            'external_call_count': len(calls), 'assignment_count': len(writes),
            'mapping_write_after_call_count': len(after),
            'assignment_after_call_count': len(any_after)}


def main():
    inventory = json.loads((OUT / 'queue_inventory.json').read_text(encoding='utf-8'))
    queue_path = OUT / 'review_queue.csv'
    if fingerprint(queue_path) != inventory['review_queue_sha256']:
        raise ValueError('Frozen review queue changed')
    queue = pd.read_csv(queue_path, dtype=str, keep_default_na=False)
    rows = []
    source_summary = []
    for source in queue.itertuples(index=False):
        path = CACHE / (source.source_id + '.sol')
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != source.source_sha256:
            raise ValueError(f'Source hash changed: {source.source_id}')
        functions = extract_functions(raw)
        details = [inspect_function(fn) for fn in functions]
        for detail in details:
            rows.append({'source_id': source.source_id, 'source_sha256': source.source_sha256,
                         **detail})
        source_summary.append({'source_id': source.source_id,
                               'source_sha256': source.source_sha256,
                               'selection_stratum': source.selection_stratum,
                               'function_count': len(details),
                               'functions_with_calls': sum(d['external_call_count'] > 0 for d in details),
                               'functions_with_mapping_write_after_call': sum(
                                   d['mapping_write_after_call_count'] > 0 for d in details),
                               'functions_with_assignment_after_call': sum(
                                   d['assignment_after_call_count'] > 0 for d in details),
                               'review_status': 'unreviewed'})
    detail_path = OUT / 'triage_functions.csv'
    summary_path = OUT / 'triage_sources.csv'
    pd.DataFrame(rows).to_csv(detail_path, index=False, lineterminator='\n')
    pd.DataFrame(source_summary).to_csv(summary_path, index=False, lineterminator='\n')
    save_json(OUT / 'triage_inventory.json', {
        'queue_sha256': inventory['review_queue_sha256'],
        'triage_functions_sha256': fingerprint(detail_path),
        'triage_sources_sha256': fingerprint(summary_path),
        'sources': len(source_summary), 'functions': len(rows),
        'sources_with_mapping_write_after_call': sum(
            row['functions_with_mapping_write_after_call'] > 0 for row in source_summary),
        'sources_with_assignment_after_call': sum(
            row['functions_with_assignment_after_call'] > 0 for row in source_summary),
        'interpretation': 'Static lexical cues for source review only; all verdicts remain unreviewed.'})
    print((OUT / 'triage_inventory.json').read_text(encoding='utf-8'))


if __name__ == '__main__':
    main()
