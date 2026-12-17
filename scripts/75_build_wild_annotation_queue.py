"""Build a source-verified, clone-screened, unlabeled review queue."""
import hashlib
import importlib
import json
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from scripts_b.clones import CloneIndex, shingles
from scripts_b.protocols import fingerprint, save_json
from scripts_b.source_structure import remove_comments

MIXED = importlib.import_module('scripts.64_prepare_mixed_source')
OUT = ROOT / 'experiments/annotation_pilot_v1'
CACHE = ROOT / '.tools/annotation_pilot_v1_sources'
SALZANO = ROOT / '.tools/salzano/contracts'
INTERACTION = re.compile(r'\.(?:call|delegatecall|staticcall|send|transfer)\b|\bnew\s+[A-Za-z_]\w*\b')


def git_blob_sha(raw):
    return hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()


def fetch(row, revision):
    path = CACHE / row.filename
    url = (f'https://raw.githubusercontent.com/smartbugs/smartbugs-wild/'
           f'{revision}/contracts/{row.filename}')
    if path.exists():
        raw = path.read_bytes()
    else:
        raw = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=30) as response:
                    raw = response.read()
                break
            except (urllib.error.URLError, TimeoutError):
                if attempt == 2:
                    raise
                time.sleep(1 + attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    if len(raw) != row.bytes or git_blob_sha(raw) != row.blob_sha:
        raise ValueError(f'Git blob verification failed: {row.filename}')
    return row.filename, raw, url


def source_shingles(raw):
    return shingles(MIXED.tokens(raw))


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    selection = json.loads((OUT / 'selection.json').read_text(encoding='utf-8'))
    manifest_path = OUT / 'candidate_manifest.csv'
    if fingerprint(manifest_path) != selection['candidate_manifest_sha256'] or \
            fingerprint(OUT / 'protocol.json') != selection['protocol_sha256']:
        raise ValueError('Frozen candidate pool changed')
    candidates = pd.read_csv(manifest_path)
    with ThreadPoolExecutor(max_workers=8) as pool:
        fetched = dict((name, (raw, url)) for name, raw, url in
                       pool.map(lambda row: fetch(row, protocol['revision']),
                                candidates.itertuples(index=False)))
    known = CloneIndex()
    prior = pd.read_csv(ROOT / 'experiments/mixed_source_v1/roles.csv')
    for row in prior.itertuples(index=False):
        path = ROOT / row.source_path
        known.insert('mixed/' + row.id, source_shingles(path.read_bytes()))
    salzano_count = 0
    for directory in sorted(SALZANO.iterdir()):
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob('*.sol')):
            raw = path.read_bytes()
            tokens = MIXED.tokens(raw)
            if not tokens:
                continue
            known.insert('salzano/' + directory.name + '/' + path.name, shingles(tokens))
            salzano_count += 1
    queue_index = CloneIndex()
    audit = []
    queue = []
    counts = {'interaction': 0, 'comparison': 0}
    template_columns = pd.read_csv(ROOT / 'data/manual_annotation_template.csv', nrows=0).columns.tolist()
    for row in candidates.itertuples(index=False):
        raw, url = fetched[row.filename]
        text = remove_comments(raw.decode('utf-8', 'replace'))
        stratum = 'interaction' if INTERACTION.search(text) else 'comparison'
        tokens = MIXED.tokens(raw)
        values = shingles(tokens) if tokens else None
        reason = ('empty_source' if values is None else
                  'near_known_corpus' if known.matches(values)[0] else
                  'near_queue_source' if queue_index.matches(values)[0] else
                  'stratum_full' if counts[stratum] >= 30 else 'selected')
        digest = hashlib.sha256(raw).hexdigest()
        audit.append({'filename': row.filename, 'source_sha256': digest,
                      'blob_sha': row.blob_sha, 'bytes': len(raw),
                      'selection_stratum': stratum, 'reason': reason})
        if reason != 'selected':
            continue
        queue_index.insert(row.filename, values)
        counts[stratum] += 1
        item = dict.fromkeys(template_columns, '')
        item.update({'source_id': Path(row.filename).stem,
                     'source_url': url, 'source_revision': protocol['revision'],
                     'source_sha256': digest, 'provenance': 'smartbugs-wild',
                     'clone_group': digest[:16], 'role': 'development_pilot'})
        item['selection_stratum'] = stratum
        item['source_bytes'] = len(raw)
        queue.append(item)
    queue_frame = pd.DataFrame(queue, columns=template_columns + ['selection_stratum', 'source_bytes'])
    audit_frame = pd.DataFrame(audit)
    queue_frame.to_csv(OUT / 'review_queue.csv', index=False, lineterminator='\n')
    audit_frame.to_csv(OUT / 'queue_audit.csv', index=False, lineterminator='\n')
    result = {'protocol_sha256': fingerprint(OUT / 'protocol.json'),
              'candidate_manifest_sha256': fingerprint(manifest_path),
              'review_queue_sha256': fingerprint(OUT / 'review_queue.csv'),
              'queue_audit_sha256': fingerprint(OUT / 'queue_audit.csv'),
              'known_sources_indexed': len(prior) + salzano_count,
              'candidates': len(candidates), 'selected': len(queue_frame),
              'selected_strata': counts,
              'audit_reasons': audit_frame.reason.value_counts().to_dict(),
              'note': 'No source label or model score was used. The queue is a development pilot, not an evaluation set.'}
    save_json(OUT / 'queue_inventory.json', result)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
