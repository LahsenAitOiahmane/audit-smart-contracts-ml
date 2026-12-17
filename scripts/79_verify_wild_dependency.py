"""Verify the pinned source of the Multipliers FATHER dependency."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts_b.protocols import fingerprint, save_json

OUT = ROOT / 'experiments/annotation_pilot_v1'
CACHE = ROOT / '.tools/annotation_pilot_v1_sources'
ADDRESS = '0x7cdfa222f37f5c4cce49b3bbfc415e8c911d1cd8'
BLOB_SHA = 'd4b3e21e364b4b946695b7fef220d6a3b7c1b285'
SOURCE_SHA256 = '0107141240cdc25378308ad0642232ac40b897a36124720f6006873de36ed234'


def main():
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    filename = ADDRESS + '.sol'
    url = ('https://raw.githubusercontent.com/smartbugs/smartbugs-wild/' +
           protocol['revision'] + '/contracts/' + filename)
    path = CACHE / filename
    if path.exists():
        raw = path.read_bytes()
    else:
        with urllib.request.urlopen(url, timeout=30) as response:
            raw = response.read()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    blob_sha = hashlib.sha1(b'blob ' + str(len(raw)).encode() + b'\0' + raw).hexdigest()
    if blob_sha != BLOB_SHA or hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError('FATHER source differs from the pinned Git blob')
    report = {
        'source_url': url, 'revision': protocol['revision'],
        'contracts_tree_sha': protocol['contracts_tree_sha'],
        'git_blob_sha1': blob_sha, 'source_sha256': fingerprint(path),
        'source_bytes': len(raw),
        'multipliers_source_id': '0x40d149f29f27d5da19b580ff642283b3c5753cea',
        'address_match': True,
        'review_scope': 'Pinned source-level dependency only; deployed bytecode and exploitability are not established.',
    }
    save_json(OUT / 'father_dependency.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
