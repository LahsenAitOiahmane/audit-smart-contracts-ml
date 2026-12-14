"""Research-only function scores from the SCRUBD real-world candidate."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import joblib
import numpy as np

from scripts_b.solidity_functions import extract_functions
from scripts_b.source_structure import features

MODEL = ROOT / 'experiments/scrubd_real_v2/model.joblib'


def screen_file(path: Path, model_path: Path = MODEL) -> dict:
    source = path.read_bytes()
    functions = extract_functions(source)
    if not functions:
        raise ValueError('No named Solidity functions could be parsed.')
    artifact = joblib.load(model_path)
    texts = [fn.state_declarations + '\n' + fn.code for fn in functions]
    data = np.stack([features(text) for text in texts]) if artifact['name'] == 'structural' else texts
    probabilities = artifact['model'].predict_proba(data)[:, 1]
    return {'source': str(path), 'method': artifact['name'], 'threshold': artifact['threshold'],
            'functions': [{'contract': fn.contract, 'function': fn.name,
                           'line': fn.start_line, 'score': round(float(p), 6),
                           'signal': bool(p >= artifact['threshold'])}
                          for fn, p in zip(functions, probabilities)],
            'warning': ('Experimental research score. The within-SCRUBD test had precision 0.585; '
                        'this model has no confirmed external generalization. A negative signal '
                        'does not establish contract safety.')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Solidity .sol file')
    args = parser.parse_args()
    try:
        print(json.dumps(screen_file(args.source), ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
