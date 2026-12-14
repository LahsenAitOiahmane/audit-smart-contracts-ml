"""Predict from deployed runtime bytecode, not contract creation bytecode."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts_b.runtime_inference import predict_runtime_hex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hex_file', type=Path, help='File containing deployed runtime bytecode in hex')
    args = parser.parse_args()
    result = predict_runtime_hex(args.hex_file.read_text(encoding='utf-8'),
                                 ROOT / 'experiments/runtime_source_v1/model.joblib')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
