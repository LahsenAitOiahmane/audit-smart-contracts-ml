"""Experimental CPU comparison of SmartBERTv2 and TrustChainAI on one Solidity file."""

import argparse
import gc
import hashlib
import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hf_specialists", ROOT / "scripts/92_evaluate_hf_specialists.py")
specialists = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(specialists)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fichier Solidity")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    source = raw.decode("utf-8-sig")
    outputs = {}
    for name, factory in (("smartbert", specialists.smartbert), ("trustchain", specialists.trustchain)):
        predict = factory()
        score, decision, focus, status = predict(source)
        outputs[name] = {
            "decision": decision, "score_reentrancy": round(score, 6),
            "focus": focus, "status": status,
        }
        del predict
        gc.collect()
    a, b = outputs["smartbert"]["decision"], outputs["trustchain"]["decision"]
    print(json.dumps({
        "status": "experimental",
        "scope": "reentrancy_only",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "models": outputs,
        "fusion": {"and": a & b, "or": a | b},
        "warning": "Les scores ne sont pas calibrés; aucune de ces décisions ne prouve une exploitation.",
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
