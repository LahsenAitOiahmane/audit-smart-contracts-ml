"""Experimental NVIDIA-hosted reentrancy assessment for one Solidity file."""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


PILOT = Path(__file__).with_name("88_nvidia_llm_pilot.py")
spec = importlib.util.spec_from_file_location("nvidia_llm_pilot", PILOT)
pilot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fichier Solidity à analyser")
    parser.add_argument("--model", choices=pilot.MODELS, default="nvidia/nemotron-3.5-decision-8b")
    args = parser.parse_args()
    raw = args.source.read_bytes()
    source = pilot.uncomment(raw.decode("utf-8-sig"))
    if len(source) > 18000:
        parser.error("Le prototype accepte au plus 18 000 caractères après retrait des commentaires")
    key = pilot.api_key()
    label, line, reason, latency, usage, score = (
        pilot.query_decision(source, key) if args.model.endswith("decision-8b")
        else pilot.query(args.model, source, key)
    )
    print(json.dumps({
        "status": "experimental",
        "scope": "reentrancy_only",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "model": args.model,
        "decision": label,
        "score": score,
        "line": line,
        "reason": reason,
        "latency_s": latency,
        "warning": "Le score n'est pas une probabilité calibrée ni une preuve d'exploitabilité.",
    }, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
