"""Local SmartBERTv2 triage with a frozen static external-interaction gate."""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts_b.call_graph_features import feature_rows  # noqa: E402

SPEC = importlib.util.spec_from_file_location("hf_specialists", ROOT / "scripts/92_evaluate_hf_specialists.py")
specialists = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(specialists)


def analyze(raw: bytes, predictor=None):
    if len(raw) > 1_000_000:
        raise ValueError("La limite expérimentale est de 1 Mo de code source.")
    source = raw.decode("utf-8-sig")
    rows = feature_rows(raw)
    base = {
        "status": "experimental",
        "scope": "reentrancy_only",
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "named_functions": len(rows),
        "method": "SmartBERTv2 ONNX sur CPU + filtre statique d'interaction externe v2",
    }
    if not rows:
        return {**base, "triage": "not_evaluable", "decision": None,
                "reason": "Aucune fonction Solidity nommée n'a été extraite."}
    predict = predictor if predictor is not None else specialists.smartbert()
    score, model_decision, focus, model_status = predict(source)
    if model_status != "ok":
        return {**base, "triage": "not_evaluable", "decision": None,
                "reason": f"Échec de l'inférence : {model_status}"}
    exposed = [
        {"contract": fn.contract, "function": fn.name, "line": fn.start_line}
        for fn, vector in rows if vector[16] > 0
    ]
    gate = bool(exposed)
    decision = bool(model_decision and gate)
    triage = ("review" if decision else
              "model_signal_without_static_exposure" if model_decision else "no_alert")
    return {
        **base, "triage": triage, "decision": decision,
        "smartbert": {"decision": bool(model_decision), "score_reentrancy": round(score, 6),
                      "highest_scoring_function": focus},
        "static": {"external_interaction_found": gate, "exposed_functions": exposed[:20],
                   "exposed_function_count": len(exposed)},
        "interpretation": "Un signal exige une revue humaine; l'absence de signal ne prouve pas la sûreté.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Fichier Solidity à examiner")
    args = parser.parse_args()
    print(json.dumps(analyze(args.source.read_bytes()), ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
