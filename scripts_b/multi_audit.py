"""Compare local reentrancy detectors without treating their scores as calibrated votes."""

import gc
import hashlib
import importlib.util
import re
from functools import lru_cache
from pathlib import Path

import joblib

from scripts_b.call_graph_features import NEW, TYPED, feature_rows
from scripts_b.source_structure import CALL, FEATURE_NAMES, features


ROOT = Path(__file__).resolve().parents[1]
OWN_BUNDLE = ROOT / "experiments/mixed_source_v1/model.joblib"
SMARTBERT_FILE = ROOT / ".tools/hf_specialists/smartbert/best_model.onnx"
TRUSTCHAIN_FILE = ROOT / ".tools/hf_specialists/trustchain/model.safetensors"
ALLOWED = ("own", "smartbert", "trustchain")


def interaction_lines(rows):
    """Candidate source lines, not a claim that an exploit exists at that line."""
    found = []
    for fn, vector in rows:
        if vector[16] <= 0:
            continue
        masked = re.sub(r"/\*.*?\*/|//[^\n]*", lambda match: re.sub(r"[^\n]", " ", match.group()),
                        fn.code, flags=re.S)
        direct = []
        for kind, pattern in (("external_call", CALL), ("contract_creation", NEW), ("typed_callback", TYPED)):
            for match in pattern.finditer(masked):
                direct.append({"contract": fn.contract, "function": fn.name,
                               "line": fn.start_line + masked.count("\n", 0, match.start()), "kind": kind})
        found.extend(direct or [{"contract": fn.contract, "function": fn.name,
                                 "line": fn.start_line, "kind": "indirect_helper"}])
    return sorted({(row["contract"], row["function"], row["line"], row["kind"]): row
                   for row in found}.values(), key=lambda row: (row["line"], row["function"]))[:40]


@lru_cache(maxsize=1)
def own_bundle():
    return joblib.load(OWN_BUNDLE)


def _specialists():
    spec = importlib.util.spec_from_file_location("hf_specialists", ROOT / "scripts/92_evaluate_hf_specialists.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def available():
    return {"own": OWN_BUNDLE.exists(), "smartbert": SMARTBERT_FILE.exists(),
            "trustchain": TRUSTCHAIN_FILE.exists()}


def _fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze(raw: bytes, selected=("own", "smartbert", "trustchain"), progress=None):
    selected = tuple(selected)
    if not selected or len(selected) != len(set(selected)) or any(item not in ALLOWED for item in selected):
        raise ValueError("Sélection de modèles invalide.")
    if len(raw) > 1_000_000:
        raise ValueError("Le code dépasse la limite de 1 Mo.")
    source = raw.decode("utf-8-sig")
    result = {"status": "experimental", "scope": "reentrancy_only",
              "source_sha256": hashlib.sha256(raw).hexdigest(),
              "selected_models": list(selected), "models": {},
              "decision_rule": "priority: smartbert > own > trustchain; positive requires static exposure",
              "interpretation": "Signals require manual review; no alert does not establish safety."}
    total = len(selected) + 2
    for index, name in enumerate(selected):
        if progress:
            progress(name, index, total)
        path = {"own": OWN_BUNDLE, "smartbert": SMARTBERT_FILE, "trustchain": TRUSTCHAIN_FILE}[name]
        if not path.exists():
            result["models"][name] = {"status": "unavailable", "reason": "Checkpoint local absent."}
            continue
        try:
            if name == "own":
                bundle = own_bundle()
                if list(bundle["features"]) != list(FEATURE_NAMES):
                    raise ValueError("Les caractéristiques du modèle ne correspondent pas.")
                score = float(bundle["model"].predict_proba(features(source)[None, :])[0, 1])
                decision = score >= float(bundle["threshold"])
                focus = "contract"
            else:
                predictor = getattr(_specialists(), name)()
                score, decision, focus, status = predictor(source)
                del predictor
                gc.collect()
                if status != "ok":
                    raise ValueError(status)
            result["models"][name] = {"status": "ok", "decision": bool(decision),
                                      "score_reentrancy": round(float(score), 6), "focus": focus,
                                      "checkpoint_sha256": _fingerprint(path)}
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as exc:
            result["models"][name] = {"status": "error", "reason": str(exc)[:240]}
    if progress:
        progress("static", len(selected), total)
    rows = feature_rows(raw)
    exposed = [{"contract": fn.contract, "function": fn.name, "line": fn.start_line}
               for fn, vector in rows if vector[16] > 0]
    evidence = interaction_lines(rows)
    gate = bool(exposed)
    result["named_functions"] = len(rows)
    result["static"] = {"external_interaction_found": gate, "exposed_functions": exposed[:20],
                        "interaction_lines": evidence, "exposed_function_count": len(exposed)}
    if progress:
        progress("fusion", len(selected) + 1, total)
    successful = {name: item for name, item in result["models"].items() if item["status"] == "ok"}
    votes = {item["decision"] for item in successful.values()}
    result["disagreement"] = len(votes) > 1
    primary = next((name for name in ("smartbert", "own", "trustchain") if name in selected), None)
    result["primary_model"] = primary
    if not rows or not primary or primary not in successful:
        result.update(triage="not_evaluable", decision=None,
                      reason="Aucune fonction nommée ou modèle principal indisponible.")
        return result
    primary_signal = successful[primary]["decision"]
    result["decision"] = bool(primary_signal and gate)
    result["triage"] = ("review" if result["decision"] else
                        "model_signal_without_static_exposure" if primary_signal else "no_alert")
    if "smartbert" in successful:
        result["smartbert"] = {"decision": successful["smartbert"]["decision"],
                               "score_reentrancy": successful["smartbert"]["score_reentrancy"],
                               "highest_scoring_function": successful["smartbert"]["focus"]}
    return result
