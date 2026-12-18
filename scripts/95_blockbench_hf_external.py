"""Prepare then score a pinned, source-deduplicated BlockBench v2 stress test."""

import argparse
import csv
import hashlib
import importlib.util
import json
import subprocess
import time
from pathlib import Path

from sklearn.metrics import confusion_matrix
from scipy.stats import beta


ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / ".tools/blockbench"
OUT = ROOT / "experiments/blockbench_hf_v1"
REVISION = "ed3e52800e2b0a171a69aeb9eee95a8eb068e54a"
SPEC = importlib.util.spec_from_file_location("hf_specialists", ROOT / "scripts/92_evaluate_hf_specialists.py")
specialists = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(specialists)


def known_hashes():
    hashes = set()
    for path in (ROOT / "experiments").rglob("*.csv"):
        if OUT in path.parents or path.stat().st_size > 5_000_000:
            continue
        with path.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                for field in ("source_sha256", "sha256", "source_hash"):
                    value = row.get(field) or ""
                    if len(value) == 64:
                        hashes.add(value.lower())
    return hashes


def prepare():
    head = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if head != REVISION:
        raise RuntimeError(f"Wrong BlockBench revision: {head}")
    prior = known_hashes()
    rows, exclusions = [], []
    for subset in ("gs", "negative"):
        base = REPO / "data/v2/datasets" / subset
        for meta_path in sorted((base / "metadata").glob("*.json")):
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if subset == "gs" and meta.get("vulnerability_type") != "reentrancy":
                continue
            if subset == "negative" and meta.get("is_vulnerable") is not False:
                continue
            sample_id = meta_path.stem
            source_path = base / "contracts" / f"{sample_id}.sol"
            if not source_path.is_file():
                exclusions.append({"id": sample_id, "reason": "missing_source"})
                continue
            raw = source_path.read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            if not specialists.extract_functions(raw):
                exclusions.append({"id": sample_id, "reason": "no_named_function"})
                continue
            if digest in prior:
                exclusions.append({"id": sample_id, "reason": "prior_exact_source"})
                continue
            rows.append({
                "id": sample_id, "subset": subset, "truth": int(subset == "gs"),
                "source_sha256": digest,
                "source_path": f"data/v2/datasets/{subset}/contracts/{sample_id}.sol",
            })
    seen = set()
    retained = []
    for row in sorted(rows, key=lambda x: x["id"]):
        if row["source_sha256"] in seen:
            exclusions.append({"id": row["id"], "reason": "duplicate_source"})
        else:
            seen.add(row["source_sha256"])
            retained.append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {"revision": REVISION, "cases": retained, "exclusions": exclusions}
    path = OUT / "manifest.json"
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("Frozen manifest differs from current selection")
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {len(retained)} sources: {sum(x['truth'] for x in retained)} positive, "
          f"{sum(not x['truth'] for x in retained)} negative; {len(exclusions)} exclusions")


def score(model_name):
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["revision"] == REVISION
    predict = getattr(specialists, model_name)()
    rows = []
    path = OUT / f"{model_name}.csv"
    for case in manifest["cases"]:
        raw = (REPO / case["source_path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == case["source_sha256"]
        start = time.monotonic()
        value, decision, focus, status = predict(raw.decode("utf-8-sig"))
        rows.append({
            "id": case["id"], "truth": case["truth"], "source_sha256": case["source_sha256"],
            "model": model_name, "decision": decision, "score_reentrancy": round(value, 9),
            "focus": focus, "status": status, "latency_s": round(time.monotonic() - start, 3),
            "rss_mb": round(specialists.PROCESS.memory_info().rss / 1e6, 1),
        })
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(f"{case['id']}: {decision} {status}", flush=True)
    print(f"Saved {len(rows)} predictions to {path}")


def summarize():
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    names = [case["id"] for case in manifest["cases"]]
    truth = [case["truth"] for case in manifest["cases"]]
    predictions = {}
    for model in ("smartbert", "trustchain"):
        with (OUT / f"{model}.csv").open(encoding="utf-8", newline="") as handle:
            rows = {row["id"]: row for row in csv.DictReader(handle)}
        assert set(rows) == set(names)
        for case in manifest["cases"]:
            row = rows[case["id"]]
            assert row["source_sha256"] == case["source_sha256"] and int(row["truth"]) == case["truth"]
            assert row["status"] == "ok", row
        predictions[model] = [int(rows[x]["decision"]) for x in names]

    def measure(values):
        tn, fp, fn, tp = confusion_matrix(truth, values, labels=[0, 1]).ravel()
        def interval(k, total):
            return [0 if k == 0 else float(beta.ppf(0.025, k, total - k + 1)),
                    1 if k == total else float(beta.ppf(0.975, k + 1, total - k))]
        return {
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "positive_recall": tp / (tp + fn),
            "positive_recall_95pct_exact": interval(tp, tp + fn),
            "negative_false_positive_rate": fp / (fp + tn),
            "negative_false_positive_rate_95pct_exact": interval(fp, fp + tn),
            "precision": tp / (tp + fp) if tp + fp else 0,
            "f1_descriptive": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
        }

    a, b = predictions["smartbert"], predictions["trustchain"]
    report = {
        "revision": REVISION, "positive_sources": sum(truth), "negative_sources": len(truth) - sum(truth),
        "smartbert": measure(a), "trustchain": measure(b),
        "and": measure([x & y for x, y in zip(a, b)]),
        "or": measure([x | y for x, y in zip(a, b)]),
        "note": "Only a few unique positive sources and an enriched negative set. F1 is descriptive, not a deployment estimate.",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def target_check():
    """Post-hoc diagnostic: classify the labeled function, not only its file."""
    manifest = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    predict = specialists.smartbert()
    rows = []
    for case in manifest["cases"]:
        if not case["truth"]:
            continue
        raw = (REPO / case["source_path"]).read_bytes()
        meta_path = REPO / "data/v2/datasets/gs/metadata" / f"{case['id']}.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        names = [value.strip() for value in meta["vulnerable_function"].split(",")]
        functions = [fn for fn in specialists.extract_functions(raw)
                     if fn.contract == meta["vulnerable_contract"] and fn.name in names]
        if not functions:
            raise RuntimeError(f"Ground-truth function missing: {case['id']}")
        for fn in functions:
            wrapped = f"pragma solidity ^0.8.0; contract {fn.contract} {{ {fn.code} }}"
            score, decision, _, status = predict(wrapped)
            rows.append({"id": case["id"], "contract": fn.contract, "function": fn.name,
                         "start_line": fn.start_line, "score_reentrancy": round(score, 9),
                         "decision": decision, "status": status})
    path = OUT / "target_function_diagnostic.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} target function predictions to {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "smartbert", "trustchain", "summary", "target_check"))
    step = parser.parse_args().step
    if step == "prepare":
        prepare()
    elif step == "summary":
        summarize()
    elif step == "target_check":
        target_check()
    else:
        score(step)


if __name__ == "__main__":
    main()
