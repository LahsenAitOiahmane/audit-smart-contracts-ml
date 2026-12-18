"""Recompute the paired, source-level NVIDIA pilot metrics from saved predictions."""

import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/nvidia_llm_pilot_v1"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def scores(truth, prediction, score=None):
    tp = sum(t == 1 and p == 1 for t, p in zip(truth, prediction))
    fp = sum(t == 0 and p == 1 for t, p in zip(truth, prediction))
    fn = sum(t == 1 and p == 0 for t, p in zip(truth, prediction))
    tn = sum(t == 0 and p == 0 for t, p in zip(truth, prediction))
    result = {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": tp / (tp + fp) if tp + fp else 0,
        "recall": tp / (tp + fn) if tp + fn else 0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
        "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2,
    }
    if score is not None:
        result["auc"] = roc_auc_score(truth, score)
        result["average_precision"] = average_precision_score(truth, score)
    return result


def main():
    llm = read_csv(OUT / "predictions_rsd_all_decision8b.csv")
    baseline = {
        row["id"].split("/")[-1] + ".sol": row
        for row in read_csv(ROOT / "experiments/mixed_source_v1/predictions.csv")
        if row["dataset"] == "rsd"
    }
    assert len(llm) == len({row["case"] for row in llm}) == len(baseline) == 143
    assert all(row["status"] == "ok" and row["truth"] == baseline[row["case"]]["label_reentrance"] for row in llm)
    truth = [int(row["truth"]) for row in llm]
    llm_pred = [int(row["prediction"] == "vulnerable") for row in llm]
    base_pred = [int(baseline[row["case"]]["decision"]) for row in llm]
    llm_score = [float(row["score"]) for row in llm]
    base_score = [float(baseline[row["case"]]["score"]) for row in llm]
    groups = defaultdict(list)
    for index, row in enumerate(llm):
        groups[row["family"]].append(index)
    rng = random.Random(42)
    differences = []
    family_names = sorted(groups)
    for _ in range(4000):
        indices = [i for family in rng.choices(family_names, k=len(family_names)) for i in groups[family]]
        if len({truth[i] for i in indices}) < 2:
            continue
        a = scores([truth[i] for i in indices], [llm_pred[i] for i in indices])
        b = scores([truth[i] for i in indices], [base_pred[i] for i in indices])
        differences.append(a["f1"] - b["f1"])
    differences.sort()
    report = {
        "dataset": "RSD pinned d7c9496121931cff7c55b2047d18fb048fefe2cb",
        "sample_count": len(llm),
        "model": "nvidia/nemotron-3.5-decision-8b",
        "threshold": 0.5,
        "llm": scores(truth, llm_pred, llm_score),
        "archived_mixed_source_baseline": scores(truth, base_pred, base_score),
        "llm_median_latency_s": statistics.median(float(row["latency_s"]) for row in llm),
        "f1_gain_family_bootstrap_95pct": [differences[int(0.025 * len(differences))], differences[int(0.975 * len(differences))]],
        "bootstrap_unit": "RSD scenario prefix (00 to 15); 4000 paired resamples, seed 42",
        "limitation": "RSD was previously inspected in this project; this is a retrospective benchmark, not independent prospective validation.",
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
