"""Summarize the unchanged SmartBERT + static gate on two inspected cohorts."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/hybrid_strategy_v1"


def read(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def scores(truth, decisions):
    tp = sum(a == b == 1 for a, b in zip(truth, decisions))
    fp = sum(a == 0 and b == 1 for a, b in zip(truth, decisions))
    fn = sum(a == 1 and b == 0 for a, b in zip(truth, decisions))
    tn = sum(a == b == 0 for a, b in zip(truth, decisions))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": tp / (tp + fp) if tp + fp else 0,
            "recall": tp / (tp + fn),
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0,
            "balanced_accuracy": (tp / (tp + fn) + tn / (tn + fp)) / 2}


def main():
    smart = {row["case"][:-4]: row for row in read(ROOT / "experiments/hf_specialists_v1/smartbert_all.csv")}
    gates = {row["id"].split("/")[-1]: row for row in
             read(ROOT / "experiments/call_graph_gate_v2/predictions.csv") if row["dataset"] == "rsd"}
    assert len(smart) == len(gates) == 143 and set(smart) == set(gates)
    names = sorted(smart)
    for name in names:
        assert smart[name]["truth"] == gates[name]["label_reentrance"]
    truth = [int(smart[name]["truth"]) for name in names]
    a = [int(smart[name]["decision"]) for name in names]
    b = [int(gates[name]["exposed"]) for name in names]
    external = json.loads((ROOT / "experiments/blockbench_hf_v1/hybrid_diagnostic.json").read_text(encoding="utf-8"))
    report = {
        "status": "retrospective_strategy_selection_not_independent_validation",
        "decision_rule": "SmartBERT argmax reentrancy on any named function AND source-level call_graph gate v2 has any external interaction",
        "rsd": {"smartbert": scores(truth, a), "hybrid": scores(truth, [x & y for x, y in zip(a, b)])},
        "blockbench_v2": {"smartbert": external["results"]["smartbert"],
                          "hybrid": external["results"]["smartbert_and_v2"]},
        "promotion": "experimental source-code triage only; neither cohort is a fresh test of this selected rule",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
