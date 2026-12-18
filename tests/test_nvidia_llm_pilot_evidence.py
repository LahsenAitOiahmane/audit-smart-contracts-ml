"""Offline checks for the saved NVIDIA benchmark evidence."""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiments/nvidia_llm_pilot_v1"


def test_rsd_decision_evidence_is_complete_and_paired():
    with (OUT / "predictions_rsd_all_decision8b.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with (ROOT / "experiments/mixed_source_v1/predictions.csv").open(encoding="utf-8", newline="") as handle:
        baseline = {
            row["id"].split("/")[-1] + ".sol": row
            for row in csv.DictReader(handle) if row["dataset"] == "rsd"
        }
    summary = json.loads((OUT / "summary.json").read_text(encoding="utf-8"))
    assert len(rows) == len({row["case"] for row in rows}) == len(baseline) == 143
    assert all(row["status"] == "ok" and row["truth"] == baseline[row["case"]]["label_reentrance"] for row in rows)
    assert all(len(row["source_sha256"]) == 64 and 0 <= float(row["score"]) <= 1 for row in rows)
    assert summary["threshold"] == 0.5
    llm = summary["llm"]
    assert (llm["tp"], llm["fp"], llm["fn"], llm["tn"]) == (30, 8, 41, 64)
    assert (summary["archived_mixed_source_baseline"]["tp"], summary["archived_mixed_source_baseline"]["fp"]) == (19, 11)


def test_saved_predictions_do_not_contain_api_key():
    for path in OUT.glob("*"):
        if path.is_file():
            assert "nvapi-" not in path.read_text(encoding="utf-8").lower()
