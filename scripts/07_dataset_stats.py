"""
07_dataset_stats.py — Statistiques du dataset v2 et figures associées.

Calcule les longueurs de séquences, le vocabulaire d'opcodes et la répartition
multi-label, puis écrit :
  - data/processed/dataset_v2_stats.json
  - docs/.../figures/fig10_sequence_lengths.png

Usage :
  .venv\\Scripts\\python.exe scripts\\07_dataset_stats.py
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "data" / "processed" / "dataset_v2.csv"
SPLITS = ROOT / "data" / "splits"
OUT = ROOT / "data" / "processed" / "dataset_v2_stats.json"
FIG = ROOT / "docs" / "A_donnees_statique_baselines" / "figures" / "fig10_sequence_lengths.png"

CLASSES = ["reentrance", "arithm", "unchecked", "access_control"]


def describe(values) -> dict:
    v = np.asarray(values, dtype=float)
    return {
        "n": int(len(v)),
        "mean": float(v.mean()),
        "std": float(v.std()),
        "min": float(v.min()),
        "p25": float(np.percentile(v, 25)),
        "median": float(np.median(v)),
        "p75": float(np.percentile(v, 75)),
        "p95": float(np.percentile(v, 95)),
        "max": float(v.max()),
    }


def main() -> None:
    df = pd.read_csv(DATASET)

    vocab = Counter()
    lengths = []
    for path in (ROOT / "data" / "processed" / "opcodes_v2").glob("*.txt"):
        tokens = path.read_text(encoding="utf-8").split()
        vocab.update(tokens)
        lengths.append(len(tokens))
    # On aligne les longueurs sur les ids du dataset pour éviter tout fichier orphelin.
    n_tokens = df["n_tokens"].to_numpy()

    stats = {
        "n_contracts": int(len(df)),
        "n_tokens": describe(n_tokens),
        "vocab_size": int(len(vocab)),
        "top_opcodes": vocab.most_common(20),
        "labels": {
            "clean": int((df["label_binaire"] == 0).sum()),
            "vulnerable": int((df["label_binaire"] == 1).sum()),
            **{c: int(df[f"label_{c}"].sum()) for c in CLASSES},
        },
        "multi_label": {
            "n_classes_par_contrat": {
                str(k): int(v)
                for k, v in df[[f"label_{c}" for c in CLASSES]].sum(axis=1).value_counts().sort_index().items()
            },
            "n_vulnerabilites_moyen": float(df[[f"label_{c}" for c in CLASSES]].sum(axis=1).mean()),
        },
        "n_detecteurs_total": describe(df["n_detecteurs_total"]),
        "splits": {},
    }

    for name in ("train", "val", "test"):
        split = pd.read_csv(SPLITS / f"{name}.csv")
        stats["splits"][name] = {
            "n": int(len(split)),
            "clean": int((split["label_binaire"] == 0).sum()),
            "vulnerable": int((split["label_binaire"] == 1).sum()),
            "labels": {c: int(split[f"label_{c}"].sum()) for c in CLASSES},
            "n_tokens": describe(split["n_tokens"]),
        }

    OUT.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    # Figure : distribution des longueurs (train / val / test)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = np.logspace(np.log10(max(n_tokens.min(), 1)), np.log10(n_tokens.max()), 60)
    for name, color in (("train", "#4F8A5B"), ("val", "#2E5A88"), ("test", "#C0504D")):
        values = pd.read_csv(SPLITS / f"{name}.csv")["n_tokens"].to_numpy()
        ax.hist(values, bins=bins, alpha=0.5, label=f"{name} (n={len(values)})", color=color)
    ax.set_xscale("log")
    ax.set_xlabel("Longueur de la séquence d'opcodes (tokens, échelle log)")
    ax.set_ylabel("Nombre de contrats")
    ax.set_title("Dataset v2 — distribution des longueurs de séquences")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG, dpi=150)
    plt.close(fig)

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
