"""
09_baseline_final_csv.py — Baseline « historique » sur final.csv (splits v1).

La mission demandait de commencer sur final.csv puis de refaire les baselines sur
des splits propres. Ce script documente la première étape, volontairement séparée
des résultats finaux :

  - données : data/splits_v1/{train,val,test}.csv (121 contrats uniques, 84/12/25) ;
  - cible : réentrance uniquement (final.csv ne fournit que ce label) ;
  - modèles : Random Forest, XGBoost, SVM linéaire calibré ;
  - vectorisation ajustée sur le train uniquement.

AVERTISSEMENT : le test ne contient que 25 contrats (24 positifs, 1 négatif).
Les scores sont donc instables et non comparables aux résultats v2. Ce script
sert à illustrer le biais de final.csv, pas à produire les métriques finales.

Sorties :
  - baselines/final_csv_baseline_metrics.csv
  - baselines/final_csv_baseline_summary.json
  - docs/A_donnees_statique_baselines/figures/fig15_final_csv_baseline.png

Usage :
  .venv\\Scripts\\python.exe scripts\\09_baseline_final_csv.py
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits_v1"
BASE_DIR = ROOT / "baselines"
FIG_DIR = ROOT / "docs" / "A_donnees_statique_baselines" / "figures"
SEED = 42
NGRAM = (1, 2)
MAX_FEATURES = 6000
MIN_DF = 3
TARGET = "label_reentrance"


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"{name}.csv")
    df["doc"] = df["opcodes_path"].map(
        lambda p: " ".join((ROOT / p).read_text(encoding="utf-8").split())
    )
    return df


def vectorize(train_docs, other_docs):
    count = CountVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=NGRAM,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        dtype=np.float32,
    )
    tfidf = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=NGRAM,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        dtype=np.float32,
    )
    X_tr_c = count.fit_transform(train_docs)
    X_ot_c = [count.transform(d) for d in other_docs]
    X_tr_t = tfidf.fit_transform(train_docs)
    X_ot_t = [tfidf.transform(d) for d in other_docs]
    return (count, X_tr_c, X_ot_c), (tfidf, X_tr_t, X_ot_t)


def build_model(name: str, y_train):
    pos = int(np.sum(y_train))
    neg = int(len(y_train) - pos)
    scale = (neg / pos) if pos else 1.0
    if name == "random_forest":
        return RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        )
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            scale_pos_weight=scale,
            n_jobs=-1,
            random_state=SEED,
        )
    return CalibratedClassifierCV(
        LinearSVC(C=0.5, class_weight="balanced", dual=True, max_iter=20000, random_state=SEED),
        method="sigmoid",
        cv=3,
    )


def best_threshold(y_true, proba) -> float:
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def main() -> None:
    train, val, test = load_split("train"), load_split("val"), load_split("test")
    y_tr = train[TARGET].to_numpy()
    y_va = val[TARGET].to_numpy()
    y_te = test[TARGET].to_numpy()

    (count, X_tr_c, (X_va_c, X_te_c)), (tfidf, X_tr_t, (X_va_t, X_te_t)) = vectorize(
        train["doc"], [val["doc"], test["doc"]]
    )

    rows = []
    probas = {}
    t0 = time.perf_counter()
    for name in ("random_forest", "xgboost", "svm_lineaire"):
        X_tr = X_tr_t if name == "svm_lineaire" else X_tr_c
        X_va = X_va_t if name == "svm_lineaire" else X_va_c
        X_te = X_te_t if name == "svm_lineaire" else X_te_c

        model = build_model(name, y_tr)
        model.fit(X_tr, y_tr)
        p_va = model.predict_proba(X_va)[:, 1]
        p_te = model.predict_proba(X_te)[:, 1]
        th = best_threshold(y_va, p_va)
        pred = (p_te >= th).astype(int)
        probas[name] = p_te
        rows.append(
            {
                "modele": name,
                "cible": "reentrance",
                "split": "test",
                "n": int(len(y_te)),
                "positifs": int(y_te.sum()),
                "seuil": th,
                "accuracy": float(accuracy_score(y_te, pred)),
                "precision": float(precision_score(y_te, pred, zero_division=0)),
                "recall": float(recall_score(y_te, pred, zero_division=0)),
                "f1": float(f1_score(y_te, pred, zero_division=0)),
                "roc_auc": float(roc_auc_score(y_te, p_te)),
            }
        )
        print(f"  {name:15s} F1={rows[-1]['f1']:.3f} AUC={rows[-1]['roc_auc']:.3f} (seuil={th:.2f})")

    # Baseline naïve : tout positif (classe majoritaire du test).
    pred_naif = np.ones_like(y_te)
    rows.append(
        {
            "modele": "naif",
            "cible": "reentrance",
            "split": "test",
            "n": int(len(y_te)),
            "positifs": int(y_te.sum()),
            "seuil": None,
            "accuracy": float(accuracy_score(y_te, pred_naif)),
            "precision": float(precision_score(y_te, pred_naif, zero_division=0)),
            "recall": float(recall_score(y_te, pred_naif, zero_division=0)),
            "f1": float(f1_score(y_te, pred_naif, zero_division=0)),
            "roc_auc": 0.5,
        }
    )

    metrics = pd.DataFrame(rows)
    metrics.to_csv(BASE_DIR / "final_csv_baseline_metrics.csv", index=False)

    summary = {
        "source": "data/raw/demir/final.csv via data/splits_v1/",
        "seed": SEED,
        "ngram": list(NGRAM),
        "vectorisation_fit": "train uniquement",
        "cible": TARGET,
        "counts": {
            "train": int(len(y_tr)),
            "val": int(len(y_va)),
            "test": int(len(y_te)),
            "positifs_test": int(y_te.sum()),
            "negatifs_test": int(len(y_te) - y_te.sum()),
        },
        "metriques": rows,
        "duree_s": round(time.perf_counter() - t0, 1),
        "avertissement": (
            "Test v1 = 25 contrats (24 positifs, 1 négatif) : scores instables et non "
            "comparables aux résultats v2. Sert uniquement à documenter le biais de final.csv."
        ),
    }
    (BASE_DIR / "final_csv_baseline_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    fig, ax = plt.subplots(figsize=(7, 4))
    models = metrics["modele"].tolist()
    vals = metrics["f1"].tolist()
    colors = ["#4F8A5B", "#2E5A88", "#C0504D", "#999999"]
    ax.bar(models, vals, color=colors[: len(models)])
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("F1 (test v1)")
    ax.set_title("Baseline historique sur final.csv — test = 25 contrats")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig15_final_csv_baseline.png", dpi=150)
    plt.close(fig)

    print("Fichiers : baselines/final_csv_baseline_metrics.csv, final_csv_baseline_summary.json")


if __name__ == "__main__":
    main()
