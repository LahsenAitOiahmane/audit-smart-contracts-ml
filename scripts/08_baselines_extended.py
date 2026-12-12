"""
08_baselines_extended.py — Compléments demandés au bloc Baselines de la Personne A.

Ajoute :
  1. comparaison des n-grammes 1, 2 et 3 (XGBoost, cible reentrance) ;
  2. validation croisée stratifiée sur le train (RF / XGBoost / SVM, cible reentrance) ;
  3. baselines one-vs-rest multi-label pour les 4 classes ;
  4. export des prédictions multi-label et des noms de fichiers demandés
     (predictions/rf_test.csv, xgb_test.csv, svm_test.csv).

Toutes les vectorisations sont ajustées sur le train uniquement.
Aucun rééquilibrage de données : les modèles utilisent des poids de classe calculés
sur le train (`class_weight` / `scale_pos_weight`).

Sorties :
  - baselines/ngram_metrics.csv
  - baselines/cv_metrics.csv
  - baselines/multilabel_metrics.csv
  - baselines/extended_summary.json
  - predictions/<modele>_multilabel_test.csv
  - predictions/{rf,xgb,svm}_test.csv (alias binaire reentrance)
  - docs/.../figures/fig12_ngram_comparison.png
  - docs/.../figures/fig13_multilabel_f1.png
  - docs/.../figures/fig14_cv_f1.png

Usage :
  .venv\\Scripts\\python.exe scripts\\08_baselines_extended.py
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
PRED_DIR = ROOT / "predictions"
BASE_DIR = ROOT / "baselines"
FIG_DIR = ROOT / "docs" / "A_donnees_statique_baselines" / "figures"

SEED = 42
CLASSES = ["reentrance", "arithm", "unchecked", "access_control"]
COLORS = {"random_forest": "#4F8A5B", "xgboost": "#2E5A88", "svm_lineaire": "#C0504D"}


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"{name}.csv")
    df["doc"] = df["opcodes_path"].map(
        lambda p: " ".join((ROOT / p).read_text(encoding="utf-8").split())
    )
    return df


def vectorize(train_docs, other_docs, ngram):
    vec = CountVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=ngram,
        max_features=12000 if ngram == (1, 3) else 6000,
        min_df=3,
        dtype=np.float32,
    )
    X_train = vec.fit_transform(train_docs)
    X_others = [vec.transform(docs) for docs in other_docs]
    return vec, X_train, X_others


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


def proba_of(model, X):
    return model.predict_proba(X)[:, 1]


def main() -> None:
    t0 = time.perf_counter()
    train, val, test = load_split("train"), load_split("val"), load_split("test")

    # ------------------------------------------------------------------
    # 1. Comparaison des n-grammes (XGBoost, cible reentrance)
    # ------------------------------------------------------------------
    print("=== 1. n-grammes 1, 2, 3 ===")
    ngram_rows = []
    ngram_curves = {}
    y_tr = train["label_reentrance"].to_numpy()
    y_va = val["label_reentrance"].to_numpy()
    y_te = test["label_reentrance"].to_numpy()
    for n in (1, 2, 3):
        vec, X_tr, (X_va, X_te) = vectorize(
            train["doc"], [val["doc"], test["doc"]], (1, n)
        )
        model = build_model("xgboost", y_tr)
        model.fit(X_tr, y_tr)
        p_va, p_te = proba_of(model, X_va), proba_of(model, X_te)
        th = best_threshold(y_va, p_va)
        pred = (p_te >= th).astype(int)
        row = {
            "ngram_max": n,
            "n_features": int(X_tr.shape[1]),
            "seuil": th,
            "accuracy": float(accuracy_score(y_te, pred)),
            "precision": float(precision_score(y_te, pred, zero_division=0)),
            "recall": float(recall_score(y_te, pred, zero_division=0)),
            "f1": float(f1_score(y_te, pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_te, p_te)),
        }
        ngram_rows.append(row)
        ngram_curves[n] = row
        print(f"  1-{n} : {row['n_features']} features | F1={row['f1']:.3f} | AUC={row['roc_auc']:.3f}")
    pd.DataFrame(ngram_rows).to_csv(BASE_DIR / "ngram_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 2. Validation croisée sur le train (cible reentrance)
    # ------------------------------------------------------------------
    print("\n=== 2. Validation croisée (3 folds, train) ===")
    _, X_tr, _ = vectorize(train["doc"], [], (1, 2))
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv_rows = []
    for name in ("random_forest", "xgboost", "svm_lineaire"):
        model = build_model(name, y_tr)
        scores = cross_validate(
            model,
            X_tr,
            y_tr,
            cv=cv,
            scoring={"f1": "f1", "roc_auc": "roc_auc", "precision": "precision", "recall": "recall"},
            n_jobs=1,
        )
        row = {
            "modele": name,
            "folds": 3,
            "f1_mean": float(np.mean(scores["test_f1"])),
            "f1_std": float(np.std(scores["test_f1"])),
            "roc_auc_mean": float(np.mean(scores["test_roc_auc"])),
            "roc_auc_std": float(np.std(scores["test_roc_auc"])),
            "precision_mean": float(np.mean(scores["test_precision"])),
            "recall_mean": float(np.mean(scores["test_recall"])),
        }
        cv_rows.append(row)
        print(f"  {name:15s} F1={row['f1_mean']:.3f} ± {row['f1_std']:.3f} | AUC={row['roc_auc_mean']:.3f}")
    pd.DataFrame(cv_rows).to_csv(BASE_DIR / "cv_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 3. One-vs-rest multi-label (4 classes)
    # ------------------------------------------------------------------
    print("\n=== 3. One-vs-rest multi-label ===")
    ml_rows = []
    ml_summary = {}

    # Une seule vectorisation (1,2) pour toutes les classes.
    _, X_tr_ml, (X_va_ml, X_te_ml) = vectorize(
        train["doc"], [val["doc"], test["doc"]], (1, 2)
    )
    for model_name in ("random_forest", "xgboost", "svm_lineaire"):
        probas_test, probas_val = {}, {}
        thresholds, inf_times = {}, {}
        for cls in CLASSES:
            y_tr_c = train[f"label_{cls}"].to_numpy()
            y_va_c = val[f"label_{cls}"].to_numpy()
            y_te_c = test[f"label_{cls}"].to_numpy()

            model = build_model(model_name, y_tr_c)
            model.fit(X_tr_ml, y_tr_c)

            t_inf = time.perf_counter()
            p_te = proba_of(model, X_te_ml)
            inf_times[cls] = (time.perf_counter() - t_inf) / len(y_te_c)
            p_va = proba_of(model, X_va_ml)

            th = best_threshold(y_va_c, p_va)
            thresholds[cls] = th
            pred = (p_te >= th).astype(int)
            probas_test[cls] = p_te
            probas_val[cls] = p_va

            ml_rows.append(
                {
                    "modele": model_name,
                    "classe": cls,
                    "n_positifs_test": int(y_te_c.sum()),
                    "seuil": th,
                    "accuracy": float(accuracy_score(y_te_c, pred)),
                    "precision": float(precision_score(y_te_c, pred, zero_division=0)),
                    "recall": float(recall_score(y_te_c, pred, zero_division=0)),
                    "f1": float(f1_score(y_te_c, pred, zero_division=0)),
                    "roc_auc": float(roc_auc_score(y_te_c, p_te)),
                }
            )
            print(
                f"  {model_name:15s} {cls:15s} F1={ml_rows[-1]['f1']:.3f} "
                f"AUC={ml_rows[-1]['roc_auc']:.3f} (seuil={th:.2f})"
            )
        ml_summary[model_name] = {"seuils": thresholds, "temps_inference_par_classe_s": inf_times}

        # Export multi-label
        out = pd.DataFrame({"id": test["id"].to_numpy()})
        for cls in CLASSES:
            out[f"p_{cls}"] = np.round(probas_test[cls], 6)
        out["temps_inference_s"] = round(sum(inf_times.values()), 8)
        out = out.sort_values("id").reset_index(drop=True)
        out.to_csv(PRED_DIR / f"{model_name}_multilabel_test.csv", index=False)

    pd.DataFrame(ml_rows).to_csv(BASE_DIR / "multilabel_metrics.csv", index=False)

    # ------------------------------------------------------------------
    # 4. Alias de prédictions binaires demandés (rf_test.csv, xgb_test.csv, svm_test.csv)
    # ------------------------------------------------------------------
    aliases = {
        "random_forest": "rf",
        "xgboost": "xgb",
        "svm_lineaire": "svm",
    }
    for model_name, short in aliases.items():
        src = PRED_DIR / f"{model_name}_reentrance_test.csv"
        if src.exists():
            shutil.copyfile(src, PRED_DIR / f"{short}_test.csv")

    # ------------------------------------------------------------------
    # Résumé + figures
    # ------------------------------------------------------------------
    extended = {
        "seed": SEED,
        "ngram_comparison": ngram_rows,
        "cv": cv_rows,
        "multilabel": ml_rows,
        "multilabel_thresholds": ml_summary,
        "aliases": {s: f"predictions/{s}_test.csv" for s in aliases.values()},
        "note": "Aucun resampling ; poids de classe calculés sur le train uniquement.",
    }
    (BASE_DIR / "extended_summary.json").write_text(
        json.dumps(extended, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # fig12 : n-grammes
    fig, ax = plt.subplots(figsize=(6, 4))
    ns = [r["ngram_max"] for r in ngram_rows]
    ax.plot(ns, [r["f1"] for r in ngram_rows], marker="o", color="#2E5A88", label="F1")
    ax.plot(ns, [r["roc_auc"] for r in ngram_rows], marker="s", color="#C0504D", label="ROC-AUC")
    ax.set_xticks(ns)
    ax.set_xticklabels([f"1-{n}" for n in ns])
    ax.set_xlabel("Plage de n-grammes")
    ax.set_ylabel("Score (test)")
    ax.set_title("XGBoost — effet de la taille des n-grammes (reentrance)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig12_ngram_comparison.png", dpi=150)
    plt.close(fig)

    # fig13 : F1 multi-label
    ml_df = pd.DataFrame(ml_rows)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.25
    x = np.arange(len(CLASSES))
    for i, model_name in enumerate(("random_forest", "xgboost", "svm_lineaire")):
        vals = [
            float(ml_df[(ml_df["modele"] == model_name) & (ml_df["classe"] == c)]["f1"].iloc[0])
            for c in CLASSES
        ]
        ax.bar(x + (i - 1) * width, vals, width=width, label=model_name, color=COLORS[model_name])
        for xi, v in zip(x + (i - 1) * width, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (test)")
    ax.set_title("Baselines one-vs-rest — F1 par classe (test v2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig13_multilabel_f1.png", dpi=150)
    plt.close(fig)

    # fig14 : validation croisée
    cv_df = pd.DataFrame(cv_rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(
        cv_df["modele"],
        cv_df["f1_mean"],
        yerr=cv_df["f1_std"],
        capsize=4,
        color=[COLORS[m] for m in cv_df["modele"]],
    )
    for i, row in cv_df.iterrows():
        ax.text(i, row["f1_mean"] + row["f1_std"] + 0.01, f"{row['f1_mean']:.3f}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (validation croisée, train)")
    ax.set_title("Validation croisée 3 folds — cible reentrance")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig14_cv_f1.png", dpi=150)
    plt.close(fig)

    print(f"\nDurée totale : {time.perf_counter() - t0:.1f}s")
    print(f"Fichiers : {BASE_DIR.relative_to(ROOT)}/ngram_metrics.csv, cv_metrics.csv, multilabel_metrics.csv")


if __name__ == "__main__":
    main()




