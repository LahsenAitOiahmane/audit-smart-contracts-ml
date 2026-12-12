"""
05_baselines.py — Baselines classiques (Random Forest, XGBoost, SVM linéaire)
sur les splits v2, à partir des séquences d'opcodes.

Objectif : fournir à la Personne B un point de comparaison chiffré et des
prédictions au format d'échange, avant/pendant son Bi-LSTM.

Deux cibles binaires sont évaluées :
  - vulnerable : label_binaire (0 = aucun détecteur cible, 1 = au moins un)
  - reentrance : label_reentrance

Protocole (anti-fuite) :
  - vectorisation (comptage / TF-IDF) ajustée UNIQUEMENT sur le train ;
  - entraînement sur train, seuil et métriques sur val, rapport final sur test ;
  - un contrat n'apparaît que dans un seul split (vérifié plus bas).

Sorties :
  - predictions/<modele>_<cible>_test.csv  (format d'échange)
  - predictions/<modele>_<cible>_val.csv
  - baselines/metrics.csv
  - baselines/summary.json
  - baselines/confusion_<modele>_<cible>.csv
  - docs/.../figures/fig06_baselines_f1.png
  - docs/.../figures/fig07_baselines_roc.png
  - docs/.../figures/fig08_baselines_time.png

Usage :
  .venv\\Scripts\\python.exe scripts\\05_baselines.py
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
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
PRED_DIR = ROOT / "predictions"
BASE_DIR = ROOT / "baselines"
FIG_DIR = ROOT / "docs" / "A_donnees_statique_baselines" / "figures"

SEED = 42
MAX_FEATURES = 6000
MIN_DF = 3
NGRAM = (1, 2)

TARGETS = {
    "vulnerable": "label_binaire",
    "reentrance": "label_reentrance",
}

MODEL_COLORS = {"random_forest": "#4F8A5B", "xgboost": "#2E5A88", "svm_lineaire": "#C0504D", "naif": "#999999"}


def load_split(name: str) -> pd.DataFrame:
    df = pd.read_csv(SPLITS / f"{name}.csv")
    df["tokens"] = df["opcodes_path"].map(
        lambda p: (ROOT / p).read_text(encoding="utf-8").split()
    )
    return df


def docs(df: pd.DataFrame) -> list[str]:
    return [" ".join(tokens) for tokens in df["tokens"]]


def metrics_row(y_true, y_pred, y_proba, model, target, split) -> dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "modele": model,
        "cible": target,
        "split": split,
        "n": int(len(y_true)),
        "positifs": int(np.sum(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def make_models(y_train) -> dict:
    pos = int(np.sum(y_train))
    neg = int(len(y_train) - pos)
    scale = (neg / pos) if pos else 1.0
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
        ),
        "xgboost": XGBClassifier(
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
        ),
        "svm_lineaire": CalibratedClassifierCV(
            LinearSVC(C=0.5, class_weight="balanced", dual=False, max_iter=20000, random_state=SEED),
            method="sigmoid",
            cv=3,
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    train = load_split("train")
    val = load_split("val")
    test = load_split("test")

    ids = {n: set(f["id"]) for n, f in (("train", train), ("val", val), ("test", test))}
    assert not (ids["train"] & ids["val"]), "fuite train/val"
    assert not (ids["train"] & ids["test"]), "fuite train/test"
    assert not (ids["val"] & ids["test"]), "fuite val/test"

    X_train_docs, X_val_docs, X_test_docs = docs(train), docs(val), docs(test)
    print(f"Docs : train={len(X_train_docs)}, val={len(X_val_docs)}, test={len(X_test_docs)}")

    # ------------------------------------------------------------------
    # Vectorisation ajustée sur le train uniquement
    # ------------------------------------------------------------------
    t_vec = time.perf_counter()
    count_vec = CountVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=NGRAM,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        dtype=np.float32,
    )
    X_train_cnt = count_vec.fit_transform(X_train_docs)
    X_val_cnt = count_vec.transform(X_val_docs)
    X_test_cnt = count_vec.transform(X_test_docs)
    vec_time = time.perf_counter() - t_vec

    tfidf_vec = TfidfVectorizer(
        tokenizer=str.split,
        preprocessor=None,
        lowercase=False,
        ngram_range=NGRAM,
        max_features=MAX_FEATURES,
        min_df=MIN_DF,
        sublinear_tf=True,
        dtype=np.float32,
    )
    X_train_tfidf = tfidf_vec.fit_transform(X_train_docs)
    X_val_tfidf = tfidf_vec.transform(X_val_docs)
    X_test_tfidf = tfidf_vec.transform(X_test_docs)

    print(f"Vectorisation : {X_train_cnt.shape[1]} features, {vec_time:.1f}s")

    all_metrics = []
    roc_data = {}
    time_data = []
    importance_data = {}
    summaries = {"seed": SEED, "vectorisation": {"max_features": MAX_FEATURES, "min_df": MIN_DF, "ngram": list(NGRAM), "fit_on": "train"}, "targets": {}}

    for target, col in TARGETS.items():
        y_train = train[col].to_numpy()
        y_val = val[col].to_numpy()
        y_test = test[col].to_numpy()
        print(f"\n=== Cible : {target} (train : {y_train.mean():.3f} positifs) ===")
        summaries["targets"][target] = {"train_pos_rate": float(y_train.mean()), "models": {}}

        # Baseline naïve : classe majoritaire (probabilité = fréquence du train)
        prior = float(y_train.mean())
        naive_proba = np.full(len(y_test), 1.0 if prior >= 0.5 else 0.0)
        naive_pred_test = (naive_proba >= 0.5).astype(int)
        naive_proba_val = np.full(len(y_val), 1.0 if prior >= 0.5 else 0.0)
        naive_pred_val = (naive_proba_val >= 0.5).astype(int)
        all_metrics.append(metrics_row(y_test, naive_pred_test, naive_proba if len(np.unique(y_test)) > 1 else np.full(len(y_test), prior), "naif", target, "test"))
        all_metrics.append(metrics_row(y_val, naive_pred_val, naive_proba_val, "naif", target, "val"))
        summaries["targets"][target]["models"]["naif"] = {
            "test_accuracy": float(accuracy_score(y_test, naive_pred_test)),
            "test_f1": float(f1_score(y_test, naive_pred_test, zero_division=0)),
        }

        models = make_models(y_train)
        for name, model in models.items():
            print(f"  - {name} ...", end=" ", flush=True)
            t_train = time.perf_counter()
            X_tr = X_train_tfidf if name == "svm_lineaire" else X_train_cnt
            X_va = X_val_tfidf if name == "svm_lineaire" else X_val_cnt
            X_te = X_test_tfidf if name == "svm_lineaire" else X_test_cnt
            model.fit(X_tr, y_train)
            train_time = time.perf_counter() - t_train

            # Seuil choisi sur la validation (max F1), puis appliqué au test.
            proba_val = model.predict_proba(X_va)[:, 1]
            thresholds = np.linspace(0.05, 0.95, 91)
            f1s = [f1_score(y_val, (proba_val >= t).astype(int), zero_division=0) for t in thresholds]
            best_t = float(thresholds[int(np.argmax(f1s))])

            # Temps d'inférence par contrat (batch, moyenne)
            t_inf = time.perf_counter()
            proba_test = model.predict_proba(X_te)[:, 1]
            inf_total = time.perf_counter() - t_inf
            per_row = inf_total / max(len(y_test), 1)

            pred_val = (proba_val >= best_t).astype(int)
            pred_test = (proba_test >= best_t).astype(int)

            all_metrics.append(metrics_row(y_val, pred_val, proba_val, name, target, "val"))
            row = metrics_row(y_test, pred_test, proba_test, name, target, "test")
            row["seuil"] = best_t
            row["temps_entrainement_s"] = round(train_time, 3)
            row["temps_inference_total_s"] = round(inf_total, 4)
            row["temps_inference_par_contrat_s"] = float(per_row)
            all_metrics.append(row)

            fpr, tpr, _ = roc_curve(y_test, proba_test)
            roc_data[(name, target)] = (fpr, tpr, roc_auc_score(y_test, proba_test))

            # Importance des features (n-grammes d'opcodes)
            feature_names = (tfidf_vec if name == "svm_lineaire" else count_vec).get_feature_names_out()
            importances = None
            if hasattr(model, "feature_importances_"):
                importances = model.feature_importances_
            elif name == "svm_lineaire" and hasattr(model, "calibrated_classifiers_"):
                coefs = [
                    np.abs(clf.estimator.coef_[0])
                    for clf in model.calibrated_classifiers_
                    if hasattr(clf, "estimator") and hasattr(clf.estimator, "coef_")
                ]
                if coefs:
                    importances = np.mean(coefs, axis=0)
            if importances is not None:
                imp_df = (
                    pd.DataFrame({"feature": feature_names, "importance": importances})
                    .sort_values("importance", ascending=False)
                    .head(50)
                    .reset_index(drop=True)
                )
                imp_df.to_csv(BASE_DIR / f"feature_importance_{name}_{target}.csv", index=False)
                importance_data[(name, target)] = imp_df

            time_data.append({"modele": name, "cible": target, "temps_entrainement_s": train_time, "temps_inference_par_contrat_s": per_row})

            summaries["targets"][target]["models"][name] = {
                "seuil": best_t,
                "val_f1": float(f1_score(y_val, pred_val, zero_division=0)),
                "test_accuracy": row["accuracy"],
                "test_precision": row["precision"],
                "test_recall": row["recall"],
                "test_f1": row["f1"],
                "test_roc_auc": row["roc_auc"],
                "temps_entrainement_s": round(train_time, 3),
                "temps_inference_par_contrat_s": float(per_row),
            }

            # Matrice de confusion (test)
            cm = confusion_matrix(y_test, pred_test, labels=[0, 1])
            pd.DataFrame(cm, index=["reel_0", "reel_1"], columns=["pred_0", "pred_1"]).to_csv(
                BASE_DIR / f"confusion_{name}_{target}.csv"
            )

            # Prédictions au format d'échange
            for split_name, frame, proba, pred in (
                ("val", val, proba_val, pred_val),
                ("test", test, proba_test, pred_test),
            ):
                out = pd.DataFrame(
                    {
                        "id": frame["id"].to_numpy(),
                        f"p_{target}": np.round(proba, 6),
                        "temps_inference_s": round(per_row, 8),
                    }
                )
                out = out.sort_values("id").reset_index(drop=True)
                # conserver l'ordre du split (id trié, comme les CSV de splits)
                order = frame.sort_values("id")["id"].to_numpy()
                out = out.set_index("id").loc[order].reset_index()
                out.to_csv(PRED_DIR / f"{name}_{target}_{split_name}.csv", index=False)

            print(f"test F1={row['f1']:.3f} (seuil={best_t:.2f})")

    # ------------------------------------------------------------------
    # Agrégation des métriques
    # ------------------------------------------------------------------
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(BASE_DIR / "metrics.csv", index=False)
    (BASE_DIR / "summary.json").write_text(
        json.dumps(summaries, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    pd.DataFrame(time_data).to_csv(BASE_DIR / "times.csv", index=False)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    # F1 test par modèle et par cible
    test_df = metrics_df[(metrics_df["split"] == "test") & (metrics_df["modele"] != "naif")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    models_order = ["random_forest", "xgboost", "svm_lineaire"]
    width = 0.38
    x = np.arange(len(TARGETS))
    for i, model in enumerate(models_order):
        vals = [
            float(test_df[(test_df["modele"] == model) & (test_df["cible"] == t)]["f1"].iloc[0])
            for t in TARGETS
        ]
        ax.bar(x + (i - 1) * width, vals, width=width, label=model, color=MODEL_COLORS[model])
        for xi, v in zip(x + (i - 1) * width, vals):
            ax.text(xi, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(list(TARGETS))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("F1 (test)")
    ax.set_title("Baselines — F1 sur le test v2 (seed 42)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig06_baselines_f1.png", dpi=150)
    plt.close(fig)

    # Courbes ROC
    n = len(TARGETS)
    fig, axes = plt.subplots(1, n, figsize=(11, 4.5))
    if n == 1:
        axes = [axes]
    for ax, target in zip(axes, TARGETS):
        for model in models_order:
            if (model, target) not in roc_data:
                continue
            fpr, tpr, auc = roc_data[(model, target)]
            ax.plot(fpr, tpr, label=f"{model} (AUC={auc:.3f})", color=MODEL_COLORS[model])
        ax.plot([0, 1], [0, 1], "--", color="#aaaaaa", lw=1)
        ax.set_title(f"ROC — {target}")
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig07_baselines_roc.png", dpi=150)
    plt.close(fig)

    # Temps
    fig, ax = plt.subplots(figsize=(8, 4))
    for model in models_order:
        vals = [
            float(pd.DataFrame(time_data).query("modele == @model and cible == @t")["temps_inference_par_contrat_s"].iloc[0] * 1000)
            for t in TARGETS
        ]
        ax.bar(np.arange(len(TARGETS)) + (models_order.index(model) - 1) * 0.25, vals, width=0.25, label=model, color=MODEL_COLORS[model])
    ax.set_xticks(np.arange(len(TARGETS)))
    ax.set_xticklabels(list(TARGETS))
    ax.set_ylabel("Temps d'inférence (ms / contrat)")
    ax.set_title("Baselines — temps d'inférence moyen (batch)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig08_baselines_time.png", dpi=150)
    plt.close(fig)

    # Importance des features (XGBoost, top 15)
    fig, axes = plt.subplots(1, len(TARGETS), figsize=(11, 5))
    if len(TARGETS) == 1:
        axes = [axes]
    for ax, target in zip(axes, TARGETS):
        key = ("xgboost", target)
        if key not in importance_data:
            continue
        top = importance_data[key].head(15).iloc[::-1]
        ax.barh(top["feature"], top["importance"], color="#2E5A88")
        ax.set_title(f"XGBoost — top features ({target})")
        ax.set_xlabel("Importance")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig11_baselines_features.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Résumé console
    # ------------------------------------------------------------------
    print("\n=== Métriques test ===")
    cols = ["modele", "cible", "accuracy", "precision", "recall", "f1", "roc_auc", "seuil"]
    print(metrics_df[(metrics_df["split"] == "test")][cols].to_string(index=False))
    print(f"\nDurée totale : {time.perf_counter() - t0:.1f}s")
    print(f"Prédictions  : {PRED_DIR.relative_to(ROOT)}")
    print(f"Métriques    : {(BASE_DIR / 'metrics.csv').relative_to(ROOT)}")


if __name__ == "__main__":
    main()


