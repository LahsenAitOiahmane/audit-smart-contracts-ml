"""
06_evaluate_predictions.py — Protocole d'évaluation des prédictions de la Personne B.

Vérifie qu'un fichier `predictions/<modele>_test.csv` respecte le format d'échange,
puis calcule les métriques contre `data/splits/test.csv`.

Format attendu :
    id, p_<classe>, temps_inference_s

- mêmes `id` et même ordre que `test.csv` (l'ordre est vérifié, pas corrigé) ;
- une ligne par contrat du test ;
- `p_<classe>` dans [0, 1].

Cibles reconnues (colonnes des splits v2) :
    p_vulnerable  -> label_binaire
    p_reentrance  -> label_reentrance
    p_arithm      -> label_arithm
    p_unchecked   -> label_unchecked
    p_access_control -> label_access_control

Sorties :
  - baselines/eval_<modele>_<cible>.csv   (métriques + matrice de confusion)
  - baselines/external_metrics.csv        (une ligne par évaluation, cumulatif)
  - docs/.../figures/fig09_external_<modele>_<cible>.png (courbe ROC)

Usage :
  .venv\\Scripts\\python.exe scripts\\06_evaluate_predictions.py predictions/bilstm_test.csv
  .venv\\Scripts\\python.exe scripts\\06_evaluate_predictions.py predictions/bilstm_test.csv --cible reentrance
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "data" / "splits" / "test.csv"
BASE_DIR = ROOT / "baselines"
FIG_DIR = ROOT / "docs" / "A_donnees_statique_baselines" / "figures"

TARGET_COLUMNS = {
    "vulnerable": "label_binaire",
    "reentrance": "label_reentrance",
    "arithm": "label_arithm",
    "unchecked": "label_unchecked",
    "access_control": "label_access_control",
}


def infer_target(columns: list[str]) -> str | None:
    for cible in TARGET_COLUMNS:
        if f"p_{cible}" in columns:
            return cible
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", help="CSV de prédictions à évaluer")
    parser.add_argument("--cible", choices=sorted(TARGET_COLUMNS), default=None)
    parser.add_argument("--seuil", type=float, default=0.5)
    args = parser.parse_args()
    if not np.isfinite(args.seuil) or not 0 <= args.seuil <= 1:
        raise ValueError("Le seuil doit être fini et compris entre 0 et 1")

    pred_path = Path(args.predictions)
    if not pred_path.is_absolute():
        pred_path = ROOT / pred_path
    if not pred_path.exists():
        raise FileNotFoundError(pred_path)

    test = pd.read_csv(TEST)
    pred = pd.read_csv(pred_path)

    cible = args.cible or infer_target(list(pred.columns))
    if cible is None:
        raise ValueError(
            "Impossible de déduire la cible : aucune colonne p_<classe> reconnue. "
            f"Colonnes attendues : {[f'p_{c}' for c in TARGET_COLUMNS]}"
        )
    proba_col = f"p_{cible}"

    # ------------------------------------------------------------------
    # Contrôles de format
    # ------------------------------------------------------------------
    erreurs = []
    if proba_col not in pred.columns:
        erreurs.append(f"colonne manquante : {proba_col}")
    if "id" not in pred.columns:
        erreurs.append("colonne manquante : id")
    if "temps_inference_s" not in pred.columns:
        erreurs.append("colonne manquante : temps_inference_s")
    if erreurs:
        raise ValueError("; ".join(erreurs))

    if len(pred) != len(test):
        erreurs.append(f"{len(pred)} lignes de prédiction pour {len(test)} contrats de test")
    if pred["id"].duplicated().any() or pred["id"].isna().any():
        erreurs.append("identifiants dupliqués ou absents")
    if list(pred["id"]) != list(test["id"]):
        same_set = set(pred["id"]) == set(test["id"])
        erreurs.append(
            "les ids ou leur ordre diffèrent de test.csv"
            + (" (même ensemble, ordre différent)" if same_set else " (ids manquants/en trop)")
        )
    proba = pd.to_numeric(pred[proba_col], errors="coerce").to_numpy()
    if np.isnan(proba).any():
        erreurs.append("valeurs non numériques dans la colonne de probabilité")
    elif ((proba < 0) | (proba > 1)).any():
        erreurs.append("probabilités hors de [0, 1]")
    times = pd.to_numeric(pred["temps_inference_s"], errors="coerce").to_numpy()
    if not np.isfinite(times).all() or (times < 0).any():
        erreurs.append("temps d'inférence non numériques, non finis ou négatifs")
    if erreurs:
        raise ValueError("Prédictions invalides :\n - " + "\n - ".join(erreurs))

    y_true = test[TARGET_COLUMNS[cible]].to_numpy()
    y_pred = (proba >= args.seuil).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    stem = pred_path.stem
    model_name = stem
    for suffix in ("_test", "_val", f"_{cible}"):
        if model_name.endswith(suffix):
            model_name = model_name[: -len(suffix)]
    metrics = {
        "fichier": str(pred_path.relative_to(ROOT)).replace("\\", "/"),
        "modele": model_name,
        "cible": cible,
        "n": int(len(y_true)),
        "positifs": int(y_true.sum()),
        "seuil": args.seuil,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "average_precision": float(average_precision_score(y_true, proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "temps_inference_moyen_s": float(pd.to_numeric(pred["temps_inference_s"], errors="coerce").mean()),
    }

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out_name = f"eval_{pred_path.stem}_{cible}.csv"
    pd.DataFrame([metrics]).to_csv(BASE_DIR / out_name, index=False)

    ext_path = BASE_DIR / "external_metrics.csv"
    if ext_path.exists():
        ext = pd.read_csv(ext_path)
        ext = ext[~((ext["fichier"] == metrics["fichier"]) & (ext["cible"] == cible))]
        ext = pd.concat([ext, pd.DataFrame([metrics])], ignore_index=True)
    else:
        ext = pd.DataFrame([metrics])
    ext.to_csv(ext_path, index=False)

    # ROC
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, proba)
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.plot(fpr, tpr, color="#2E5A88", label=f"AUC={metrics['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="#aaaaaa", lw=1)
        ax.set_xlabel("Taux de faux positifs")
        ax.set_ylabel("Taux de vrais positifs")
        ax.set_title(f"{pred_path.stem} — {cible} (test v2)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"fig09_external_{pred_path.stem}_{cible}.png", dpi=150)
        plt.close(fig)

    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print(f"\nMétriques : {(BASE_DIR / out_name).relative_to(ROOT)}")
    print(f"Cumul     : {ext_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
