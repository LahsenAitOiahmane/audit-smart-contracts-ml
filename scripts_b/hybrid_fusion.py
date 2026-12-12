"""
scripts_b/hybrid_fusion.py — Fusion hybride Bi-LSTM + features statiques.

Variantes comparées sur le test v2 (cible `reentrance`) :
  1. statique seul   : Slither (compteurs de détecteurs + sévérité) ;
  2. Bi-LSTM seul    : probabilité du modèle profond ;
  3. hybride         : HistGradientBoosting sur [p_BiLSTM + features statiques] ;
  4. variantes « hors_reentrance » : sans `n_reentrance` ni `n_detecteurs_total`.

La variante 1 (et donc la 3) atteint F1 = 1,0 **par construction** : `n_reentrance > 0`
est exactement `label_reentrance`. Les variantes 4 servent d'ablation honnête et sont
celles exportées dans `predictions/hybrid_test.csv`.

Les features statiques sont standardisées sur le train uniquement.
Le seuil est choisi sur la validation, puis appliqué au test.

AVERTISSEMENT : les features statiques et les labels proviennent tous deux de
Slither. La variante hybride est donc structurellement favorisée ; ce n'est pas
une validation indépendante.

Sorties :
  - baselines/hybrid_ablation.csv
  - baselines/hybrid_summary.json
  - predictions/hybrid_test.csv
  - models/hybrid_fusion.joblib

Usage :
  .venv\\Scripts\\python.exe scripts_b\\hybrid_fusion.py
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts_b"))

from model import BiLSTMClassifier, encode_tokens  # noqa: E402
from train_bilstm import OpcodeDataset, collate, best_threshold  # noqa: E402

SPLITS = ROOT / "data" / "splits"
STATIC = ROOT / "static" / "static_features.csv"
MODELS = ROOT / "models"
BASE = ROOT / "baselines"
PRED = ROOT / "predictions"

STATIC_COLS = [
    "n_detecteurs_total",
    "n_reentrance",
    "n_arithm",
    "n_unchecked",
    "n_access_control",
    "severite_max",
]

# Ablation honnête : on retire les features qui contiennent directement le label
# (`n_reentrance` et `n_detecteurs_total`, qui compte aussi les détecteurs de
# réentrance). Les features restantes viennent du même outil (Slither) mais ne
# déterminent plus mécaniquement `label_reentrance`.
STATIC_COLS_HORS_REENTRANCE = [
    "n_arithm",
    "n_unchecked",
    "n_access_control",
    "severite_max",
]


def load_split(name: str):
    df = pd.read_csv(SPLITS / f"{name}.csv")
    docs = [(ROOT / p).read_text(encoding="utf-8").split() for p in df["opcodes_path"]]
    return df, docs


def metrics(y_true, p, threshold):
    pred = (p >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "threshold": float(threshold),
    }


@torch.no_grad()
def embed_and_predict(model, loader, device):
    model.eval()
    embeddings, probs = [], []
    for x, lengths, _ in loader:
        x, lengths = x.to(device), lengths.to(device)
        embeddings.append(model.encode(x, lengths).cpu().numpy())
        probs.append(torch.sigmoid(model(x, lengths)).cpu().numpy())
    return np.concatenate(embeddings), np.concatenate(probs)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(MODELS / "bilstm_reentrance.pt"))
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    t0 = time.perf_counter()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    vocab = ckpt["vocab"]
    device = torch.device("cpu")
    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        emb_dim=cfg["emb_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    data = {}
    for name in ("train", "val", "test"):
        df, docs = load_split(name)
        ds = OpcodeDataset(df["id"], docs, df["label_reentrance"].to_numpy(np.float32), vocab, cfg["max_len"])
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        emb, prob = embed_and_predict(model, loader, device)
        data[name] = {"df": df, "emb": emb, "p": prob, "y": df["label_reentrance"].to_numpy(int)}

    static = pd.read_csv(STATIC)[["id"] + STATIC_COLS]
    for name in data:
        merged = data[name]["df"][["id"]].merge(static, on="id", how="left")
        data[name]["static"] = merged[STATIC_COLS].to_numpy(np.float32)
        data[name]["static_hors_reentrance"] = merged[STATIC_COLS_HORS_REENTRANCE].to_numpy(np.float32)

    scaler = StandardScaler().fit(data["train"]["static"])
    scaler_hors = StandardScaler().fit(data["train"]["static_hors_reentrance"])
    for name in data:
        data[name]["static_z"] = scaler.transform(data[name]["static"])
        data[name]["static_hors_z"] = scaler_hors.transform(data[name]["static_hors_reentrance"])

    rows = []
    # 1. Statique seul
    static_model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=args.seed
    )
    static_model.fit(data["train"]["static_z"], data["train"]["y"])
    p_static_val = static_model.predict_proba(data["val"]["static_z"])[:, 1]
    p_static_test = static_model.predict_proba(data["test"]["static_z"])[:, 1]
    th_static = best_threshold(data["val"]["y"], p_static_val)
    rows.append(
        {
            "variante": "statique_seul",
            "split": "val",
            **metrics(data["val"]["y"], p_static_val, th_static),
        }
    )
    rows.append(
        {
            "variante": "statique_seul",
            "split": "test",
            **metrics(data["test"]["y"], p_static_test, th_static),
        }
    )

    # 2. Bi-LSTM seul
    th_bilstm = best_threshold(data["val"]["y"], data["val"]["p"])
    for name in ("val", "test"):
        rows.append(
            {
                "variante": "bilstm_seul",
                "split": name,
                **metrics(data[name]["y"], data[name]["p"], th_bilstm),
            }
        )

    # 3. Hybride : probabilité Bi-LSTM + features statiques
    X_train = np.hstack([data["train"]["p"].reshape(-1, 1), data["train"]["static_z"]])
    X_val = np.hstack([data["val"]["p"].reshape(-1, 1), data["val"]["static_z"]])
    X_test = np.hstack([data["test"]["p"].reshape(-1, 1), data["test"]["static_z"]])
    hybrid = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=args.seed
    )
    hybrid.fit(X_train, data["train"]["y"])
    p_hy_val = hybrid.predict_proba(X_val)[:, 1]
    p_hy_test = hybrid.predict_proba(X_test)[:, 1]
    th_hy = best_threshold(data["val"]["y"], p_hy_val)
    rows.append({"variante": "hybride", "split": "val", **metrics(data["val"]["y"], p_hy_val, th_hy)})
    rows.append({"variante": "hybride", "split": "test", **metrics(data["test"]["y"], p_hy_test, th_hy)})

    # 4. Ablation sans les features qui contiennent directement le label
    static_hors_model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=args.seed
    )
    static_hors_model.fit(data["train"]["static_hors_z"], data["train"]["y"])
    p_sh_val = static_hors_model.predict_proba(data["val"]["static_hors_z"])[:, 1]
    p_sh_test = static_hors_model.predict_proba(data["test"]["static_hors_z"])[:, 1]
    th_sh = best_threshold(data["val"]["y"], p_sh_val)
    rows.append({"variante": "statique_hors_reentrance", "split": "val", **metrics(data["val"]["y"], p_sh_val, th_sh)})
    rows.append({"variante": "statique_hors_reentrance", "split": "test", **metrics(data["test"]["y"], p_sh_test, th_sh)})

    Xh_train = np.hstack([data["train"]["p"].reshape(-1, 1), data["train"]["static_hors_z"]])
    Xh_val = np.hstack([data["val"]["p"].reshape(-1, 1), data["val"]["static_hors_z"]])
    Xh_test = np.hstack([data["test"]["p"].reshape(-1, 1), data["test"]["static_hors_z"]])
    hybrid_hors = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_leaf_nodes=31, random_state=args.seed
    )
    hybrid_hors.fit(Xh_train, data["train"]["y"])
    p_hh_val = hybrid_hors.predict_proba(Xh_val)[:, 1]
    p_hh_test = hybrid_hors.predict_proba(Xh_test)[:, 1]
    th_hh = best_threshold(data["val"]["y"], p_hh_val)
    rows.append({"variante": "hybride_hors_reentrance", "split": "val", **metrics(data["val"]["y"], p_hh_val, th_hh)})
    rows.append({"variante": "hybride_hors_reentrance", "split": "test", **metrics(data["test"]["y"], p_hh_test, th_hh)})

    df_metrics = pd.DataFrame(rows)
    df_metrics.to_csv(BASE / "hybrid_ablation.csv", index=False)

    # Prédictions hybrides au format d'échange
    inf_time = time.perf_counter() - t0
    per_contract = inf_time / max(len(data["test"]["y"]), 1)
    # On exporte la variante honnête (sans n_reentrance), pas la variante
    # tautologique qui atteint F1=1,0 par construction.
    out = pd.DataFrame(
        {
            "id": data["test"]["df"]["id"].to_numpy(),
            "p_reentrance": np.round(p_hh_test, 6),
            "temps_inference_s": round(per_contract, 8),
        }
    )
    out.to_csv(PRED / "hybrid_test.csv", index=False)

    joblib.dump(
        {
            # Modèle « complet » : contient n_reentrance, donc fuit le label.
            "model": hybrid,
            "static_scaler": scaler,
            "static_cols": STATIC_COLS,
            "threshold": th_hy,
            # Variante honnête utilisée par la démo (sans les features de réentrance).
            "model_hors_reentrance": hybrid_hors,
            "static_scaler_hors_reentrance": scaler_hors,
            "static_cols_hors_reentrance": STATIC_COLS_HORS_REENTRANCE,
            "threshold_hors_reentrance": th_hh,
        },
        MODELS / "hybrid_fusion.joblib",
    )

    summary = {
        "checkpoint": str(Path(args.checkpoint).relative_to(ROOT)),
        "seed": args.seed,
        "n_train": len(data["train"]["y"]),
        "n_val": len(data["val"]["y"]),
        "n_test": len(data["test"]["y"]),
        "static_cols": STATIC_COLS,
        "static_cols_hors_reentrance": STATIC_COLS_HORS_REENTRANCE,
        "controle_fuite": {
            "n_reentrance_positif_egal_label": bool(
                (
                    (data["test"]["static"][:, STATIC_COLS.index("n_reentrance")] > 0)
                    == (data["test"]["y"] > 0)
                ).all()
            ),
            "explication": (
                "n_reentrance > 0 est le label label_reentrance : la variante statique_seul "
                "obtient F1=1,0 par construction, ce n'est pas une performance."
            ),
        },
        "variantes": rows,
        "predictions_exportees": "hybride_hors_reentrance",
        "threshold_predictions_exportees": th_hh,
        "hybrid_inference_time_per_contract_s": per_contract,
        "avertissement": (
            "Features statiques et labels issus de Slither : la fusion hybride est "
            "structurellement favorisée, ce n'est pas une validation indépendante."
        ),
    }
    (BASE / "hybrid_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(df_metrics.to_string(index=False))
    print(f"Fichiers : {BASE/'hybrid_ablation.csv'}, {PRED/'hybrid_test.csv'}")


if __name__ == "__main__":
    main()
