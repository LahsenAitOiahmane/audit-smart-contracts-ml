"""
scripts_b/train_bilstm.py — Bi-LSTM sur les opcodes (Personne B).

Deux tâches :
  - `reentrance` : binaire, cible `label_reentrance` ;
  - `multilabel` : 5 sorties indépendantes (`vulnerable` + 4 classes).

Protocole anti-fuite :
  - vocabulaire construit sur le train uniquement ;
  - entraînement sur train, seuil(s) choisi(s) sur validation, test utilisé une fois ;
  - échantillonnage uniforme à `max_len` opcodes si la séquence est plus longue.

Sorties :
  - models/bilstm_<tache>.pt
  - baselines/bilstm_<tache>_metrics.json
  - predictions/bilstm_test.csv (binaire reentrance)
  - predictions/bilstm_multilabel_test.csv (multi-label)
  - predictions/bilstm_{val,test}.csv selon la tâche

Usage :
  .venv\\Scripts\\python.exe scripts_b\\train_bilstm.py --task reentrance --epochs 6
  .venv\\Scripts\\python.exe scripts_b\\train_bilstm.py --task multilabel --epochs 6
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset

from model import BiLSTMClassifier, build_vocab, encode_tokens

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
MODELS = ROOT / "models"
PRED = ROOT / "predictions"
BASE = ROOT / "baselines"

TASKS = {
    "reentrance": {
        "columns": ["label_reentrance"],
        "names": ["reentrance"],
        "num_classes": 1,
        "prefix": "bilstm_reentrance",
    },
    "multilabel": {
        "columns": [
            "label_binaire",
            "label_reentrance",
            "label_arithm",
            "label_unchecked",
            "label_access_control",
        ],
        "names": [
            "vulnerable",
            "reentrance",
            "arithm",
            "unchecked",
            "access_control",
        ],
        "num_classes": 5,
        "prefix": "bilstm_multilabel",
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(name: str, limit: int = 0) -> tuple[pd.DataFrame, list[list[str]]]:
    df = pd.read_csv(SPLITS / f"{name}.csv")
    if limit:
        df = df.head(limit).reset_index(drop=True)
    docs = [
        (ROOT / p).read_text(encoding="utf-8").split()
        for p in df["opcodes_path"]
    ]
    return df, docs


class OpcodeDataset(Dataset):
    def __init__(self, ids, docs, labels, vocab, max_len):
        self.ids = list(ids)
        self.x = [
            torch.tensor(encode_tokens(d, vocab, max_len), dtype=torch.long)
            for d in docs
        ]
        self.y = torch.tensor(labels, dtype=torch.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def collate(batch):
    xs, ys = zip(*batch)
    lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
    max_len = int(lengths.max().item())
    padded = torch.zeros(len(xs), max_len, dtype=torch.long)
    for i, x in enumerate(xs):
        padded[i, : len(x)] = x
    return padded, lengths, torch.stack(ys)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    probs, ys = [], []
    for x, lengths, y in loader:
        x, lengths = x.to(device), lengths.to(device)
        logits = model(x, lengths)
        probs.append(torch.sigmoid(logits).cpu())
        ys.append(y)
    p = torch.cat(probs).numpy()
    y = torch.cat(ys).numpy()
    return y, p


def compute_metrics(y_true, p, threshold=0.5):
    pred = (p >= threshold).astype(int)
    out = {
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
    }
    try:
        out["roc_auc"] = float(roc_auc_score(y_true, p))
    except ValueError:
        out["roc_auc"] = None
    return out


def best_threshold(y_true, p) -> float:
    thresholds = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (p >= t).astype(int), zero_division=0) for t in thresholds]
    return float(thresholds[int(np.argmax(scores))])


def evaluate_multilabel(y_true, probs, thresholds):
    rows = {}
    for i, name in enumerate(TASKS["multilabel"]["names"]):
        rows[name] = compute_metrics(y_true[:, i], probs[:, i], thresholds[name])
    rows["macro_f1"] = float(np.mean([rows[n]["f1"] for n in TASKS["multilabel"]["names"]]))
    return rows


def train(args):
    set_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cpu")

    cfg = TASKS[args.task]
    MODELS.mkdir(exist_ok=True)
    PRED.mkdir(exist_ok=True)
    BASE.mkdir(exist_ok=True)

    print(f"=== Tâche {args.task} | max_len={args.max_len} | threads={args.threads} ===")
    train_df, train_docs = load_split("train", args.limit_train)
    val_df, val_docs = load_split("val", args.limit_eval)
    test_df, test_docs = load_split("test", args.limit_eval)

    vocab = build_vocab(train_docs, min_freq=args.min_freq)
    print(f"Vocabulaire : {len(vocab)} tokens (train uniquement)")

    y_train = train_df[cfg["columns"]].to_numpy(dtype=np.float32)
    y_val = val_df[cfg["columns"]].to_numpy(dtype=np.float32)
    y_test = test_df[cfg["columns"]].to_numpy(dtype=np.float32)
    if cfg["num_classes"] == 1:
        y_train, y_val, y_test = y_train[:, 0], y_val[:, 0], y_test[:, 0]

    train_ds = OpcodeDataset(train_df["id"], train_docs, y_train, vocab, args.max_len)
    val_ds = OpcodeDataset(val_df["id"], val_docs, y_val, vocab, args.max_len)
    test_ds = OpcodeDataset(test_df["id"], test_docs, y_test, vocab, args.max_len)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = BiLSTMClassifier(
        vocab_size=len(vocab),
        emb_dim=args.emb_dim,
        hidden_size=args.hidden,
        num_layers=args.layers,
        num_classes=cfg["num_classes"],
        dropout=args.dropout,
    ).to(device)

    if args.init_from:
        init_path = Path(args.init_from)
        if not init_path.is_absolute():
            init_path = ROOT / init_path
        init_ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
        if init_ckpt["vocab"] != vocab:
            raise ValueError("Vocabulaire incompatible : les indices des embeddings doivent être identiques")
        init_state = {
            k: v for k, v in init_ckpt["state_dict"].items() if not k.startswith("fc.")
        }
        missing, unexpected = model.load_state_dict(init_state, strict=False)
        print(f"Initialisation depuis {init_path.name} (couche fc réinitialisée)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Paramètres : {n_params:,}")

    if cfg["num_classes"] == 1:
        pos = float(y_train.sum())
        neg = float(len(y_train) - pos)
        pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    else:
        pos = y_train.sum(axis=0)
        neg = len(y_train) - pos
        pos_weight = torch.tensor(neg / np.maximum(pos, 1.0), dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_score = -1.0
    best_state = None
    history = []
    patience = 0
    t0 = time.perf_counter()
    best_path = MODELS / f"{cfg['prefix']}_best.pt"

    for epoch in range(1, args.epochs + 1):
        epoch_t0 = time.perf_counter()
        model.train()
        total_loss = 0.0
        for x, lengths, y in train_loader:
            x, lengths, y = x.to(device), lengths.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x, lengths)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item() * len(y)

        y_val_pred, p_val = predict(model, val_loader, device)
        if cfg["num_classes"] == 1:
            val_metrics = compute_metrics(y_val_pred, p_val, 0.5)
            score = val_metrics["f1"]
            detail = f"F1={score:.3f} AUC={val_metrics['roc_auc']:.3f}"
        else:
            thresholds = {n: 0.5 for n in cfg["names"]}
            val_metrics = evaluate_multilabel(y_val_pred, p_val, thresholds)
            score = val_metrics["macro_f1"]
            detail = f"macro-F1={score:.3f}"

        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_ds),
                "val": val_metrics,
            }
        )
        epoch_time = time.perf_counter() - epoch_t0
        print(
            f"  epoch {epoch}: loss={total_loss/len(train_ds):.4f} | {detail} "
            f"| {epoch_time:.1f}s"
        )

        if score > best_score + 1e-6:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            patience = 0
            # Sauvegarde intermédiaire : permet de reprendre même si le processus est interrompu.
            torch.save(
                {
                    "state_dict": best_state,
                    "vocab": vocab,
                    "config": {
                        "emb_dim": args.emb_dim,
                        "hidden_size": args.hidden,
                        "num_layers": args.layers,
                        "num_classes": cfg["num_classes"],
                        "dropout": args.dropout,
                        "max_len": args.max_len,
                        "task": args.task,
                        "names": cfg["names"],
                    },
                    "thresholds": {n: 0.5 for n in cfg["names"]},
                    "partial": True,
                },
                best_path,
            )
        else:
            patience += 1
            if patience >= args.patience:
                print("  early stopping")
                break

        if args.max_minutes and (time.perf_counter() - t0) / 60 >= args.max_minutes:
            print(f"  budget de {args.max_minutes} min atteint, arrêt propre")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    train_time = time.perf_counter() - t0

    # Seuils sur la validation
    y_val_true, p_val = predict(model, val_loader, device)
    if cfg["num_classes"] == 1:
        threshold = best_threshold(y_val_true, p_val)
        thresholds = {"reentrance": threshold}
        val_metrics = compute_metrics(y_val_true, p_val, threshold)
    else:
        thresholds = {
            name: best_threshold(y_val_true[:, i], p_val[:, i])
            for i, name in enumerate(cfg["names"])
        }
        val_metrics = evaluate_multilabel(y_val_true, p_val, thresholds)

    # Test + temps d'inférence
    t_inf = time.perf_counter()
    y_test_true, p_test = predict(model, test_loader, device)
    inf_time = time.perf_counter() - t_inf
    per_contract = inf_time / max(len(test_df), 1)

    if cfg["num_classes"] == 1:
        test_metrics = compute_metrics(y_test_true, p_test, threshold)
    else:
        test_metrics = evaluate_multilabel(y_test_true, p_test, thresholds)

    print("Test :", json.dumps(test_metrics, ensure_ascii=False))

    # Sauvegarde du modèle
    ckpt = {
        "state_dict": model.state_dict(),
        "vocab": vocab,
        "config": {
            "emb_dim": args.emb_dim,
            "hidden_size": args.hidden,
            "num_layers": args.layers,
            "num_classes": cfg["num_classes"],
            "dropout": args.dropout,
            "max_len": args.max_len,
            "task": args.task,
            "names": cfg["names"],
        },
        "thresholds": thresholds,
    }
    ckpt_path = MODELS / f"{cfg['prefix']}.pt"
    torch.save(ckpt, ckpt_path)

    metrics = {
        "task": args.task,
        "seed": args.seed,
        "config": ckpt["config"],
        "n_params": n_params,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "train_time_s": round(train_time, 2),
        "inference_time_total_s": round(inf_time, 4),
        "inference_time_per_contract_s": per_contract,
        "thresholds": thresholds,
        "val": val_metrics,
        "test": test_metrics,
        "history": history,
        "vocab_size": len(vocab),
        "limitations": [
            "Séquences échantillonnées uniformément à max_len opcodes (pas la longueur totale).",
            "Modèle volontairement compact (CPU), sans recherche d'hyperparamètres exhaustive.",
            "Labels générés par Slither : circularité avec les features statiques.",
        ],
    }
    (BASE / f"{cfg['prefix']}_metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Export des prédictions au format d'échange
    if cfg["num_classes"] == 1:
        out = pd.DataFrame(
            {
                "id": test_df["id"].to_numpy(),
                "p_reentrance": np.round(p_test, 6),
                "temps_inference_s": round(per_contract, 8),
            }
        )
        out.to_csv(PRED / "bilstm_test.csv", index=False)
        val_out = pd.DataFrame(
            {
                "id": val_df["id"].to_numpy(),
                "p_reentrance": np.round(p_val, 6),
                "temps_inference_s": round(per_contract, 8),
            }
        )
        val_out.to_csv(PRED / "bilstm_val.csv", index=False)
    else:
        out = pd.DataFrame({"id": test_df["id"].to_numpy()})
        for i, name in enumerate(cfg["names"]):
            out[f"p_{name}"] = np.round(p_test[:, i], 6)
        out["temps_inference_s"] = round(per_contract, 8)
        out.to_csv(PRED / "bilstm_multilabel_test.csv", index=False)
        val_out = pd.DataFrame({"id": val_df["id"].to_numpy()})
        for i, name in enumerate(cfg["names"]):
            val_out[f"p_{name}"] = np.round(p_val[:, i], 6)
        val_out["temps_inference_s"] = round(per_contract, 8)
        val_out.to_csv(PRED / "bilstm_multilabel_val.csv", index=False)

    print(f"Modèle : {ckpt_path.relative_to(ROOT)}")
    print(f"Prédictions : {PRED.relative_to(ROOT)}")
    print(f"Durée : {train_time:.1f}s")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["reentrance", "multilabel"], required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--max-len", type=int, default=512)
    p.add_argument("--emb-dim", type=int, default=64)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--min-freq", type=int, default=1)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit-train", type=int, default=0, help="0 = tout le train (debug)")
    p.add_argument("--limit-eval", type=int, default=0, help="0 = tout val/test (debug)")
    p.add_argument("--max-minutes", type=float, default=0, help="0 = pas de limite")
    p.add_argument("--init-from", type=str, default="", help="checkpoint pour initialiser l'encodeur")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
