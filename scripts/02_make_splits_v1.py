"""
02_make_splits_v1.py — Premiers splits propres (v1) à partir de final.csv.

Cette version débloque la Personne B à la fin de la semaine 1. Elle corrige la
fuite de données majeure de final.csv : le split se fait par CONTRAT UNIQUE
(hash de la séquence d'opcodes), jamais par ligne.

Règles appliquées :
  - dédoublonnage par hash de la séquence normalisée ;
  - suppression des contrats au label contradictoire (même code, labels différents) ;
  - split stratifié 70 / 10 / 20 (train / val / test), seed = 42 ;
  - aucun contrat dans deux ensembles ;
  - AUCUN rééquilibrage à ce stade (le rééquilibrage éventuel se fera uniquement
    sur le train, plus tard, et sera documenté).

Limite importante : final.csv ne contient que 8 contrats « clean » uniques
(9 avec le contrat ambigu). Ces splits v1 servent à démarrer, pas à conclure.
Les splits v2 utiliseront un dataset élargi (ScrawlD / Slither audited contracts).

Sorties :
  - data/splits/train.csv, val.csv, test.csv
  - data/splits/split_metadata.json
  - data/processed/opcodes/<id>.txt
  - docs/A_donnees_statique_baselines/figures/fig02_split_distribution.png

Usage :
  .venv\\Scripts\\python.exe scripts\\02_make_splits_v1.py
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "demir" / "final.csv"
SPLITS_DIR = ROOT / "data" / "splits"
OPCODES_DIR = ROOT / "data" / "processed" / "opcodes"
META_PATH = SPLITS_DIR / "split_metadata.json"
FIG_PATH = (
    ROOT
    / "docs"
    / "A_donnees_statique_baselines"
    / "figures"
    / "fig02_split_distribution.png"
)

SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.10
TEST_RATIO = 0.20


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"{CSV_PATH} absent.")

    # ------------------------------------------------------------------
    # 1. Chargement + nettoyage
    # ------------------------------------------------------------------
    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]
    df["contract_code"] = df["contract_code"].astype(str).str.strip()
    df["vulnerability"] = df["vulnerability"].astype(str).str.strip()
    df = df.loc[~df["contract_code"].isin(["", "nan", "None"])].copy()

    df["opcodes_norm"] = df["contract_code"].str.replace(r"\s+", " ", regex=True)
    df["id"] = df["opcodes_norm"].map(sha256)

    n_rows = len(df)
    n_unique_before = df["id"].nunique()

    # ------------------------------------------------------------------
    # 2. Contrats ambigus : même code, labels différents -> exclus
    # ------------------------------------------------------------------
    n_labels_per_id = df.groupby("id")["vulnerability"].nunique()
    ambiguous_ids = set(n_labels_per_id[n_labels_per_id > 1].index)
    df_amb = df[df["id"].isin(ambiguous_ids)].copy()
    df = df[~df["id"].isin(ambiguous_ids)].copy()

    # ------------------------------------------------------------------
    # 3. Un contrat = une ligne
    # ------------------------------------------------------------------
    unique_df = (
        df.sort_values("index")
        .drop_duplicates("id", keep="first")
        .reset_index(drop=True)
    )

    # Labels binaires : reentrancy = 1, clean = 0
    label_map = {"clean": 0, "reentrancy": 1}
    unknown = set(unique_df["vulnerability"].unique()) - set(label_map)
    if unknown:
        raise ValueError(f"Labels inattendus : {unknown}")

    unique_df["label_binaire"] = unique_df["vulnerability"].map(label_map).astype(int)
    unique_df["label_reentrance"] = unique_df["label_binaire"]
    unique_df["n_tokens"] = unique_df["opcodes_norm"].str.split().map(len)

    # ------------------------------------------------------------------
    # 4. Écriture des séquences d'opcodes dans des fichiers séparés
    # ------------------------------------------------------------------
    OPCODES_DIR.mkdir(parents=True, exist_ok=True)
    for _, row in unique_df.iterrows():
        (OPCODES_DIR / f"{row['id']}.txt").write_text(
            row["opcodes_norm"], encoding="utf-8"
        )

    # ------------------------------------------------------------------
    # 5. Split stratifié par contrat unique (70/10/20)
    #    Deux tirages : train vs temp, puis val vs test.
    # ------------------------------------------------------------------
    train_df, temp_df = train_test_split(
        unique_df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=unique_df["label_binaire"],
        random_state=SEED,
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)),
        stratify=temp_df["label_binaire"],
        random_state=SEED,
        shuffle=True,
    )

    # ------------------------------------------------------------------
    # 6. Export au format d'échange
    # ------------------------------------------------------------------
    export_cols = [
        "id",
        "label_binaire",
        "label_reentrance",
        "n_tokens",
    ]

    def export(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
        out = frame[export_cols].copy()
        out["opcodes_path"] = out["id"].map(
            lambda i: f"data/processed/opcodes/{i}.txt"
        )
        # Ordre stable pour que B retrouve exactement les mêmes lignes.
        out = out.sort_values("id").reset_index(drop=True)
        out.to_csv(SPLITS_DIR / f"{split_name}.csv", index=False)
        return out

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    train_out = export(train_df, "train")
    val_out = export(val_df, "val")
    test_out = export(test_df, "test")

    # ------------------------------------------------------------------
    # 7. Vérifications anti-fuite
    # ------------------------------------------------------------------
    ids_train = set(train_out["id"])
    ids_val = set(val_out["id"])
    ids_test = set(test_out["id"])
    overlaps = {
        "train_val": len(ids_train & ids_val),
        "train_test": len(ids_train & ids_test),
        "val_test": len(ids_val & ids_test),
    }
    assert all(v == 0 for v in overlaps.values()), f"Fuite détectée : {overlaps}"

    # ------------------------------------------------------------------
    # 8. Métadonnées
    # ------------------------------------------------------------------
    def class_counts(frame: pd.DataFrame) -> dict:
        vc = frame["label_binaire"].value_counts().to_dict()
        return {
            "clean (0)": int(vc.get(0, 0)),
            "reentrancy (1)": int(vc.get(1, 0)),
            "total": int(len(frame)),
        }

    metadata = {
        "version": "v1",
        "source": "data/raw/demir/final.csv",
        "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "n_rows_raw": int(n_rows),
        "n_unique_contracts_before_ambiguous_removal": int(n_unique_before),
        "n_ambiguous_contracts_removed": int(len(ambiguous_ids)),
        "ambiguous_ids": sorted(ambiguous_ids),
        "n_unique_contracts_final": int(len(unique_df)),
        "counts": {
            "train": class_counts(train_out),
            "val": class_counts(val_out),
            "test": class_counts(test_out),
        },
        "overlap_checks": overlaps,
        "resampling": "aucun (le rééquilibrage, si nécessaire, sera appliqué au train uniquement)",
        "limitations": [
            "final.csv ne contient que 8 contrats 'clean' uniques après nettoyage.",
            "La classe clean est donc sous-représentée : métriques de test très instables.",
            "Ces splits v1 servent à démarrer ; les splits v2 utiliseront un dataset élargi.",
            "Le contrat au label contradictoire a été exclu.",
        ],
        "files": {
            "train": "data/splits/train.csv",
            "val": "data/splits/val.csv",
            "test": "data/splits/test.csv",
            "opcodes_dir": "data/processed/opcodes/",
        },
    }
    META_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 9. Figure
    # ------------------------------------------------------------------
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    splits = ["train", "val", "test"]
    classes = [0, 1]
    class_names = {0: "clean", 1: "reentrancy"}
    colors = {0: "#4F8A5B", 1: "#C0504D"}

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bottoms = {s: 0 for s in splits}
    for c in classes:
        vals = [
            int((frame["label_binaire"] == c).sum())
            for frame in (train_out, val_out, test_out)
        ]
        ax.bar(
            splits,
            vals,
            bottom=[bottoms[s] for s in splits],
            label=class_names[c],
            color=colors[c],
        )
        for i, s in enumerate(splits):
            if vals[i] > 0:
                ax.text(
                    i,
                    bottoms[s] + vals[i] / 2,
                    str(vals[i]),
                    ha="center",
                    va="center",
                    color="white",
                    fontsize=10,
                    fontweight="bold",
                )
        for s, v in zip(splits, vals):
            bottoms[s] += v

    ax.set_title("Splits v1 par contrat unique (seed=42)")
    ax.set_ylabel("Nombre de contrats")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 10. Résumé
    # ------------------------------------------------------------------
    print("=== Splits v1 ===")
    print(f"Lignes brutes                    : {n_rows}")
    print(f"Contrats uniques avant exclusion : {n_unique_before}")
    print(f"Contrats ambigus exclus          : {len(ambiguous_ids)}")
    print(f"Contrats uniques retenus         : {len(unique_df)}")
    print(f"Train : {class_counts(train_out)}")
    print(f"Val   : {class_counts(val_out)}")
    print(f"Test  : {class_counts(test_out)}")
    print(f"Chevauchements                   : {overlaps}")
    print(f"Métadonnées                      : {META_PATH.relative_to(ROOT)}")
    print(f"Figure                           : {FIG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
