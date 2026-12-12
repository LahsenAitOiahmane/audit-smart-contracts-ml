"""
01_inspect_final.py — Inspection reproductible de final.csv (dépôt Demir et al.)

Objectif Personne A :
  - comprendre les colonnes, la taille et la répartition des classes ;
  - mesurer les doublons (exacts et par hash de la séquence d'opcodes) ;
  - détecter les conflits de labels et les risques de fuite de données ;
  - mesurer la longueur des séquences d'opcodes ;
  - produire des statistiques JSON + une figure, sans modifier les données.

Sorties :
  - data/processed/final_inspection.json
  - docs/A_donnees_statique_baselines/figures/fig01_final_distribution.png

Usage :
  .venv\\Scripts\\python.exe scripts\\01_inspect_final.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # pas d'affichage interactif
import matplotlib.pyplot as plt
import pandas as pd

# ---------------------------------------------------------------------------
# Chemins (relatifs à la racine du dépôt)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "raw" / "demir" / "final.csv"
OUT_JSON = ROOT / "data" / "processed" / "final_inspection.json"
FIG_PATH = (
    ROOT
    / "docs"
    / "A_donnees_statique_baselines"
    / "figures"
    / "fig01_final_distribution.png"
)

SEED = 42  # fixée pour tout le projet


def sha256(text: str) -> str:
    """Hash stable d'une chaîne (sert d'identifiant de contrat)."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> None:
    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"{CSV_PATH} absent. Télécharger le dépôt Demir puis copier final.csv "
            "dans data/raw/demir/."
        )

    df = pd.read_csv(CSV_PATH)
    df.columns = [c.strip() for c in df.columns]

    # ------------------------------------------------------------------
    # 1. Structure générale
    # ------------------------------------------------------------------
    n_rows = len(df)
    columns = list(df.columns)
    nulls = {c: int(df[c].isna().sum()) for c in df.columns}

    code_col = "contract_code"
    label_col = "vulnerability"
    if code_col not in df.columns or label_col not in df.columns:
        raise ValueError(
            f"Colonnes attendues absentes. Colonnes trouvées : {columns}"
        )

    # Nettoyage minimal : espaces superflus, séquences vides.
    df[code_col] = df[code_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip()

    empty_mask = df[code_col].isin(["", "nan", "None"])
    n_empty = int(empty_mask.sum())
    df = df.loc[~empty_mask].copy()

    # ------------------------------------------------------------------
    # 2. Doublons
    # ------------------------------------------------------------------
    # Doublon exact de la séquence d'opcodes (après normalisation des espaces).
    normalized = df[code_col].str.replace(r"\s+", " ", regex=True)
    n_exact_dupes = int(normalized.duplicated().sum())

    # Doublon par hash de la séquence normalisée.
    df["id"] = normalized.map(sha256)
    n_hash_dupes = int(df["id"].duplicated().sum())

    # Un même hash peut-il porter des labels contradictoires ?
    conflicts = df.groupby("id")[label_col].nunique()
    conflict_ids = conflicts[conflicts > 1].index.tolist()
    n_label_conflicts = len(conflict_ids)

    # Vue « un contrat = une ligne » (première occurrence).
    unique_df = df.drop_duplicates("id").copy()
    unique_label_counts = {
        str(k): int(v) for k, v in unique_df[label_col].value_counts().items()
    }
    raw_label_counts = {
        str(k): int(v) for k, v in df[label_col].value_counts().items()
    }

    # Combien de copies par contrat ?
    copies_per_id = df.groupby("id").size()
    copies_distribution = {
        str(int(k)): int(v) for k, v in copies_per_id.value_counts().sort_index().items()
    }
    max_copies = int(copies_per_id.max())
    duplicated_ids = int((copies_per_id > 1).sum())

    # Baseline naïve : prédire la classe majoritaire (en lignes).
    majority_ratio = float(df[label_col].value_counts(normalize=True).max())

    # ------------------------------------------------------------------
    # 3. Longueurs et vocabulaire d'opcodes
    # ------------------------------------------------------------------
    token_lists = normalized.str.split()
    lengths = token_lists.map(len)

    opcode_counter: Counter[str] = Counter()
    for tokens in token_lists:
        opcode_counter.update(tokens)

    length_stats = {
        "min": int(lengths.min()),
        "q1": float(lengths.quantile(0.25)),
        "median": float(lengths.median()),
        "mean": float(lengths.mean()),
        "q3": float(lengths.quantile(0.75)),
        "p95": float(lengths.quantile(0.95)),
        "max": int(lengths.max()),
        "std": float(lengths.std()),
    }

    # ------------------------------------------------------------------
    # 4. Rapport JSON
    # ------------------------------------------------------------------
    report = {
        "source": str(CSV_PATH.relative_to(ROOT)).replace("\\", "/"),
        "seed": SEED,
        "n_rows_raw": n_rows,
        "n_rows_after_empty_removed": int(len(df)),
        "n_empty_removed": n_empty,
        "columns": columns,
        "nulls": nulls,
        "label_column": label_col,
        "label_counts_rows": raw_label_counts,
        "label_counts_unique_ids": unique_label_counts,
        "majority_class_ratio_rows": majority_ratio,
        "n_exact_duplicate_sequences": n_exact_dupes,
        "n_duplicate_hashes": n_hash_dupes,
        "n_unique_ids": int(df["id"].nunique()),
        "n_ids_with_duplicates": duplicated_ids,
        "copies_per_id_distribution": copies_distribution,
        "max_copies_for_one_id": max_copies,
        "n_ids_with_conflicting_labels": n_label_conflicts,
        "conflict_ids_sample": conflict_ids[:10],
        "sequence_length_tokens": length_stats,
        "vocabulary_size": int(len(opcode_counter)),
        "top_20_tokens": opcode_counter.most_common(20),
        "alertes": [
            (
                "Fuite de données potentielle : le fichier contient "
                f"{n_rows} lignes pour seulement {df['id'].nunique()} contrats uniques "
                f"({n_hash_dupes} doublons par hash)."
            ),
            (
                "La classe 'clean' est quasi entièrement composée de quelques contrats "
                f"répétés (max {max_copies} copies pour un même id)."
            ),
            (
                f"{n_label_conflicts} contrat(s) portent des labels contradictoires "
                "(même bytecode étiqueté à la fois clean et reentrancy)."
            ),
            (
                "Un split aléatoire par ligne placerait le même contrat dans train et "
                "test : il faut obligatoirement spliter par id unique."
            ),
            (
                "La baseline naïve (classe majoritaire) atteint déjà "
                f"{majority_ratio:.3f} d'accuracy en lignes : toute accuracy proche de "
                "ce chiffre doit être interprétée avec prudence."
            ),
        ],
        "note": (
            "final.csv contient des séquences d'opcodes déjà converties "
            "(colonne contract_code), pas du bytecode brut."
        ),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # 5. Figure : classes (lignes vs ids uniques) + longueurs
    # ------------------------------------------------------------------
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # 5a. Lignes brutes
    labels = list(raw_label_counts.keys())
    axes[0].bar(labels, list(raw_label_counts.values()), color="#2E5A88")
    axes[0].set_title("Lignes (final.csv brut)")
    axes[0].set_ylabel("Nombre de lignes")
    for i, v in enumerate(raw_label_counts.values()):
        axes[0].text(i, v, str(v), ha="center", va="bottom", fontsize=9)

    # 5b. Contrats uniques
    labels_u = list(unique_label_counts.keys())
    axes[1].bar(labels_u, list(unique_label_counts.values()), color="#C0504D")
    axes[1].set_title("Contrats uniques (dédoublonnés par hash)")
    axes[1].set_ylabel("Nombre de contrats")
    for i, v in enumerate(unique_label_counts.values()):
        axes[1].text(i, v, str(v), ha="center", va="bottom", fontsize=9)

    # 5c. Longueurs
    axes[2].hist(lengths, bins=30, color="#4F8A5B", edgecolor="white")
    axes[2].set_title("Longueur des séquences d'opcodes")
    axes[2].set_xlabel("Nombre de tokens")
    axes[2].set_ylabel("Nombre de lignes")

    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # 6. Résumé console
    # ------------------------------------------------------------------
    print("=== Inspection final.csv ===")
    print(f"Lignes brutes              : {n_rows}")
    print(f"Séquences vides retirées   : {n_empty}")
    print(f"Lignes exploitables        : {len(df)}")
    print(f"Contrats uniques (hash)    : {df['id'].nunique()}")
    print(f"Colonnes                   : {columns}")
    print(f"Classes (lignes)           : {raw_label_counts}")
    print(f"Classes (ids uniques)      : {unique_label_counts}")
    print(f"Doublons par hash          : {n_hash_dupes}")
    print(f"Conflits de labels         : {n_label_conflicts}")
    print(f"Copies max pour un id      : {max_copies}")
    print(f"Baseline majoritaire       : {majority_ratio:.3f}")
    print(f"Vocabulaire d'opcodes      : {len(opcode_counter)}")
    print(f"Longueur (médiane/moyenne) : {length_stats['median']:.0f} / {length_stats['mean']:.0f} tokens")
    print(f"Longueur (max)             : {length_stats['max']} tokens")
    print(f"JSON                       : {OUT_JSON.relative_to(ROOT)}")
    print(f"Figure                     : {FIG_PATH.relative_to(ROOT)}")

    print("\n=== ALERTES ===")
    for a in report["alertes"]:
        print(f"- {a}")


if __name__ == "__main__":
    main()
