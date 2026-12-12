"""
03_build_dataset_slither.py — Construction du dataset v2 à partir du dataset
« Slither audited smart contracts » (Hugging Face, mwritescode).

Pourquoi : final.csv (Demir) ne contient que 8 contrats clean uniques et 1 126
doublons. On construit un dataset élargi, dédoublonné, avec des labels Slither
communs aux contrats sains et vulnérables, puis des splits par contrat unique.

Entrées :
  - .tools/slither_contracts0.parquet  (15 000 contrats)
  - .tools/slither_contracts8.parquet  (608 contrats)

Sorties :
  - data/processed/dataset_v2.csv          (une ligne par contrat unique)
  - data/processed/opcodes_v2/<id>.txt     (séquences d'opcodes)
  - data/splits/{train,val,test}.csv       (v2, seed 42, 70/10/20)
  - data/splits/split_metadata_v2.json
  - static/static_features.csv             (features dérivées de Slither)
  - static/slither_sample.csv              (échantillon pour le benchmark de temps)
  - data/raw/slither_sources/<id>.sol
  - docs/A_donnees_statique_baselines/figures/fig03_dataset_v2.png

Classes retenues (4) :
  - reentrance     : reentrancy-eth, reentrancy-no-eth, reentrancy-benign,
                     reentrancy-unlimited-gas
  - arithm         : divide-before-multiply
  - unchecked      : unchecked-transfer, unchecked-lowlevel, unchecked-send
  - access_control : tx-origin, arbitrary-send, suicidal, controlled-delegatecall,
                     controlled-array-length, unprotected-upgrade

Les contrats qui n'ont QUE des détecteurs hors classes cibles (ex. locked-ether,
weak-prng, incorrect-equality) sont exclus du binaire « vulnérable vs clean »
(label ambigu). Ils restent comptés dans les statistiques.

Usage :
  .venv\\Scripts\\python.exe scripts\\03_build_dataset_slither.py
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pyevmasm
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
PARQUETS = [
    ROOT / ".tools" / "slither_contracts0.parquet",
    ROOT / ".tools" / "slither_contracts8.parquet",
]
OPCODES_DIR = ROOT / "data" / "processed" / "opcodes_v2"
DATASET_CSV = ROOT / "data" / "processed" / "dataset_v2.csv"
SPLITS_DIR = ROOT / "data" / "splits"
META_PATH = SPLITS_DIR / "split_metadata_v2.json"
STATIC_FEATURES = ROOT / "static" / "static_features.csv"
SLITHER_SAMPLE = ROOT / "static" / "slither_sample.csv"
SOURCES_DIR = ROOT / "data" / "raw" / "slither_sources"
FIG_PATH = (
    ROOT
    / "docs"
    / "A_donnees_statique_baselines"
    / "figures"
    / "fig03_dataset_v2.png"
)

SEED = 42
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.10, 0.20

# ---------------------------------------------------------------------------
# Mapping détecteurs Slither -> classes du projet
# ---------------------------------------------------------------------------
CLASS_CHECKS = {
    "reentrance": {
        "reentrancy-eth",
        "reentrancy-no-eth",
        "reentrancy-benign",
        "reentrancy-unlimited-gas",
    },
    "arithm": {"divide-before-multiply"},
    "unchecked": {"unchecked-transfer", "unchecked-lowlevel", "unchecked-send"},
    "access_control": {
        "tx-origin",
        "arbitrary-send",
        "suicidal",
        "controlled-delegatecall",
        "controlled-array-length",
        "unprotected-upgrade",
    },
}

SEVERITY = {"High": 3, "Medium": 2, "Low": 1, "Informational": 0}


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_results(raw: str):
    """Retourne (detectors, success)."""
    try:
        data = json.loads(raw)
    except Exception:
        return [], False
    if not data.get("success", False):
        return [], False
    return data.get("results", {}).get("detectors", []) or [], True


def bytecode_to_opcodes(bytecode: str) -> str | None:
    """Convertit un bytecode hex en séquence d'opcodes séparés par des espaces."""
    if not bytecode:
        return None
    hexstr = bytecode.strip().lower()
    if hexstr.startswith("0x"):
        hexstr = hexstr[2:]
    if len(hexstr) < 20 or len(hexstr) % 2 != 0:
        return None
    try:
        raw = bytes.fromhex(hexstr)
        ops = [ins.name for ins in pyevmasm.disassemble_all(raw)]
    except Exception:
        return None
    if len(ops) < 5:
        return None
    return " ".join(ops)


def main() -> None:
    missing = [str(p) for p in PARQUETS if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Parquet manquants : " + ", ".join(missing) + "\n"
            "Télécharger contracts0.parquet et contracts8.parquet depuis "
            "https://huggingface.co/datasets/mwritescode/slither-audited-smart-contracts"
        )

    con = duckdb.connect()
    query = f"""
        SELECT contracts, bytecode, results
        FROM read_parquet({[str(p).replace(chr(92), '/') for p in PARQUETS]})
    """
    con.execute(query)

    records = []
    stats = Counter()
    seen_ids = set()

    while True:
        batch = con.fetchmany(1000)
        if not batch:
            break
        for address, bytecode, raw_results in batch:
            stats["rows"] += 1
            detectors, ok = parse_results(raw_results or "")
            if not ok:
                stats["slither_error"] += 1
                continue

            opcodes = bytecode_to_opcodes(bytecode or "")
            if opcodes is None:
                stats["empty_or_invalid_opcodes"] += 1
                continue

            count_by_class = {c: 0 for c in CLASS_CHECKS}
            severity_max = 0
            checks = set()
            for det in detectors:
                check = det.get("check", "")
                checks.add(check)
                severity_max = max(severity_max, SEVERITY.get(det.get("impact", ""), 0))
                for cls, mapping in CLASS_CHECKS.items():
                    if check in mapping:
                        count_by_class[cls] += 1

            flags = {c: int(count_by_class[c] > 0) for c in CLASS_CHECKS}
            has_target = any(flags.values())
            has_other_only = (len(checks) > 0) and not has_target

            if has_other_only:
                stats["excluded_other_only"] += 1
                continue
            if not detectors:
                stats["clean"] += 1
            else:
                stats["vulnerable"] += 1

            # Identifiant = hash du bytecode normalisé (sans 0x, minuscules).
            hexstr = (bytecode or "").strip().lower()
            if hexstr.startswith("0x"):
                hexstr = hexstr[2:]
            cid = sha256(hexstr)
            if cid in seen_ids:
                stats["duplicate_bytecode"] += 1
                continue
            seen_ids.add(cid)

            records.append(
                {
                    "id": cid,
                    "address": address,
                    "opcodes": opcodes,
                    "n_tokens": len(opcodes.split()),
                    "label_binaire": int(has_target),
                    "label_reentrance": flags["reentrance"],
                    "label_arithm": flags["arithm"],
                    "label_unchecked": flags["unchecked"],
                    "label_access_control": flags["access_control"],
                    "n_detecteurs_total": len(detectors),
                    "n_reentrance": count_by_class["reentrance"],
                    "n_arithm": count_by_class["arithm"],
                    "n_unchecked": count_by_class["unchecked"],
                    "n_access_control": count_by_class["access_control"],
                    "severite_max": severity_max,
                    "checks": sorted(checks),
                }
            )

    con.close()

    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("Aucun contrat valide extrait.")

    # Dédoublonnage par séquence d'opcodes (au cas où deux bytecodes diffèrent
    # mais produisent la même séquence).
    df["opcode_hash"] = df["opcodes"].map(sha256)
    before = len(df)
    df = df.sort_values("id").drop_duplicates("opcode_hash", keep="first").reset_index(drop=True)
    stats["duplicate_opcodes"] = before - len(df)

    # Classe primaire pour la stratification.
    def primary(row):
        for cls in ("reentrance", "arithm", "unchecked", "access_control"):
            if row[f"label_{cls}"]:
                return cls
        return "clean"

    df["primary_class"] = df.apply(primary, axis=1)

    # ------------------------------------------------------------------
    # Splits 70/10/20 stratifiés par classe primaire
    # ------------------------------------------------------------------
    train_df, temp_df = train_test_split(
        df,
        test_size=(VAL_RATIO + TEST_RATIO),
        stratify=df["primary_class"],
        random_state=SEED,
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=(TEST_RATIO / (VAL_RATIO + TEST_RATIO)),
        stratify=temp_df["primary_class"],
        random_state=SEED,
        shuffle=True,
    )

    # ------------------------------------------------------------------
    # Écriture des opcodes et des splits
    # ------------------------------------------------------------------
    OPCODES_DIR.mkdir(parents=True, exist_ok=True)
    for _, row in df.iterrows():
        (OPCODES_DIR / f"{row['id']}.txt").write_text(row["opcodes"], encoding="utf-8")

    export_cols = [
        "id",
        "label_binaire",
        "label_reentrance",
        "label_arithm",
        "label_unchecked",
        "label_access_control",
        "n_tokens",
    ]

    def export(frame: pd.DataFrame, name: str):
        out = frame[export_cols].copy()
        out["opcodes_path"] = out["id"].map(lambda i: f"data/processed/opcodes_v2/{i}.txt")
        out = out.sort_values("id").reset_index(drop=True)
        out.to_csv(SPLITS_DIR / f"{name}.csv", index=False)
        return out

    train_out = export(train_df, "train")
    val_out = export(val_df, "val")
    test_out = export(test_df, "test")

    ids = {name: set(f["id"]) for name, f in (("train", train_out), ("val", val_out), ("test", test_out))}
    overlaps = {
        "train_val": len(ids["train"] & ids["val"]),
        "train_test": len(ids["train"] & ids["test"]),
        "val_test": len(ids["val"] & ids["test"]),
    }
    assert all(v == 0 for v in overlaps.values()), f"Fuite : {overlaps}"

    # ------------------------------------------------------------------
    # Features statiques
    # ------------------------------------------------------------------
    static_cols = [
        "id",
        "n_detecteurs_total",
        "n_reentrance",
        "n_arithm",
        "n_unchecked",
        "n_access_control",
        "severite_max",
    ]
    static_df = df[static_cols].copy()
    static_df["temps_slither_s"] = pd.NA  # rempli par le benchmark Slither
    STATIC_FEATURES.parent.mkdir(parents=True, exist_ok=True)
    static_df.to_csv(STATIC_FEATURES, index=False)

    # ------------------------------------------------------------------
    # Échantillon de sources pour le benchmark de temps Slither
    # ------------------------------------------------------------------
    sample = (
        df.groupby("primary_class", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), 50), random_state=SEED))
        .reset_index(drop=True)
    )
    sample_ids = sample["id"].tolist()
    sample_addresses = sample["address"].tolist()

    con = duckdb.connect()
    placeholders = ",".join(["?"] * len(sample_addresses))
    sources = con.execute(
        f"""
        SELECT contracts, source_code
        FROM read_parquet({[str(p).replace(chr(92), '/') for p in PARQUETS]})
        WHERE contracts IN ({placeholders})
        """,
        sample_addresses,
    ).fetchall()
    con.close()

    source_map = {}
    for address, source in sources:
        if source:
            source_map[address] = source

    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    sample_rows = []
    for _, row in sample.iterrows():
        src = source_map.get(row["address"])
        if not src:
            continue
        path = SOURCES_DIR / f"{row['id']}.sol"
        path.write_text(src, encoding="utf-8")
        sample_rows.append(
            {
                "id": row["id"],
                "address": row["address"],
                "primary_class": row["primary_class"],
                "source_path": str(path.relative_to(ROOT)).replace("\\", "/"),
            }
        )
    pd.DataFrame(sample_rows).to_csv(SLITHER_SAMPLE, index=False)

    # ------------------------------------------------------------------
    # Dataset complet (opcodes non inclus pour éviter un CSV géant)
    # ------------------------------------------------------------------
    dataset_out = df.drop(columns=["opcodes", "opcode_hash", "checks"]).copy()
    dataset_out.to_csv(DATASET_CSV, index=False)

    # ------------------------------------------------------------------
    # Métadonnées
    # ------------------------------------------------------------------
    def counts(frame: pd.DataFrame) -> dict:
        return {
            "total": int(len(frame)),
            "clean": int((frame["label_binaire"] == 0).sum()),
            "vulnerable": int((frame["label_binaire"] == 1).sum()),
            "reentrance": int(frame["label_reentrance"].sum()),
            "arithm": int(frame["label_arithm"].sum()),
            "unchecked": int(frame["label_unchecked"].sum()),
            "access_control": int(frame["label_access_control"].sum()),
        }

    metadata = {
        "version": "v2",
        "source": "Hugging Face mwritescode/slither-audited-smart-contracts",
        "source_files": [str(p.relative_to(ROOT)).replace("\\", "/") for p in PARQUETS],
        "date": pd.Timestamp.now().strftime("%Y-%m-%d"),
        "seed": SEED,
        "ratios": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "processing_stats": dict(stats),
        "n_unique_contracts": int(len(df)),
        "counts_total": counts(df),
        "counts": {
            "train": counts(train_out),
            "val": counts(val_out),
            "test": counts(test_out),
        },
        "overlap_checks": overlaps,
        "class_mapping": {c: sorted(v) for c, v in CLASS_CHECKS.items()},
        "notes": [
            "Labels générés par Slither (labels circulaires, limite connue du projet).",
            "Contrats avec uniquement des détecteurs hors classes cibles exclus.",
            "Dédoublonnage par hash du bytecode puis par hash de la séquence d'opcodes.",
            "Aucun rééquilibrage avant le split.",
            "temps_slither_s sera rempli par scripts/05_slither_benchmark.py.",
        ],
    }
    META_PATH.parent.mkdir(parents=True, exist_ok=True)
    META_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

    # ------------------------------------------------------------------
    # Figure
    # ------------------------------------------------------------------
    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    classes = ["clean", "reentrance", "arithm", "unchecked", "access_control"]
    splits = [("train", train_out), ("val", val_out), ("test", test_out)]
    fig, ax = plt.subplots(figsize=(9, 5))
    width = 0.25
    x = range(len(classes))
    colors = ["#4F8A5B", "#C0504D", "#2E5A88", "#D98C3F", "#8064A2"]
    for i, (name, frame) in enumerate(splits):
        vals = []
        for c in classes:
            if c == "clean":
                vals.append(int((frame["label_binaire"] == 0).sum()))
            else:
                vals.append(int(frame[f"label_{c}"].sum()))
        ax.bar([j + (i - 1) * width for j in x], vals, width=width, label=name, alpha=0.9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes, rotation=15)
    ax.set_ylabel("Nombre de contrats (multi-label)")
    ax.set_title("Dataset v2 — répartition par classe et par split (seed=42)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_PATH, dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # Résumé
    # ------------------------------------------------------------------
    print("=== Dataset v2 ===")
    print(f"Lignes lues                : {stats['rows']}")
    print(f"Erreurs Slither            : {stats['slither_error']}")
    print(f"Opcodes vides/invalides    : {stats['empty_or_invalid_opcodes']}")
    print(f"Exclus (détecteurs hors cible) : {stats['excluded_other_only']}")
    print(f"Doublons bytecode          : {stats['duplicate_bytecode']}")
    print(f"Doublons opcodes           : {stats['duplicate_opcodes']}")
    print(f"Contrats uniques retenus   : {len(df)}")
    print(f"Total                      : {counts(df)}")
    print(f"Train                      : {counts(train_out)}")
    print(f"Val                        : {counts(val_out)}")
    print(f"Test                       : {counts(test_out)}")
    print(f"Chevauchements             : {overlaps}")
    print(f"Métadonnées                : {META_PATH.relative_to(ROOT)}")
    print(f"Figure                     : {FIG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
