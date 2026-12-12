"""
04_slither_benchmark.py — Benchmark de temps Slither sur un échantillon.

Contexte : Slither est installé dans l'environnement Python ; les binaires solc
anciens (0.4 à 0.7) sont bloqués par Smart App Control sur cette machine.
Le benchmark se limite donc aux sources compatibles solc 0.8.19 (caret ^0.8.x
avec x <= 19, ou >=0.8), et documente les autres comme non mesurées.

Entrées :
  - static/slither_sample.csv (id, address, primary_class, source_path)
  - static/static_features.csv (features issues du dataset HF)

Sorties :
  - static/json/<id>.json          (sorties Slither)
  - static/time_benchmark.csv      (temps, succès, nombre de détecteurs)
  - static/static_features.csv     (temps_slither_s mis à jour)
  - docs/.../figures/fig04_slither_time.png
  - docs/.../figures/fig05_slither_agreement.png

Usage :
  .venv\\Scripts\\python.exe scripts\\04_slither_benchmark.py
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "static" / "slither_sample.csv"
STATIC_FEATURES = ROOT / "static" / "static_features.csv"
JSON_DIR = ROOT / "static" / "json"
BENCH = ROOT / "static" / "time_benchmark.csv"
FIG_TIME = (
    ROOT / "docs" / "A_donnees_statique_baselines" / "figures" / "fig04_slither_time.png"
)
FIG_AGREE = (
    ROOT / "docs" / "A_donnees_statique_baselines" / "figures" / "fig05_slither_agreement.png"
)

SOLC = Path.home() / ".solc-select" / "artifacts" / "solc-0.8.19" / "solc-0.8.19.exe"
TIMEOUT_S = 180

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


def pragma_version(source: str) -> str | None:
    m = re.search(r"pragma\s+solidity\s+([^;]+);", source)
    return m.group(1).strip() if m else None


def solc_compatible(pragma: str | None) -> bool:
    """Vrai si la source compile avec solc 0.8.19."""
    if not pragma:
        return False
    p = pragma.replace(" ", "")
    # exact 0.8.19 uniquement (les versions exactes plus anciennes exigent leur solc)
    if re.fullmatch(r"0\.8\.19", p):
        return True
    # caret ^0.8.x avec x <= 19
    m = re.fullmatch(r"\^0\.8\.(\d+)", p)
    if m and int(m.group(1)) <= 19:
        return True
    # plages >=0.8 ... <0.9
    if p.startswith(">=0.8") and ("<0.9" in p or "<" not in p):
        return True
    if p.startswith(">0.8") and "<0.9" in p:
        return True
    return False


def main() -> None:
    if not SAMPLE.exists():
        raise FileNotFoundError(f"{SAMPLE} absent : lancer scripts/03_build_dataset_slither.py")
    if not SOLC.exists():
        raise FileNotFoundError(f"solc introuvable : {SOLC}")

    sample = pd.read_csv(SAMPLE)
    static = pd.read_csv(STATIC_FEATURES) if STATIC_FEATURES.exists() else None
    JSON_DIR.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, r in sample.iterrows():
        source_path = ROOT / r["source_path"]
        source = source_path.read_text(encoding="utf-8", errors="ignore")
        pragma = pragma_version(source)

        if not solc_compatible(pragma):
            rows.append(
                {
                    "id": r["id"],
                    "address": r["address"],
                    "primary_class": r["primary_class"],
                    "pragma": pragma,
                    "solc_version": None,
                    "success": False,
                    "time_s": None,
                    "n_detectors_ours": None,
                    "reentrance_ours": None,
                    "arithm_ours": None,
                    "unchecked_ours": None,
                    "access_control_ours": None,
                    "error": "solc_version_unavailable (SAC bloque les anciens binaires)",
                }
            )
            continue

        out_json = JSON_DIR / f"{r['id']}.json"
        out_json.unlink(missing_ok=True)
        cmd = [
            sys.executable,
            "-m",
            "slither",
            str(source_path),
            "--solc",
            str(SOLC),
            "--json",
            str(out_json),
        ]
        start = time.perf_counter()
        try:
            proc = subprocess.run(
                cmd,
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=TIMEOUT_S,
            )
            elapsed = time.perf_counter() - start
            # Slither renvoie un code de sortie non nul (souvent -1) dès qu'il
            # trouve des détecteurs : ce n'est PAS un échec. Le vrai critère est
            # la présence d'un JSON exploitable.
            success = out_json.exists()
            error = None if success else (proc.stderr or proc.stdout or "échec")[-500:]
        except subprocess.TimeoutExpired:
            elapsed = time.perf_counter() - start
            success = False
            error = f"timeout > {TIMEOUT_S}s"

        n_det = {c: None for c in CLASS_CHECKS}
        n_total = None
        if success:
            try:
                data = json.loads(out_json.read_text(encoding="utf-8"))
                if not data.get("success", False):
                    success = False
                    error = f"slither : {data.get('error')}"
                    detectors = []
                else:
                    detectors = data.get("results", {}).get("detectors", []) or []
                n_total = len(detectors)
                n_det = {c: 0 for c in CLASS_CHECKS}
                for det in detectors:
                    check = det.get("check", "")
                    for cls, mapping in CLASS_CHECKS.items():
                        if check in mapping:
                            n_det[cls] += 1
            except Exception as exc:  # noqa: BLE001
                success = False
                error = f"json illisible : {exc}"

        rows.append(
            {
                "id": r["id"],
                "address": r["address"],
                "primary_class": r["primary_class"],
                "pragma": pragma,
                "solc_version": "0.8.19",
                "success": success,
                "time_s": round(elapsed, 3),
                "n_detectors_ours": n_total,
                "reentrance_ours": n_det["reentrance"],
                "arithm_ours": n_det["arithm"],
                "unchecked_ours": n_det["unchecked"],
                "access_control_ours": n_det["access_control"],
                "error": error,
            }
        )
        print(
            f"[{i + 1}/{len(sample)}] {r['id'][:10]}… "
            f"{'OK' if success else 'FAIL'} {elapsed:.2f}s"
        )

    bench = pd.DataFrame(rows)
    BENCH.parent.mkdir(parents=True, exist_ok=True)
    bench.to_csv(BENCH, index=False)

    measured = bench[bench["success"] == True].copy()  # noqa: E712

    # Mise à jour des temps dans static_features.csv
    if static is not None and not measured.empty:
        time_map = measured.set_index("id")["time_s"]
        static["temps_slither_s"] = static["id"].map(time_map).where(
            static["temps_slither_s"].isna(), static["temps_slither_s"]
        )
        # Écrase les NaN par les temps mesurés
        static["temps_slither_s"] = static.apply(
            lambda row: time_map.get(row["id"], row["temps_slither_s"]), axis=1
        )
        static.to_csv(STATIC_FEATURES, index=False)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    if not measured.empty:
        FIG_TIME.parent.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        measured.boxplot(column="time_s", by="primary_class", ax=ax, grid=False)
        ax.set_title("Temps d'analyse Slither par classe (solc 0.8.19)")
        ax.set_ylabel("Temps (s)")
        ax.set_xlabel("Classe primaire")
        plt.suptitle("")
        fig.tight_layout()
        fig.savefig(FIG_TIME, dpi=150)
        plt.close(fig)

        # Accord avec les features HF : présence de la classe (0/1)
        merged = measured.merge(
            static[["id", "n_reentrance", "n_arithm", "n_unchecked", "n_access_control"]],
            on="id",
            how="left",
        )
        agree_rows = []
        for cls, col_hf, col_ours in [
            ("reentrance", "n_reentrance", "reentrance_ours"),
            ("arithm", "n_arithm", "arithm_ours"),
            ("unchecked", "n_unchecked", "unchecked_ours"),
            ("access_control", "n_access_control", "access_control_ours"),
        ]:
            hf = (merged[col_hf].fillna(0) > 0).astype(int)
            ours = (merged[col_ours].fillna(0) > 0).astype(int)
            agree_rows.append(
                {
                    "classe": cls,
                    "n": len(merged),
                    "accord": int((hf == ours).sum()),
                    "accord_pct": float((hf == ours).mean() * 100),
                }
            )
        agree = pd.DataFrame(agree_rows)
        agree.to_csv(ROOT / "static" / "slither_agreement.csv", index=False)

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(agree["classe"], agree["accord_pct"], color="#2E5A88")
        ax.set_ylim(0, 100)
        ax.set_ylabel("Accord (%)")
        ax.set_title("Accord Slither (notre exécution) vs labels du dataset HF")
        for i, v in enumerate(agree["accord_pct"]):
            ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        fig.tight_layout()
        fig.savefig(FIG_AGREE, dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # Résumé
    # ------------------------------------------------------------------
    print("\n=== Benchmark Slither ===")
    print(f"Échantillon total      : {len(bench)}")
    print(f"Mesurés (succès)        : {len(measured)}")
    print(f"Non mesurés / échecs    : {len(bench) - len(measured)}")
    if not measured.empty:
        print(
            "Temps (s) : "
            f"moyenne={measured['time_s'].mean():.2f}, "
            f"médiane={measured['time_s'].median():.2f}, "
            f"écart-type={measured['time_s'].std():.2f}, "
            f"max={measured['time_s'].max():.2f}"
        )
        print("\nPar classe :")
        print(measured.groupby("primary_class")["time_s"].agg(["count", "mean", "std", "median"]))
    print(f"\nCSV : {BENCH.relative_to(ROOT)}")
    print(f"JSON : {JSON_DIR.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
