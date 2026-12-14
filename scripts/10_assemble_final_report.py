"""
10_assemble_final_report.py — Assemble le rapport final (Personne A + Personne B).

Lit `docs/A_donnees_statique_baselines/rapport_final_A.md` et
`docs/B_deeplearning_hybride_demo/rapport_section.md`, retire leurs titres H1,
et produit `docs/rapport_final_complet.md` avec page de garde et conclusion.

Usage :
  .venv\\Scripts\\python.exe scripts\\10_assemble_final_report.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A_PATH = ROOT / "docs" / "A_donnees_statique_baselines" / "rapport_final_A.md"
B_PATH = ROOT / "docs" / "B_deeplearning_hybride_demo" / "rapport_section.md"
OUT_PATH = ROOT / "docs" / "rapport_final_complet.md"

HEAD = """# Rapport final — Audit intelligent des smart contracts par ML et analyse statique

**Projet universitaire** — équipe de 2 personnes
**Dataset** : v2, 11 497 contrats uniques, seed 42
**Date** : 12 décembre 2026
**Dépôt** : https://github.com/MAITO465/audit-smart-contracts-ml

> Ce document assemble les deux parties du projet. Chaque chiffre provient d'un fichier versionné
> (`baselines/`, `predictions/`, `data/`, `static/`). Les tableaux restent à rapprocher de ces fichiers lors de chaque révision.
> Les limites méthodologiques (labels circulaires Slither, troncature des séquences, fuite de
> `n_reentrance`) sont explicitées dans les deux parties et rappelées en conclusion.

---

# Partie I — Données, analyse statique et baselines (Personne A)

"""

MID = """

---

# Partie II — Deep learning, fusion hybride et démo (Personne B)

"""

TAIL = """

---

# Conclusion générale

Le projet livre un prototype de chaîne d'analyse : dataset dédoublonné de 11 497 contrats,
splits sans chevauchement, features Slither, baselines classiques, Bi-LSTM, fusion hybride et démo.

Trois résultats doivent être retenus, y compris les résultats négatifs :

1. Les baselines classiques sur n-grammes restent les meilleures sur ce dataset :
   XGBoost atteint F1 = 0,906 (`reentrance`) et 0,937 (`vulnerable`).
2. Le Bi-LSTM compact atteint F1 = 0,752 sur `reentrance`, en dessous de XGBoost. Les facteurs possibles, non isolés expérimentalement, incluent
   l'échantillonnage uniforme à 256 opcodes alors que 98 % des contrats sont plus longs, ainsi
   qu'un budget d'entraînement CPU réduit (3 epochs, 1 couche).
3. La fusion « complète » atteint F1 = 1,000 **par fuite de label** : `n_reentrance` est exactement
   `label_reentrance`. L'ablation honnête (sans `n_reentrance` ni `n_detecteurs_total`) donne
   Bi-LSTM 0,752 → hybride 0,839, gain observé sur ces labels mais structurellement favorisé par la source commune
   des features et des labels (Slither).

La limite principale du projet reste la **circularité des labels** : ils sont produits par Slither,
comme les features statiques. Aucun chiffre de ce rapport ne mesure une capacité à retrouver une
vérité indépendante. Les prolongements utiles sont documentés dans
`docs/B_deeplearning_hybride_demo/passation.md` : GPU, séquences plus longues, Op2Vec pré-entraîné,
plusieurs seeds et, surtout, une validation sur des labels indépendants.
"""


def body_without_h1(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if lines and lines[0].startswith("# "):
        lines = lines[2:]  # titre + sous-titre
    return "\n".join(lines).strip()


def main() -> None:
    merged = HEAD + body_without_h1(A_PATH) + MID + body_without_h1(B_PATH) + TAIL
    review = ROOT / "docs" / "revue_et_plan_2026-12-13.md"
    if review.exists():
        merged += "\n\n---\n\n" + review.read_text(encoding="utf-8-sig")
    research = ROOT / "docs" / "recherche_2026-12-13.md"
    if research.exists():
        merged += "\n\n---\n\n" + research.read_text(encoding="utf-8-sig")
    validation = ROOT / "docs" / "validation_finale_2026-12-14.md"
    if validation.exists():
        merged += "\n\n---\n\n" + validation.read_text(encoding="utf-8-sig")
    OUT_PATH.write_text(merged, encoding="utf-8", newline="\n")
    print(f"Rapport assemblé : {OUT_PATH.relative_to(ROOT)} ({len(merged)} caractères)")


if __name__ == "__main__":
    main()
