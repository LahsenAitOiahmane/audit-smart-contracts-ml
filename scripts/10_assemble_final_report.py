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

**Projet universitaire** — effectif et noms à compléter par l'équipe ; A et B désignent des blocs de travail
**Dataset** : v2, 11 497 contrats uniques, seed 42
**Mise à jour** : 23 décembre 2026
**Dépôt** : https://github.com/LahsenAitOiahmane/audit-smart-contracts-ml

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

## Portée du titre et lecture des résultats

« Audit intelligent des Smart Contracts par Machine Learning et analyse statique »
désigne ici une **aide à l'audit** : des modèles apprennent des signaux dans les
opcodes ou le code source, tandis que Slither produit des alertes statiques.
La démo rassemble ces signaux pour orienter une revue humaine. Elle ne certifie
ni l'absence de vulnérabilité ni l'exploitabilité d'une alerte.

Dans ce rapport, « interne » et « externe » qualifient **la provenance de
l'évaluation**, et non la visibilité `internal` d'une fonction Solidity. Le
test interne utilise des contrats distincts du train, mais issus du même
corpus Hugging Face dont les labels proviennent largement de Slither. Le test
externe utilise CGT, une autre collection avec ses propres annotations de
réentrance. Les contrats d'un test interne sont donc nouveaux pour le modèle,
sans que leur population et leur méthode de labellisation soient nouvelles.

Le F1 interne historique de **0,752** pour le Bi-LSTM et **0,906** pour XGBoost
mesure surtout la reproduction des labels du corpus principal. Après contrôle
approximatif des familles proches, une validation interne à trois seeds donne
un F1 moyen de **0,808** au Bi-LSTM ; sur **1 162** contrats externes CGT, les
trois F1 sont **0,076 à 0,113**, et celui de XGBoost **0,136**. Les tests
historiques et la validation à trois seeds ont des partitions différentes :
leurs chiffres ne doivent pas être soustraits comme une mesure causale unique.
Les prédictions, seuils et exclusions du test externe sont dans
`experiments/validation_v4/external/`.

La cause principale probable est un **décalage de tâche et de population**.
Les alertes Slither regroupées pour `reentrance` ne sont pas équivalentes par
définition aux annotations SWC-107 de CGT. La proportion positive passe de
**36,4 %** dans le train interne groupé à **8,0 %** dans CGT ; les longueurs
et motifs d'appels changent aussi. La baisse de prévalence réduit la précision
à seuil inchangé, mais n'explique pas à elle seule le mauvais classement des
scores : l'AUC externe du Bi-LSTM est entre **0,415 et 0,459**. Son entrée de
**256 opcodes** peut manquer des relations utiles. Cette limitation n'est pas
la cause unique : l'essai TF-IDF sur le code complet obtient aussi un F1 CGT
de **0,114** (`experiments/external_shift_v5/`). Une ancienne partition avait
également **576 familles heuristiques** présentes dans plusieurs rôles ; la
validation par groupes corrige ce point sans résoudre le transfert externe.
Ces observations ne permettent pas d'attribuer une part chiffrée de l'échec à
chaque facteur.

## Améliorations proposées pour la généralisation externe

1. **Fixer la cible.** Définir une réentrance opérationnelle et préciser si
   les cas bénins, en lecture seule, ou limités à un contrat parmi plusieurs
   comptent comme positifs. Vérifier des labels positifs **et** négatifs par
   revue humaine ; conserver l'identité du contrat et de la fonction concernés.
2. **Construire des données représentatives.** Réunir plusieurs provenances,
   versions de Solidity et familles de scénarios. Contrôler les doublons et
   répartir les familles proches entre train, calibration et test. Ajouter
   simplement plus de labels issus du même outil ne corrigerait pas le décalage
   de définition observé.
3. **Comparer des représentations adaptées.** Tester le code d'exécution entier
   et des caractéristiques de flux d'appels et d'écritures d'état qui couvrent
   les relations entre fonctions. Les essais lexicaux et les graphes locaux
   déjà réalisés restent exploratoires ; aucune nouvelle architecture ne doit
   être présentée comme une amélioration avant validation indépendante.
4. **Calibrer puis confirmer.** Choisir le seuil sur une calibration provenant
   de la population visée, rapporter précision, rappel, F1, AUC et erreurs par
   provenance, puis évaluer une dernière cohorte tenue à l'écart de tous les
   choix de données, caractéristiques et seuils. Le corpus CGT déjà consulté
   reste un diagnostic, pas ce dernier test aveugle.

Ces travaux prolongeraient le prototype ; ils ne sont pas des résultats déjà
obtenus. Le livrable actuel est un projet académique reproductible avec une
limite de généralisation explicitement mesurée.
L'importance du contrôle des répétitions entre train et test est également
documentée dans [Nguyen et al., 2026](https://www.sciencedirect.com/science/article/pii/S2405959526000238),
sur d'autres corpus de vulnérabilités de smart contracts.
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
    manual_transfer = ROOT / "docs" / "salzano_amelioration_2026-12-17.md"
    if manual_transfer.exists():
        merged += "\n\n---\n\n" + manual_transfer.read_text(encoding="utf-8-sig")
    platform_section = ROOT / "docs" / "rapport_partie_III.md"
    if platform_section.exists():
        merged += "\n\n---\n\n" + platform_section.read_text(encoding="utf-8-sig").strip() + "\n"
    OUT_PATH.write_text(merged, encoding="utf-8", newline="\n")
    print(f"Rapport assemblé : {OUT_PATH.relative_to(ROOT)} ({len(merged)} caractères)")


if __name__ == "__main__":
    main()
