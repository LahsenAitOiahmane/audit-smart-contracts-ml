# Plan de travail — Personne A

Plan aligné sur le document de répartition (6 semaines). Les durées sont des estimations ; elles
seront ajustées avec la deadline réelle.

## État au 2026-12-06

- Étapes 0 à 6 : **faites** (environnement, inspection, splits v1 puis v2, collecte élargie,
  analyse statique Slither, baselines RF/XGBoost/SVM).
- Étape 7 (rapport) : trame remplie dans `rapport_section.md`, à relire et compléter avec les
  résultats de la Personne B pour la fusion hybride.
- Écarts par rapport au plan initial :
  - pas d'Etherscan (clé absente) : dataset élargi pris sur Hugging Face
    (`mwritescode/slither-audited-smart-contracts`), bytecodes déjà fournis ;
  - Slither exécuté sous Windows natif (pas WSL2/Docker), avec solc 0.8.19 uniquement ;
  - 187 contrats de l'échantillon non mesurés (solc 0.4–0.7 bloqué par Smart App Control).

## Étape 0 — Environnement (0,5 jour)

- Installer Python 3.10+ (Miniconda recommandé) et créer `.venv`.
- `pip install -r requirements.txt`.
- Vérifier `pandas`, `scikit-learn`, `xgboost`.
- Choisir la stratégie Slither : **WSL2** (recommandé) ou Docker.
- **Critère de sortie** : `python -c "import pandas, sklearn, xgboost"` passe sans erreur.

## Étape 1 — Inspection de `final.csv` (0,5–1 jour)

- Cloner / télécharger le dépôt Demir, charger `final.csv`.
- Documenter colonnes, nombre de lignes, classes, longueurs, doublons exacts.
- **Livrable** : `data/raw/final.csv` + statistiques dans le journal.
- **Critère de sortie** : fiche d'inspection (colonnes, taille, répartition) versionnée.

## Étape 2 — Première version des splits depuis `final.csv` (1 jour)

- Hash du bytecode, dédoublonnage, split stratifié 70/10/20 (seed 42).
- **Livrable** : `data/splits/{train,val,test}.csv` (v1).
- **Critère de sortie** : aucun id dans deux splits ; répartition des classes documentée.
- Cette version débloque la Personne B dès la fin de la semaine 1.

## Étape 3 — Collecte élargie (2–3 jours)

- Télécharger ScrawlD et un échantillon Slither audited contracts.
- Récupérer les bytecodes via Etherscan (clé API, gestion des quotas et erreurs).
- Convertir en opcodes, supprimer les vides, dédoublonner par hash.
- **Livrable** : `data/processed/contracts.parquet` + scripts de collecte.
- **Critère de sortie** : dataset consolidé, aucun doublon, source des labels tracée.

## Étape 4 — Splits propres définitifs (1–2 jours)

- Labels communs Slither pour sains et vulnérables.
- Split stratifié par contrat unique, seed fixe.
- Rééquilibrage **uniquement** sur le train.
- Statistiques + fiche dataset.
- **Livrable** : `data/splits/*.csv` (v2 finale), `docs/.../fiche_dataset.md`.
- **Critère de sortie** : anti-fuite vérifiée, splits figés et communiqués à B.

## Étape 5 — Analyse statique Slither (3–4 jours)

- Installer Slither + `solc-select` (WSL2/Docker).
- Exécuter sur un échantillon, conserver les JSON.
- Table détecteurs → classes ; mesure du temps par contrat.
- **Livrables** : `static/static_features.csv`, `static/time_benchmark.csv`, guide d'installation.
- **Critère de sortie** : une ligne par contrat, mêmes ids que les splits ; temps mesurés.

## Étape 6 — Baselines (4–5 jours, en parallèle des étapes 3–5)

- Features n-grammes (n = 1–3), TF-IDF, comptages.
- Random Forest, XGBoost, SVM (binaire puis one-vs-rest), validation croisée sur le train.
- Importance des features.
- **Livrables** : `baselines/`, `predictions/{rf,xgb,svm}_test.csv`, figures.
- **Critère de sortie** : mêmes ids et même ordre que `test.csv`, métriques sur le test.

## Étape 7 — Rapport et soutenance (semaines 5–6)

- Rédiger les chapitres Données, Analyse statique, Baselines.
- Assembler le rapport final, la bibliographie et les diapositives.
- **Critère de sortie** : chaque chiffre relié à un fichier de résultats versionné.

## Dépendances et points de synchronisation

- B dépend des splits (fin semaine 1) et des features statiques (fin semaine 3).
- Point hebdomadaire de 15 minutes : fichiers, blocages, décisions.
- Un commit par jour de travail minimum.
