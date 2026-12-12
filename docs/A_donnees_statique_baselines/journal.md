# Journal — Personne A (Données, analyse statique, baselines)

## 2026-12-06 — Cadrage du projet et mise en place du dépôt

- **Objectif** : lire le document de répartition à 2 personnes, comprendre le périmètre de la
  Personne A et préparer un dépôt reproductible avant de commencer les données.
- **Méthode / outils** : lecture du PDF `Repartition_2_Personnes_Audit_Smart_Contracts.pdf` et de
  `prompt A.txt` ; création de l'arborescence `data/`, `static/`, `baselines/`, `predictions/`,
  `docs/A_donnees_statique_baselines/`, `scripts/` ; rédaction du `README.md`, de
  `requirements.txt` et de la trame de rapport.
- **Commandes ou code clé** : création de l'arborescence et des fichiers de configuration
  (aucune donnée téléchargée à ce stade).
- **Résultat (chiffres, fichiers produits)** : structure du dépôt et documentation initiale.
  Aucun résultat expérimental — rien n'a encore été exécuté.
- **Problèmes rencontrés** :
  - Aucun interpréteur Python n'est installé sur la machine (`python`, `pip`, `conda` absents du
    PATH) : l'étape 1 du plan est donc l'installation de l'environnement.
  - Slither dépend de `solc` ; sous Windows natif l'installation est fragile. Il faudra choisir
    entre WSL2 et Docker (question posée à l'utilisateur).
  - Aucune clé API Etherscan fournie pour l'instant : le téléchargement des bytecodes est bloqué.
- **Décision prise et pourquoi** :
  - Adopter les formats d'échange de la section 6 du PDF sans modification (ids = hash du bytecode,
    un contrat dans un seul split, rééquilibrage uniquement sur le train) pour éviter les problèmes
    d'intégration avec la Personne B.
  - Retenir une seed unique (42) pour tous les splits et modèles, à confirmer.
  - Classes cibles proposées : `reentrance`, `arithm`, `timestamp`, `unchecked` ; la liste définitive
    dépendra des labels réellement disponibles dans les données.
  - Ne rien suréchantillonner avant le split.
- **Message pour l'autre personne** : le dépôt est initialisé, les formats d'échange sont figés dans
  le `README.md`. Aucun split n'est encore disponible ; en attendant, travailler sur `final.csv` du
  dépôt Demir. La première version des splits est prévue à la fin de la semaine 1.
- **Prochaine étape** : installer Python (Miniconda ou venv) puis inspecter `final.csv`.

## 2026-12-06 — Inspection de final.csv et splits v1 (livraison à B)

- **Objectif** : inspecter `final.csv` du dépôt Demir, vérifier la qualité des données et produire
  une première version des splits pour débloquer la Personne B.
- **Méthode / outils** : Python 3.12 + pandas 2.2.3 (environnement `.venv`), scripts
  `scripts/01_inspect_final.py` et `scripts/02_make_splits_v1.py` ; split stratifié par contrat
  unique (hash SHA-256), seed 42, 70/10/20 ; exclusion des labels contradictoires.
- **Commandes ou code clé** :
  - `.venv\Scripts\python.exe scripts\01_inspect_final.py`
  - `.venv\Scripts\python.exe scripts\02_make_splits_v1.py`
- **Résultat (chiffres, fichiers produits)** :
  - `final.csv` : 1 251 lignes brutes, 3 séquences vides retirées, **1 248 lignes exploitables**
    pour seulement **122 contrats uniques** (1 126 doublons par hash).
  - Classes en lignes : `clean` = 1 134, `reentrancy` = 114 ; en contrats uniques :
    `clean` = 8, `reentrancy` = 114.
  - 1 contrat au label contradictoire (même code étiqueté clean et reentrancy) → exclu.
  - Baseline majoritaire en lignes : **0,909** d'accuracy.
  - Longueur des séquences : médiane 1 625 tokens, moyenne 2 901, max 18 229.
  - Splits v1 : train 84 (6 clean / 78 reentrancy), val 12 (1 / 11), test 25 (1 / 24),
    chevauchement nul.
  - Fichiers : `data/splits/{train,val,test}.csv`, `data/splits/split_metadata.json`,
    `data/processed/opcodes/<id>.txt` (121 fichiers), `data/processed/final_inspection.json`.
  - Figures : `fig01_final_distribution.png`, `fig02_split_distribution.png`.
- **Problèmes rencontrés** :
  - `final.csv` est massivement dupliqué et la classe `clean` ne contient que 8 contrats uniques
    répétés ~126 fois : risque de fuite majeur si on split par ligne.
  - 1 contrat a des labels contradictoires.
  - Smart App Control de Windows bloque certains binaires (pandas 3.x, pyarrow `_fs`) :
    pandas épinglé à 2.2.3, pyarrow à 26.0.1.
  - Slither n'est pas encore installé (WSL2/Docker à trancher) ; pas de clé Etherscan.
- **Décision prise et pourquoi** :
  - Split **par contrat unique**, jamais par ligne, pour éliminer la fuite.
  - Exclusion du contrat ambigu plutôt que de deviner son label.
  - Publication immédiate de splits v1 (avec limites documentées) pour que B puisse brancher son
    pipeline ; splits v2 après élargissement du dataset.
  - Aucun rééquilibrage avant le split ; rééquilibrage éventuel uniquement sur le train.
- **Message pour l'autre personne** : splits v1 disponibles dans `data/splits/`, format décrit dans
  `docs/A_donnees_statique_baselines/message_pour_B.md`. Attention : `final.csv` ne contient que
  8 contrats clean uniques, les métriques v1 ne sont pas conclusives ; utiliser ces splits pour
  tester le pipeline, pas pour conclure.
- **Prochaine étape** : élargir le dataset (ScrawlD + Slither audited contracts), produire les
  splits v2, puis lancer les baselines.

### Message de commit proposé

```
data: inspecte final.csv et livre les splits v1 sans fuite (seed 42)

- scripts 01/02 : inspection + split par contrat unique (hash SHA-256)
- splits v1 : 84/12/25 contrats, chevauchement nul
- alerte documentée : 1248 lignes pour 122 contrats, 8 clean uniques
- docs : journal, plan, trame de rapport, message de passation pour B
```

### Résumé 3 lignes pour la Personne B

1. Les splits v1 sans fuite sont prêts : `data/splits/{train,val,test}.csv` + `data/processed/opcodes/`.
2. Format : `id, label_binaire, label_reentrance, n_tokens, opcodes_path` (chemins relatifs au dépôt).
3. `final.csv` est biaisé (8 clean uniques, 1126 doublons) : utilise ces splits pour brancher le pipeline, pas pour conclure ; splits v2 à venir.

## 2026-12-06 — Dataset v2, analyse statique et baselines

- **Objectif** : remplacer `final.csv` (biaisé) par un dataset élargi et dédoublonné, produire les
  features statiques et les baselines classiques pour la Personne A.
- **Méthode / outils** : dataset Hugging Face `mwritescode/slither-audited-smart-contracts`
  (`contracts0.parquet`, `contracts8.parquet`), conversion bytecode → opcodes avec `pyevmasm`,
  dédoublonnage par hash (bytecode puis séquence d'opcodes), split 70/10/20 stratifié par classe
  primaire (seed 42, par contrat unique). Slither 0.11.6 + solc 0.8.19 pour le benchmark.
  Baselines : n-grammes d'opcodes (1–2, 6 000 features, `min_df=3`), vectorisation ajustée sur le
  train, Random Forest / XGBoost / SVM linéaire calibré, seuil choisi sur la validation.
- **Commandes ou code clé** :
  - `.venv\Scripts\python.exe scripts\03_build_dataset_slither.py`
  - `.venv\Scripts\python.exe scripts\04_slither_benchmark.py`
  - `.venv\Scripts\python.exe scripts\05_baselines.py`
  - `.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions\xgboost_reentrance_test.csv`
  - `.venv\Scripts\python.exe scripts\07_dataset_stats.py`
- **Résultat (chiffres, fichiers produits)** :
  - Dataset v2 : 15 608 lignes lues, 64 opcodes invalides, 3 479 contrats exclus (détecteurs hors
    cibles), 369 doublons de bytecode, 199 doublons d'opcodes → **11 497 contrats uniques**.
  - Répartition : clean 4 429 ; vulnerable 7 068 ; reentrance 4 404 ; arithm 2 534 ;
    unchecked 1 945 ; access_control 2 471 (multi-label).
  - Splits : train 8 047 / val 1 150 / test 2 300, chevauchement nul.
  - Séquences : médiane 3 651 tokens, moyenne 4 421, p95 10 379, max 18 673 ; vocabulaire 142 opcodes.
  - Slither : 59/250 contrats mesurés (187 bloqués par l'absence de solc 0.4–0.7), temps moyen
    0,67 s, médiane 0,58 s, écart-type 0,30 s, max 1,91 s.
  - Accord Slither frais vs labels HF : reentrance 88,1 %, arithm 100 %, unchecked 100 %,
    access_control 76,3 % → confirme la circularité des labels.
  - Baselines test : XGBoost F1 0,937 (vulnerable) et 0,906 (reentrance) ; Random Forest 0,934 /
    0,901 ; SVM 0,925 / 0,885 ; baseline naïve 0,761 / 0,000.
  - Fichiers : `data/processed/dataset_v2.csv`, `data/processed/opcodes_v2/`,
    `data/splits/{train,val,test}.csv`, `data/splits/split_metadata_v2.json`,
    `static/static_features.csv`, `static/time_benchmark.csv`, `static/slither_agreement.csv`,
    `baselines/metrics.csv`, `baselines/summary.json`, `predictions/*.csv`,
    `docs/.../figures/fig03..fig10`.
- **Problèmes rencontrés** :
  - Slither renvoie un code de sortie non nul dès qu'il trouve des détecteurs : le critère de succès
    a été corrigé en « JSON présent et valide ».
  - Smart App Control bloque les binaires `solc` 0.4–0.7 : 187 contrats non mesurés.
  - `polars` et `pyarrow >= 14` cassent sur cette machine ; lecture des parquet via DuckDB.
- **Décision prise et pourquoi** :
  - Remplacer `final.csv` par le dataset HF Slither pour obtenir des contrats clean et vulnérables
    réels en quantité suffisante.
  - Exclure les contrats dont les seuls détecteurs sont hors classes cibles (label binaire ambigu).
  - Conserver les splits v1 dans `data/splits_v1/` pour la traçabilité, sans les utiliser.
  - Publier les prédictions et les métriques brutes, sans arrondir les résultats dans le rapport.
- **Message pour l'autre personne** : les splits v2 (11 497 contrats) et `static/static_features.csv`
  sont disponibles ; utiliser v2 pour les résultats finaux, v1 uniquement pour l'historique.
- **Prochaine étape** : rédiger les chapitres Données / Analyse statique / Baselines à partir de
  `rapport_section.md`, puis attendre les prédictions de B pour l'évaluation et la fusion hybride.

## 2026-12-10 — Compléments baselines (n-grammes, CV, multi-label) et baseline final.csv

- **Objectif** : couvrir explicitement les points du bloc Baselines de la mission (n-grammes 1 à 3,
  validation croisée sur le train, one-vs-rest multi-label, prédictions `rf/xgb/svm_test.csv`) et
  documenter la baseline historique demandée sur `final.csv`.
- **Méthode / outils** : `scripts/08_baselines_extended.py` (CountVectorizer ajusté sur le train,
  XGBoost pour les n-grammes, 3 folds stratifiés, one-vs-rest sur 4 classes) et
  `scripts/09_baseline_final_csv.py` (splits v1, cible réentrance).
- **Résultat (chiffres)** :
  - n-grammes XGBoost / reentrance (test) : F1 0,898 (1-1) → 0,906 (1-2) → 0,909 (1-3).
  - validation croisée train / reentrance : RF 0,883 ± 0,005 ; XGBoost 0,891 ± 0,003 ;
    SVM 0,830 ± 0,006.
  - multi-label F1 test : XGBoost reentrance 0,906, arithm 0,769, unchecked 0,773,
    access_control 0,808 ; RF 0,901 / 0,755 / 0,754 / 0,801 ; SVM 0,861 / 0,713 / 0,720 / 0,700.
  - baseline v1 (`final.csv`) : F1 1,000 (RF, XGBoost), 0,980 (SVM) sur 25 contrats dont
    24 positifs → résultat non interprétable, documenté comme biais.
- **Fichiers produits** : `baselines/ngram_metrics.csv`, `baselines/cv_metrics.csv`,
  `baselines/multilabel_metrics.csv`, `baselines/extended_summary.json`,
  `baselines/final_csv_baseline_metrics.csv`, `baselines/final_csv_baseline_summary.json`,
  `predictions/*_multilabel_test.csv`, `predictions/{rf,xgb,svm}_test.csv`,
  `figures/fig12..fig15`, `rapport_final_A.md`, `slides_A.md`.
- **Problèmes rencontrés** : les SVM calibrés en one-vs-rest sont lents ; `max_iter=20000` a été
  nécessaire pour converger, d'où ~26 min pour le script 08. Les alias `rf/xgb/svm_test.csv` avaient
  été copiés avant une ré-exécution de `05_baselines.py` ; ils ont été régénérés et vérifiés
  identiques aux fichiers sources.
- **Décision prise et pourquoi** : conserver les résultats v2 comme référence ; la baseline v1 ne
  sert qu'à illustrer le biais de `final.csv`. Aucun rééquilibrage de données, uniquement des poids
  de classe calculés sur le train.
- **Message pour l'autre personne** : les compléments sont dans `baselines/` ; les alias
  `predictions/{rf,xgb,svm}_test.csv` sont désormais strictement identiques aux prédictions
  `*_reentrance_test.csv`.
- **Prochaine étape** : attendre les prédictions de B, lancer `06_evaluate_predictions.py`, puis
  fusion hybride et démo.

### Message de commit proposé

```
data: dataset v2 Slither, analyse statique et baselines classiques

- scripts 03-09 : dataset v2 (11 497 contrats), benchmark Slither, RF/XGB/SVM, évaluation
- splits v2 8047/1150/2300, chevauchement nul, seed 42
- static_features.csv + accord Slither/labels (circularité documentée)
- baselines : XGBoost F1 0,937 (vulnerable) / 0,906 (reentrance)
- compléments : n-grammes 1-3, validation croisée, multi-label one-vs-rest, baseline final.csv
- rapport_final_A.md + slides_A.md + archive handoff v2
```

### Résumé 3 lignes pour la Personne B

1. Les splits v2 sont prêts : `data/splits/{train,val,test}.csv` (11 497 contrats, 8 047/1 150/2 300) + `data/processed/opcodes_v2/`.
2. `static/static_features.csv` couvre tous les contrats (temps Slither renseigné pour 59) ; les baselines RF/XGB/SVM, n-grammes, CV et multi-label sont dans `baselines/` et `predictions/`.
3. Utilise v2 pour les résultats finaux ; `final.csv`/v1 ne servent qu'à la reproduction historique (F1 1,0 non interprétable) ; attention aux labels circulaires Slither.

## Modèle pour les prochaines sessions

```md
## AAAA-MM-JJ — Titre de la session
- Objectif :
- Méthode / outils :
- Commandes ou code clé :
- Résultat (chiffres, fichiers produits) :
- Problèmes rencontrés :
- Décision prise et pourquoi :
- Message pour l'autre personne :
- Prochaine étape :
```
