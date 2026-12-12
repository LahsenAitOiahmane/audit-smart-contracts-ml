# Personne A — Données, analyse statique et baselines

> Chaque chiffre de cette section provient d'un fichier de résultats versionné (chemins indiqués).
> Aucun résultat n'est estimé ni inventé. Les limites sont explicitées dans chaque sous-section.

## 1. Données

### Objectif

Construire un dataset propre, dédoublonné, avec une source de labels commune (Slither) pour les
contrats sains et vulnérables, et des splits train/validation/test sans fuite de données.

### Méthodologie (données, outils, paramètres, seeds)

Deux jeux de données ont été examinés.

**a) `final.csv` (dépôt Demir, article de base).** Inspection complète avec
`scripts/01_inspect_final.py` :

- 1 251 lignes brutes, 3 séquences vides retirées → 1 248 lignes exploitables ;
- seulement **122 contrats uniques** (1 126 doublons par hash) ;
- classes en lignes : `clean` = 1 134, `reentrancy` = 114 ;
- classes en contrats uniques : `clean` = **8**, `reentrancy` = 114 ;
- 1 contrat porte des labels contradictoires (même code étiqueté clean et reentrancy) → exclu ;
- baseline naïve « tout prédire clean » : **0,909** d'accuracy en lignes ;
- longueur des séquences : médiane 1 625 tokens, moyenne 2 901, max 18 229.

Ce jeu ne permet donc ni un test fiable ni une comparaison honnête : la classe `clean` ne contient
que 8 contrats, répétés environ 126 fois. Un split aléatoire par ligne placerait le même contrat
dans train et test (fuite massive). Une première version de splits (v1, 84/12/25 contrats) a été
produite par contrat unique pour débloquer la Personne B ; elle est conservée dans
`data/splits_v1/` à titre historique et n'est plus utilisée pour les résultats.

**b) Dataset v2 (courant).** Source : Hugging Face
`mwritescode/slither-audited-smart-contracts` (`contracts0.parquet`, `contracts8.parquet`),
labels générés par Slither. Chaîne de traitement (`scripts/03_build_dataset_slither.py`) :

1. conversion bytecode → opcodes avec `pyevmasm` (noms d'opcodes, sans immédiats PUSH) ;
2. suppression des séquences vides ou invalides ;
3. dédoublonnage par hash SHA-256 du bytecode puis par hash de la séquence d'opcodes ;
4. mapping des détecteurs Slither vers quatre classes cibles :

| Classe | Détecteurs Slither |
|---|---|
| `reentrance` | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-unlimited-gas` |
| `arithm` | `divide-before-multiply` |
| `unchecked` | `unchecked-transfer`, `unchecked-lowlevel`, `unchecked-send` |
| `access_control` | `tx-origin`, `arbitrary-send`, `suicidal`, `controlled-delegatecall`, `controlled-array-length`, `unprotected-upgrade` |

5. exclusion des contrats dont **tous** les détecteurs sont hors classes cibles (label binaire
   ambigu) ;
6. split 70/10/20 stratifié par classe primaire, **par contrat unique**, seed **42**.

Aucun rééquilibrage n'a été appliqué avant le split.

### Résultats

Construction (`data/splits/split_metadata_v2.json`) :

| Étape | Nombre |
|---|---:|
| Lignes lues | 15 608 |
| Séquences d'opcodes vides/invalides | 64 |
| Exclus (détecteurs hors cibles) | 3 479 |
| Doublons de bytecode | 369 |
| Doublons de séquence d'opcodes | 199 |
| **Contrats uniques retenus** | **11 497** |

Répartition multi-label (`data/processed/dataset_v2_stats.json`) :

| Classe | Total | Train | Val | Test |
|---|---:|---:|---:|---:|
| clean (`label_binaire = 0`) | 4 429 | 3 100 | 443 | 886 |
| vulnerable (`label_binaire = 1`) | 7 068 | 4 947 | 707 | 1 414 |
| `reentrance` | 4 404 | 3 082 | 441 | 881 |
| `arithm` | 2 534 | 1 791 | 244 | 499 |
| `unchecked` | 1 945 | 1 357 | 191 | 397 |
| `access_control` | 2 471 | 1 717 | 247 | 507 |
| **Total contrats** | **11 497** | **8 047** | **1 150** | **2 300** |

- Un contrat peut cumuler plusieurs classes : 4 429 sans classe cible, 3 873 avec 1 classe,
  2 207 avec 2, 885 avec 3, 103 avec 4 ; moyenne 0,99 classe par contrat.
- Chevauchement train/val/test : **0** (assertions dans le script).
- Longueur des séquences : médiane 3 651 tokens, moyenne 4 421, écart-type 3 115, p95 10 379,
  max 18 673, min 12.
- Vocabulaire : **142 opcodes distincts**.
- Figures : `fig01_final_distribution.png`, `fig02_split_distribution.png`,
  `fig03_dataset_v2.png`, `fig10_sequence_lengths.png`.

### Analyse critique

Le dataset v2 corrige les deux défauts majeurs de `final.csv` : le nombre de contrats uniques
(11 497 contre 122) et l'absence de fuite (split par contrat, pas par ligne). La classe `clean`
devient exploitable (4 429 contrats) et les quatre classes cibles sont suffisamment représentées
pour un apprentissage multi-label.

En revanche, **les labels sont produits par Slither**, c'est-à-dire par le même outil que celui
utilisé pour les features statiques. Il s'agit d'une forme de circularité : un modèle qui apprend
les motifs détectés par Slither peut obtenir de très bons scores sans nécessairement généraliser à
des vulnérabilités réelles. Cette limite est structurelle au projet et doit être discutée dans le
rapport final ; elle est mesurée en section 2.

Le dataset provient d'adresses Etherscan et peut contenir des contrats très proches (mêmes
bibliothèques, mêmes templates). Le dédoublonnage exact par hash ne supprime pas ces quasi-doublons ;
une analyse de similarité plus fine reste une piste d'amélioration.

### Limites et pistes d'amélioration

- Labels mono-source (Slither) : envisager un second outil (Mythril, Oyente, Slither version
  différente) et mesurer l'accord inter-outils.
- Quasi-doublons non détectés par hash exact : envisager une déduplication par similarité
  (MinHash, plus proche voisin sur les n-grammes).
- Pas de rééquilibrage : pour `reentrance`, la classe positive reste minoritaire (38 % du train) ;
  une pondération ou un sur-échantillonnage **du train uniquement** pourra être testé.
- Les contrats 0.4–0.7 ne peuvent pas être recompilés localement (voir section 2), ce qui limite
  l'analyse statique mais pas les features issues du dataset.

## 2. Analyse statique

### Objectif

Exécuter Slither, mapper ses détecteurs vers les classes du projet et produire les features
statiques ainsi qu'un benchmark de temps.

### Méthodologie (données, outils, paramètres, seeds)

- Outil : **Slither 0.11.6** (`slither-analyzer`), exécuté via Python, avec **solc 0.8.19**
  (binaire officiel `solc-windows-amd64`).
- Échantillon : 250 contrats tirés du dataset v2 (50 par classe primaire au maximum), sources
  écrites dans `data/raw/slither_sources/` et listées dans `static/slither_sample.csv`.
- Sorties JSON conservées dans `static/json/<id>.json`.
- Mapping détecteurs → classes identique à celui de la section 1.
- Mesure du temps par contrat avec `time.perf_counter()` autour de l'appel Slither.
- Un run est considéré réussi si le JSON est présent et valide (Slither renvoie un code de sortie
  non nul dès qu'il trouve des détecteurs : ce n'est pas un échec).

### Résultats

Benchmark (`static/time_benchmark.csv`) :

| Indicateur | Valeur |
|---|---:|
| Contrats de l'échantillon | 250 |
| Analysés avec succès | **59** |
| Non mesurés (solc ancien indisponible) | 187 |
| Échecs de compilation | 4 |
| Temps moyen | 0,67 s |
| Temps médian | 0,58 s |
| Écart-type | 0,30 s |
| Temps max | 1,91 s |

Temps par classe primaire (contrats mesurés) :

| Classe primaire | n | Moyenne (s) | Médiane (s) | Max (s) |
|---|---:|---:|---:|---:|
| clean | 7 | 0,383 | 0,366 | 0,448 |
| reentrance | 26 | 0,701 | 0,599 | 1,361 |
| arithm | 7 | 0,902 | 0,839 | 1,618 |
| unchecked | 12 | 0,548 | 0,508 | 1,003 |
| access_control | 7 | 0,827 | 0,674 | 1,906 |

Features statiques (`static/static_features.csv`) : une ligne par contrat du dataset v2 (11 497),
avec `n_detecteurs_total`, `n_reentrance`, `n_arithm`, `n_unchecked`, `n_access_control`,
`severite_max` et `temps_slither_s` (renseigné pour les 59 contrats mesurés).

Accord entre notre exécution de Slither et les labels du dataset HF
(`static/slither_agreement.csv`) :

| Classe | n | Accord | Accord (%) |
|---|---:|---:|---:|
| `reentrance` | 59 | 52 | 88,1 |
| `arithm` | 59 | 59 | 100,0 |
| `unchecked` | 59 | 59 | 100,0 |
| `access_control` | 59 | 45 | 76,3 |

Figures : `fig04_slither_time.png`, `fig05_slither_agreement.png`.

### Analyse critique

Les temps mesurés (moins de 2 s par contrat) sont faibles car les contrats de l'échantillon sont de
taille modérée et Slither analyse une seule unité de compilation à la fois. Ils ne doivent pas être
généralisés à des contrats industriels de plusieurs milliers de lignes.

L'accord très élevé avec les labels du dataset (`arithm` et `unchecked` à 100 %) n'est pas une
validation indépendante : il confirme au contraire que **les labels et les features statiques
proviennent du même outil**. Les écarts sur `reentrance` (88 %) et `access_control` (76 %)
s'expliquent probablement par des versions de Slither/solc différentes et par des variantes de
sources ; ils mériteraient une analyse contrat par contrat.

La couverture est incomplète : 187 contrats sur 250 n'ont pas pu être analysés faute de binaires
`solc` 0.4–0.7 (Smart App Control bloque ces exécutables sous Windows). Le benchmark porte donc sur
59 contrats seulement, ce qui limite la portée des temps moyens.

### Limites et pistes d'amélioration

- Installer les anciens `solc` (0.4.26, 0.5.17, 0.6.12, 0.7.6) dans un environnement Linux/WSL2 ou
  Docker pour analyser les 187 contrats manquants.
- Tester plusieurs versions de Slither et mesurer la stabilité des détecteurs.
- Compléter avec un second outil statique pour obtenir un accord inter-outils indépendant.
- Le temps Slither n'est renseigné que pour 59 contrats : ne pas l'utiliser comme feature
  d'apprentissage sans traitement explicite des valeurs manquantes.

## 3. Baselines

### Objectif

Fournir des baselines classiques pour juger l'apport du deep learning.

### Méthodologie (données, outils, paramètres, seeds)

- Données : splits v2 (`data/splits/`), deux cibles binaires :
  - `vulnerable` : `label_binaire` (au moins une classe cible) ;
  - `reentrance` : `label_reentrance`.
- Features : n-grammes d'opcodes (n = 1 à 2), `CountVectorizer` / `TfidfVectorizer`,
  `max_features = 6 000`, `min_df = 3`, vectorisation **ajustée sur le train uniquement**.
- Modèles :
  - Random Forest (300 arbres, `class_weight = balanced_subsample`) ;
  - XGBoost (300 arbres, profondeur 6, `scale_pos_weight`) ;
  - SVM linéaire (`LinearSVC`, C = 0,5, calibré par `CalibratedClassifierCV`).
- Seuil de décision choisi sur la validation (max F1), puis appliqué au test.
- Seed 42 ; script `scripts/05_baselines.py`.

### Résultats

Métriques sur le **test v2** (2 300 contrats) — `baselines/metrics.csv` :

| Cible | Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| vulnerable | Random Forest | 0,918 | 0,922 | 0,947 | 0,934 | 0,976 |
| vulnerable | XGBoost | 0,921 | 0,923 | 0,952 | **0,937** | 0,978 |
| vulnerable | SVM linéaire | 0,907 | 0,911 | 0,939 | 0,925 | 0,969 |
| vulnerable | Naïf (majoritaire) | 0,615 | 0,615 | 1,000 | 0,761 | 0,500 |
| reentrance | Random Forest | 0,925 | 0,910 | 0,892 | 0,901 | 0,977 |
| reentrance | XGBoost | 0,927 | 0,899 | 0,913 | **0,906** | 0,979 |
| reentrance | SVM linéaire | 0,912 | 0,886 | 0,884 | 0,885 | 0,968 |
| reentrance | Naïf (majoritaire) | 0,617 | 0,000 | 0,000 | 0,000 | 0,500 |

Temps (batch, test) — `baselines/times.csv` :

| Modèle | Entraînement (s) | Inférence (ms / contrat) |
|---|---:|---:|
| Random Forest | 1,5–1,6 | 0,031–0,035 |
| XGBoost | 3,2–3,3 | 0,007–0,008 |
| SVM linéaire | 0,56–0,59 | 0,004 |

- Matrices de confusion : `baselines/confusion_<modele>_<cible>.csv`.
- Importance des features : `baselines/feature_importance_<modele>_<cible>.csv` (top 50 des
  n-grammes). Pour XGBoost, les n-grammes les plus contributifs sont, pour `reentrance`,
  `JUMPDEST POP`, `REVERT JUMPDEST`, `REVERT`, `POP ADDRESS`, `GAS` ; pour `vulnerable`, `PUSH4`,
  `SWAP4 POP`, `CALL`, `SLOAD GT`. Ces motifs sont cohérents avec des appels externes et des
  changements d'état, mais restent des corrélats de surface : ils ne prouvent pas une
  compréhension sémantique de la réentrance.
- Prédictions au format d'échange :
  `predictions/{random_forest,xgboost,svm_lineaire}_{vulnerable,reentrance}_{val,test}.csv`.
- Figures : `fig06_baselines_f1.png`, `fig07_baselines_roc.png`, `fig08_baselines_time.png`,
  `fig11_baselines_features.png`.

### Compléments : n-grammes, validation croisée et multi-label

Le script `scripts/08_baselines_extended.py` complète le protocole :

- comparaison des n-grammes 1, 1–2 et 1–3 (XGBoost, cible `reentrance`) ;
- validation croisée stratifiée 3 folds sur le train (seuil 0,5) ;
- one-vs-rest multi-label pour les quatre classes, seuil choisi sur la validation.

**Effet de la taille des n-grammes** (XGBoost, `reentrance`, test) :

| n-grammes | Features | F1 | ROC-AUC |
|---|---:|---:|---:|
| 1 | 142 | 0,898 | 0,972 |
| 1–2 | 6 000 | 0,906 | 0,979 |
| 1–3 | 12 000 | **0,909** | 0,980 |

**Validation croisée 3 folds sur le train** (`reentrance`) :

| Modèle | F1 moyen | Écart-type | ROC-AUC moyen |
|---|---:|---:|---:|
| Random Forest | 0,883 | 0,005 | 0,971 |
| XGBoost | 0,891 | 0,003 | 0,973 |
| SVM linéaire | 0,830 | 0,006 | 0,931 |

**One-vs-rest multi-label** (F1 test) :

| Modèle | reentrance | arithm | unchecked | access_control |
|---|---:|---:|---:|---:|
| Random Forest | 0,901 | 0,755 | 0,754 | 0,801 |
| XGBoost | **0,906** | **0,769** | **0,773** | **0,808** |
| SVM linéaire | 0,861 | 0,713 | 0,720 | 0,700 |

Fichiers : `baselines/ngram_metrics.csv`, `baselines/cv_metrics.csv`,
`baselines/multilabel_metrics.csv`, `baselines/extended_summary.json` ;
figures `fig12_ngram_comparison.png`, `fig13_multilabel_f1.png`, `fig14_cv_f1.png`.

**Baseline historique sur `final.csv`** (`scripts/09_baseline_final_csv.py`, splits v1,
cible `reentrance`) : F1 = 1,000 pour RF et XGBoost, 0,980 pour le SVM. Le test ne contient que
25 contrats dont 24 positifs : ces scores sont non interprétables et illustrent le biais de
`final.csv`. Ils ne sont pas comparables aux résultats v2.

### Analyse critique

Les trois baselines dépassent largement la classe majoritaire, en particulier pour `vulnerable`
(F1 ≈ 0,93 contre 0,76 pour le naïf). XGBoost est systématiquement le meilleur des trois, de peu
(écart ≤ 0,01 de F1 avec Random Forest), ce qui suggère que le signal est largement linéaire et
capturé par les n-grammes : le SVM, plus simple, reste proche.

Ces scores élevés doivent être lus avec la limite des labels : les classes sont définies par
Slither, et les n-grammes d'opcodes peuvent refléter des motifs de compilation ou de bibliothèques
plus que des vulnérabilités sémantiques. Ils constituent néanmoins une référence chiffrée utile
pour situer le Bi-LSTM de la Personne B : un modèle profond qui ne dépasserait pas ces valeurs
n'apporterait pas de gain démontré sur cette représentation.

Le temps d'inférence des baselines est négligeable (quelques microsecondes par contrat en batch),
mais il ne inclut pas la vectorisation, ni le temps d'analyse statique. La comparaison de temps avec
Slither et avec le Bi-LSTM devra être faite à périmètre égal (même machine, même batch).

### Limites et pistes d'amélioration

- Les résultats multi-label restent traités en one-vs-rest : les corrélations entre classes ne sont
  pas modélisées explicitement.
- Les 3-grammes n'apportent que +0,003 de F1 pour un doublement des features ; une sélection de
  features par importance reste à tester.
- La validation croisée utilise un seuil fixe à 0,5, alors que le test utilise un seuil choisi sur la
  validation : les deux séries ne sont pas strictement comparables.
- Comparer avec une baseline « features statiques seules » (`static/static_features.csv`) pour
  mesurer l'apport respectif des opcodes et de Slither reste une piste ouverte.

## 4. Synthèse et passation

- Les splits v2 (11 497 contrats, seed 42, chevauchement nul) et les opcodes associés sont la
  référence pour les résultats finaux.
- Les features statiques sont disponibles pour tous les contrats ; le temps Slither n'est mesuré
  que sur 59 contrats.
- Les baselines RF / XGBoost / SVM sont entraînées et évaluées ; les prédictions sont au format
  d'échange.
- Le protocole d'évaluation des prédictions de la Personne B est implémenté dans
  `scripts/06_evaluate_predictions.py` (contrôle des ids et de l'ordre, métriques, ROC).
- Limite transversale à rappeler dans le rapport : **labels circulaires** (Slither), donc accord
  outil/dataset mécaniquement élevé ; les scores ne mesurent pas directement la vérité terrain.
