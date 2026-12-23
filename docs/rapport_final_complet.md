# Rapport final — Audit intelligent des smart contracts par ML et analyse statique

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

**Projet** : Audit intelligent des Smart Contracts par Machine Learning et analyse statique
**Équipe** : Personne A (données, analyse statique, baselines) — Personne B (deep learning, fusion hybride, démo)
**Date** : 10 décembre 2026
**Version du dataset** : v2 (seed 42)

---

## Résumé

Ce rapport couvre le bloc « Données, analyse statique et baselines » du projet. L'inspection du
jeu de données de l'article de base (`final.csv`, Demir et al., 2023) révèle un biais majeur :
1 248 lignes pour seulement 122 contrats uniques, dont 8 contrats sains répétés environ 126 fois.
Un split aléatoire par ligne placerait donc les mêmes contrats dans l'apprentissage et le test.

Pour corriger ce biais, un dataset élargi et dédoublonné de **11 497 contrats** a été construit à
partir du dataset public `mwritescode/slither-audited-smart-contracts`, avec quatre classes de
vulnérabilités (`reentrance`, `arithm`, `unchecked`, `access_control`) et des splits
8 047 / 1 150 / 2 300 sans chevauchement. Slither a été exécuté sur un échantillon de 250 contrats
(59 mesurés) pour produire les features statiques et un benchmark de temps. Enfin, trois baselines
classiques (Random Forest, XGBoost, SVM linéaire) ont été entraînées et évaluées sur les opcodes.

Les meilleures baselines atteignent un F1 de **0,937** pour la cible `vulnerable` et **0,906** pour
`reentrance` sur le test. Ces scores élevés doivent être interprétés avec la limite principale du
projet : les labels sont générés par Slither, c'est-à-dire par le même outil que les features
statiques. Cette circularité est mesurée et discutée.

---

## 1. Introduction

### 1.1 Contexte

Les smart contracts Ethereum manipulent des actifs financiers et sont immuables après déploiement.
Les vulnérabilités (réentrance, erreurs arithmétiques, retours non vérifiés, contrôle d'accès
défaillant) peuvent provoquer des pertes importantes. Les analyseurs statiques classiques sont
précis mais lents ; les approches par apprentissage automatique cherchent à réduire ce temps
d'analyse.

L'article de base (Demir et al., 2023) propose Op2Vec (Skip-Gram sur les opcodes) suivi d'un
Bi-LSTM pour détecter la réentrance, avec des labels générés par Slither et une accuracy annoncée
d'environ 96 %. Ses limites sont connues : dataset minuscule, une seule classe de vulnérabilité,
labels circulaires, absence de baselines classiques.

### 1.2 Objectifs de la Personne A

1. Construire un dataset propre, dédoublonné et sans fuite de données.
2. Produire des splits stratifiés par contrat unique et une fiche dataset.
3. Exécuter Slither, mapper ses détecteurs vers les classes du projet et mesurer le temps d'analyse.
4. Fournir des baselines classiques (Random Forest, XGBoost, SVM) avec validation croisée,
   importance des features et prédictions au format d'échange.
5. Documenter les résultats, les limites et les biais méthodologiques.

---

## 2. Données

### 2.1 Inspection du dataset de l'article

Le fichier `final.csv` du dépôt Demir a été inspecté avec `scripts/01_inspect_final.py`.

| Indicateur | Valeur |
|---|---:|
| Lignes brutes | 1 251 |
| Séquences vides retirées | 3 |
| Lignes exploitables | 1 248 |
| Contrats uniques | **122** |
| Doublons par hash | 1 126 |
| `clean` (lignes) | 1 134 |
| `reentrancy` (lignes) | 114 |
| `clean` (contrats uniques) | **8** |
| `reentrancy` (contrats uniques) | 114 |
| Contrats au label contradictoire | 1 (exclu) |
| Baseline naïve (accuracy lignes) | 0,909 |
| Longueur médiane / moyenne / max | 1 625 / 2 901 / 18 229 tokens |

**Conclusion** : le dataset publié ne permet pas une évaluation fiable. La classe `clean` est
essentiellement composée de 8 contrats dupliqués ; un split aléatoire par ligne crée une fuite
massive. Une première version de splits (v1, 84/12/25 contrats) a été produite par contrat unique
pour débloquer la Personne B, puis archivée dans `data/splits_v1/`.

### 2.2 Dataset v2

**Source** : Hugging Face `mwritescode/slither-audited-smart-contracts`
(`contracts0.parquet`, `contracts8.parquet`). Les bytecodes sont fournis dans le dataset ; aucun
appel à l'API Etherscan n'a été nécessaire.

**Chaîne de traitement** (`scripts/03_build_dataset_slither.py`) :

1. lecture des parquet avec DuckDB ;
2. conversion bytecode → opcodes avec `pyevmasm` (noms d'opcodes, sans immédiats PUSH) ;
3. suppression des séquences vides ou invalides (< 5 instructions) ;
4. mapping des détecteurs Slither vers quatre classes cibles ;
5. exclusion des contrats dont tous les détecteurs sont hors classes cibles ;
6. dédoublonnage par hash SHA-256 du bytecode, puis par hash de la séquence d'opcodes ;
7. split 70/10/20 stratifié par classe primaire, par contrat unique, seed 42.

**Mapping des détecteurs** :

| Classe | Détecteurs Slither |
|---|---|
| `reentrance` | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-unlimited-gas` |
| `arithm` | `divide-before-multiply` |
| `unchecked` | `unchecked-transfer`, `unchecked-lowlevel`, `unchecked-send` |
| `access_control` | `tx-origin`, `arbitrary-send`, `suicidal`, `controlled-delegatecall`, `controlled-array-length`, `unprotected-upgrade` |

**Chiffres de construction** :

| Étape | Nombre |
|---|---:|
| Lignes lues | 15 608 |
| Séquences invalides | 64 |
| Exclus (hors classes cibles) | 3 479 |
| Doublons de bytecode | 369 |
| Doublons de séquence d'opcodes | 199 |
| **Contrats uniques retenus** | **11 497** |

### 2.3 Splits et statistiques

| Split | Contrats | clean | vulnerable | reentrance | arithm | unchecked | access_control |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 8 047 | 3 100 | 4 947 | 3 082 | 1 791 | 1 357 | 1 717 |
| val | 1 150 | 443 | 707 | 441 | 244 | 191 | 247 |
| test | 2 300 | 886 | 1 414 | 881 | 499 | 397 | 507 |
| **total** | **11 497** | **4 429** | **7 068** | **4 404** | **2 534** | **1 945** | **2 471** |

- Multi-label : 4 429 contrats sans classe cible, 3 873 avec 1 classe, 2 207 avec 2, 885 avec 3,
  103 avec 4 ; moyenne 0,99 classe par contrat.
- Longueur des séquences : médiane 3 651 tokens, moyenne 4 421, écart-type 3 115, p95 10 379,
  max 18 673, min 12.
- Vocabulaire : **142 opcodes distincts**.
- Chevauchement train/val/test : **0** (assertions dans le script).
- Aucun rééquilibrage de données. Les modèles utilisent des poids de classe calculés sur le train
  uniquement (`class_weight`, `scale_pos_weight`), ce qui évite toute fuite et tout duplicata.

Métadonnées : `data/splits/split_metadata_v2.json` ; statistiques :
`data/processed/dataset_v2_stats.json` ; fiche : `docs/A_donnees_statique_baselines/fiche_dataset.md`.

### 2.4 Limites du dataset

1. **Labels circulaires** : les classes sont produites par Slither, comme les features statiques.
2. **Quasi-doublons** : le dédoublonnage est exact (hash) ; des contrats très similaires peuvent
   subsister (mêmes bibliothèques, mêmes templates).
3. **Déséquilibre** : `reentrance` représente 38 % du train ; `arithm` et `unchecked` sont
   minoritaires.
4. **Pas de vérité terrain indépendante** : les scores ne mesurent pas directement la sécurité
   réelle des contrats.

---

## 3. Analyse statique

### 3.1 Méthodologie

- Outil : **Slither 0.11.6** (`slither-analyzer`), exécuté via Python.
- Compilateur : **solc 0.8.19** (binaire officiel `solc-windows-amd64`).
- Échantillon : 250 contrats (50 par classe primaire au maximum), sources dans
  `data/raw/slither_sources/`, listées dans `static/slither_sample.csv`.
- Sorties JSON : `static/json/<id>.json`.
- Temps mesuré avec `time.perf_counter()` autour de l'appel Slither.
- Un run est réussi si le JSON est présent et valide : Slither renvoie un code de sortie non nul
  dès qu'il trouve des détecteurs, ce n'est pas un échec.

### 3.2 Résultats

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

**Features statiques** (`static/static_features.csv`) : une ligne par contrat (11 497), avec
`n_detecteurs_total`, `n_reentrance`, `n_arithm`, `n_unchecked`, `n_access_control`,
`severite_max` et `temps_slither_s` (renseigné pour 59 contrats).

**Accord avec les labels du dataset** (`static/slither_agreement.csv`) :

| Classe | n | Accord | Accord (%) |
|---|---:|---:|---:|
| `reentrance` | 59 | 52 | 88,1 |
| `arithm` | 59 | 59 | 100,0 |
| `unchecked` | 59 | 59 | 100,0 |
| `access_control` | 59 | 45 | 76,3 |

### 3.3 Analyse critique

L'accord très élevé (`arithm` et `unchecked` à 100 %) n'est pas une validation indépendante : il
confirme que les labels et les features statiques proviennent du même outil. Les écarts sur
`reentrance` (88 %) et `access_control` (76 %) s'expliquent probablement par des versions de
Slither/solc différentes et par des variantes de sources.

La couverture est incomplète : 187 contrats sur 250 n'ont pas pu être analysés faute de binaires
`solc` 0.4–0.7 (Smart App Control bloque ces exécutables sous Windows). Le benchmark porte donc sur
59 contrats seulement.

### 3.4 Limites et perspectives

- Installer les anciens `solc` (0.4.26, 0.5.17, 0.6.12, 0.7.6) sous WSL2 ou Docker pour analyser
  les 187 contrats manquants.
- Tester plusieurs versions de Slither et mesurer la stabilité des détecteurs.
- Compléter avec un second outil statique (Mythril, SmartCheck) pour un accord inter-outils.

---

## 4. Baselines classiques

### 4.1 Protocole

- Données : splits v2 (`data/splits/`).
- Features : n-grammes d'opcodes, `CountVectorizer` / `TfidfVectorizer`, `max_features = 6 000`
  (12 000 pour les 3-grammes), `min_df = 3`, vectorisation **ajustée sur le train uniquement**.
- Modèles : Random Forest (300 arbres), XGBoost (300 arbres, profondeur 6), SVM linéaire calibré.
- Seuil de décision choisi sur la validation (max F1), appliqué au test.
- Cibles binaires : `vulnerable` (`label_binaire`) et `reentrance` (`label_reentrance`).
- Multi-label : one-vs-rest pour les quatre classes.
- Validation croisée : 3 folds stratifiés sur le train.
- Seed 42. Scripts : `05_baselines.py` et `08_baselines_extended.py`.

**Politique de rééquilibrage** : aucun resampling des données. Les poids de classe sont calculés
sur le train et passés aux modèles (`class_weight = balanced_subsample`, `scale_pos_weight`,
`class_weight = balanced`). Cette approche respecte la règle « rééquilibrer uniquement le train »
sans dupliquer de contrats ni modifier les fichiers de splits.

### 4.2 Baseline historique sur `final.csv` (splits v1)

La consigne demandait de commencer sur `final.csv` avant de refaire les baselines sur les splits
propres. `scripts/09_baseline_final_csv.py` rejoue donc RF / XGBoost / SVM sur les splits v1
(84/12/25 contrats, cible `reentrance`, vectorisation ajustée sur le train).

| Modèle | Test n | Positifs | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Random Forest | 25 | 24 | 1,000 | 1,000 |
| XGBoost | 25 | 24 | 1,000 | 1,000 |
| SVM linéaire | 25 | 24 | 0,980 | 1,000 |
| Naïf (tout positif) | 25 | 24 | 0,960 | 0,500 |

Ces scores ne doivent pas être présentés comme des performances : le test ne contient qu'un seul
contrat sain. Ils confirment au contraire que `final.csv` ne permet pas une évaluation fiable.
Les résultats de référence sont ceux des splits v2.

### 4.3 Résultats binaires (test v2)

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

Temps (batch, test) :

| Modèle | Entraînement (s) | Inférence (ms / contrat) |
|---|---:|---:|
| Random Forest | 1,5–1,6 | 0,031–0,035 |
| XGBoost | 3,2–3,3 | 0,007–0,008 |
| SVM linéaire | 0,56–0,59 | 0,004 |

### 4.4 Effet de la taille des n-grammes

XGBoost, cible `reentrance`, test :

| n-grammes | Features | F1 | ROC-AUC |
|---|---:|---:|---:|
| 1 | 142 | 0,898 | 0,972 |
| 1–2 | 6 000 | 0,906 | 0,979 |
| 1–3 | 12 000 | **0,909** | 0,980 |

Le gain entre 1–2 et 1–3 est faible (+0,003 de F1) pour un doublement du nombre de features. Le
compromis 1–2 reste le plus économique ; les 3-grammes sont conservés comme variante.

### 4.5 Validation croisée sur le train

Cible `reentrance`, 3 folds stratifiés, seuil par défaut 0,5 :

| Modèle | F1 moyen | Écart-type | ROC-AUC moyen |
|---|---:|---:|---:|
| Random Forest | 0,883 | 0,005 | 0,971 |
| XGBoost | 0,891 | 0,003 | 0,973 |
| SVM linéaire | 0,830 | 0,006 | 0,931 |

Les scores de validation croisée sont légèrement inférieurs aux scores de test : le seuil y est
fixé à 0,5 (pas de réglage sur la validation) et les folds n'ont pas la même distribution que le
test. L'écart-type très faible indique une bonne stabilité.

### 4.6 Résultats multi-label one-vs-rest (test v2)

| Modèle | Classe | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|
| Random Forest | reentrance | 0,910 | 0,892 | 0,901 | 0,977 |
| Random Forest | arithm | 0,837 | 0,687 | 0,755 | 0,948 |
| Random Forest | unchecked | 0,681 | 0,844 | 0,754 | 0,958 |
| Random Forest | access_control | 0,796 | 0,807 | 0,801 | 0,949 |
| XGBoost | reentrance | 0,899 | 0,913 | 0,906 | 0,979 |
| XGBoost | arithm | 0,846 | 0,705 | 0,769 | 0,947 |
| XGBoost | unchecked | 0,823 | 0,728 | 0,773 | 0,966 |
| XGBoost | access_control | 0,843 | 0,775 | 0,808 | 0,949 |
| SVM linéaire | reentrance | 0,862 | 0,860 | 0,861 | 0,939 |
| SVM linéaire | arithm | 0,686 | 0,743 | 0,713 | 0,885 |
| SVM linéaire | unchecked | 0,689 | 0,753 | 0,720 | 0,901 |
| SVM linéaire | access_control | 0,689 | 0,712 | 0,700 | 0,873 |

Les classes `arithm` et `unchecked` sont plus difficiles : leurs signaux sont moins spécifiques dans
les n-grammes d'opcodes. Le SVM décroche nettement en multi-label, ce qui justifie l'usage
d'XGBoost comme baseline principale.

### 4.7 Importance des features

Les n-grammes les plus contributifs pour XGBoost sont, pour `reentrance` : `JUMPDEST POP`,
`REVERT JUMPDEST`, `REVERT`, `POP ADDRESS`, `GAS` ; pour `vulnerable` : `PUSH4`, `SWAP4 POP`,
`CALL`, `SLOAD GT`. Ces motifs sont cohérents avec des appels externes et des changements d'état,
mais restent des corrélats de surface : ils ne prouvent pas une compréhension sémantique de la
réentrance.

Fichiers : `baselines/feature_importance_<modele>_<cible>.csv` (top 50).

### 4.8 Limites des baselines

- Les scores élevés doivent être lus avec la circularité des labels.
- Les n-grammes capturent la forme du bytecode, pas la sémantique.
- Le temps d'inférence n'inclut ni la vectorisation ni l'analyse statique.
- Le multi-label est traité en one-vs-rest, sans modéliser les corrélations entre classes.
- Pas de recherche d'hyperparamètres exhaustive ; les modèles sont volontairement standard.

---

## 5. Discussion générale et biais

1. **Fuite de données** : évitée par le split par contrat unique et le dédoublonnage. Les splits v1
   et v2 ont été vérifiés par assertions (intersections nulles).
2. **Circularité des labels** : les classes v2 proviennent de Slither. L'accord entre une exécution
   fraîche de Slither et les labels est de 88,1 % (`reentrance`), 100 % (`arithm`, `unchecked`) et
   76,3 % (`access_control`). Un modèle qui apprend à reproduire Slither peut obtenir de très bons
   scores sans détecter de vulnérabilités réelles.
3. **Biais de dataset** : les contrats proviennent d'Etherscan et peuvent contenir des templates
   similaires. Le dédoublonnage exact ne supprime pas les quasi-doublons.
4. **Couverture statique** : 59 contrats mesurés seulement ; les temps ne sont pas représentatifs
   de contrats industriels.
5. **Reproductibilité** : seed 42, scripts numérotés, fichiers de résultats versionnés. Les chiffres
   du rapport proviennent tous de `baselines/`, `static/` ou `data/processed/`.

---

## 6. Conclusion et passation

Le bloc « Données, analyse statique et baselines » est fonctionnel :

- dataset v2 de 11 497 contrats, quatre classes, splits sans fuite ;
- features statiques Slither et benchmark de temps ;
- baselines RF / XGBoost / SVM, validation croisée, n-grammes 1–3, multi-label, importance des
  features ;
- prédictions au format d'échange et protocole d'évaluation pour la Personne B.

Les résultats fournissent un point de comparaison exigeant pour le Bi-LSTM : un modèle profond qui
ne dépasse pas F1 ≈ 0,91 (`reentrance`) ou ≈ 0,94 (`vulnerable`) n'apporte pas de gain démontré sur
cette représentation. La limite des labels circulaires reste la principale réserve méthodologique
du projet.

**Prochaines étapes** : Bi-LSTM de la Personne B, fusion hybride, ablation, démo, rapport final
commun.

---

## Bibliographie

1. Demir, H. O., Parlat, S. Z., & Gumus, A. (2023). *Ethereum Blockchain Smart Contract
   Vulnerability Detection Using Deep Learning*. 2023 7th International Symposium on Innovative
   Approaches in Smart Technologies (ISAS), Istanbul, Türkiye, pp. 1–5.
   https://doi.org/10.1109/ISAS60782.2023.10391797
2. Ashizawa, N., Yanai, N., Cruz, J. P., & Okamura, S. (2022). *Eth2Vec: Learning contract-wide
   code representations for vulnerability detection on Ethereum smart contracts*. Blockchain:
   Research and Applications, 3(1), 100101. https://doi.org/10.1016/j.bcra.2022.100101
3. Bani-Hani, R. M., Shatnawi, A. S., & Al-Yahya, L. (2024). *Vulnerability Detection and
   Classification of Ethereum Smart Contracts Using Deep Learning*. Future Internet, 16(9), 321.
   https://doi.org/10.3390/fi16090321

**Références citées dans le cadrage mais non fournies dans les documents du projet** : SmartCFG,
GATv2+LSTM, et le survey avec cadre de KPI. Elles sont mentionnées comme perspectives et doivent
être complétées par l'équipe avant le rendu final ; aucun détail bibliographique n'a été inventé.

---

## Annexes

### A. Fichiers de résultats

| Fichier | Contenu |
|---|---|
| `data/splits/{train,val,test}.csv` | splits v2 |
| `data/splits/split_metadata_v2.json` | seed, comptages, mapping, limites |
| `data/processed/dataset_v2.csv` | une ligne par contrat (labels + features) |
| `data/processed/dataset_v2_stats.json` | statistiques |
| `data/processed/opcodes_v2/<id>.txt` | séquences d'opcodes |
| `static/static_features.csv` | features Slither |
| `static/time_benchmark.csv` | temps mesurés |
| `static/slither_agreement.csv` | accord outil/dataset |
| `baselines/metrics.csv` | métriques binaires (val + test) |
| `baselines/ngram_metrics.csv` | comparaison 1/2/3-grammes |
| `baselines/cv_metrics.csv` | validation croisée |
| `baselines/multilabel_metrics.csv` | one-vs-rest |
| `baselines/feature_importance_*.csv` | importance des n-grammes |
| `predictions/*.csv` | prédictions au format d'échange |

### B. Reproductibilité

```powershell
.venv\Scripts\python.exe scripts\01_inspect_final.py          # v1, historique
.venv\Scripts\python.exe scripts\02_make_splits_v1.py         # v1, historique
.venv\Scripts\python.exe scripts\03_build_dataset_slither.py  # dataset + splits v2
.venv\Scripts\python.exe scripts\04_slither_benchmark.py      # analyse statique
.venv\Scripts\python.exe scripts\05_baselines.py              # baselines binaires
.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions\rf_test.csv
.venv\Scripts\python.exe scripts\07_dataset_stats.py          # statistiques
.venv\Scripts\python.exe scripts\08_baselines_extended.py     # n-grammes, CV, multi-label
```

### C. Écarts par rapport au plan initial

| Point prévu | Réalisation | Justification |
|---|---|---|
| Bytecode via Etherscan | bytecodes du dataset Hugging Face | clé API absente ; dataset déjà fourni |
| ScrawlD | téléchargé (labels/outils, sans sources) | non intégré : sources absentes |
| Mythril / SmartCheck | non exécutés | optionnels, priorité aux baselines |
| Slither sous WSL2/Docker | Windows natif, solc 0.8.19 | WSL2 non installé ; 187 contrats non mesurés |
| Rééquilibrage du train | poids de classe sur le train | évite duplication et fuite ; méthodologie standard |
| Rapport final + diapositives | `rapport_final_A.md` + `slides_A.md` | livrés dans ce dépôt |

---

# Partie II — Deep learning, fusion hybride et démo (Personne B)

**Projet** : Audit intelligent des Smart Contracts par Machine Learning et analyse statique
**Équipe** : Personne A (données, analyse statique, baselines) — Personne B (deep learning, fusion hybride, démo)
**Date** : 12 décembre 2026
**Version du dataset** : v2 (seed 42)
**Matériel** : CPU uniquement (PyTorch 2.15.0+cpu), 4 threads

---

## Résumé

Ce bloc complète les baselines classiques de la Personne A avec un réseau récurrent
(Bi-LSTM) entraîné directement sur les séquences d'opcodes, puis avec une fusion hybride
qui combine la probabilité du réseau et les features statiques de Slither.

Sur le test v2 (2 300 contrats), le Bi-LSTM `reentrance` atteint un **F1 de 0,752**
(précision 0,671 ; rappel 0,855 ; ROC-AUC 0,875). C'est **nettement en dessous** de la
baseline XGBoost de la Personne A (F1 0,906 pour la même cible). Ce résultat négatif est
assumé et expliqué : le modèle est volontairement compact, entraîné sur CPU, et les séquences
sont tronquées à 256 opcodes alors que la médiane dépasse 3 600 opcodes.

La fusion hybride montre l'apport des features statiques, mais cet apport est **structurellement
favorisé** : features et labels proviennent tous deux de Slither. Ce n'est pas une validation
indépendante, et ce point est explicité dans toutes les sections concernées.

---

## 1. Objectifs de la Personne B

1. Entraîner un Bi-LSTM sur les séquences d'opcodes du dataset v2, pour la cible `reentrance`
   puis en multi-label (`vulnerable` + 4 classes).
2. Respecter le protocole anti-fuite : vocabulaire appris sur le train, seuils choisis sur la
   validation, test utilisé une seule fois.
3. Exporter les prédictions au format d'échange (`id, p_<classe>, temps_inference_s`).
4. Comparer statique seul / Bi-LSTM seul / hybride sur le test.
5. Fournir une démo Streamlit et documenter les limites.

---

## 2. Données et prétraitement

Source : splits v2 de la Personne A (`data/splits/{train,val,test}.csv`, 8 047 / 1 150 / 2 300
contrats, seed 42, zéro chevauchement). Les séquences sont lues depuis
`data/processed/opcodes_v2/<id>.txt` (un opcode par token).

| Split | Contrats | `reentrance` positifs | Longueur médiane | p90 | Max |
|---|---:|---:|---:|---:|---:|
| train | 8 047 | 3 082 | 3 610 | 8 730 | 18 662 |
| val | 1 150 | 441 | 3 794 | 8 598 | 17 983 |
| test | 2 300 | 881 | 3 662 | 8 963 | 18 673 |

**Vocabulaire** : construit sur le train uniquement (`min_freq=1`), soit **144 tokens**
(les immédiats des `PUSH` sont exclus). Les tokens inconnus du train sont remplacés par `<unk>`.

**Échantillonnage** : les séquences sont ramenées à `max_len = 256` tokens par échantillonnage
uniforme (on conserve le début, la fin et la répartition globale). C'est une contrainte de budget
CPU, et une limite forte : **98 % des contrats dépassent 256 opcodes** ; pour la séquence médiane,
seuls ~7 % des opcodes sont vus par le modèle. Un motif de réentrance localisé au milieu du
bytecode peut donc être invisible. Ce choix est discuté en section 7.

---

## 3. Modèle Bi-LSTM

- Embedding de dimension 64 (vocabulaire 144), dropout 0,3 ;
- un Bi-LSTM à **1 couche**, taille cachée 96 par direction ;
- pooling moyen + max sur la séquence, puis couche linéaire ;
- perte `BCEWithLogitsLoss` avec `pos_weight` calculé sur le train (déséquilibre 4 965 / 3 082) ;
- optimiseur AdamW (`lr=1e-3`, `weight_decay=1e-4`), gradient clipping à 1,0 ;
- batch 64, seed 42, 3 epochs, early stopping (patience 2) ;
- **134 017 paramètres**, entraînement en 401 s sur CPU (4 threads).

Le multi-label réutilise le même encodeur (initialisation depuis le checkpoint `reentrance`,
couche de sortie réinitialisée) avec 5 sorties indépendantes et un `pos_weight` par classe.

---

## 4. Résultats — cible `reentrance`

Seuil choisi sur la validation (max F1) : **0,38**, puis appliqué une seule fois au test.

| Split | Accuracy | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| validation | 0,775 | 0,663 | 0,841 | 0,741 | 0,857 |
| **test** | **0,784** | **0,671** | **0,855** | **0,752** | **0,875** |

Matrice de confusion (test) : TN 1 050, FP 369, FN 128, TP 753.
Temps d'inférence moyen : **1,87 ms/contrat** (4,29 s pour les 2 300 contrats, CPU).

Fichiers : `baselines/bilstm_reentrance_metrics.json`,
`baselines/eval_bilstm_test_reentrance.csv`, `predictions/bilstm_test.csv`,
`predictions/bilstm_val.csv`, `models/bilstm_reentrance.pt`.
Courbe ROC : `docs/A_donnees_statique_baselines/figures/fig09_external_bilstm_test_reentrance.png`.

### 4.1 Comparaison aux baselines classiques (même test, même cible)

| Modèle | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost (n-grammes, Personne A) | 0,899 | 0,913 | **0,906** | 0,979 |
| Random Forest (n-grammes) | 0,910 | 0,892 | 0,901 | 0,977 |
| SVM linéaire (n-grammes) | 0,886 | 0,884 | 0,885 | 0,968 |
| **Bi-LSTM (256 opcodes)** | 0,671 | **0,855** | 0,752 | 0,875 |

**Lecture honnête** : le Bi-LSTM est battu par les trois baselines. Son rappel est correct
(0,855) mais sa précision chute (0,671) : il signale beaucoup de faux positifs (369). Cela
s'explique par (a) la troncature à 256 tokens, (b) un modèle et un budget d'entraînement très
réduits, (c) l'absence d'embeddings Op2Vec pré-entraînés utilisés dans l'article de base.
Les n-grammes voient l'ensemble de la séquence et bénéficient d'un modèle plus adapté aux
signatures locales répétées.

---

## 5. Multi-label (5 sorties)

Encodeur initialisé depuis le checkpoint `reentrance`, couche de sortie réinitialisée ;
**135 557 paramètres**. Un seuil est choisi par classe sur la validation (max F1).

| Classe | Seuil (val) | Accuracy | Précision | Rappel | F1 test | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| `vulnerable` | 0,36 | 0,795 | 0,779 | 0,930 | **0,848** | 0,888 |
| `reentrance` | 0,59 | 0,793 | 0,696 | 0,814 | 0,750 | 0,869 |
| `arithm` | 0,40 | 0,514 | 0,293 | 0,878 | 0,440 | 0,714 |
| `unchecked` | 0,52 | 0,620 | 0,274 | 0,725 | 0,397 | 0,724 |
| `access_control` | 0,60 | 0,652 | 0,342 | 0,627 | 0,443 | 0,712 |
| **macro-F1** | — | — | — | — | **0,576** | — |

Durée d'entraînement : 387 s (4 threads) ; inférence : 0,66 ms/contrat.
Fichiers : `baselines/bilstm_multilabel_metrics.json`, `predictions/bilstm_multilabel_test.csv`,
`baselines/eval_bilstm_multilabel_test_{vulnerable,reentrance}.csv`.

**Comparaison avec le one-vs-rest de la Personne A** (F1 test) :

| Classe | XGBoost (n-grammes) | Bi-LSTM multi-label |
|---|---:|---:|
| `reentrance` | 0,906 | 0,750 |
| `arithm` | 0,769 | 0,440 |
| `unchecked` | 0,773 | 0,397 |
| `access_control` | 0,808 | 0,443 |

Le multi-label est le point faible du bloc B. Les seuils bas (0,36–0,60) et les rappels élevés
associés à des précisions faibles (0,27–0,34 pour les trois classes non principales) montrent un
modèle qui sur-signale. Deux causes : la troncature à 256 opcodes, et le déséquilibre propre à
chaque classe combiné à un budget d'entraînement de 3 epochs. `vulnerable` reste correct car la
classe est majoritaire et le signal plus grossier. Ces chiffres ne doivent pas être présentés comme
un résultat compétitif face aux baselines.

---

## 6. Fusion hybride

### 6.1 Le piège : la feature est le label

`static/static_features.csv` contient `n_reentrance`, le nombre de détecteurs de réentrance
renvoyés par Slither. Or `label_reentrance` a été construit comme « au moins un détecteur de
réentrance ». Sur le test, la table de contingence est parfaite :

| | `n_reentrance = 0` | `n_reentrance > 0` |
|---|---:|---:|
| `label_reentrance = 0` | 1 419 | 0 |
| `label_reentrance = 1` | 0 | 881 |

Un classifieur sur `n_reentrance` (ou `n_detecteurs_total`, qui la compte) atteint donc
**F1 = 1,000 par construction**. C'est une fuite de label, pas une performance. La variante
« hybride » qui inclut cette colonne hérite mécaniquement de ce F1 = 1,000.

### 6.2 Ablation honnête (sans les features de réentrance)

Pour obtenir une comparaison informative, on retire `n_reentrance` et `n_detecteurs_total` et on
garde `n_arithm`, `n_unchecked`, `n_access_control`, `severite_max` (toujours issus de Slither).
Résultats sur le test (seuil choisi sur validation) :

| Variante | Précision | Rappel | F1 | ROC-AUC | Seuil |
|---|---:|---:|---:|---:|---:|
| statique seul (avec `n_reentrance`) | 1,000 | 1,000 | **1,000** (fuite) | 1,000 | 0,05 |
| hybride (avec `n_reentrance`) | 1,000 | 1,000 | **1,000** (fuite) | 1,000 | 0,05 |
| Bi-LSTM seul | 0,671 | 0,855 | 0,752 | 0,875 | 0,38 |
| statique hors réentrance | 0,799 | 0,823 | 0,811 | 0,939 | 0,41 |
| **hybride hors réentrance** | 0,771 | **0,919** | **0,839** | **0,955** | 0,31 |

Sur la validation, les valeurs correspondantes sont 0,818 (statique hors) et 0,844 (hybride hors).

**Interprétation** : la fusion apporte +0,087 de F1 au Bi-LSTM seul (0,752 → 0,839) et +0,028 au
statique hors réentrance (0,811 → 0,839). C'est un vrai gain de fusion. Mais il reste **biaisé** :
les features `n_arithm`, `n_unchecked`, `n_access_control` proviennent du même outil que les labels.
Leur pouvoir prédictif sur `reentrance` reflète des corrélations entre détecteurs Slither (un contrat
signalé pour plusieurs motifs l'est souvent pour réentrance aussi), pas une compréhension
sémantique du contrat. Ce résultat ne prouve pas que la fusion généraliserait à des labels
indépendants.

Fichiers : `baselines/hybrid_ablation.csv`, `baselines/hybrid_summary.json`,
`predictions/hybrid_test.csv` (variante honnête exportée), `models/hybrid_fusion.joblib`,
`baselines/eval_hybrid_test_reentrance.csv`.
Note : `predictions/hybrid_test.csv` correspond bien à `hybride_hors_reentrance` (seuil 0,31) ;
la variante à F1 = 1,000 n'est conservée que dans l'ablation, à titre de démonstration de la fuite.

---

## 7. Démo Streamlit

`app.py` propose de coller ou téléverser une séquence d'opcodes, puis affiche :

- la probabilité de réentrance du Bi-LSTM et le verdict au seuil de validation (0,38) ;
- les probabilités multi-label (5 classes) sous forme de barres ;
- une probabilité hybride, calculée avec la variante **sans** `n_reentrance` ni
  `n_detecteurs_total` (la variante complète serait tautologique) ;
- un rappel explicite des limites (labels Slither, probabilités ≠ preuve).

Lancement : `.venv\Scripts\streamlit.exe run app.py`.

**Test effectué** : démarrage headless + sonde `/_stcore/health` → HTTP 200. Test fonctionnel avec
`streamlit.testing.v1.AppTest` sur une séquence d'exemple :

- aucune exception au chargement ni après clic sur « Analyser » ;
- résultat : probabilité réentrance **54,4 %** au seuil 0,38 → verdict « Vulnérable » ;
- probabilité hybride : ~0,0 % (aucune feature statique renseignée).

Ces valeurs ne sont qu'un test de bon fonctionnement, pas une évaluation. La démo charge
`models/bilstm_reentrance.pt`, `models/bilstm_multilabel.pt` et `models/hybrid_fusion.joblib`
(environ 2,4 Mo + 2,4 Mo + quelques dizaines de Ko).

---

## 8. Limites et menaces sur la validité

1. **Troncature à 256 opcodes** : 98 % des contrats sont plus longs ; le modèle ne voit qu'une
   fraction de la séquence. C'est la limite la plus pénalisante pour `reentrance`.
2. **Budget CPU volontairement réduit** : 3 epochs, 1 couche, hidden 96, sans recherche
   d'hyperparamètres. Les résultats ne mesurent pas le plafond de l'architecture Bi-LSTM.
3. **Labels circulaires** : les labels viennent de Slither ; les features statiques aussi. La
   fusion hybride est donc avantagée par construction, et les scores absolus ne mesurent pas une
   capacité de généralisation à une vérité indépendante.
4. **Pas d'Op2Vec pré-entraîné** : l'article de base utilise des vecteurs d'opcodes appris sur un
   large corpus ; ici l'embedding est appris de zéro sur 8 047 contrats.
5. **Pas de GPU** : PyTorch installé en version CPU ; un entraînement plus long n'était pas
   compatible avec le budget de la machine.
6. **Un seul run par configuration** (seed 42) : pas d'intervalle de confiance sur les métriques.
7. **Classes rares** : `unchecked` (1 357 positifs train) et `access_control` (1 717) sont moins
   représentées ; le multi-label en souffre davantage.

---

## 9. Reproductibilité

```powershell
# Bi-LSTM binaire
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task reentrance --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 30

# Multi-label (encodeur initialisé depuis le binaire)
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task multilabel --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 35 `
  --init-from models\bilstm_reentrance.pt

# Évaluation au format d'échange
.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions/bilstm_test.csv --seuil 0.38

# Fusion hybride
.venv\Scripts\python.exe scripts_b\hybrid_fusion.py

# Démo
.venv\Scripts\streamlit.exe run app.py
```

Toutes les métriques citées proviennent de fichiers versionnés dans `baselines/` et
`predictions/` ; aucune valeur n'est saisie à la main.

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


---

# Revue du dépôt et plan de travail — 13 décembre 2026

## Périmètre et attribution

Référence examinée : `main` au commit `252466a`. Les sept commits de l'historique
accessible sont attribués à MAITO465. Les mentions « A » et « B » décrivent des blocs
de travail ; Git ne permet pas d'identifier une autre personne derrière ces blocs.
Le compte connecté dispose de WRITE sur le dépôt. Aucun ancien code local n'a été remplacé.

## Ce qui existait avant cette intervention

| Commit | Contribution observable |
|---|---|
| 143c279 | Premier commit : dataset v2, scripts données/Slither/baselines, résultats, prédictions, documentation A et documents PDF |
| 3dcf283 | Retrait des deux PDF scientifiques ; exclusion du dossier articles |
| 03edf7f | Retrait des deux PDF de répartition ; le message indique une conservation locale, invérifiable depuis Git |
| 06205da | Retrait du prompt A ; conservation locale annoncée, invérifiable depuis Git |
| 52c1daa | Bi-LSTM binaire et multi-label, artefacts, fusion et ablations, démo Streamlit, documentation B |
| 9f2a67f | Réparation du cumul external_metrics.csv |
| 252466a | Rapport A+B assemblé, diapositives B et script d'assemblage |

Les PDF supprimés restent dans l'historique Git. Leur retrait de la branche courante
n'est pas un effacement de l'historique.

## Comparaison avec le PDF initial et nos recommandations

| Plan initial | État réel au commit de référence | Conclusion |
|---|---|---|
| Cinq rôles P1–P5 ; six personnes évoquées en discussion | README : deux personnes A/B | Réorganisation déjà opérée ; effectif réel à confirmer entre membres |
| final.csv + ScrawlD + Slither | Dataset principal Slither/Hugging Face, 11 497 contrats ; final.csv conservé comme expérience historique | ScrawlD non intégré |
| Op2Vec Skip-Gram + Bi-LSTM fidèle à Demir | Embedding appris dans PyTorch + Bi-LSTM compact ; pas de reproduction fidèle Op2Vec | Variante du modèle, pas reproduction de l'article |
| Huit classes ScrawlD envisagées | Quatre groupes de détecteurs : reentrance, arithm, unchecked, access_control | Définition de la tâche modifiée |
| ARTHM = overflow/underflow dans ScrawlD | arithm = divide-before-multiply | Cette classe mesure un risque d'arrondi/précision, pas les débordements |
| Réentrance | Inclut reentrancy-benign | Les signaux regroupés n'ont pas tous une conséquence exploitable |
| Slither, Mythril, SmartCheck | Slither uniquement, 59 succès sur 250 sources échantillonnées | Comparaison multi-outils non réalisée ; échecs et versions limitent le benchmark |
| RF, XGBoost, SVM | Présents, CV et multi-label aussi | Travail substantiel déjà livré |
| Splits communs sans fuite | Aucun ID commun ; dédoublonnage exact bytecode/opcodes | Les clones proches/familles de contrats ne sont pas contrôlés |
| Fusion évaluée par ablation | Ablation explicite, fuite directe documentée | La source commune des labels et features persiste |
| Rapport pour source ou bytecode | Démo initiale : opcodes uniquement, saisie statique manuelle | Bytecode et export ajoutés dans cette intervention ; source Solidity non prise en charge |
| Évaluation indépendante des outils producteurs de labels | Absente | Les scores mesurent l'accord avec Slither, pas une vérité terrain indépendante |

Le retrait de n_reentrance et n_detecteurs_total ne suffit pas à établir une évaluation
indépendante. severite_max est calculée à partir de toutes les alertes, y compris celles
de réentrance : elle peut encore transporter une information dérivée du label cible.
La fusion est entraînée sur les scores du modèle de base sur son propre train ; un vrai
stacking doit employer des prédictions hors pli ou un ensemble dédié au méta-modèle.
Le rapport doit conserver ces réserves, y compris pour l'ablation dite « honnête ».

## Corrections réalisées

- Inférence extraite dans scripts_b/inference.py, utilisable sans Streamlit.
- Scores binaire et multi-label conservés séparément ; chaque classe utilise le seuil de son checkpoint.
- La fusion reçoit exclusivement le score du Bi-LSTM binaire avec lequel elle a été entraînée,
  et expose son propre seuil (0,31 dans l'artefact fourni).
- Fusion activée seulement si l'utilisateur confirme disposer des résultats statiques ;
  aucune assimilation silencieuse entre données absentes et absence d'alerte.
- Nettoyage des opérandes PUSH pour respecter la représentation d'entraînement ; ajout de
  l'entrée bytecode et export du rapport JSON, avec temps et couverture des tokens.
- Contrôle du vocabulaire lors du transfert d'embeddings entre checkpoints.
- Contrôles supplémentaires des temps, IDs et seuils de l'évaluateur existant.
- Restauration des opcodes depuis une révision Hugging Face fixe, avec manifeste local SHA-256,
  vérification des longueurs et sans régénérer les splits ni les résultats historiques.
- Vérification automatisée des splits et de tous les CSV de prédictions ; recalcul des principales
  métriques avec les seuils publiés ; intervalles bootstrap à 95 % (1 000 réplications, seed 42).
- Tests de régression sur les vrais checkpoints et la démo ; workflow CI pour un clone neuf.

## Résultats vérifiés

Les nombres ci-dessous proviennent du recalcul de scripts/12_verify_repository.py sur les
prédictions existantes. Ce ne sont pas de nouveaux entraînements.

| Réentrance — test v2 | F1 | Intervalle bootstrap 95 % |
|---|---:|---:|
| XGBoost | 0,906 | [0,891 ; 0,920] |
| Bi-LSTM | 0,752 | [0,731 ; 0,773] |
| Fusion hors réentrance | 0,839 | [0,821 ; 0,856] |

Ces intervalles supposent des observations indépendantes par contrat et ne corrigent ni
les clones proches, ni le bruit des labels, ni le choix antérieur des expériences après
consultation du test. Le gain hybride sur Bi-LSTM ne dépasse pas la baseline XGBoost.
Le vocabulaire et les poids livrés restent inchangés ; les métriques originales restent archivées.

## Plan de travail ordonné et critères de fin

| Priorité | Travail | Critère de fin | État |
|---|---|---|---|
| 1 | Corriger la démo, les scores/seuils et les contrôles d'entrée | Tests des deux checkpoints et de la fusion réussis | Réalisé |
| 2 | Rendre les données d'entraînement récupérables | 11 497 fichiers d'opcodes et contrôle des longueurs | Réalisé : 11 497 fichiers restaurés |
| 3 | Recalculer et auditer les résultats disponibles | IDs alignés, zéro chevauchement, métriques cohérentes | Réalisé |
| 4 | Documenter le vrai périmètre et les limites | Écarts au plan expliqués, aucune affirmation de reproduction fidèle | Réalisé |
| 5 | Créer une évaluation indépendante | Corpus positif ET négatif, sources et familles documentées | Diagnostic CGT réalisé sur 123 contrats ; extension et contrôle des familles restent à faire |
| 6 | Refaire le stacking | Prédictions hors pli ; supprimer aussi la sévérité issue des alertes cibles ; sélection sur validation | À entraîner après fixation du nouveau protocole |
| 7 | Reproduire Op2Vec puis comparer les variantes | Code/article complet vérifiés, corpus embedding distinct, versions fixées, plusieurs seeds | Non réalisé ; le modèle actuel est une variante |
| 8 | Élargir la comparaison statique | Environnement avec compilateurs compatibles, taux de succès et temps bout en bout comparables | Non réalisé : sorties Mythril/SmartCheck absentes |

Ne pas ajouter des couches profondes ou des classes uniquement pour augmenter le périmètre.
La priorité scientifique est la qualité des labels et la validité du test. Les prolongements 5–8
restent des expériences distinctes. Le diagnostic externe ci-dessous constitue une première
évaluation indépendante des labels Slither, sans établir une validation générale du système.


## Diagnostic externe indépendant des labels Slither — CGT

Source : [Consolidated Ground Truth](https://github.com/gsalzer/cgt), révision
`f8cd72cf7fbbfebc809c454667eee271706a4b2b`. Ses auteurs décrivent des évaluations
manuellement vérifiées, positives et négatives. Le protocole retient SWC-107, écarte
les annotations contradictoires d'un même bytecode, tire au plus 64 exemples de chaque
label avec seed 42, puis exclut les correspondances exactes de bytecode/opcodes avec
les 11 497 contrats internes et les doublons de l'échantillon. Les familles de clones
proches ne sont pas contrôlées. Le code téléchargé reste en cache local, non versionné.

Sur 128 candidats, 5 exclus et 123 évalués (59 positifs), avec le checkpoint binaire
inchangé et son seuil 0,38 choisi antérieurement sur la validation interne :

| Mesure | Valeur |
|---|---:|
| Précision | 0,400 |
| Rappel | 0,305 |
| F1 | 0,346 |
| ROC-AUC | 0,479 |
| TN / FP / FN / TP | 37 / 27 / 41 / 18 |

Fichiers : `scripts/14_external_cgt.py`, `predictions/cgt_reentrance_external.csv`,
`baselines/cgt_external_metrics.json`. Aucune sélection de seuil sur ces labels externes.
Ce diagnostic est défavorable à la généralisation du Bi-LSTM livré. Il ne permet pas
à lui seul d'attribuer la baisse à un facteur précis : CGT utilise ici du bytecode de
création, sa population diffère de HF et SWC-107 n'est pas exactement le groupe Slither
incluant la réentrance bénigne. L'échantillonnage équilibré ne mesure pas la prévalence réelle.
La fusion n'est pas évaluée sur CGT, faute de features Slither comparables. Il faut donc
conserver ce résultat négatif dans le rapport et éviter toute revendication d'audit fiable.

## Journal des vérifications finales

- 15 tests réussis sous Windows, Python 3.13.5, PyTorch 2.15.0+cpu, scikit-learn 1.9.1.
- Démo vérifiée avec AppTest, avec et sans contexte statique, sur les vrais artefacts.
- Parité du lecteur rapide avec pyevmasm testée sur les 256 octets isolés et des
  séquences pseudo-aléatoires, dont des PUSH incomplets.
- 23 CSV internes vérifiés, zéro chevauchement des IDs et zéro fichier d'opcodes manquant.
- Checkpoints rejoués sur les 2 300 contrats de test : écart maximal inférieur à 1e-6
  pour chaque modèle et la fusion (`docs/replay_results.json`).
- Contrôle externe CGT exécuté ; les scores et décisions restent distincts du test v2.
- Compilation Python et contrôle des espaces Git réussis.
- Workflow GitHub Actions ajouté ; son exécution distante reste à observer après publication.
- Le lecteur pyevmasm historique utilise le fork Istanbul : les opcodes plus récents
  ne sont pas correctement représentés. Le lecteur rapide conserve cette limite pour
  rester compatible avec les poids entraînés ; une migration imposerait de reconstruire
  les données et de réentraîner les modèles.


---

# Démarrage des trois travaux de recherche — 13 décembre 2026

Les commits 288a956, 35d43d3 et 02b49b5 ont été poussés sur la branche
`fix/reproducibility-and-inference`. La CI de cette publication a réussi.

## 1. Fusion à partitions disjointes

`scripts/15_hybrid_holdout.py` réentraîne le Bi-LSTM sur les 8 047 contrats du train.
La validation est divisée en sélection du modèle de base, entraînement du méta-modèle
et calibration des seuils. Aucun de ces ensembles ne sert à entraîner les poids du Bi-LSTM.
La fusion conserve uniquement n_arithm, n_unchecked et n_access_control ;
n_reentrance, n_detecteurs_total et severite_max sont exclus. Le méta-modèle est
une régression logistique standardisée ajustée exclusivement sur meta_fit.

Exécution : 3 epochs, seed 42.
Partitions : {'train': 8047, 'test': 2300, 'base_selection': 383, 'meta_fit': 383, 'calibration': 384}.

| Modèle | F1 test interne | Seuil calibration |
|---|---:|---:|
| bilstm | 0.731 | 0.44 |
| static_only | 0.518 | 0.31 |
| hybrid | 0.736 | 0.41 |

Gain de F1 : 0.0057, intervalle bootstrap apparié 95 % [-0.0064 ; 0.0169].
Cet intervalle contient zéro : cette expérience ne démontre pas un gain robuste.

Le test interne a déjà été consulté lors des travaux précédents : cette expérience reste
exploratoire. Les compteurs hors cible et les labels viennent toujours de Slither ;
les partitions disjointes ne corrigent ni le bruit des labels ni les familles de clones proches.

## 2. Reproduction de la référence Op2Vec + Bi-LSTM

Référence primaire : [dépôt des auteurs](https://github.com/miralab-ai/blockchain-vulnerability-detection),
révision `7a2f33943a65ef95852e7faf37c6a9d43b1a5eed`.
Le runner scripts/16_demir_reference.py cible les cellules 18–29 du notebook,
avec embeddings fournis gelés, Bi-LSTM de 100 unités, softmax, Adam, batch 16,
longueur 14 638 et 10 epochs pour le profil notebook. Les hashes des trois fichiers
sources sont enregistrés dans l’audit.

Le filtre du notebook retient 247 lignes : {'clean': 133, 'reentrancy': 114}.
Elles représentent 122 séquences normalisées uniques.
Chevauchements de séquences : {'train_val': 8, 'train_test': 9, 'val_test': 8}.
Les vecteurs ont 75 entrées de dimension 100.
L’index zéro est PUSH, alors que mask_zero=True.

L’itération positionnelle après filtrage corrige une erreur d’index du notebook sans
changer les lignes sélectionnées. Le profil smoke a entraîné une epoch sur une version
tronquée, uniquement pour vérifier l’exécution. Keras 3 avec le backend torch émet
des avertissements sur le masquage : son équivalence n’est pas validée.
Le profil notebook impose donc --backend tensorflow. Le téléchargement de TensorFlow
a échoué par timeout sur cette machine ; aucune reproduction complète ni confirmation
du chiffre de 96 % n’est annoncée. Le corpus séparé des 15 000 contrats utilisé pour
entraîner Skip-Gram n’est pas fourni : réutiliser vectors_v2.kv ne reproduit pas cette étape.

## 3. Évaluation externe et comparaison des outils

Source : [Consolidated Ground Truth](https://github.com/gsalzer/cgt), révision
`f8cd72cf7fbbfebc809c454667eee271706a4b2b`. Ses auteurs décrivent des labels
manuellement vérifiés ; ils ne proviennent pas de nos propres audits.
Le benchmark étendu exclut les exemples du premier diagnostic ainsi que les correspondances
exactes avec les données internes. Les désaccords d’annotations sont exclus.

Sélection : {'sampled': 247, 'excluded': 13, 'previous_diagnostic_excluded': 123}.

| Modèle | N | Positifs | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| bilstm_original | 234 | 37 | 0.103 | 0.336 |
| bilstm_holdout_v3 | 234 | 37 | 0.132 | 0.342 |
| xgboost | 234 | 37 | 0.102 | 0.632 |

Les seuils sont choisis sur validation interne, jamais sur CGT. XGBoost est réentraîné
avec la version installée, sans supposer que ses poids sont ceux de l’expérience historique.
SWC-107 diffère du groupe Slither qui inclut la réentrance bénigne ; les distributions
et le bytecode de création diffèrent également. Les faibles scores ne permettent pas
d’isoler une cause unique, mais empêchent de revendiquer une généralisation fiable.

### Comparaison statique appariée

Slither 0.11.6 et Solidity 0.8.19 ont passé un smoke test sur un petit contrat local.
Solidity 0.4.26 fonctionne aussi. SmartCheck 2.0.1 fonctionne avec un JRE 8 isolé ;
le Java système n’a pas été modifié. Les exécutables et archives sont vérifiés par SHA-256
et restent dans .tools/. scripts/20_prepare_static_tools.py reproduit cette préparation Windows.
SmartCheck ne contient pas de règle explicite SOLIDITY_REENTRANCY : la comparaison porte
sur les appels non vérifiés (SWC-104), avec une correspondance explicite des règles.
Mythril reste absent ; les distributions WSL présentes ne démarrent pas car leurs disques
virtuels sont introuvables. Aucun chiffre Mythril n’est inventé.

| Outil | Succès / tentatives | N apparié | F1 SWC-104 |
|---|---:|---:|---:|
| slither | 16 / 16 | 16 | 0.667 |
| smartcheck | 16 / 16 | 16 | 0.667 |

Ce diagnostic statique est petit et sélectionné pour la compatibilité du compilateur.
Les labels CGT portent sur des contrats et les outils analysent les fichiers ; les règles
ne sont pas strictement équivalentes. Le temps inclut le lancement des outils. Les erreurs
sont comptées séparément et ne deviennent jamais des labels négatifs. Les temps ont été
mesurés pendant un entraînement CPU concurrent ; ils ne constituent pas un benchmark isolé.

## Vérification et suite scientifique

21 tests ont passé localement : partitions disjointes, features autorisées, normalisation
de référence, gestion du padding, checkpoints et démo. Les résultats expérimentaux complets
sont dans experiments/ ; les données brutes et outils tiers restent en cache local.
Restent : reproduction complète sous TensorFlow compatible, corpus Op2Vec original,
plusieurs seeds pour la fusion, contrôle des familles de clones et benchmark statique élargi.
Ces étapes ne sont pas déclarées terminées par le seul ajout de scripts.


---

# Validation finale des expériences — 14 décembre 2026

Les trois procédures de validation exécutables sont terminées : rejeu du classifieur
de référence, campagne à trois seeds et évaluation externe avec contrôle des clones.
Les résultats négatifs font partie du bilan. Ils ne sont pas remplacés par les scores
historiques plus favorables.

## 1. Rejeu de référence Op2Vec + Bi-LSTM

Le notebook publié par les auteurs de Demir et al. a été rejoué avec leurs vecteurs
Op2Vec gelés, un Bi-LSTM de 100 unités, Adam, batch 16, 10 epochs et une limite
de 14 638 indices avant masquage. La révision des sources et leurs SHA-256 figurent
dans `experiments/validation_v4/reference/audit.json`.

L’environnement TensorFlow 2.22.0 / Keras 3.16.0 est isolé de l’environnement PyTorch.
Le téléchargement du wheel est vérifié par SHA-256. Les adaptations comprennent
l’itération positionnelle corrigeant le filtrage du notebook et la compaction des
indices masqués. La compaction conserve l’ordre des tokens non masqués après la
troncature originale ; un contrôle TensorFlow vérifie sorties et gradients.
Le mélange des mini-batches est déterministe (NumPy, seed 42) ; il ne prétend pas
reconstituer un état aléatoire non publié par les auteurs.

Résultat : accuracy **100.0% sur 50 lignes**.
Ce résultat a été recalculé indépendamment à partir du checkpoint et des 50
prédictions sauvegardées, avec contrôle de l’agrégation sur tous les mini-batches.

**Interprétation :** les 247 lignes sélectionnées ne représentent que 122 séquences
normalisées uniques, et des séquences sont communes à train et test. Le masquage
de l’index zéro masque aussi PUSH. Cette accuracy élevée ne prouve aucune capacité
de généralisation. Elle ne constitue pas une confirmation du chiffre de 96 % de
l’article sur un protocole identique.

**Limite matérielle restante :** le corpus séparé de 15 000 contrats qui a servi
à entraîner les embeddings n’est pas publié. Le classifieur à vecteurs fournis est
rejoué ; l’entraînement original complet de Skip-Gram n’est pas reproductible avec
les ressources disponibles. Cette distinction figure dans le statut machine.

## 2. Validation de la fusion sur trois seeds

Les 11,497 contrats ont été répartis en 6,483 groupes heuristiques.
**576 groupes** avaient des membres dans plusieurs anciennes partitions.
La nouvelle répartition utilise des folds de groupes : un groupe ne traverse jamais
les rôles train, sélection du modèle de base, méta-entraînement, calibration et test.
La stratification porte sur la réentrance ; les proportions de lignes sont donc
approximatives. Ces validations ne couvrent pas toutes les classes multi-label.

La méthode enlève uniquement les métadonnées CBOR Solidity reconnues, propose des
candidats par MinHash/LSH (128 permutations, seed 42, seuil candidat 0,8), puis
vérifie un Jaccard d’au moins 0,9 sur les ensembles de 8-grammes d’opcodes hachés.
Les composantes connexes définissent les groupes. La méthode est conservatrice
et approximative ; elle ne garantit pas de retrouver tous les clones sémantiques.

| Rôle | Contrats | Positifs | Groupes |
|---|---:|---:|---:|
| base_selection | 373 | 136 | 177 |
| calibration | 371 | 134 | 225 |
| meta_fit | 371 | 134 | 224 |
| test | 2585 | 1165 | 1037 |
| train | 7797 | 2835 | 4820 |

Les seeds **7, 21 et 42** utilisent exactement les mêmes partitions, 3 epochs
et 256 opcodes. Elles sont toutes publiées ; aucune meilleure seed n’est retenue.
La fusion utilise uniquement n_arithm, n_unchecked et n_access_control. Ses poids
sont appris sur meta_fit et les seuils sur calibration. Les colonnes de réentrance,
le total des détecteurs et la sévérité globale sont exclus.

| Modèle | F1 moyen | Écart-type entre seeds |
|---|---:|---:|
| bilstm | 0.808 | 0.018 |
| hybrid | 0.803 | 0.025 |
| static_only | 0.452 | 0.000 |

static_only désigne une régression sur les trois compteurs hors cible,
pas une mesure de Slither comme analyseur de réentrance.

Gain moyen de fusion : **-0.0052**, intervalle bootstrap hiérarchique 95 %
**[-0.0424 ; +0.0198]**, avec rééchantillonnage des seeds et des groupes.
**Conclusion : aucun gain robuste de la fusion n’est démontré.** Trois seeds
ne suffisent pas à estimer précisément toutes les sources de variance.

Les scores ne sont pas directement comparables aux anciens tests : les partitions
et la représentation nettoyée ont changé. Le corpus et ses résultats avaient déjà
été examinés : la répartition v4 reste une validation exploratoire, pas un test aveugle.

## 3. Généralisation externe et contrôle des clones

Le sous-ensemble CGT SWC-107 disponible contient 1246 bytecodes uniques après exclusion
de 143 identifiants dont les annotations se contredisent.
Aucun quota de classes ni sélection fondée sur les prédictions n’est appliqué.
Les métadonnées sont nettoyées comme pour les données internes. Les correspondances
proches avec le corpus interne, les séquences externes identiques et les labels
contradictoires pour une entrée identique sont écartés et consignés.

Cohorte finale : **1162 contrats**, dont **93 positifs**,
répartis en **1073 groupes** pour les intervalles d’incertitude.

| Modèle | F1 | Rappel | ROC-AUC | Intervalle F1 par groupes |
|---|---:|---:|---:|---|
| bilstm_seed_7 | 0.113 | 0.387 | 0.448 | [0.080 ; 0.146] |
| bilstm_seed_21 | 0.086 | 0.183 | 0.459 | [0.043 ; 0.126] |
| bilstm_seed_42 | 0.076 | 0.161 | 0.415 | [0.038 ; 0.116] |
| xgboost | 0.136 | 0.215 | 0.643 | [0.083 ; 0.197] |

Les seuils restent ceux de la calibration interne. Le modèle XGBoost utilise
les n-grammes entraînés sur le train groupé et ses paramètres fixes documentés.
Les labels externes ne servent ni à ajuster les modèles ni à sélectionner leurs seuils.
Le prédicteur naïf issu de la classe majoritaire du train obtient une accuracy de 0.920
et un F1 nul : l’accuracy seule serait particulièrement trompeuse sur cette cohorte.

**Conclusion : la généralisation externe reste faible.** La définition SWC-107,
la population historique de CGT et le bytecode de création diffèrent du contexte
d’apprentissage. Ces différences et les limites des labels empêchent d’attribuer
la baisse à une cause unique. La fusion n’est pas évaluée sur CGT, faute de features
statiques comparables. L’ancien diagnostic Slither/SmartCheck sur 16 sources SWC-104
reste un diagnostic exploratoire distinct.

## Contrôles et état de clôture

- 30 tests passent localement ; les contrôles de masquage TensorFlow et de gradients sont exécutés.
- Les prédictions, seuils, splits et hashes des artefacts sont vérifiés indépendamment.
- Les trois workflows disponibles sont terminés, avec des résultats positifs et négatifs conservés.
- L’entraînement original des embeddings reste non reproduit, faute du corpus publié.
- Les résultats ne justifient ni un avantage de la fusion ni une fiabilité générale du détecteur.

Le livrable académique peut présenter un prototype reproductible et une analyse
critique fondée sur ces expériences. Les limites documentées ne doivent pas être
remplacées par une affirmation de détection fiable sur tout contrat inconnu.

## Reproduire les validations

```powershell
python -m pip install -r requirements-research.txt
python scripts/11_restore_opcodes.py
python scripts/22_build_clone_groups.py
python scripts/24_multi_seed_validation.py
python scripts/25_external_clone_validation.py
py -3.12 -m venv .venv-tf
python scripts/23_download_reference_runtime.py # secours au téléchargement standard, Windows/Python 3.12
.venv-tf\Scripts\python -m pip install .tools/tensorflow_wheel/tensorflow-2.22.0-cp312-cp312-win_amd64.whl -r requirements-demir-tensorflow.txt
.venv-tf\Scripts\python scripts/16_demir_reference.py --profile notebook --backend tensorflow --compact-masked --output experiments/validation_v4/reference
.venv-tf\Scripts\python scripts/27_verify_reference_predictions.py
python scripts/26_finalize_validation.py
```

Le téléchargement de secours ci-dessus cible Windows et Python 3.12. Sur un autre OS,
installer directement requirements-demir-tensorflow.txt avec le Python compatible.
Le lanceur py doit désigner une installation Python 3.12 ; un chemin explicite convient aussi.

Pour vérifier les preuves déjà versionnées sans réentraîner :

```powershell
python scripts/26_finalize_validation.py --check-only
```

Sources : [code des auteurs Demir](https://github.com/miralab-ai/blockchain-vulnerability-detection),
[CGT](https://github.com/gsalzer/cgt), [documentation MinHash/LSH](https://ekzhu.com/datasketch/lsh.html).


---

# Évaluation de données manuelles supplémentaires — 17 décembre 2026

Pour tester si des labels manuels améliorent le transfert, nous avons utilisé
le [jeu de Salzano et al.](https://link.springer.com/article/10.1007/s10664-026-10867-7)
à la révision `da079440bf2cf4fd803c864ef29aeea8a3da50c3`. Le sous-ensemble
réel SmartBugs Results a été désigné comme test avant la lecture de ses labels
et avant l'entraînement du nouveau candidat. Son protocole est dans
`experiments/salzano_transfer_v1/protocol.json`.

Les sources de développement SmartBugs Curated et ZEUS ont été comparées aux
sources du test et aux **779** sources de développement déjà disponibles.
Les annotations manuelles ont priorité sur leurs clones proches antérieurement
étiquetés. Après les exclusions, le candidat utilise **577 sources manuelles**,
dont **34 positives**, ainsi que **742 sources antérieures**, dont **90 positives**.
Son seuil **0,55** vient de prédictions hors pli sur les seules sources manuelles
de développement. Le test retient **1 126 sources réelles** après contrôle
approximatif des clones et des chevauchements avec l'ancien développement,
dont **34** annotées réentrantes. Les sources brutes restent dans un cache local
non versionné ; les identifiants, hashes, exclusions et prédictions sont versionnés.

| Sur les 1 126 sources réelles | Ancien modèle | Candidat avec labels manuels |
|---|---:|---:|
| TP / FP / FN / TN | 10 / 8 / 24 / 1 084 | 17 / 18 / 17 / 1 074 |
| Précision | 0,556 | 0,486 |
| Rappel | 0,294 | 0,500 |
| F1 | 0,385 | 0,493 |
| Balanced accuracy | 0,643 | 0,742 |
| AUC | 0,810 | 0,783 |
| Average precision | 0,338 | 0,324 |

Le candidat retrouve **7 positifs supplémentaires**, mais ajoute **10 fausses
alertes**. Le gain F1 apparié est **+0,108**, avec intervalle bootstrap à 95 %
**[-0,021 ; +0,250]** : il n'est pas établi avec précision. Le gain de balanced
accuracy est **+0,098** avec intervalle **[+0,039 ; +0,171]**, sous l'hypothèse
que les sources retenues sont indépendantes après le contrôle de clones.
L'AUC et l'average precision diminuent : le classement des contrats par score
ne s'améliore pas. Le candidat prédit positifs tous les cas déjà signalés par
l'ancien modèle et ajoute seulement les 17 alertes ci-dessus.

Un diagnostic **postérieur** choisit un autre seuil pour l'ancien modèle sur
540 sources manuelles qui ne sont pas proches de son ancien développement
(16 positives). Au seuil 0,65, l'ancien modèle obtient F1 **0,491** sur le
nouveau test, presque le F1 **0,493** du candidat. Cette comparaison a été
décidée après l'ouverture du test ; elle explique que le gain F1 observé
provient surtout du compromis de seuil, sans constituer une nouvelle
validation indépendante.

Sur les anciens corpus, **38 des 68** sources CGT sont proches du nouveau
développement manuel. Sur les **30** autres, les deux modèles ont les mêmes
décisions ; le gain apparent sur les 68 ne peut pas être interprété comme un
transfert indépendant. Sur Fürst, la balanced accuracy passe de **0,625** à
**0,500** ; sur RSD, de **0,557** à **0,545**. Ces corpus avaient déjà été
consultés et servent seulement de contrôles exploratoires.

**Décision :** le candidat n'est pas intégré à la démo. L'ajout de données
manuelles améliore le rappel au seuil fixé, mais n'apporte pas ici la preuve
d'une meilleure discrimination générale. Le test réel a seulement 34 positifs,
la définition de réentrance peut différer entre corpus et les clones sont
détectés par une méthode approximative. Un prochain essai crédible exige plus
de positifs manuels variés pour le développement et une nouvelle cohorte
gardée à l'écart de tous les choix du modèle.

Reproduction, après récupération du dépôt tiers à sa révision figée (les
autres caches de corpus du projet doivent aussi être présents) :

```powershell
git clone --filter=blob:none --sparse https://github.com/fsalzano/Empirical-Analysis-of-Vulnerability-Detection-Tools-for-Solidity-Smart-Contracts.git .tools/salzano
git -C .tools/salzano checkout da079440bf2cf4fd803c864ef29aeea8a3da50c3
git -C .tools/salzano sparse-checkout set csvs contracts/smartbugs_curated contracts/zeus_safe_contracts contracts/zeus_vulnerable_contracts contracts/sb_results_contracts
python scripts/69_prepare_salzano_transfer.py
python scripts/70_train_salzano_manual.py
python scripts/71_score_salzano_holdout.py
python scripts/72_salzano_threshold_diagnostic.py
python scripts/73_salzano_prior_corpora_check.py
```


---

# Partie III — Modèle retenu, validation externe et plateforme locale

## 1. Ce que nous avons entraîné nous-mêmes

Le projet a entraîné des **modèles propres** sur les données du module :
Random Forest, XGBoost et SVM à partir de n-grammes d'opcodes, puis un
Bi-LSTM sur les séquences d'opcodes. Il a également testé une fusion du
Bi-LSTM avec des caractéristiques statiques. Ces modèles sont distincts des
checkpoints Hugging Face évalués plus tard.

Le corpus v2 contient **11 497 contrats uniques**, répartis en 8 047
contrats d'entraînement, 1 150 de validation et 2 300 de test, sans contrat
identique dans plusieurs partitions. Les labels `reentrance`, `arithm`,
`unchecked` et `access_control` sont dérivés de sorties Slither : cette
origine rend le test interne utile pour la reproductibilité, mais ne
constitue pas une vérité indépendante sur l'exploitabilité.

Le Bi-LSTM binaire a un embedding de 64 dimensions, une couche bidirectionnelle
de taille cachée 96 par direction, un dropout de 0,3, un pooling moyen et
maximal, puis une sortie binaire. Il voit **256 opcodes** par contrat après
échantillonnage uniforme ; la plupart des séquences sont plus longues. Les
paramètres ont été ajustés pendant trois epochs sur CPU avec AdamW
(`lr=0,001`, `weight_decay=0,0001`), batch 64, `BCEWithLogitsLoss` pondérée
et clipping du gradient à 1,0. Le seuil vient de la validation, pas du test.
Dans l'expérience initiale, il atteint F1 **0,752** sur le test interne ;
XGBoost atteint **0,906** sur la même cible et le même test. La variante
multi-label possède cinq sorties indépendantes, dont les résultats par classe
sont détaillés en partie II.

La validation plus stricte v4 a répété l'entraînement pour les seeds
**7, 21 et 42**, avec séparation par groupes de contrats proches et rôles
distincts pour l'entraînement, le choix de modèle, la calibration et le
test. Sur **2 585 exemples de test** et 1 037 groupes, le F1 moyen du
Bi-LSTM est **0,808** ; la fusion avec les trois caractéristiques statiques
hors réentrance donne **0,803**. Le gain de la fusion n'est pas robuste entre
les seeds. Les fichiers de référence sont
`experiments/validation_v4/protocol.json` et
`experiments/validation_v4/multi_seed_summary.json`. Le corpus original
distinct de 15 000 contrats utilisé pour apprendre l'Op2Vec de l'article
n'est pas publié ; sa reproduction intégrale n'a pas été affirmée.

## 2. Pourquoi un modèle spécialisé supplémentaire

Les bons scores internes sur labels Slither ne se transposent pas de façon
fiable aux contrats externes. Pour améliorer le **triage sur code Solidity**,
nous avons téléchargé et évalué le checkpoint
[SmartBERTv2](https://huggingface.co/FrancoMorales1/SmartBERTv2-Vulnerability-Detection),
déjà pré-entraîné et ajusté par ses auteurs. **Nous n'avons pas entraîné ni
réentraîné SmartBERTv2.** Il classe chaque fonction dans cinq classes,
dont « Re-entrancy » et « Safe ». Nous retirons les commentaires, formatons
la fonction comme décrit par sa carte, limitons l'entrée à 510 tokens et
utilisons le modèle ONNX sur CPU. Une source est signalée si au moins une
fonction reçoit la classe réentrance.

Le checkpoint [TrustChainAI](https://huggingface.co/emekaphilians/trustchainai-codebert)
a aussi été testé comme comparateur. Il lit le début du contrat dans une
fenêtre de 512 tokens et n'a pas été retenu pour la décision principale :
sur trois grandes sources positives BlockBench, les fonctions annotées
commencent bien après cette fenêtre. Il peut désormais être sélectionné
comme sortie comparative dans la plateforme. Le pilote NVIDIA Decision 8B
reste un autre comparateur archivé ; il n'est pas nécessaire à la détection locale.

## 3. Analyse statique ajoutée à SmartBERTv2

La décision expérimentale de la démonstration est : **alerte SmartBERT ET
interaction externe plausible repérée par `call_graph_gate_v2` dans la
source**. Le filtre repère un appel direct, une création de contrat, un
callback typé ou un helper local menant à une interaction externe. Il est
approximatif et opère au niveau du fichier : il peut confirmer une alerte
pour une autre fonction que celle signalée par SmartBERT. La plateforme
affiche donc séparément le score du modèle, la fonction la mieux classée et
les fonctions d'interaction externe. Une alerte reste une demande d'audit
humain, pas une preuve de faille.

| Cohorte | SmartBERT seul | SmartBERT + filtre statique | Limite majeure |
| --- | --- | --- | --- |
| RSD, 71 positifs / 72 négatifs | 61 TP, 42 FP, F1 **0,701** | 61 TP, 40 FP, F1 **0,709** | Cohorte déjà consultée pendant le projet. |
| BlockBench v2, 3 sources positives / 97 négatives | 3 TP, 21 FP, F1 descriptif **0,222** | 3 TP, 15 FP, F1 descriptif **0,286** | Trois positifs seulement ; labels négatifs sans référence d'audit par fichier. |

Ces résultats ont servi à choisir la règle : ils ne sont pas une validation
indépendante de la règle choisie. Sur BlockBench, SmartBERT reconnaît 3/3
**fichiers** positifs, mais une vérification postérieure des fonctions
annotées n'en classe que 2/3 comme réentrantes. Aucun score externe F1
**0,85** n'a été démontré. Protocoles, hashes et prédictions figurent dans
`experiments/hf_specialists_v1/`, `experiments/blockbench_hf_v1/` et
`experiments/hybrid_strategy_v1/`.

## 4. Plateforme et LLM explicatif

La plateforme principale est composée d'un site Next.js (`web/`) et d'une
API FastAPI (`api_platform.py`). Elle permet la création de comptes,
la connexion, un fil d'audit, le dépôt ou collage de code `.sol`,
l'analyse CPU, l'historique SQLite, l'export JSON, l'explication et le chat
attaché à une analyse. Le frontend communique avec l'API par un proxy
Next.js sur la même origine ; la session est signée et conservée dans un
cookie HTTP-only. L'ancienne interface `app_platform.py` reste un prototype
Streamlit utilisable séparément.
Le code source, les résultats et les messages sont conservés dans
`.tools/audit_platform.sqlite`, ignoré par Git. Les mots de passe sont
salés et hachés avec PBKDF2-HMAC-SHA256 ; les requêtes SQL sont paramétrées.
Il s'agit d'un prototype académique pour accès local, pas d'un service
multi-utilisateur exposé à Internet.

Le module NVIDIA est **optionnel** et intervient **après** la détection.
Le modèle par défaut est `nvidia/nemotron-3.5-lightning-30b-a3b`,
configurable par `NVIDIA_CHAT_MODEL`.
Une action explicite envoie à l'API NVIDIA Chat Completions le résultat, des extraits
limités de fonctions pertinentes et jusqu'à trois passages retrouvés par
recherche lexicale dans la documentation versionnée du projet. Ce RAG local
léger ne nécessite ni embeddings ni base vectorielle. Le LLM
explique les observations et répond aux questions, mais ne modifie pas la
classification. Sans `NVIDIA_API_KEY`, l'analyse, l'historique et l'export
fonctionnent ; les boutons d'explication et de chat indiquent la
configuration manquante. L'intégration a été vérifiée avec un transport
simulé et par un appel NVIDIA réel sur un contrat synthétique. **La qualité
des explications sur les contrats réels de l'utilisateur n'a pas été
évaluée.** Une réponse NVIDIA ne constitue pas une seconde validation de
la détection.

La nouvelle interface utilise shadcn/ui et des jetons visuels documentés dans
`web/DESIGN.md`. Le dossier `test_contracts/` fournit six cas de démonstration
chargés depuis le site : deux positifs, deux négatifs pour leur chemin décrit
et deux ambigus. Le triage signale les deux positifs et laisse sans alerte le
cas CEI. Il signale aussi le contrat protégé par verrou (score de classe
0,998), une fausse alerte dans ce contexte. Le hook externe donne un signal
sans exposition statique repérée ; l'autre cas ambigu donne une alerte. Ces
résultats exposent les limites du filtre et du score et ne constituent pas un
benchmark indépendant. Le tableau et les sources sont dans
`test_contracts/README.md`.

Le parcours principal est un fil de conversation. « Nouvel audit » ouvre
un fil vide, sans saisie de message ; le dépôt d'un `.sol` affiche l'attente puis le résultat du
détecteur. Les échanges de chaque contrat restent accessibles dans
l'historique latéral. L'explication NVIDIA ouvre ensuite le chat : le message
saisi apparaît aussitôt à droite, un indicateur d'attente à gauche, puis la
réponse. Un simple salut demande une réponse brève liée au contrat plutôt
qu'une nouvelle fiche d'audit.
Un PDF texte contenant du code Solidity peut aussi être importé : le texte
extrait est montré et modifiable avant toute analyse. Un PDF image sans texte
extractible n'est pas pris en charge.

Avant chaque explication NVIDIA, le site affiche les données envoyées et
demande un accord pour l'explication et les questions suivantes. Les questions
et l'historique récent sont transmis comme messages de conversation. Il accueille l'utilisateur avec le nom du contrat,
le triage et le score. Les réponses Markdown sont rendues en titres, listes
et blocs de code. Le prompt d'explication impose quatre rubriques : résultat,
indices, limites et vérifications humaines. Cette présentation aide à lire
l'analyse, sans transformer le LLM en preuve de vulnérabilité.

### Extension multi-modèles de la plateforme

La version actuelle permet de sélectionner, pour les nouveaux audits, le
modèle `mixed_source_v1` entraîné dans le projet, SmartBERTv2 et TrustChainAI.
Ils sont exécutés successivement sur le code Solidity ; la progression compte
les étapes terminées, y compris le filtre statique et la décision. L'interface
maintient chaque étape visible au moins 3,5 secondes pour la démonstration,
sans retarder le worker ni inventer une étape terminée. Elle affiche leurs décisions, scores et statuts
séparément, ainsi que les désaccords. Le modèle du projet utilisé ici est une
régression logistique sur caractéristiques source ; le Bi-LSTM historique
attend des opcodes et n'est pas appliqué directement au fichier `.sol`.

La règle principale est fixée avant l'inférence : SmartBERTv2 si sélectionné,
sinon le modèle du projet, sinon TrustChainAI. L'alerte nécessite également
une interaction externe détectée par le filtre statique. Un modèle principal
indisponible rend l'analyse non évaluable, sans remplacement silencieux.
Un panneau de code montre les lignes candidates du filtre et la fonction
classée par SmartBERT. Ces positions facilitent la revue humaine, sans
constituer une localisation prouvée de la vulnérabilité ; un appel indirect
est indiqué à l'entrée de sa fonction auxiliaire. Le code extrait d'un PDF
est examiné après confirmation par l'utilisateur, avec sa propre numérotation.
Les scores de classe ne sont ni calibrés entre modèles ni additionnés. Le
LLM reste réservé, après consentement, à l'explication de cet audit et au
chat ; il n'attribue aucun vote à la décision finale. Les nouveaux modes
de sélection n'ont **pas encore de benchmark externe indépendant**.
Le protocole technique, les tâches asynchrones locales et l'option Celery
pour Linux sont décrits dans `docs/plateforme_multimode.md`.

## 5. Reproduction de la plateforme

```powershell
python -m pip install -r requirements-multimode.txt
python scripts/91_fetch_hf_specialists.py smartbert
python scripts/91_fetch_hf_specialists.py trustchain
python -m uvicorn api_platform:app --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```powershell
cd web
npm ci
npm run dev
```

Ouvrir `http://127.0.0.1:3000`. Le guide complet se trouve dans
`docs/plateforme_next_fastapi.md`. L'API et le site ont été testés de
bout en bout avec un vrai checkpoint SmartBERTv2 sur un contrat Solidity de
réentrance ; le résultat était « À examiner ». Ce contrôle est un essai
fonctionnel, pas une nouvelle mesure de précision.

Au premier lancement, créer le compte local dans l'interface. Pour activer
les explications et le chat, définir `NVIDIA_API_KEY` dans l'environnement
ou dans le fichier `.env` non versionné. Le modèle SmartBERT occupe environ
498 Mo sur disque et son processus est resté sous 1 Go de RAM lors des
benchmarks. Les grosses données d'entraînement supprimées ne sont pas
nécessaires à l'inférence de la plateforme.
