# Rapport — Personne A
## Données, analyse statique et baselines classiques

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

