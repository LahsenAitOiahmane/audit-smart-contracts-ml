# Diapositives — Personne A (données, analyse statique, baselines)

> Trame de 12 diapositives, avec notes de présentation. Les chiffres renvoient aux fichiers de
> `baselines/`, `data/` et `static/`. À adapter au format de soutenance (PowerPoint / PDF).

---

## Diapositive 1 — Titre

**Audit intelligent des Smart Contracts par Machine Learning et analyse statique**

- Données, analyse statique et baselines classiques
- Personne A — [Nom]
- Projet universitaire — [Université / module] — [Date]

*Notes : annoncer le plan en 4 parties : données, analyse statique, baselines, limites et passation.*

---

## Diapositive 2 — Contexte et objectifs

- L'article de base (Demir et al., 2023) : Op2Vec + Bi-LSTM, réentrance, ~96 % d'accuracy.
- Limites : dataset minuscule, une seule vulnérabilité, labels circulaires, pas de baselines.
- Notre objectif : dataset élargi, 4 classes, splits sans fuite, baselines classiques, fusion avec
  Slither, démo.

*Notes : insister sur la reproductibilité et sur la comparaison honnête avec des baselines.*

---

## Diapositive 3 — Le problème du dataset de l'article

`final.csv` (dépôt Demir) :

- 1 248 lignes exploitables pour **122 contrats uniques** ;
- `clean` = **8 contrats uniques**, répétés ~126 fois ;
- 1 contrat au label contradictoire (exclu) ;
- baseline naïve « tout clean » = **0,909** d'accuracy.

Conséquence : un split par ligne crée une fuite massive (même contrat en train et en test).

*Notes : montrer que l'accuracy de 96 % de l'article n'est pas comparable sans corriger ce biais.*

---

## Diapositive 4 — Dataset v2

| Étape | Nombre |
|---|---:|
| Lignes lues | 15 608 |
| Contrats uniques retenus | **11 497** |
| Exclus (détecteurs hors cibles) | 3 479 |
| Doublons de bytecode | 369 |

| Classe | Total | Train | Test |
|---|---:|---:|---:|
| clean | 4 429 | 3 100 | 886 |
| vulnerable | 7 068 | 4 947 | 1 414 |
| reentrance | 4 404 | 3 082 | 881 |
| arithm | 2 534 | 1 791 | 499 |
| unchecked | 1 945 | 1 357 | 397 |
| access_control | 2 471 | 1 717 | 507 |

*Notes : source Hugging Face `mwritescode/slither-audited-smart-contracts` ; bytecodes fournis,
pas d'appel Etherscan nécessaire. Vocabulaire : 142 opcodes ; médiane 3 651 tokens.*

---

## Diapositive 5 — Splits et anti-fuite

- 70 / 10 / 20, seed **42**, stratifié par classe primaire.
- Split **par contrat unique** (hash SHA-256 du bytecode).
- Chevauchement train / val / test : **0** (assertions).
- 8 047 / 1 150 / 2 300 contrats.
- Aucun rééquilibrage de données ; poids de classe calculés sur le train uniquement.

*Notes : répondre à la question « comment évitez-vous la fuite ? » : hash du bytecode, dédoublonnage
exact, vérification programmatique des intersections.*

---

## Diapositive 6 — Analyse statique Slither

- Slither 0.11.6 + solc 0.8.19.
- 59 contrats mesurés sur 250 ; 187 bloqués (solc 0.4–0.7 indisponible sous Windows).
- Temps : moyenne **0,67 s**, médiane **0,58 s**, max **1,91 s**.
- Accord avec les labels du dataset :
  - reentrance **88,1 %**
  - arithm **100 %**
  - unchecked **100 %**
  - access_control **76,3 %**

*Notes : l'accord élevé n'est pas une validation indépendante : labels et features viennent du même
outil. C'est une limite majeure à assumer.*

---

## Diapositive 7 — Protocole des baselines

- Features : n-grammes d'opcodes (1–1, 1–2, 1–3), comptage / TF-IDF.
- Vectorisation ajustée **sur le train uniquement**.
- Modèles : Random Forest, XGBoost, SVM linéaire calibré.
- Seuil choisi sur la validation (max F1), appliqué au test.
- Cibles : `vulnerable` (binaire) et `reentrance`, puis one-vs-rest pour les 4 classes.
- Validation croisée 3 folds sur le train.

*Notes : expliquer pourquoi le seuil est choisi sur la validation et pas sur le test.*

---

## Diapositive 8 — Résultats binaires (test)

| Cible | Modèle | F1 | ROC-AUC |
|---|---|---:|---:|
| vulnerable | XGBoost | **0,937** | 0,978 |
| vulnerable | Random Forest | 0,934 | 0,976 |
| vulnerable | SVM | 0,925 | 0,969 |
| reentrance | XGBoost | **0,906** | 0,979 |
| reentrance | Random Forest | 0,901 | 0,977 |
| reentrance | SVM | 0,885 | 0,968 |

Baseline naïve : 0,761 (vulnerable) / 0,000 (reentrance).

*Notes : les modèles classiques sont déjà très performants ; le Bi-LSTM devra faire aussi bien ou
mieux pour justifier sa complexité.*

---

## Diapositive 9 — Compléments : n-grammes, CV, multi-label

- n-grammes (XGBoost, reentrance) : F1 0,898 (1-1) → 0,906 (1-2) → **0,909** (1-3).
- Validation croisée (train, reentrance) : RF 0,883 ± 0,005 ; XGB 0,891 ± 0,003 ;
  SVM 0,830 ± 0,006.
- Multi-label (F1 test, XGBoost) : reentrance 0,906 ; arithm 0,769 ; unchecked 0,773 ;
  access_control 0,808. SVM : 0,861 / 0,713 / 0,720 / 0,700.
- Baseline v1 (`final.csv`) : F1 1,000 sur 25 contrats dont 24 positifs → non interprétable,
  illustre le biais (fig15).

*Notes : les classes rares (`arithm`, `unchecked`) sont plus difficiles ; le SVM décroche en
multi-label. Les scores de CV sont légèrement inférieurs au test : seuil fixé à 0,5 et folds
différents.*

---

## Diapositive 10 — Limites

1. **Labels circulaires** : classes générées par Slither, comme les features statiques.
2. **Quasi-doublons** : dédoublonnage exact seulement.
3. **Couverture statique partielle** : 59 contrats mesurés ; solc anciens indisponibles.
4. **Pas de vérité terrain indépendante** : les scores ne mesurent pas directement la sécurité réelle.
5. **Pas de resampling** : déséquilibre géré par les poids de classe, pas par les données.

*Notes : assumer ces limites explicitement ; elles sont discutées dans le rapport.*

---

## Diapositive 11 — Passation à la Personne B

- Splits v2 : `data/splits/{train,val,test}.csv` (11 497 contrats).
- Opcodes : `data/processed/opcodes_v2/<id>.txt`.
- Features statiques : `static/static_features.csv`.
- Baselines : `baselines/metrics.csv`, `ngram_metrics.csv`, `cv_metrics.csv`,
  `multilabel_metrics.csv`, `final_csv_baseline_metrics.csv`.
- Prédictions d'exemple : `predictions/` (dont alias `rf_test.csv`, `xgb_test.csv`, `svm_test.csv`).
- Évaluation : `scripts/06_evaluate_predictions.py`.
- Archive : `handoff_personne_B_v2.zip`.

*Notes : montrer le dossier et le script de vérification anti-fuite.*

---

## Diapositive 12 — Conclusion et prochaines étapes

- Dataset v2 propre, 11 497 contrats, splits sans fuite.
- Analyse statique exécutée et mesurée ; circularité documentée.
- Baselines solides : F1 0,937 (vulnerable), 0,906 (reentrance).
- Prochaines étapes : Bi-LSTM de B, fusion hybride, ablation, démo, rapport final.

*Notes : rappeler que les résultats de B seront comparés aux mêmes splits et au même protocole.*
