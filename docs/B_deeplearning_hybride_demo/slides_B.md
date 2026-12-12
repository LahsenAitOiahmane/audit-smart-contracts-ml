# Diapositives — Personne B (deep learning, fusion hybride, démo)

> Trame de 12 diapositives, avec notes de présentation. Les chiffres renvoient aux fichiers de
> `baselines/` et `predictions/`. À adapter au format de soutenance (PowerPoint / PDF).

---

## Diapositive 1 — Titre

**Audit intelligent des Smart Contracts par Machine Learning et analyse statique**

- Deep learning, fusion hybride et démo
- Personne B — [Nom]
- Projet universitaire — [Université / module] — [Date]

*Notes : annoncer le plan : données, modèle, résultats, fusion, démo, limites.*

---

## Diapositive 2 — Objectifs du bloc B

- Entraîner un Bi-LSTM sur les opcodes du dataset v2 (Personne A).
- Cible principale : `reentrance` ; puis multi-label (`vulnerable` + 4 classes).
- Respecter le protocole anti-fuite : vocabulaire sur le train, seuil sur la validation, test
  utilisé une seule fois.
- Exporter les prédictions au format d'échange `id, p_<classe>, temps_inference_s`.
- Comparer statique seul / Bi-LSTM / hybride, puis fournir une démo Streamlit.

*Notes : insister sur la reproductibilité et sur l'évaluation par le script de la Personne A.*

---

## Diapositive 3 — Données et contrainte de calcul

| Split | Contrats | `reentrance` positifs | Longueur médiane |
|---|---:|---:|---:|
| train | 8 047 | 3 082 | 3 610 |
| val | 1 150 | 441 | 3 794 |
| test | 2 300 | 881 | 3 662 |

- Vocabulaire : **144 tokens**, appris sur le train uniquement.
- Séquences ramenées à **256 opcodes** par échantillonnage uniforme.
- **98 % des contrats dépassent 256 opcodes** : le modèle ne voit qu'une fraction du contrat.

*Notes : c'est la limite la plus importante du bloc B ; l'annoncer avant les résultats.*

---

## Diapositive 4 — Modèle Bi-LSTM

- Embedding 64 (vocabulaire 144), dropout 0,3.
- Bi-LSTM **1 couche**, hidden 96 par direction.
- Pooling moyen + max, couche linéaire.
- `BCEWithLogitsLoss` avec `pos_weight` calculé sur le train.
- AdamW, lr 1e-3, gradient clipping 1,0, batch 64, seed 42.
- **134 017 paramètres**, 3 epochs, **401 s** sur CPU (4 threads).

*Notes : modèle volontairement compact à cause de l'absence de GPU ; ne pas le présenter comme un
modèle optimal.*

---

## Diapositive 5 — Résultat `reentrance`

Seuil choisi sur la validation : **0,38**.

| Split | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| validation | 0,663 | 0,841 | 0,741 | 0,857 |
| **test** | **0,671** | **0,855** | **0,752** | **0,875** |

- Matrice de confusion (test) : TN 1 050, FP 369, FN 128, TP 753.
- Inférence : **1,87 ms/contrat**.

*Notes : bon rappel, précision faible → beaucoup de faux positifs.*

---

## Diapositive 6 — Comparaison aux baselines

| Modèle | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| XGBoost (n-grammes) | 0,899 | 0,913 | **0,906** | 0,979 |
| Random Forest | 0,910 | 0,892 | 0,901 | 0,977 |
| SVM linéaire | 0,886 | 0,884 | 0,885 | 0,968 |
| **Bi-LSTM (256 opcodes)** | 0,671 | 0,855 | 0,752 | 0,875 |

**Le Bi-LSTM est en dessous.** Causes : troncature, budget CPU, pas d'Op2Vec pré-entraîné.
Les n-grammes voient toute la séquence.

*Notes : assumer le résultat négatif ; c'est une contribution honnête, pas un échec caché.*

---

## Diapositive 7 — Multi-label (5 sorties)

| Classe | F1 test | ROC-AUC |
|---|---:|---:|
| `vulnerable` | 0,848 | 0,888 |
| `reentrance` | 0,750 | 0,869 |
| `arithm` | 0,440 | 0,714 |
| `unchecked` | 0,397 | 0,724 |
| `access_control` | 0,443 | 0,712 |
| **macro-F1** | **0,576** | — |

Encodeur initialisé depuis le modèle binaire ; seuils par classe sur la validation.

*Notes : les classes rares sur-signalées (précision 0,27–0,34) ; XGBoost one-vs-rest reste devant.*

---

## Diapositive 8 — Fusion hybride : le piège

- `n_reentrance` (feature Slither) = **exactement** `label_reentrance`.
- Sur le test : 1 419 / 1 419 négatifs à `n_reentrance = 0`, 881 / 881 positifs au-dessus.
- Donc « statique seul » et « hybride » atteignent **F1 = 1,000 par construction**.

**Ce n'est pas une performance, c'est une fuite de label.**

*Notes : montrer la table de contingence ; c'est le point méthodologique clé de la soutenance.*

---

## Diapositive 9 — Fusion : ablation honnête

Sans `n_reentrance` ni `n_detecteurs_total` (test, seuil sur validation) :

| Variante | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Bi-LSTM seul | 0,671 | 0,855 | 0,752 | 0,875 |
| statique hors réentrance | 0,799 | 0,823 | 0,811 | 0,939 |
| **hybride hors réentrance** | 0,771 | 0,919 | **0,839** | 0,955 |

Gain de +0,087 sur le Bi-LSTM, mais les features restent issues de Slither → favorisées.

*Notes : la fusion apporte quelque chose, sans prouver une généralisation indépendante.*

---

## Diapositive 10 — Démo Streamlit

- Coller/téléverser une séquence d'opcodes.
- Sorties : probabilité réentrance + verdict au seuil 0,38, barres multi-label, probabilité hybride
  (variante sans `n_reentrance`).
- Testée : HTTP 200 en headless, `AppTest` sans exception.
- Exemple : séquence de test → 54,4 % (seuil 0,38) → « Vulnérable ».

*Notes : rappeler que la démo est un prototype académique, pas un audit certifié.*

---

## Diapositive 11 — Limites

1. Troncature à 256 opcodes (98 % des contrats plus longs).
2. Budget CPU : 3 epochs, 1 couche, pas de recherche d'hyperparamètres.
3. Labels **circulaires** : produits par Slither, comme les features statiques.
4. Pas d'Op2Vec pré-entraîné ; embedding appris de zéro.
5. Un seul run (seed 42) : pas d'intervalle de confiance.
6. Fusion « complète » inutilisable à cause de la fuite de `n_reentrance`.

*Notes : chaque limite est documentée et mesurée, pas seulement mentionnée.*

---

## Diapositive 12 — Conclusion et passation

- Chaîne complète : données → baselines → Bi-LSTM → fusion → démo.
- Meilleur résultat du projet : XGBoost (F1 0,906) ; Bi-LSTM 0,752, honnêtement en dessous.
- Fuite de label identifiée et corrigée par une ablation ; résultat hybride honnête : 0,839.
- Prolongements : GPU, `max_len` 2 048–4 096, Op2Vec, plusieurs seeds, labels indépendants.
- Détail : `docs/B_deeplearning_hybride_demo/passation.md`.

*Notes : terminer sur la rigueur méthodologique plutôt que sur les scores bruts.*
