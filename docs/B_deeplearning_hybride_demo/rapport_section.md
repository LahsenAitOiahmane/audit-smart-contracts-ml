# Rapport — Personne B
## Deep learning (Bi-LSTM), fusion hybride et démo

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
