# Message pour la Personne B — dataset v2, features statiques et baselines disponibles

## Ce qui est prêt

### 1. Splits v2 (à utiliser pour les résultats finaux)

| Fichier | Contrats | clean (0) | vulnerable (1) |
|---|---:|---:|---:|
| `data/splits/train.csv` | 8 047 | 3 100 | 4 947 |
| `data/splits/val.csv` | 1 150 | 443 | 707 |
| `data/splits/test.csv` | 2 300 | 886 | 1 414 |

- Seed : **42** ; 70 / 10 / 20, stratifié par classe primaire, **par contrat unique**.
- Aucun chevauchement train / val / test (vérifié par assertion).
- Séquences d'opcodes : `data/processed/opcodes_v2/<id>.txt` (11 497 fichiers, ~280 Mo).
- Métadonnées : `data/splits/split_metadata_v2.json`.
- Statistiques : `data/processed/dataset_v2_stats.json`.

### 2. Features statiques (pour ta fusion hybride)

`static/static_features.csv` — une ligne par contrat, mêmes `id` que les splits :

```csv
id,n_detecteurs_total,n_reentrance,n_arithm,n_unchecked,n_access_control,severite_max,temps_slither_s
```

- `temps_slither_s` n'est renseigné que pour **59** contrats (benchmark local) : traite les valeurs
  manquantes explicitement.
- Temps mesurés : moyenne 0,67 s, médiane 0,58 s (`static/time_benchmark.csv`).
- Accord Slither frais / labels du dataset : reentrance 88,1 %, arithm 100 %, unchecked 100 %,
  access_control 76,3 % (`static/slither_agreement.csv`) → **labels circulaires**, à discuter.

### 3. Baselines classiques (ton point de comparaison)

`baselines/metrics.csv`, `baselines/summary.json`, `baselines/times.csv`.

| Cible | Modèle | F1 test | ROC-AUC test |
|---|---|---:|---:|
| vulnerable | Random Forest | 0,934 | 0,976 |
| vulnerable | XGBoost | **0,937** | 0,978 |
| vulnerable | SVM linéaire | 0,925 | 0,969 |
| reentrance | Random Forest | 0,901 | 0,977 |
| reentrance | XGBoost | **0,906** | 0,979 |
| reentrance | SVM linéaire | 0,885 | 0,968 |

Prédictions correspondantes : `predictions/<modele>_<cible>_{val,test}.csv`.
Alias binaires demandés par le format : `predictions/{rf,xgb,svm}_test.csv` (identiques aux
fichiers `*_reentrance_test.csv`, mêmes ids et même ordre que `test.csv`).

**Compléments disponibles** :

- `baselines/ngram_metrics.csv` : n-grammes 1 / 1–2 / 1–3 (XGBoost, reentrance), F1 0,898 → 0,909.
- `baselines/cv_metrics.csv` : validation croisée 3 folds sur le train (RF 0,883 ; XGB 0,891 ;
  SVM 0,830 de F1 moyen).
- `baselines/multilabel_metrics.csv` : one-vs-rest 4 classes ; XGBoost F1 0,906 / 0,769 / 0,773 /
  0,808 (reentrance / arithm / unchecked / access_control).
- `predictions/{random_forest,xgboost,svm_lineaire}_multilabel_test.csv` : probabilités des
  4 classes pour chaque contrat du test.
- `baselines/final_csv_baseline_metrics.csv` : baseline historique sur v1 (`final.csv`), F1 1,000
  sur 25 contrats dont 24 positifs → **non interprétable**, ne pas citer comme résultat.

## Format exact des splits

```csv
id,label_binaire,label_reentrance,label_arithm,label_unchecked,label_access_control,n_tokens,opcodes_path
02b07694...,1,1,0,0,1,2176,data/processed/opcodes_v2/02b07694....txt
```

- `id` : hash SHA-256 du bytecode normalisé ;
- `label_binaire` : 0 = clean, 1 = au moins une classe cible ;
- `label_<classe>` : multi-label (0/1), classes `reentrance`, `arithm`, `unchecked`, `access_control` ;
- `opcodes_path` : chemin **relatif à la racine du dépôt** ;
- lignes triées par `id`.

## Code de chargement

```python
from pathlib import Path
import pandas as pd

ROOT = Path(".")  # racine du dépôt
split = pd.read_csv(ROOT / "data/splits/train.csv")
opcodes = [(ROOT / p).read_text(encoding="utf-8").split() for p in split["opcodes_path"]]
labels = split[["label_reentrance", "label_arithm", "label_unchecked", "label_access_control"]].to_numpy()
```

## Ce que tu dois produire (format d'échange)

```csv
id,p_reentrance,temps_inference_s
<id>,<probabilité entre 0 et 1>,<secondes>
```

- **mêmes `id` et même ordre que `test.csv`** ;
- une ligne par contrat du test ;
- nom du fichier = `predictions/<modele>_test.csv` (ex. `predictions/bilstm_test.csv`).

Pour vérifier ton fichier et obtenir les métriques :

```powershell
.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions\bilstm_test.csv --cible reentrance
```

Le script contrôle la présence des ids, leur ordre, la plage des probabilités, puis écrit
`baselines/eval_bilstm_reentrance.csv` et `baselines/external_metrics.csv`.

## ⚠️ Limites à garder en tête

1. **`final.csv` (article de base) est biaisé** : 1 248 lignes pour 122 contrats uniques, 8 clean
   uniques répétés ~126 fois. Il ne sert plus qu'à la reproduction historique (dans `data/raw/demir/`).
2. Les splits v1 (84/12/25) sont conservés dans `data/splits_v1/` pour la traçabilité ; ne pas les
   utiliser pour les résultats.
3. **Labels circulaires** : les classes v2 sont générées par Slither ; l'accord outil/dataset est
   mécaniquement élevé. Les scores des baselines ne mesurent pas directement la vérité terrain.
4. Les contrats 0.4–0.7 n'ont pas pu être analysés localement (solc ancien bloqué par Smart App
   Control) : 59 contrats mesurés seulement pour le temps Slither.
5. Aucun rééquilibrage n'a été appliqué ; `reentrance` représente 38 % du train.

## Ce que tu peux faire dès maintenant

- [ ] Charger les splits v2 et vérifier l'absence de fuite.
- [ ] Brancher ton loader sur `data/processed/opcodes_v2/`.
- [ ] Entraîner ton Bi-LSTM (binaire `reentrance` puis multi-label 4 classes).
- [ ] Exporter `predictions/bilstm_test.csv` et lancer `06_evaluate_predictions.py`.
- [ ] Comparer tes F1 à ceux des baselines ci-dessus.
- [ ] Tester la fusion hybride avec `static/static_features.csv` (ablation : statique seul, ML seul,
      hybride).

## Ce dont j'ai besoin de toi

- Confirmation que le format v2 te convient.
- Ton premier `predictions/bilstm_test.csv` pour lancer l'évaluation.
- Tes remarques sur le loader (longueur max, troncature, vocabulaire de 142 opcodes).
- Tes résultats pour la section « Modèle principal » du rapport.
