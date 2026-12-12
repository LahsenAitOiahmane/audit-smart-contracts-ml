# scripts_b — Bi-LSTM, fusion hybride et démo

Cette partie correspond au bloc de Personne B : deep learning, fusion hybride et démo.

## Entraînement

```powershell
# Cible principale de l'article : réentrance (binaire) — configuration CPU légère
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task reentrance --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 30

# Multi-label : vulnerable + 4 classes (encodeur initialisé depuis le binaire)
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task multilabel --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 35 `
  --init-from models\bilstm_reentrance.pt
```

Le vocabulaire est construit sur le train uniquement (144 tokens). Les séquences plus longues que
`--max-len` (512 par défaut) sont échantillonnées uniformément pour conserver le début, la fin et la
répartition globale des opcodes. **Attention** : 98 % des contrats dépassent 256 tokens ; à
`max_len=256`, le modèle ne voit qu'une fraction de chaque contrat.

## Résultats (test v2, seed 42)

| Tâche | Métrique | Valeur |
|---|---|---:|
| reentrance | F1 / ROC-AUC | 0,752 / 0,875 |
| multi-label | macro-F1 | 0,576 |

Comparaison : XGBoost (n-grammes, Personne A) atteint 0,906 sur `reentrance` ; le Bi-LSTM compact
est donc **en dessous**, résultat assumé et documenté.

## Fusion hybride

```powershell
.venv\Scripts\python.exe scripts_b\hybrid_fusion.py
```

Compare : statique seul / Bi-LSTM seul / hybride, sur la cible `reentrance`.

**Fuite de label** : `n_reentrance` (feature statique) est exactement le label `label_reentrance`.
La variante « statique seul » et « hybride » atteignent donc F1 = 1,000 par construction. Le script
ajoute une ablation `hors_reentrance` (sans `n_reentrance` ni `n_detecteurs_total`) :

| Variante (test) | F1 |
|---|---:|
| Bi-LSTM seul | 0,752 |
| statique hors réentrance | 0,811 |
| hybride hors réentrance | 0,839 |

`predictions/hybrid_test.csv` contient la variante **hors_reentrance** (seuil 0,31).

## Démo

```powershell
.venv\Scripts\streamlit.exe run app.py
```

La démo charge `models/bilstm_reentrance.pt`, `models/bilstm_multilabel.pt` et
`models/hybrid_fusion.joblib`, puis produit un rapport d'audit à partir d'une séquence d'opcodes.
Elle utilise la variante de fusion sans `n_reentrance` (sinon la sortie serait tautologique).

## Limites

- Modèle compact, entraîné sur CPU, sans recherche d'hyperparamètres exhaustive.
- Séquences échantillonnées à 256 opcodes (pas la longueur totale).
- Labels et features statiques issus de Slither : circularité assumée, fuite directe via
  `n_reentrance`.
- La démo est un prototype académique, pas un audit de sécurité certifié.
- Un seul run (seed 42) : pas d'intervalle de confiance.
