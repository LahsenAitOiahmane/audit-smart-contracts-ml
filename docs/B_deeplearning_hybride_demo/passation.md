# Passation — bloc B

**Date** : 12 décembre 2026
**État** : bloc B terminé dans sa version « budget CPU ». Tous les chiffres cités proviennent de
fichiers versionnés.

## Ce qui est fait

| Élément | État | Fichier(s) |
|---|---|---|
| Bi-LSTM `reentrance` (F1 test 0,752) | ✅ | `models/bilstm_reentrance.pt`, `baselines/bilstm_reentrance_metrics.json` |
| Bi-LSTM multi-label (macro-F1 0,576) | ✅ | `models/bilstm_multilabel.pt`, `baselines/bilstm_multilabel_metrics.json` |
| Prédictions au format d'échange | ✅ | `predictions/bilstm_test.csv`, `predictions/bilstm_multilabel_test.csv` |
| Évaluation par le script A | ✅ | `baselines/eval_bilstm_*`, `baselines/external_metrics.csv` |
| Ablation fusion + fuite de label | ✅ | `baselines/hybrid_ablation.csv`, `baselines/hybrid_summary.json` |
| Fusion exportée (hors réentrance) | ✅ | `predictions/hybrid_test.csv`, `models/hybrid_fusion.joblib` |
| Démo Streamlit | ✅ (testée headless + AppTest) | `app.py` |
| Chapitre B du rapport | ✅ | `docs/B_deeplearning_hybride_demo/rapport_section.md` |
| Journal | ✅ | `docs/B_deeplearning_hybride_demo/journal.md` |

## Résultats à retenir (test v2, seed 42)

- Bi-LSTM `reentrance` : **F1 0,752**, précision 0,671, rappel 0,855, ROC-AUC 0,875, seuil 0,38.
- XGBoost (Personne A) sur la même cible : F1 0,906 → **le Bi-LSTM est en dessous**.
- Multi-label : macro-F1 0,576 ; seules `vulnerable` (0,848) et `reentrance` (0,750) tiennent.
- Fusion : `n_reentrance` = label, donc F1 1,000 tautologique. Sans cette colonne :
  Bi-LSTM 0,752 → hybride **0,839**.

## Ce qui n'a pas été fait (et pourquoi)

1. **Entraînement complet / GPU** : PyTorch est installé en version CPU ; 24 threads bloquaient la
   machine. Configuration retenue : 3 epochs, 1 couche, hidden 96, `max_len=256`, 4 threads.
2. **Séquences complètes** : 98 % des contrats dépassent 256 opcodes. Un vrai gain nécessiterait
   un GPU et `max_len` proche de 2 048–4 096 (ou une architecture hiérarchique).
3. **Op2Vec pré-entraîné** (article de base) : non utilisé ; embedding appris de zéro.
4. **Recherche d'hyperparamètres / plusieurs seeds** : non faite ; pas d'intervalle de confiance.
5. **Validation indépendante des labels** : impossible sans un autre analyseur ou une revue
   manuelle ; la circularité Slither reste la limite principale.

## Pour reprendre

```powershell
# Vérifier l'environnement
.venv\Scripts\python.exe -c "import torch, streamlit; print(torch.__version__)"

# Rejouer les métriques sans réentraîner
.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions/bilstm_test.csv --seuil 0.38

# Relancer la fusion (rapide)
.venv\Scripts\python.exe scripts_b\hybrid_fusion.py

# Démo
.venv\Scripts\streamlit.exe run app.py
```

Pour améliorer le bloc B en priorité : GPU + `--max-len 2048` + 10–15 epochs, puis comparer au
F1 0,752 actuel. Ne pas réutiliser `n_reentrance` comme feature dans une comparaison honnête.

## Fichiers non versionnés

`data/processed/opcodes_v2/` (~280 Mo) et `.venv/` restent locaux. Les splits et
`static/static_features.csv` sont versionnés ; sans les opcodes, seuls les artefacts déjà
produits (modèles, prédictions) sont utilisables.
