# Journal — Personne B (deep learning, fusion hybride, démo)

## 2026-12-12 — Implémentation du Bi-LSTM, de la fusion et de la démo

- **Objectif** : compléter le bloc B du projet à partir des splits v2 et des features statiques
  fournis par Personne A : Bi-LSTM sur opcodes, fusion hybride, ablation, démo Streamlit.
- **Méthode / outils** :
  - PyTorch 2.15 (CPU), Python 3.12 ; 4 threads (24 threads provoquaient une contention extrême) ;
  - vocabulaire construit sur le train uniquement (144 tokens) ;
  - séquences échantillonnées uniformément à `max_len = 256` opcodes (contrainte CPU) ;
  - Bi-LSTM 1 couche, embedding 64, hidden 96, pooling moyen + max, dropout 0,3 ;
  - perte `BCEWithLogitsLoss` avec `pos_weight` calculé sur le train ;
  - seuil(s) choisis sur la validation, test utilisé une seule fois ;
  - fusion : HistGradientBoosting sur `[p_BiLSTM + features statiques]` ;
  - démo : Streamlit (`app.py`), testée avec `AppTest`.
- **Commandes** :
  ```powershell
  .venv\Scripts\python.exe scripts_b\train_bilstm.py --task reentrance --epochs 3 --max-len 256 `
    --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 30
  .venv\Scripts\python.exe scripts_b\train_bilstm.py --task multilabel --epochs 3 --max-len 256 `
    --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 35 `
    --init-from models\bilstm_reentrance.pt
  .venv\Scripts\python.exe scripts_b\hybrid_fusion.py
  .venv\Scripts\streamlit.exe run app.py
  ```
- **Résultats (test v2)** :
  - Bi-LSTM `reentrance` : F1 **0,752**, précision 0,671, rappel 0,855, ROC-AUC 0,875,
    seuil 0,38, 1,87 ms/contrat ; entraînement 401 s.
  - Bi-LSTM multi-label : macro-F1 **0,576** (`vulnerable` 0,848, `reentrance` 0,750,
    `arithm` 0,440, `unchecked` 0,397, `access_control` 0,443) ; entraînement 387 s.
  - Fusion : `n_reentrance` est exactement le label → F1 1,000 tautologique. Ablation sans
    `n_reentrance` ni `n_detecteurs_total` : statique 0,811, hybride **0,839** (AUC 0,955).
  - Détail : `baselines/bilstm_*_metrics.json`, `baselines/hybrid_ablation.csv`,
    `baselines/hybrid_summary.json`, `docs/B_deeplearning_hybride_demo/rapport_section.md`.
- **Problèmes rencontrés** :
  - pas de GPU CUDA : entraînement CPU ; 24 threads bloquaient la machine, ramené à 4 ;
  - séquences longues (médiane ~3 650 opcodes) : 98 % des contrats dépassent 256 tokens, donc le
    modèle ne voit qu'une fraction de chaque contrat — limite majeure ;
  - les features statiques et les labels viennent tous deux de Slither, et `n_reentrance` est
    littéralement le label : la fusion « complète » est une fuite, pas une performance.
- **Décision prise et pourquoi** : modèle volontairement compact et reproductible plutôt qu'un
  entraînement GPU long ; documenter explicitement l'échantillonnage, la fuite et la circularité ;
  exporter la variante de fusion honnête dans `predictions/hybrid_test.csv`.
- **Comparaison aux baselines A** : le Bi-LSTM (0,752) reste **en dessous** de XGBoost (0,906) sur
  `reentrance`. Résultat négatif assumé : budget CPU, troncature, pas d'Op2Vec pré-entraîné.
- **Prochaine étape** : rapport final assemblé (A + B), handoff et push GitHub.
