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

- 29 tests passent localement ; les contrôles de masquage TensorFlow et de gradients sont exécutés.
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
