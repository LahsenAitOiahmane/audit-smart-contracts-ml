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
