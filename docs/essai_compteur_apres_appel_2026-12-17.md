# Essai du compteur contrôlé puis modifié après un appel — 17 décembre 2026

Le cas [HODLWallet](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x4a8d3a662e0fd6a8bd39ed0f91e4c1b729c81a38.sol)
montre une limite de retrait vérifiée avant un appel riche en gaz, avec un
compteur incrémenté seulement après cet appel. Le modèle initial comptait déjà
les écritures de mapping après appel ; il ne distinguait pas que **le même
mapping** avait servi de condition avant le callback. Le nouveau signal compte
les fonctions présentant ce motif et écarte les fonctions portant un
modificateur de réentrance explicite (`noReentrancy`, `nonReentrant`, etc.).
Il reste lexical : les branches, alias et protections non standard ne sont pas
résolus.

`scripts/85_audit_guarded_state_feature.py` a mesuré ce signal sur les **779**
sources du développement `mixed_source_v1`, puis exclu l'unique source en
quarantaine. Parmi les **778** restantes, **49/109 positives** et **0/669
négatives** portent le signal. Les positifs sont presque tous de Ca' Foscari
(46 sur 49), ce qui limite la diversité. Un négatif qui le portait avant la
correction était protégé par `noReentrancy` ; son exclusion du signal repose
sur l'examen du code et un test dédié.

Deux modèles de même forme (normalisation et régression logistique) ont été
entraînés sur les **mêmes 622 sources propres** : l'un avec les 11 variables
initiales, l'autre avec le nouveau signal. Les seuils sont choisis par la
même règle sur les **156 sources de calibration**, sans recours aux corpus
externes. `scripts/86_compare_guarded_feature.py` fixe modèles, scores et
empreintes dans `experiments/guarded_state_feature_v1/`.

| Calibration (156 sources, 22 positives) | Base propre | Avec signal |
|---|---:|---:|
| Seuil choisi | 0,70 | 0,50 |
| TP / FP / FN / TN | 20 / 10 / 2 / 124 | 20 / 11 / 2 / 123 |
| F1 | 0,769 | 0,755 |
| Balanced accuracy | 0,917 | 0,914 |
| AUC | 0,928 | 0,936 |
| Average precision | 0,719 | 0,787 |

Le classement augmente légèrement, mais la décision au seuil sélectionné
ajoute une fausse alerte sans nouveau positif. Le score diagnostique de
`HODLWallet`, étudié avant l'essai, passe de **0,751** pour la base propre à
**0,988** pour le candidat. Cela vérifie que la variable représente le cas
visé, pas qu'elle généralise.

Un dernier contrôle diagnostique a rejoué les deux modèles sur les **1 126**
sources réelles Salzano déjà consultées auparavant (34 positives) ; ce n'est
pas une validation aveugle. Le candidat donne TP/FP/FN/TN **15/14/19/1078**,
F1 **0,476**, AUC **0,819** et average precision **0,379**. La base propre
donne **12/9/22/1083**, F1 **0,436**, AUC **0,810** et average precision
**0,338**. Mais **une seule** source réelle porte la nouvelle variable, et
elle est positive. Au seuil 0,50 appliqué aussi à la base, son F1 atteint
**0,471**, presque celui du candidat. Les intervalles bootstrap appariés à
95 % couvrent zéro pour tous les gains : F1 **[-0,041 ; +0,150]**, balanced
accuracy **[-0,002 ; +0,101]**, AUC **[-0,002 ; +0,023]** et average precision
**[-0,011 ; +0,097]**. Les résultats détaillés figurent dans
`salzano_transfer.json` et `salzano_transfer_predictions.csv`.
Ce bootstrap rééchantillonne les sources par classe et suppose leur
indépendance après le contrôle approximatif des clones ; il ne couvre pas
l'incertitude des labels ni la sélection antérieure des hypothèses.

**Décision :** conserver cette variable comme expérience et aide à la revue,
sans remplacer le modèle de la démo. La meilleure détection de `HODLWallet`
et la légère hausse de classement ne suffisent pas à établir un gain externe.
Il faut des positifs de ce sous-type dans plusieurs provenances et un nouveau
test tenu à l'écart de la conception de la variable.
