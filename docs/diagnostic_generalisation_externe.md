# Diagnostic de généralisation externe — 14 décembre 2026

L'expérience v4 a évalué 1 162 bytecodes de création CGT SWC-107, après exclusion
des doublons et des clones repérés. Les seuils venaient de la calibration interne.
Le F1 externe était de 0,076 à 0,113 pour les trois Bi-LSTM et de 0,136 pour XGBoost.
Ce résultat ne permet pas d'affirmer que le détecteur est fiable sur un nouveau contrat.

## Causes observées et limites de l'attribution

| Mesure | Train interne | CGT externe |
|---|---:|---:|
| Contrats | 7 797 | 1 162 |
| Proportion de positifs | 36,4 % | 8,0 % |
| Longueur médiane (opcodes) | 3 404 | 1 683 |
| `CALL` dans les 256 premiers opcodes | 4,4 % | 19,1 % |

La baisse de prévalence réduit la précision à seuil inchangé. Les statistiques
de longueur et de préfixe confirment un changement de population et de forme des
entrées. Le Bi-LSTM v4 n'utilise que 256 opcodes, alors que 91,3 % des entrées CGT
sont plus longues ; un appel ou une fonction vulnérable plus loin dans le code peut
donc être invisible pour lui. Ce dernier point est une limite de représentation,
pas la preuve que chaque erreur vient de la troncature.

Le XGBoost utilise le bytecode complet, mais son AUC passe d'environ 0,79 sur les
contrats externes de 724 à 1 683 opcodes à 0,46 sur ceux de plus de 3 225 opcodes.
Les sources CGT diffèrent aussi : AUC 0,515 sur 462 contrats CodeSmells et 0,629
sur 566 Zeus. Les petits sous-groupes, dont certains ont très peu de positifs,
ne permettent pas de conclusions solides. La [documentation CGT](https://github.com/gsalzer/cgt)
précise que les labels représentent une propriété définie par chaque jeu source ;
ils ne sont pas équivalents par construction aux alertes Slither utilisées à l'entraînement.
La contribution respective de ce décalage de labels et de la distribution des
bytecodes ne peut pas être séparée avec ces données.

## Amélioration expérimentée

Le script `scripts/28_external_shift_diagnosis.py` entraîne une seule alternative
fixée à l'avance : TF-IDF des unigrammes et bigrammes d'opcodes sur le code complet,
puis régression logistique équilibrée. L'entraînement utilise le train interne et le
seuil 0,57 est choisi sur la calibration interne. Aucun label CGT ne sert à ajuster
le modèle ou le seuil.

| Modèle | F1 test interne | F1 CGT | AUC CGT |
|---|---:|---:|---:|
| TF-IDF + régression logistique | 0,929 | 0,114 | 0,612 |
| XGBoost v4 | — | 0,136 | 0,643 |

L'alternative couvre le code complet et obtient un score interne élevé, mais ne
résout pas le problème externe. Elle reste une expérience, sans remplacement du
modèle livré. La démo et son rapport JSON affichent désormais explicitement que
leurs signaux sont exploratoires. Les prédictions et mesures de cette expérience
sont dans `experiments/external_shift_v5/`.

## Travail nécessaire avant toute revendication de fiabilité

Il faut constituer un jeu annoté indépendamment, avec la même définition précise
de réentrance pour l'entraînement et l'évaluation, en séparant les sources et les
familles de clones. Il faut ensuite comparer des représentations qui couvrent le
code d'exécution entier et localisent les appels et les écritures d'état, régler
les seuils sur une calibration correspondant à la population visée, puis mesurer
précision, rappel, calibration et erreurs par source. Une dernière cohorte tenue
à l'écart de tous ces choix est nécessaire pour estimer la généralisation. Aucun
des scores actuels ne satisfait cette dernière condition : CGT avait déjà été
consulté lors des diagnostics antérieurs.

Pour rejouer l'expérience avec les caches de corpus restaurés :

```powershell
python -m pip install -r requirements-research.txt
python scripts/28_external_shift_diagnosis.py
```
