# Diagnostic des fausses alertes CGT

Le diagnostic utilise les 68 sources eThor/Zeus du benchmark
`experiments/cgt_real_transfer_v1/`, après contrôle des doublons et clones
définis dans son protocole. Le modèle initial signale les 68 sources ; le filtre
v2 garde 51 alertes, dont 20 sur des sources étiquetées sûres. Les labels CGT
sont au niveau d'un contrat cible et peuvent être ambigus dans un fichier qui
contient plusieurs contrats. Les observations ci-dessous décrivent donc des
discordances avec les labels, pas une preuve de sûreté ou de vulnérabilité.

| Observation sur les 20 fausses alertes | Nombre |
| --- | ---: |
| Toutes les interactions reconnues dans la source sont `send`/`transfer` | 15 |
| La fonction au score ML maximal n'a pas d'exposition reconnue par le filtre v2 | 11 |
| Un marqueur lexical de garde apparaît sur cette fonction maximale | 0 |
| Une écriture de mapping après appel est reconnue sur cette fonction maximale | 1 |

Ces catégories se chevauchent. Le motif « seulement `send`/`transfer` » apparaît
aussi dans **2 des 31 vrais positifs**. Une interaction de ce type ne peut donc
pas être déclarée sûre par une simple règle lexicale.

Une première règle exploratoire exigeait qu'une même fonction franchisse le
seuil ML de 0,45 et présente une exposition externe. Sur ces mêmes sources,
elle retire 9 fausses alertes mais perd **20 vrais positifs** : 11 TP, 11 FP,
20 FN et 26 TN, contre 31 TP, 20 FP, 0 FN et 17 TN pour le filtre v2. Cette
règle n'est pas retenue. Elle avait été conçue après observation de ces erreurs.

Le diagnostic pointe deux limites mesurables : l'agrégation par score maximal
peut sélectionner une autre fonction que celle qui contient l'interaction, et
les caractéristiques actuelles ne séparent pas assez les formes d'appel et le
contexte des écritures d'état. Les marqueurs lexicaux de garde ne permettent
pas à eux seuls de conclure qu'un appel est protégé.

## Suite technique

1. Construire des caractéristiques par fonction qui séparent `call`,
   `delegatecall`, `send` et `transfer`, et qui placent les écritures d'état
   avant ou après l'interaction dans la même fonction ou un helper accessible.
2. Entraîner et calibrer le nouveau candidat uniquement sur les partitions de
   développement, puis figer le seuil et la règle d'agrégation.
3. Mesurer le candidat sur un corpus tenu à l'écart du développement et
   rapporter les faux positifs, faux négatifs et résultats par provenance.

Protocole, identifiants et prédictions du diagnostic :
`experiments/cgt_error_analysis_v1/`. Reproduction :
`python scripts/60_diagnose_cgt_false_alerts.py`.
