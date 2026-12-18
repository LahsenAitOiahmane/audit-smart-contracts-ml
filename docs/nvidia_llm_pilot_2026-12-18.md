# Pilote NVIDIA NIM pour la réentrance — 18 décembre 2026

## Objectif et données

Tester si un petit modèle hébergé peut compléter la détection de réentrance sans
réinstaller les corpus et modèles volumineux. Le script ne conserve pas les sources
Solidity : il les télécharge une par une depuis la révision figée
`d7c9496121931cff7c55b2047d18fb048fefe2cb` de
[`reentrancy-detection-llms`](https://github.com/ca-foscari-reentrancy-research-group/reentrancy-detection-llms),
retire les commentaires en gardant les numéros de ligne et vérifie l'empreinte
SHA-256 de chaque source. Le nom du fichier, qui contient le label, n'est pas
envoyé au modèle. Les labels RSD sont ceux du benchmark vérifié manuellement
par ses auteurs. Les sources sont envoyées à l'API NVIDIA ; il faut donc avoir
le droit de transmettre tout autre contrat soumis à ce service.

La clé est lue dans `NVIDIA_API_KEY` ou `.env`, qui est ignoré par Git. Elle
n'est pas enregistrée dans les prédictions.

## Disponibilité des endpoints

Les essais du 18 décembre ont donné :

| Modèle | Résultat |
| --- | --- |
| Nemotron 3.5 Bolt E4B, 8B | Deux expirations de 35 à 90 s sur les premiers cas |
| Kimi K2.6 | HTTP 410 sur deux cas ; endpoint obsolète pour cette clé |
| MiniMax M3.1 Flash | Deux expirations de 35 s |
| Nemotron 3.5 Lightning 30B | Réponses effectives, médiane 1,15 s sur 16 cas |
| Poolside Laguna XS 2.1 | Réponses effectives, médiane 0,92 s sur 16 cas |
| Nemotron 3.5 Decision 8B | Réponses effectives, médiane 0,305 s sur 143 cas |

Les statuts du catalogue peuvent changer ; une annonce de « free endpoint » ne
garantit pas la réussite d'un appel réel. Le modèle Decision utilise l'endpoint
`/v1/systemone`, les deux modèles de code utilisent `/v1/chat/completions`.

## Contrôle des prompts sur 16 scénarios

Huit paires vulnérable/sûr ont été choisies parmi plusieurs familles RSD. Le
premier prompt classait presque tous les contrats vulnérables, même quand un
verrou ou une mise à jour d'état bloquait l'exploitation. Le second demande
explicitement un chemin d'attaque concret. Il a été conçu **après** l'inspection
des erreurs du premier prompt : les chiffres ci-dessous sont des diagnostics,
pas une validation indépendante. Pour les réponses `uncertain` ou invalides,
la décision opérationnelle est négative et l'anomalie reste visible dans le CSV.

| Modèle et prompt 2 | TP | FP | FN | TN | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Lightning 30B | 4 | 2 | 4 | 6 | 0,571 |
| Laguna XS 2.1 | 4 | 1 | 4 | 7 | 0,615 |
| Decision 8B, entrée sans numéros de ligne | 3 | 1 | 5 | 7 | 0,500 |

La formulation de l'entrée du Decision 8B (numérotée ou non) modifie ses
prédictions. Le protocole complet ci-dessous utilise l'entrée **sans** numéros
de ligne et le seuil fixe 0,50. La sortie du Decision 8B est un score de
classification, sans localisation ni explication ; ce score n'est pas calibré
comme probabilité d'exploitabilité.

Un second groupe de huit paires, non utilisé pour réécrire le prompt, donne
Decision 8B : 4 TP, 0 FP, 4 FN, 8 TN, F1 0,667, avec une erreur HTTP 502 comptée
comme cas manqué ; Lightning : 3 TP, 2 FP, 5 FN, 6 TN, F1 0,462 ; Laguna :
2 TP, 1 FP, 6 FN, 7 TN, F1 0,364. Ces paires sont apparentées au même benchmark
RSD déjà examiné pendant les étapes antérieures du projet.

## Benchmark RSD complet, 143 sources

Seuil Decision 8B fixé à 0,50 avant ce passage ; aucun réglage sur les labels.
Les 143 appels ont réussi. Comparaison appariée avec le candidat ML
`mixed_source_v1` archivé sur les mêmes 143 identifiants et la même révision RSD :

| Méthode | TP | FP | FN | TN | Précision | Rappel | F1 | AUC | Médiane API |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision 8B | 30 | 8 | 41 | 64 | 0,789 | 0,423 | 0,550 | 0,755 | 0,305 s |
| ML `mixed_source_v1` | 19 | 11 | 52 | 61 | 0,633 | 0,268 | 0,376 | 0,576 | sans appel API |

La différence de F1 est +0,174 sur ce benchmark. Le bootstrap apparié par
famille de scénarios (16 préfixes, 4 000 tirages, graine 42) donne un intervalle
95 % de **[-0,062 ; +0,402]** : il comprend zéro. Une union `ML OU Decision 8B`
calculée après coup donne 38 TP, 16 FP, 33 FN, 56 TN, F1 0,608 ; elle ne constitue
pas un protocole validé et augmente les fausses alertes.

RSD avait déjà été inspecté dans le projet. Les variantes du prompt et les
endpoints ont été comparés sur ses scénarios. Ce test rétrospectif mesure donc
un potentiel, pas la fiabilité sur des contrats externes inconnus. Le rappel
de 42 % signifie que le Decision 8B manque encore 41 des 71 vulnérables RSD.
Les scénarios RSD sont courts et équilibrés ; les résultats ne prédisent pas
ceux d'une population réelle à faible prévalence.

## Utilisation et décision

Le prototype reste **expérimental**, limité à la réentrance ; il n'est pas
branché à la décision de la démo. Pour auditer un fichier local autorisé à être
transmis à NVIDIA :

```powershell
python scripts/89_audit_solidity_nvidia.py chemin/contrat.sol
python scripts/89_audit_solidity_nvidia.py chemin/contrat.sol --model poolside/laguna-xs-2.1
```

Le premier modèle donne une classification et un score ; le second peut donner
une ligne et une justification. Le résultat doit être vérifié sur le code et,
pour une conclusion de sécurité, par un test d'exploitation ou un audit humain.
Pour rejouer le benchmark sans corpus local :

```powershell
python scripts/88_nvidia_llm_pilot.py --suite all --max-cases 1000 --models nvidia/nemotron-3.5-decision-8b --output experiments/nvidia_llm_pilot_v1/predictions_rsd_all_decision8b.csv
python scripts/90_summarize_nvidia_pilot.py
```

Les prédictions, empreintes, temps de réponse et le résumé sont dans
`experiments/nvidia_llm_pilot_v1/`. Prochaine validation : un jeu de contrats
réels récemment annotés et non inspectés pendant le choix des prompts, avec
vérification des familles de clones et des labels au niveau fonction.
