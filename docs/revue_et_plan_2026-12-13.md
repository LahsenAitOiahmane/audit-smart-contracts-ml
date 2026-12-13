# Revue du dépôt et plan de travail — 13 décembre 2026

## Périmètre et attribution

Référence examinée : `main` au commit `252466a`. Les sept commits de l'historique
accessible sont attribués à MAITO465. Les mentions « A » et « B » décrivent des blocs
de travail ; Git ne permet pas d'identifier une autre personne derrière ces blocs.
Le compte connecté dispose de WRITE sur le dépôt. Aucun ancien code local n'a été remplacé.

## Ce qui existait avant cette intervention

| Commit | Contribution observable |
|---|---|
| 143c279 | Premier commit : dataset v2, scripts données/Slither/baselines, résultats, prédictions, documentation A et documents PDF |
| 3dcf283 | Retrait des deux PDF scientifiques ; exclusion du dossier articles |
| 03edf7f | Retrait des deux PDF de répartition ; le message indique une conservation locale, invérifiable depuis Git |
| 06205da | Retrait du prompt A ; conservation locale annoncée, invérifiable depuis Git |
| 52c1daa | Bi-LSTM binaire et multi-label, artefacts, fusion et ablations, démo Streamlit, documentation B |
| 9f2a67f | Réparation du cumul external_metrics.csv |
| 252466a | Rapport A+B assemblé, diapositives B et script d'assemblage |

Les PDF supprimés restent dans l'historique Git. Leur retrait de la branche courante
n'est pas un effacement de l'historique.

## Comparaison avec le PDF initial et nos recommandations

| Plan initial | État réel au commit de référence | Conclusion |
|---|---|---|
| Cinq rôles P1–P5 ; six personnes évoquées en discussion | README : deux personnes A/B | Réorganisation déjà opérée ; effectif réel à confirmer entre membres |
| final.csv + ScrawlD + Slither | Dataset principal Slither/Hugging Face, 11 497 contrats ; final.csv conservé comme expérience historique | ScrawlD non intégré |
| Op2Vec Skip-Gram + Bi-LSTM fidèle à Demir | Embedding appris dans PyTorch + Bi-LSTM compact ; pas de reproduction fidèle Op2Vec | Variante du modèle, pas reproduction de l'article |
| Huit classes ScrawlD envisagées | Quatre groupes de détecteurs : reentrance, arithm, unchecked, access_control | Définition de la tâche modifiée |
| ARTHM = overflow/underflow dans ScrawlD | arithm = divide-before-multiply | Cette classe mesure un risque d'arrondi/précision, pas les débordements |
| Réentrance | Inclut reentrancy-benign | Les signaux regroupés n'ont pas tous une conséquence exploitable |
| Slither, Mythril, SmartCheck | Slither uniquement, 59 succès sur 250 sources échantillonnées | Comparaison multi-outils non réalisée ; échecs et versions limitent le benchmark |
| RF, XGBoost, SVM | Présents, CV et multi-label aussi | Travail substantiel déjà livré |
| Splits communs sans fuite | Aucun ID commun ; dédoublonnage exact bytecode/opcodes | Les clones proches/familles de contrats ne sont pas contrôlés |
| Fusion évaluée par ablation | Ablation explicite, fuite directe documentée | La source commune des labels et features persiste |
| Rapport pour source ou bytecode | Démo initiale : opcodes uniquement, saisie statique manuelle | Bytecode et export ajoutés dans cette intervention ; source Solidity non prise en charge |
| Évaluation indépendante des outils producteurs de labels | Absente | Les scores mesurent l'accord avec Slither, pas une vérité terrain indépendante |

Le retrait de n_reentrance et n_detecteurs_total ne suffit pas à établir une évaluation
indépendante. severite_max est calculée à partir de toutes les alertes, y compris celles
de réentrance : elle peut encore transporter une information dérivée du label cible.
La fusion est entraînée sur les scores du modèle de base sur son propre train ; un vrai
stacking doit employer des prédictions hors pli ou un ensemble dédié au méta-modèle.
Le rapport doit conserver ces réserves, y compris pour l'ablation dite « honnête ».

## Corrections réalisées

- Inférence extraite dans scripts_b/inference.py, utilisable sans Streamlit.
- Scores binaire et multi-label conservés séparément ; chaque classe utilise le seuil de son checkpoint.
- La fusion reçoit exclusivement le score du Bi-LSTM binaire avec lequel elle a été entraînée,
  et expose son propre seuil (0,31 dans l'artefact fourni).
- Fusion activée seulement si l'utilisateur confirme disposer des résultats statiques ;
  aucune assimilation silencieuse entre données absentes et absence d'alerte.
- Nettoyage des opérandes PUSH pour respecter la représentation d'entraînement ; ajout de
  l'entrée bytecode et export du rapport JSON, avec temps et couverture des tokens.
- Contrôle du vocabulaire lors du transfert d'embeddings entre checkpoints.
- Contrôles supplémentaires des temps, IDs et seuils de l'évaluateur existant.
- Restauration des opcodes depuis une révision Hugging Face fixe, avec manifeste local SHA-256,
  vérification des longueurs et sans régénérer les splits ni les résultats historiques.
- Vérification automatisée des splits et de tous les CSV de prédictions ; recalcul des principales
  métriques avec les seuils publiés ; intervalles bootstrap à 95 % (1 000 réplications, seed 42).
- Tests de régression sur les vrais checkpoints et la démo ; workflow CI pour un clone neuf.

## Résultats vérifiés

Les nombres ci-dessous proviennent du recalcul de scripts/12_verify_repository.py sur les
prédictions existantes. Ce ne sont pas de nouveaux entraînements.

| Réentrance — test v2 | F1 | Intervalle bootstrap 95 % |
|---|---:|---:|
| XGBoost | 0,906 | [0,891 ; 0,920] |
| Bi-LSTM | 0,752 | [0,731 ; 0,773] |
| Fusion hors réentrance | 0,839 | [0,821 ; 0,856] |

Ces intervalles supposent des observations indépendantes par contrat et ne corrigent ni
les clones proches, ni le bruit des labels, ni le choix antérieur des expériences après
consultation du test. Le gain hybride sur Bi-LSTM ne dépasse pas la baseline XGBoost.
Le vocabulaire et les poids livrés restent inchangés ; les métriques originales restent archivées.

## Plan de travail ordonné et critères de fin

| Priorité | Travail | Critère de fin | État |
|---|---|---|---|
| 1 | Corriger la démo, les scores/seuils et les contrôles d'entrée | Tests des deux checkpoints et de la fusion réussis | Réalisé |
| 2 | Rendre les données d'entraînement récupérables | 11 497 fichiers d'opcodes et contrôle des longueurs | Réalisé : 11 497 fichiers restaurés |
| 3 | Recalculer et auditer les résultats disponibles | IDs alignés, zéro chevauchement, métriques cohérentes | Réalisé |
| 4 | Documenter le vrai périmètre et les limites | Écarts au plan expliqués, aucune affirmation de reproduction fidèle | Réalisé |
| 5 | Créer une évaluation indépendante | Corpus positif ET négatif, sources et familles documentées | Diagnostic CGT réalisé sur 123 contrats ; extension et contrôle des familles restent à faire |
| 6 | Refaire le stacking | Prédictions hors pli ; supprimer aussi la sévérité issue des alertes cibles ; sélection sur validation | À entraîner après fixation du nouveau protocole |
| 7 | Reproduire Op2Vec puis comparer les variantes | Code/article complet vérifiés, corpus embedding distinct, versions fixées, plusieurs seeds | Non réalisé ; le modèle actuel est une variante |
| 8 | Élargir la comparaison statique | Environnement avec compilateurs compatibles, taux de succès et temps bout en bout comparables | Non réalisé : sorties Mythril/SmartCheck absentes |

Ne pas ajouter des couches profondes ou des classes uniquement pour augmenter le périmètre.
La priorité scientifique est la qualité des labels et la validité du test. Les prolongements 5–8
restent des expériences distinctes. Le diagnostic externe ci-dessous constitue une première
évaluation indépendante des labels Slither, sans établir une validation générale du système.


## Diagnostic externe indépendant des labels Slither — CGT

Source : [Consolidated Ground Truth](https://github.com/gsalzer/cgt), révision
`f8cd72cf7fbbfebc809c454667eee271706a4b2b`. Ses auteurs décrivent des évaluations
manuellement vérifiées, positives et négatives. Le protocole retient SWC-107, écarte
les annotations contradictoires d'un même bytecode, tire au plus 64 exemples de chaque
label avec seed 42, puis exclut les correspondances exactes de bytecode/opcodes avec
les 11 497 contrats internes et les doublons de l'échantillon. Les familles de clones
proches ne sont pas contrôlées. Le code téléchargé reste en cache local, non versionné.

Sur 128 candidats, 5 exclus et 123 évalués (59 positifs), avec le checkpoint binaire
inchangé et son seuil 0,38 choisi antérieurement sur la validation interne :

| Mesure | Valeur |
|---|---:|
| Précision | 0,400 |
| Rappel | 0,305 |
| F1 | 0,346 |
| ROC-AUC | 0,479 |
| TN / FP / FN / TP | 37 / 27 / 41 / 18 |

Fichiers : `scripts/14_external_cgt.py`, `predictions/cgt_reentrance_external.csv`,
`baselines/cgt_external_metrics.json`. Aucune sélection de seuil sur ces labels externes.
Ce diagnostic est défavorable à la généralisation du Bi-LSTM livré. Il ne permet pas
à lui seul d'attribuer la baisse à un facteur précis : CGT utilise ici du bytecode de
création, sa population diffère de HF et SWC-107 n'est pas exactement le groupe Slither
incluant la réentrance bénigne. L'échantillonnage équilibré ne mesure pas la prévalence réelle.
La fusion n'est pas évaluée sur CGT, faute de features Slither comparables. Il faut donc
conserver ce résultat négatif dans le rapport et éviter toute revendication d'audit fiable.

## Journal des vérifications finales

- 15 tests réussis sous Windows, Python 3.13.5, PyTorch 2.15.0+cpu, scikit-learn 1.9.1.
- Démo vérifiée avec AppTest, avec et sans contexte statique, sur les vrais artefacts.
- Parité du lecteur rapide avec pyevmasm testée sur les 256 octets isolés et des
  séquences pseudo-aléatoires, dont des PUSH incomplets.
- 23 CSV internes vérifiés, zéro chevauchement des IDs et zéro fichier d'opcodes manquant.
- Checkpoints rejoués sur les 2 300 contrats de test : écart maximal inférieur à 1e-6
  pour chaque modèle et la fusion (`docs/replay_results.json`).
- Contrôle externe CGT exécuté ; les scores et décisions restent distincts du test v2.
- Compilation Python et contrôle des espaces Git réussis.
- Workflow GitHub Actions ajouté ; son exécution distante reste à observer après publication.
- Le lecteur pyevmasm historique utilise le fork Istanbul : les opcodes plus récents
  ne sont pas correctement représentés. Le lecteur rapide conserve cette limite pour
  rester compatible avec les poids entraînés ; une migration imposerait de reconstruire
  les données et de réentraîner les modèles.
