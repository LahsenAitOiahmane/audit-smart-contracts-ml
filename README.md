# Audit intelligent des Smart Contracts par ML et analyse statique

## Plateforme Next.js + FastAPI

Le [site Next.js](web/app/page.tsx) utilise l'[API FastAPI](api_platform.py)
pour la connexion locale, l'analyse de code Solidity, le fil de conversation,
l'historique SQLite, l'export JSON et le chat lié à une analyse. L'interface
est disponible en français, anglais et arabe (RTL) ; les réponses du chat
suivent la langue de chaque question. Le profil propose cinq avatars et
une initiale, et les paramètres gèrent la langue et les suppressions. Le
volet d'historique se redimensionne et se replie sur PC. L'assistant de
l'interface reste limité au contrat de l'audit actif ; les demandes hors
sujet ou portant sur d'autres audits sont refusées côté API. Le
[guide de lancement](docs/plateforme_next_fastapi.md) donne les commandes
pour démarrer les deux serveurs. Le [rapport final](docs/rapport_final_complet.md)
distingue les modèles entraînés dans le projet du checkpoint SmartBERTv2
utilisé par la plateforme. L'ancienne interface [Streamlit](app_platform.py)
reste disponible comme prototype.

La détection CPU est locale. La clé `NVIDIA_API_KEY` dans `.env` active
l'explication et le chat avec Nemotron 3.5 Lightning. Un appel réel sur un
contrat synthétique a validé l'accès à l'endpoint NVIDIA. Ces réponses
expliquent le résultat, sans changer la classification.

Le dossier [test_contracts](test_contracts/README.md) contient six contrats
Solidity courts (positifs, négatifs et ambigus) et leurs résultats réellement
observés. Dans **Nouvel audit**, leurs cartes lancent l'analyse. L'interface
utilise [shadcn/ui](web/DESIGN.md), avec un dialogue
avant l'envoi d'extraits à NVIDIA et un chat Markdown contextualisé.
Un PDF texte contenant du code Solidity peut aussi être importé : le code
extrait est montré pour vérification avant le triage local.

## Démonstration locale sur code Solidity

La [stratégie retenue](docs/strategie_hybride_pour_demo_2026-12-18.md) combine
SmartBERTv2 et un filtre statique d'interaction externe. Elle s'exécute sur
CPU avec `python scripts/97_audit_solidity_hybrid.py contrat.sol` ou
`python -m streamlit run app_hybrid.py` après installation de
`requirements-hybrid.txt` et téléchargement du checkpoint SmartBERT.
Il s'agit d'un triage expérimental, avec F1 **0,709** sur RSD ; aucun score
F1 **0,85** n'a été établi sur un test externe inédit.

## Comparaison de modèles spécialisés sur CPU

SmartBERTv2 et TrustChainAI ont été exécutés localement sur les mêmes 143
contrats RSD, avec moins de 1 Go de RAM chacun. Leur F1 de réentrance est
respectivement **0,701** et **0,621**. Une fusion simple avec le pilote NVIDIA
Decision 8B atteint au mieux **0,707** de F1 (SmartBERT OU Decision 8B), sans
validation indépendante ni gain net suffisant pour changer la démo. Voir le
[protocole, les résultats et la reproduction](docs/hf_specialists_comparison_2026-12-18.md).

Un [contrôle externe supplémentaire sur BlockBench v2](docs/blockbench_hf_external_2026-12-18.md)
compte 3 sources positives distinctes et 97 négatives après exclusions.
SmartBERT signale les 3 positives et 21 négatives ; TrustChain ne signale
aucune source. Ce lot est trop petit en positifs pour confirmer la fiabilité
du détecteur.

## Pilote LLM hébergé (réentrance)

Un essai NVIDIA NIM sans téléchargement de modèle local compare trois endpoints
sur des scénarios Solidity vérifiés. Le plus petit modèle exploitable testé,
Nemotron 3.5 Decision 8B, obtient **F1 0,550** sur les 143 scénarios RSD contre
**0,376** pour le candidat ML `mixed_source_v1`, mais ne détecte que **30 des 71**
vulnérables. RSD était déjà connu pendant le développement : le résultat reste
expérimental et n'est pas intégré à la décision de la démo. La commande pour un
fichier Solidity est `python scripts/89_audit_solidity_nvidia.py contrat.sol`.
Voir [protocole et limites](docs/nvidia_llm_pilot_2026-12-18.md).

## Vérification préalable d'une interaction externe

Un contrôle exploratoire retire le signal du modèle avec graphe d'appels si
aucune interaction externe n'est repérée. Il supprime **10 fausses alertes sur
Fürst** et **5 sur RSD** sans y perdre de cas positifs. Sur SCRUBD/CD, il
supprime 5 fausses alertes mais perd aussi **7 vrais positifs** : des appels de
haut niveau, appels hérités ou callbacks échappent au graphe local. Le filtre
n'est donc pas ajouté à la démo. Les prédictions sont dans
`experiments/call_graph_gate_v2/`.

Une extension exploratoire repère aussi les appels sur variables de type
contrat/interface et les API de callback ERC-721. Elle récupère les 7 cas
positifs perdus sur SCRUBD/CD, mais réintroduit 4 fausses alertes : le résultat
final est **33 TP, 30 FP, 12 FN, 72 TN** (balanced accuracy **0,720**). Sur
Fürst et RSD, les résultats restent ceux du filtre précédent. Ce réglage a
été conçu après examen des erreurs de test : il ne constitue pas une validation
indépendante et ne passe pas dans la démo. La reconnaissance des variables
typées est approximative et peut confondre des déclarations provenant de
contrats différents du même fichier. Protocole et prédictions :
`experiments/call_graph_gate_v3/`. Reproduction :
`python scripts/50_extended_exposure_gate.py`.

Un contrôle séparé sur **234 fonctions synthétiques SCRUBD/SD** (16 fichiers,
aucun hash de source ou de fonction identique au corpus CD) ne confirme pas de
gain utile : le modèle initial donne **121 TP, 58 FP, 27 FN, 28 TN** ; les
filtres v2 et v3 donnent tous deux **121 TP, 57 FP, 27 FN, 29 TN**. Leur
balanced accuracy passe seulement de **0,572 à 0,577**. Ces cas synthétiques
étaient disponibles lors des travaux précédents et ne prouvent pas une
généralisation aux contrats réels. Protocole et prédictions :
`experiments/call_graph_gate_sd_v1/`. Reproduction :
`python scripts/51_validate_exposure_sd.py`.

Sur les sources réelles du benchmark agrégé Ca’ Foscari, **426 sources** restent
après exclusion de 4 sources identiques au corpus CD et de 2 doublons. Le modèle
initial prédit presque tout positif (**116 TP, 309 FP, 0 FN, 1 TN**). Le filtre
v2 donne **114 TP, 66 FP, 2 FN, 244 TN** (balanced accuracy **0,885**) ; le
filtre v3 est moins bon ici (**114 TP, 82 FP, 2 FN, 228 TN**, balanced accuracy
**0,859**). Le résultat agrégé dépend fortement de la provenance : le groupe
`other` contient 285 sources sûres et seulement 5 réentrantes ; le filtre v2 y
laisse 47 fausses alertes et manque 1 des 5 positives. Sur le sous-groupe
`_cgt` (66 positives, 22 sûres), il donne **65 TP, 16 FP, 1 FN, 6 TN**
(balanced accuracy **0,629**) ; v3 donne **65 TP, 21 FP, 1 FN, 1 TN**
(**0,515**). Les groupes `_hg` et `_rs` ne changent pas et comptent chacun
seulement 1 et 2 sources sûres. Ce corpus avait déjà été inventorié dans le
projet, ses labels portent sur la source entière et les clones proches ne sont
pas exclus : le score agrégé ne justifie pas une promotion du filtre.
Protocole et prédictions : `experiments/call_graph_gate_aggregated_v1/`.
Reproduction : `python scripts/52_validate_exposure_aggregated.py`.

Un contrôle des clones sur le sous-groupe réel `_cgt` a retiré les sources
proches de fonctions ayant servi à entraîner le modèle et regroupé les sources
quasi identiques entre elles (Jaccard sur 8-grammes de tokens ≥ 0,90). Parmi
les 88 sources initiales, **5** ressemblent à une fonction d'entraînement,
**2** appartiennent à un groupe de sources très proches avec labels opposés,
et **76** restent après toutes les exclusions et la déduplication (55 positives,
21 sûres). Sur ces 76, le filtre v2 donne **54 TP, 15 FP, 1 FN, 6 TN**,
balanced accuracy **0,634** ; v3 donne **54 TP, 20 FP, 1 FN, 1 TN**, balanced
accuracy **0,515**. L'intervalle bootstrap par classe à 95 % pour le gain
apparié de v2 sur le modèle initial est **[0,039 ; 0,238]**, sous l'hypothèse
que les sources restantes sont indépendantes. Cette hypothèse, les labels
portant sur la source entière et l'inspection préalable du corpus empêchent
encore de revendiquer un détecteur fiable sur des contrats inconnus. Audit et
prédictions : `experiments/call_graph_gate_cgt_clone_v1/`. Reproduction :
`python scripts/53_audit_cgt_clones.py` puis `python scripts/54_cgt_bootstrap.py`.

Le [corpus CGT](https://github.com/gsalzer/cgt) fournit un autre contrôle sur
des sources réelles eThor et Zeus. Après exclusion des labels contradictoires
pour une même source, sélection équilibrée avant scoring et déduplication des
clones proches, **68 sources** restent (31 réentrantes, 37 sûres). Le modèle
initial classe les 68 comme positives : **31 TP, 37 FP, 0 FN, 0 TN**. Le filtre
v2 donne **31 TP, 20 FP, 0 FN, 17 TN**, soit balanced accuracy **0,730**
contre **0,500** pour le modèle initial. Le filtre v3 donne exactement les mêmes
décisions. Le gain vient donc entièrement du filtre d'exposition, sans preuve
que le modèle ML distingue les contrats de ce corpus. L'intervalle bootstrap
par classe à 95 % du gain apparié est **[0,149 ; 0,311]**, sous l'hypothèse
d'indépendance des sources conservées. Les labels portent parfois sur un
contrat cible parmi plusieurs dans un fichier ; le corpus n'est pas un audit
prospectif aveugle. Protocole, exclusions et prédictions :
`experiments/cgt_real_transfer_v1/`. Reproduction :
`python scripts/56_prepare_cgt_real.py`, `python scripts/57_audit_cgt_real_clones.py`,
`python scripts/58_score_cgt_real.py`, puis `python scripts/59_cgt_real_bootstrap.py`.

L'analyse des **20 fausses alertes CGT** est dans
`docs/diagnostic_fausses_alertes_cgt.md` : 15 sources ne présentent que des
interactions `send`/`transfer` parmi les appels reconnus, mais ce motif existe
aussi dans 2 vrais positifs. Exiger une exposition dans la même fonction que
le score maximal fait perdre 20 vrais positifs. Aucune de ces règles issues du
test n'est intégrée au détecteur.

Un candidat ML figé avant son entraînement ajoute **11 caractéristiques** sur
les formes d'appel et l'ordre lexical des écritures. Son seuil **0,30** est
choisi sur la seule calibration SCRUBD/CD. Sur le test SCRUBD/CD, sa balanced
accuracy est **0,698** contre **0,715** pour le modèle précédent ; sur Fürst,
**0,642** contre **0,575** ; sur RSD, **0,534** dans les deux cas. Sur CGT,
les deux modèles classent les **68 sources positives** ; l'AUC du nouveau
modèle y est **0,517**, proche du hasard. Le gain Fürst ne se généralise donc
pas. Changer seulement le seuil ne résoudrait pas le mauvais classement des
scores CGT. Ce candidat reste expérimental et n'est pas intégré à la démo.
Protocole, modèle et prédictions : `experiments/interaction_model_v1/`.
Reproduction : `python scripts/61_train_interaction_model.py`, puis
`python scripts/62_interaction_score_diagnostic.py`.

Un modèle déjà entraîné sur des **labels au niveau source** existait dans
`experiments/foscari_source_v1/`. Sans réentraînement ni changement de son seuil
0,57, il a été évalué sur les autres corpus. Un clone proche de ses données de
développement est exclu de CGT : sur les **67** sources restantes, il donne
**23 TP, 3 FP, 7 FN, 34 TN**, balanced accuracy **0,843** et AUC **0,904**.
Sur Fürst, il donne **50 TP, 0 FP, 70 FN, 60 TN** : il manque plus de la moitié
des vulnérables malgré une AUC **0,934**. Sur RSD, il donne **14 TP, 18 FP,
57 FN, 54 TN**, balanced accuracy **0,474** et AUC **0,485**. La calibration
ne transfère pas entre les trois corpus ; ajuster le seuil sur leurs labels
ferait fuiter les jeux de test. Ce modèle reste hors de la démo. Protocole,
audit des clones et prédictions : `experiments/source_model_transfer_v1/`.
Reproduction : `python scripts/63_transfer_source_model.py`.

Un essai supplémentaire mélange les sources Ca’ Foscari avec les sous-ensembles
CGT CodeSmells et Doublade, en retirant les doublons et clones proches des
trois jeux d'évaluation. Il conserve **779 sources** de développement, dont
109 positives ; la calibration représente chaque provenance et chaque classe.
Le seuil **0,75** est choisi sur cette calibration seulement, où la balanced
accuracy atteint **0,928**. Le transfert reste insuffisant : **20 TP, 0 FP,
11 FN, 37 TN** sur CGT ; **30 TP, 0 FP, 90 FN, 60 TN** sur Fürst ; **19 TP,
11 FP, 52 FN, 61 TN** sur RSD. L'AUC est respectivement **0,920**, **0,667**
et **0,576**. Le contrôle postérieur qui laisse une provenance de développement
de côté donne des AUC entre 0,798 et 0,961, mais ces provenances ne couvrent
pas les formes des jeux externes. Le candidat n'est pas intégré à la démo.
Protocole, audit, rôles et prédictions : `experiments/mixed_source_v1/`.
Reproduction : `python scripts/64_prepare_mixed_source.py`,
`python scripts/65_train_mixed_source.py`, puis
`python scripts/66_origin_transfer_diagnostic.py`.

L'analyse des erreurs de ce modèle montre que **80 des 90** positifs manqués
sur Fürst n'ont aucun motif « appel puis écriture dans une même fonction »
reconnu par ses caractéristiques. Les familles CREATE et DELEGATECALL
représentent chacune 30 cas manqués. Sur RSD, **40 des 52** positifs manqués
contiennent un marqueur de garde ; un tel mot ne suffit donc pas à les déclarer
sûrs. Fürst contient **36 modèles de scénario**, chacun décliné en cinq
versions, et RSD **16 familles de scénario** : les 180 et 143 lignes ne sont
pas autant d'observations indépendantes. Diagnostic détaillé :
`python scripts/67_mixed_source_error_analysis.py`.

Un candidat exploratoire ajoute les huit caractéristiques de relations entre
fonctions déjà présentes dans le projet, agrégées au niveau source, sur les
mêmes rôles d'entraînement et de calibration. Son seuil **0,55** vient de la
calibration seule. Sur CGT il donne **23 TP, 0 FP, 8 FN, 37 TN** ; sur Fürst
**40 TP, 20 FP, 80 FN, 40 TN** ; sur RSD **30 TP, 24 FP, 41 FN, 48 TN**. Les
balanced accuracies sont **0,871**, **0,500** et **0,545**. Les corpus externes
avaient déjà été inspectés avant de choisir ces nouvelles caractéristiques ;
ces chiffres sont exploratoires et le candidat n'est pas intégré à la démo.
Protocole et prédictions : `experiments/source_interaction_v1/`.
Reproduction : `python scripts/68_train_source_interaction.py`.

Un nouveau contrôle utilise les [annotations manuelles de Salzano et al.](https://link.springer.com/article/10.1007/s10664-026-10867-7)
et réserve les sources réelles SmartBugs Results avant le scoring. Après
exclusion des clones proches, il reste **1 126 sources de test**, dont **34
positives**. Un candidat entraîné avec **577 sources manuelles** supplémentaires
fait passer le F1 de **0,385 à 0,493** et la balanced accuracy de **0,643 à
0,742**, mais ajoute 10 fausses alertes pour 7 vrais positifs récupérés.
L'intervalle bootstrap du gain F1 est **[-0,021 ; +0,250]** et l'AUC baisse de
**0,810 à 0,783**. Un simple réglage postérieur du seuil de l'ancien modèle
atteint F1 **0,491** ; l'amélioration de la discrimination n'est donc pas
démontrée. Les anciennes comparaisons CGT contiennent 38 sources proches du
nouveau développement ; après leur exclusion, les décisions des deux modèles
sont identiques sur les 30 autres. Le nouveau modèle reste hors de la démo.
Protocole et résultats : `experiments/salzano_transfer_v1/` ; analyse détaillée :
`docs/salzano_amelioration_2026-12-17.md`.
Pour préparer une nouvelle cohorte sans réutiliser ce test, voir
`docs/protocole_annotation_reentrance.md` et
`data/manual_annotation_template.csv`.
Le premier lot pilote est préparé dans `experiments/annotation_pilot_v1/` :
60 sources réelles sans label et un audit des clones. Les deux formulaires
vierges restent disponibles, mais la [revue solo](docs/revue_solo_pilote_2026-12-17.md)
utilise maintenant un triage reproductible et des preuves par fonction. Ce lot
sert au développement après annotation vérifiée, pas à un nouveau score externe.

Le [corpus InPlusLab](https://github.com/InPlusLab/ReentrancyStudy-Data) a aussi
été examiné avant scoring : parmi 46 sources positives, 33 sont identiques à
des sources déjà utilisées et une autre est un doublon. Il ne reste que 12
positives candidates. L'inventaire figé est dans
`experiments/inplus_reentrancy_v1/` ; ce petit ensemble n'est pas présenté
comme confirmation supplémentaire. Un [audit de nouveauté](docs/inplus_positifs_nouveaux_2026-12-17.md)
réduit ces 12 sources à cinq familles de clones, dont deux seulement sans
voisin proche dans le développement connu. Il révèle aussi un conflit de label
sur une source quasi identique. Le modèle actuel détecte la famille positive
`PIG_BANK` ; le statut de l'autre famille reste à confirmer.

Un [audit des attaques Sereum](docs/sereum_attaques_sources_2026-12-17.md)
retrouve quatre fichiers sources sans voisin proche dans les corpus connus,
représentant trois familles de fonctions après rapprochement des deux
`PrivateBank`. Le modèle inchangé détecte `PrivateBank` et `TheDAO`, mais
manque `HODLWallet` au seuil figé. Ce sont des cas de développement déjà
examinés, pas un test indépendant.

Un [essai de caractéristique ciblée](docs/essai_compteur_apres_appel_2026-12-17.md)
repère les mappings vérifiés avant un appel riche en gaz et modifiés après.
Il augmente le score de `HODLWallet`, mais baisse légèrement F1 et balanced
accuracy sur la calibration propre. Sur Salzano réel déjà consulté, le gain F1
est incertain et presque reproduit par un simple changement de seuil de la
base. Le candidat reste expérimental et n'est pas intégré à la démo.

## Appels entre fonctions

Le candidat suivant ajoute aux caractéristiques existantes les appels à une
fonction du même contrat, les créations de contrats et les écritures qui suivent
un appel à une fonction risquée. Sur le test SCRUBD/CD, il atteint balanced
accuracy **0,715** ; sur Fürst **0,575** ; sur RSD **0,534**. Les **39 fausses
alertes sur 60 sources sûres** de Fürst et **58 sur 72** de RSD empêchent sa
promotion. Son protocole, modèle et prédictions sont dans
`experiments/call_graph_v1/`. Ce graphe local reste approximatif : il ne prouve
pas qu'un chemin d'exécution soit réellement exploitable.

## Contrôle du modèle structurel

Le modèle limité à onze caractéristiques de fonction obtient balanced accuracy
**0,665** sur RSD, **0,500** sur Fürst et **0,617** sur le test SCRUBD/CD. Il
manque 80 des 120 cas positifs de Fürst. Les prédictions du contrôle sont dans
`experiments/structure_diagnostic_v1/`. Ces caractéristiques ne suivent pas
encore les appels entre fonctions ou les appels indirects de constructeur.

## Effet des noms de variables

Une expérience exploratoire retire les commentaires et remplace les noms de
variables par des marqueurs tout en conservant leurs répétitions. Sur le test
SCRUBD/CD déjà utilisé, la précision passe de 0,585 à **0,638** et le rappel de
0,844 à **0,667**. Sur Fürst, les fausses alertes passent de 49 à **11 sur 60** ;
sur RSD, la balanced accuracy reste **0,490**. Les résultats et le protocole
sont dans `experiments/identifier_ablation_v3/`. Ces corpus avaient déjà été
examinés : cette expérience sert au diagnostic et ne valide pas un nouveau
détecteur.

## Résultat du transfert entre corpus

Le modèle entraîné sur SCRUBD/CD a été appliqué sans changement de seuil aux
sources de Fürst et aux scénarios RSD de Ca’ Foscari. Le signal d'un fichier est
le score maximal de ses fonctions. Sur **180 sources Fürst**, il donne F1 **0,810**
mais balanced accuracy **0,571**, avec **49 fausses alertes sur 60** sources
non réentrantes. Sur **143 sources RSD**, il donne F1 **0,611** et balanced accuracy
**0,485**, avec **61 fausses alertes sur 72** sources sûres. Ce transfert ne
confirme donc pas une détection fiable. Les prédictions, le protocole figé et
les contrôles de recouvrement sont dans `experiments/source_transfer_v1/`.

Le jeu [SC_UEE](https://github.com/1052445594/SC_UEE) a aussi été audité pour
un contrôle indépendant. Parmi ses 97 sources « RE », 23 sont identiques à des
sources SCRUBD et 64 contiennent une fonction très proche de l'entraînement.
Il ne reste que 10 sources, dont 2 positives : ce jeu n'a pas été scoré comme
benchmark indépendant. L'inventaire et les 87 exclusions sont dans
`experiments/sc_uee_external_v1/`.

## Modèle expérimental entraîné sur fonctions réelles

Une seconde expérience SCRUBD/CD sépare les fonctions par fichier source et par
clones proches avant l'entraînement : **445** fonctions pour apprendre, **147**
pour choisir modèle et seuil, **147** pour le test. Le modèle à n-grammes de
caractères choisi sur la calibration obtient au test **38 vrais positifs, 27
fausses alertes, 7 faux négatifs et 75 vrais négatifs** : précision **0,585**,
rappel **0,844**, F1 **0,691**, balanced accuracy **0,790**. La règle lexicale
obtient F1 0,246 et balanced accuracy 0,553 sur ces mêmes fonctions. Le seuil de
précision 0,60 fixé dans `experiments/scrubd_real_v2/protocol.json` n'est pas
atteint ; ce modèle reste **expérimental**. Ce test interne est exploratoire car
des résultats agrégés sur SCRUBD/CD avaient déjà été vus dans l'expérience v1.

Le modèle sauvegardé peut produire des scores par fonction pour une source
Solidity avec les dépendances de recherche installées :

```powershell
python scripts/42_screen_scrubd_model.py chemin/contrat.sol
```

L'absence de signal ne certifie pas la sûreté du contrat. Une validation sur un
nouveau corpus indépendant reste nécessaire avant toute revendication de
généralisation.

## Vérification sur fonctions réelles SCRUBD

Le [corpus SCRUBD](https://github.com/sujeetc/SCRUBD) est figé à la révision
`9dba192`. L'analyseur syntaxique retrouve 234 fonctions synthétiques (SD) et
739 fonctions réelles (CD) sans ambiguïté ; les 15 autres labels sont exclus avec
une raison enregistrée. Un classifieur à n-grammes de caractères est choisi par
validation croisée entre fichiers SD, puis évalué une fois sur CD. Il classe les
**739 fonctions comme vulnérables** : précision 0,306, rappel 1, F1 0,468 et balanced
accuracy 0,500. Il ne passe pas le critère de promotion et n'est pas dans la démo.
La règle lexicale antérieure atteint balanced accuracy 0,581 sur CD, mais seulement
58 vrais positifs sur 226. Le protocole, le modèle expérimental, toutes les
prédictions et les exclusions se trouvent dans `experiments/scrubd_functions_v1/`.
Pour rejouer l'expérience avec `requirements-research.txt` installé :

```powershell
git clone https://github.com/sujeetc/SCRUBD.git .tools/scrubd
git -C .tools/scrubd checkout 9dba1928d4aea9a5d27014e5f31a8ed0b703f711
python scripts/38_inventory_scrubd.py
python scripts/39_train_scrubd_functions.py
```

Le décalage est net : 63,2 % des fonctions SD retenues sont positives, contre
30,6 % dans CD ; le modèle produit des scores entre 0,562 et 0,782 sur CD. CD a
été constitué à partir de fonctions signalées par au moins un outil d'analyse,
ce qui limite l'extrapolation à tous les contrats réels.

## Contrôle indépendant de la règle source

La règle lexicale a été évaluée sans modification sur le jeu académique de
[Lisa Fürst](https://github.com/lmfuerst/DA_Testdaten), distinct de Ca’ Foscari.
Parmi 260 sources, 80 sont classées « Possibly » et exclues du benchmark binaire.
Sur les **180 labels certains**, la règle trouve **40 des 120** cas réentrants et
produit **20 fausses alertes** : précision **0,667**, rappel **0,333**, F1 **0,444**,
balanced accuracy **0,500** et MCC **0,000**. Une prédiction toujours positive
obtient F1 **0,800** sur ce jeu déséquilibré. Les catégories create-based et
delegated sont entièrement manquées. L’expérience, ses exclusions et les
prédictions sont dans `experiments/fuerst_external_v1/`.

Après avoir récupéré Ca’ Foscari dans `.tools/foscari` comme indiqué plus bas,
le benchmark se rejoue depuis les sources originales avec :

```powershell
git clone https://github.com/lmfuerst/DA_Testdaten.git .tools/fuerst
git -C .tools/fuerst checkout 8986c168c2d79060a8bd1bb095d4e302543fbf61
python scripts/37_benchmark_fuerst_source.py
```

Le script vérifie la révision et publie les empreintes des prédictions et des
exclusions. Les 39 tests locaux rejouent les métriques à partir des CSV versionnés.

Ce test montre que le score RSD 0,689 de la règle ne se transfère pas à tous les
types de réentrance. La démo présente donc le motif comme une aide à la revue,
et jamais comme une décision de sécurité.

## Contrôle expérimental du code source

Le modèle sur onze caractéristiques lexicales des fonctions Solidity obtient
**F1 0,260** sur 141 sources RSD réservées, contre **0,222** pour le modèle bytecode
sur les mêmes cas. La règle explicite « appel externe suivi d'une écriture dans
une `mapping` » obtient **51 vrais positifs, 26 fausses alertes, 20 faux négatifs
et 46 vrais négatifs** sur les 143 sources RSD disponibles (précision 0,662,
rappel 0,718, F1 0,689). Le motif a été examiné sur des exemples RSD avant cette
mesure : le score est donc **exploratoire**. La règle est une analyse lexicale ;
elle ne démontre pas qu'un chemin d'exécution vulnérable existe.

Les preuves et prédictions sont dans `experiments/foscari_source_v1/` et
`experiments/source_rule_v1/`. Pour l'essayer sur un fichier Solidity :

```powershell
python scripts/36_screen_solidity_source.py chemin/contrat.sol
```

## Entraînement sur les annotations vérifiées Ca’ Foscari

L'expérience `experiments/foscari_train_v1/` entraîne deux représentations figées
sur les sources compilées du jeu agrégé et choisit le modèle sur une partition de
sélection, puis le seuil sur une calibration disjointe par groupes de clones.
**78 bundles de bytecode identiques** ont été retirés du jeu agrégé avant la répartition.
Le modèle sélectionné est une régression logistique sur les n-grammes d'opcodes.
Sur la calibration : **F1 0,851**. Sur les **154 scénarios RSD réservés** :
**10 vrais positifs, 10 fausses alertes, 68 vulnérabilités manquées et 66 vrais
négatifs** (précision 0,500, rappel 0,128, F1 0,204). L'intervalle F1 par familles
est [0,058 ; 0,362]. Les 154 prédictions sont rejouables depuis le modèle sauvegardé.
Le modèle reste expérimental et n'est pas substitué à la démo.

Avec le dépôt Ca’ Foscari à la révision indiquée ci-dessous et les dépendances de
`requirements-research.txt`, l'expérience se rejoue par :

```powershell
python scripts/33_train_foscari_bundles.py
```

## Nouveau benchmark de données — scénarios Ca’ Foscari

Le jeu de scénarios [Ca’ Foscari](https://github.com/ca-foscari-reentrancy-research-group/reentrancy-detection-llms)
est figé à la révision `d7c9496`. Sur 154 scénarios, 22 ont plusieurs contrats
compilés sans cible identifiable et 13 ont une séquence d'opcodes déjà présente ;
119 restent évaluables, dont 62 annotés réentrants. Le XGBoost de création déjà
entraîné obtient **0 vrai positif, 0 faux positif, 62 faux négatifs et 57 vrais négatifs**
avec son seuil interne figé (F1 = 0, AUC = 0,581). Les prédictions et exclusions sont
dans `experiments/foscari_rsd_v1/`. Ce résultat est une mesure du modèle existant,
pas un nouveau réglage sur les scénarios.

L'inventaire du jeu agrégé de la même source est dans
`experiments/foscari_aggregated_inventory_v1/` : la révision téléchargée contient
432 sources (120 réentrantes, 312 sûres), dont 410 avec un artefact compilé.
Le README amont annonce 436 contrats ; cet écart est consigné avant tout usage
de ces données pour entraîner un modèle.

Pour rejouer l'inventaire et le benchmark (les caches de corpus internes v4 doivent
avoir été restaurés avec les scripts 11 et 22) :

```powershell
git clone https://github.com/ca-foscari-reentrancy-research-group/reentrancy-detection-llms.git .tools/foscari
git -C .tools/foscari checkout d7c9496121931cff7c55b2047d18fb048fefe2cb
python scripts/32_audit_foscari_aggregated.py
python scripts/31_benchmark_foscari_rsd.py
```

Le benchmark sur le **bytecode runtime** utilise les annotations CGT SWC-107,
garde la source eThor hors entraînement et calibration, et contrôle les clones.
Sur 506 contrats de test, le modèle obtient précision **0,267**, rappel **0,387**,
F1 **0,316** et AUC **0,707** ; l'intervalle F1 par groupes est **[0,176 ; 0,460]**.
Les artefacts vérifiables sont dans `experiments/runtime_source_v1/`. Le modèle est
accessible dans la démo et par `python scripts/30_predict_runtime.py chemin/runtime.hex`.
Il faut fournir le **code d'exécution déployé**. Ce benchmark ne valide pas un usage
comme auditeur automatique : 160 hashes runtime aux labels contradictoires ont été
exclus, et eThor avait été consulté dans les diagnostics exploratoires antérieurs.

Le [diagnostic de généralisation externe](docs/diagnostic_generalisation_externe.md)
explique la faiblesse des résultats CGT et documente une alternative sur le code
complet. Cette alternative ne dépasse pas le XGBoost existant sur CGT et n'est pas
utilisée par la démo. Les signaux de la démo sont exploratoires.

## Validation v4 — 14 décembre 2026

Les trois procédures de validation exécutables sont terminées. Le [bilan final](docs/validation_finale_2026-12-14.md)
et le [statut machine](experiments/validation_v4/validation_status.json) détaillent les preuves et les limites.

- Rejeu TensorFlow du notebook auteur : 10 epochs, prédictions revérifiées sur les 50 lignes de test.
  L'accuracy de 100 % porte sur un split contenant des séquences déjà présentes dans le train.
- Fusion sur les seeds 7, 21 et 42, avec partitions disjointes par groupes : F1 moyen Bi-LSTM 0,808,
  fusion 0,803. Le gain de fusion n'est pas démontré.
- Évaluation externe sur 1 162 contrats CGT après contrôle des clones : F1 Bi-LSTM entre 0,076 et 0,113,
  XGBoost 0,136. La généralisation externe reste faible.
- Le corpus original de 15 000 contrats pour entraîner Skip-Gram n'est pas publié ; cette étape
  originale n'est pas reproduite. Le rejeu du classifieur utilise les vecteurs fournis.

Ce README conserve les expériences historiques v1/v2/v3. La démo utilise leurs poids ; les résultats
v4 et leurs commandes figurent dans le bilan final. Les scores de tests différents ne sont pas
interchangeables.

Vérification des résultats versionnés, sans réentraînement ni environnement TensorFlow :

```powershell
python -m pip install -r requirements-demo.txt
python -m pytest -q
python scripts/26_finalize_validation.py --check-only
```


Projet universitaire (équipe de 2 personnes).

- **Personne A** : données, analyse statique (Slither), baselines classiques (Random Forest, XGBoost, SVM).
- **Personne B** : deep learning (Bi-LSTM, embeddings appris), fusion hybride, démo.

Article de base : Demir, Parlat, Gumus, « Ethereum Blockchain Smart Contract Vulnerability Detection
Using Deep Learning », ISAS 2023.
Dépôt de référence : https://github.com/miralab-ai/blockchain-vulnerability-detection
(`lstm_model.ipynb`, `vectors_v2.kv`, `final.csv`).

## Objectif

Construire un outil d'audit hybride qui combine :

1. un modèle ML entraîné sur les opcodes d'un smart contract ;
2. les résultats d'un analyseur statique (Slither) ;

puis évaluer rigoureusement son apport (precision, recall, F1, temps d'analyse), avec des splits
propres, dédoublonnés et sans fuite de données.

## Structure du dépôt

```
repo/
  data/
    raw/demir/                        # final.csv, lstm_model.ipynb, vectors_v2.kv
    raw/slither_sources/              # sources .sol de l'échantillon de benchmark
    processed/
      dataset_v2.csv                  # 11 497 contrats uniques (labels + features)
      dataset_v2_stats.json           # statistiques reproductibles
      opcodes_v2/<id>.txt             # séquences d'opcodes (11497 fichiers, ~280 Mo)
      opcodes/<id>.txt                # séquences v1 (historique)
    splits/                           # v2 courante : train/val/test + split_metadata_v2.json
    splits_v1/                        # v1 historique (final.csv, 121 contrats)
  static/
    static_features.csv               # A -> B : features Slither par contrat
    time_benchmark.csv                # A -> B : temps mesurés
    slither_agreement.csv             # accord Slither frais vs labels du dataset
    slither_sample.csv                # échantillon utilisé pour le benchmark
    json/<id>.json                    # sorties Slither brutes (59 contrats)
  baselines/
    metrics.csv                       # toutes les métriques (val + test)
    summary.json                      # résumé par modèle / cible
    times.csv                         # temps d'entraînement / inférence
    confusion_*.csv                   # matrices de confusion
    external_metrics.csv              # évaluations de prédictions externes (Personne B)
  predictions/                        # <modele>_<cible>_{val,test}.csv
  docs/
    rapport_final_complet.md          # rapport final assemblé (A + B)
    A_donnees_statique_baselines/     # journal, plan, rapport, slides, figures
    B_deeplearning_hybride_demo/      # rapport B, journal, slides, passation
  scripts/
    01_inspect_final.py               # inspection de final.csv (v1)
    02_make_splits_v1.py              # splits v1 (historique)
    03_build_dataset_slither.py       # dataset v2 + splits
    04_slither_benchmark.py           # benchmark Slither
    05_baselines.py                   # RF / XGBoost / SVM
    06_evaluate_predictions.py        # protocole d'évaluation (prédictions de B)
    07_dataset_stats.py               # statistiques + figure des longueurs
    10_assemble_final_report.py       # assemble le rapport final A + B
  scripts_b/
    model.py                          # vocabulaire, encodage, Bi-LSTM
    train_bilstm.py                   # entraînement binaire / multi-label
    hybrid_fusion.py                  # ablation statique / Bi-LSTM / hybride
    README.md
  app.py                              # démo Streamlit
  models/                             # checkpoints légers versionnés
  README.md
```

## Contrats d'échange (à respecter strictement)

### `data/splits/*.csv`

Colonnes : `id`, `label_binaire`, `label_reentrance`, `label_arithm`, `label_unchecked`,
`label_access_control`, `n_tokens`, `opcodes_path`.

- `id` = hash SHA-256 du bytecode normalisé ; un contrat n'apparaît que dans **un seul** split.
- `opcodes_path` est relatif à la racine du dépôt.
- Les lignes sont triées par `id`.
- Seed 42, split 70/10/20 stratifié par classe primaire, **par contrat unique**.
- Aucun rééquilibrage avant le split.

### `static/static_features.csv`

`id, n_detecteurs_total, n_reentrance, n_arithm, n_unchecked, n_access_control, severite_max,
temps_slither_s` — une ligne par contrat, mêmes ids que les splits. `temps_slither_s` n'est
renseigné que pour les 59 contrats effectivement analysés localement.

### `predictions/<modele>_<cible>_{val,test}.csv`

`id, p_<cible>, temps_inference_s` — mêmes ids et même ordre que le split correspondant.
Le script `06_evaluate_predictions.py` vérifie le format et calcule les métriques.

## Dataset v2 (courant)

Source : Hugging Face `mwritescode/slither-audited-smart-contracts`
(fichiers `contracts0.parquet` + `contracts8.parquet`), labels générés par Slither.
Conversion bytecode → opcodes avec `pyevmasm`, dédoublonnage par hash du bytecode puis par hash de
la séquence d'opcodes.

| Split | Contrats | clean | vulnerable | reentrance | arithm | unchecked | access_control |
|---|---:|---:|---:|---:|---:|---:|---:|
| train | 8 047 | 3 100 | 4 947 | 3 082 | 1 791 | 1 357 | 1 717 |
| val | 1 150 | 443 | 707 | 441 | 244 | 191 | 247 |
| test | 2 300 | 886 | 1 414 | 881 | 499 | 397 | 507 |
| **total** | **11 497** | **4 429** | **7 068** | **4 404** | **2 534** | **1 945** | **2 471** |

- Multi-label : 4 429 contrats sans vulnérabilité cible, 3 873 avec 1 classe, 2 207 avec 2,
  885 avec 3, 103 avec 4.
- Longueur des séquences : médiane 3 651 tokens, moyenne 4 421, p95 10 379, max 18 673.
- Vocabulaire : 142 opcodes distincts (sans immédiats PUSH).
- Chevauchement train/val/test : **0** (assertions dans le script 03).
- Métadonnées complètes : `data/splits/split_metadata_v2.json`.
- Statistiques : `data/processed/dataset_v2_stats.json`.

### Mapping détecteurs Slither → classes

| Classe | Détecteurs Slither |
|---|---|
| `reentrance` | `reentrancy-eth`, `reentrancy-no-eth`, `reentrancy-benign`, `reentrancy-unlimited-gas` |
| `arithm` | `divide-before-multiply` |
| `unchecked` | `unchecked-transfer`, `unchecked-lowlevel`, `unchecked-send` |
| `access_control` | `tx-origin`, `arbitrary-send`, `suicidal`, `controlled-delegatecall`, `controlled-array-length`, `unprotected-upgrade` |

Les contrats qui n'ont **que** des détecteurs hors classes cibles (ex. `locked-ether`,
`weak-prng`, `incorrect-equality`) sont exclus du binaire « vulnérable vs clean » (label ambigu) ;
ils restent comptés dans les statistiques de construction (3 479 exclus).

## Analyse statique Slither

- Slither 0.11.6 exécuté localement avec `solc 0.8.19`.
- Échantillon : 250 sources, dont **59 analysées avec succès** ; 187 non mesurées car leur pragma
  exige un `solc` ancien (0.4 à 0.7), binaire bloqué par Smart App Control sous Windows.
- Temps mesurés (59 contrats) : moyenne 0,67 s, médiane 0,58 s, écart-type 0,30 s, max 1,91 s.
- Accord entre notre exécution et les labels du dataset HF :
  `reentrance` 88,1 %, `arithm` 100 %, `unchecked` 100 %, `access_control` 76,3 %.
  Cet accord élevé confirme que les labels sont **circulaires** (produits par le même outil) —
  limite méthodologique majeure à discuter dans le rapport.

## Baselines classiques (test v2, seed 42)

Features : n-grammes d'opcodes (1–2), 6 000 features max, `min_df=3`, vectorisation ajustée sur le
train uniquement. Seuil choisi sur la validation (max F1).

| Cible | Modèle | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|
| vulnerable | Random Forest | 0,918 | 0,922 | 0,947 | 0,934 | 0,976 |
| vulnerable | XGBoost | 0,921 | 0,923 | 0,952 | **0,937** | 0,978 |
| vulnerable | SVM linéaire | 0,907 | 0,911 | 0,939 | 0,925 | 0,969 |
| vulnerable | Naïf (majoritaire) | 0,615 | 0,615 | 1,000 | 0,761 | 0,500 |
| reentrance | Random Forest | 0,925 | 0,910 | 0,892 | 0,901 | 0,977 |
| reentrance | XGBoost | 0,927 | 0,899 | 0,913 | **0,906** | 0,979 |
| reentrance | SVM linéaire | 0,912 | 0,886 | 0,884 | 0,885 | 0,968 |
| reentrance | Naïf (majoritaire) | 0,617 | 0,000 | 0,000 | 0,000 | 0,500 |

- Métriques complètes (val + test) : `baselines/metrics.csv`.
- Résumé : `baselines/summary.json` ; temps : `baselines/times.csv`.
- Importance des n-grammes : `baselines/feature_importance_<modele>_<cible>.csv`.
- Prédictions : `predictions/{random_forest,xgboost,svm_lineaire}_{vulnerable,reentrance}_{val,test}.csv`
  et alias binaires `predictions/{rf,xgb,svm}_test.csv` (strictement identiques aux fichiers
  `*_reentrance_test.csv`, mêmes ids et même ordre que `test.csv`).
- Figures : `fig06_baselines_f1.png`, `fig07_baselines_roc.png`, `fig08_baselines_time.png`,
  `fig11_baselines_features.png`.

### Compléments : n-grammes, validation croisée, multi-label

**Effet de la taille des n-grammes** (XGBoost, cible `reentrance`, test) :

| n-grammes | Features | F1 | ROC-AUC |
|---|---:|---:|---:|
| 1 | 142 | 0,898 | 0,972 |
| 1–2 | 6 000 | 0,906 | 0,979 |
| 1–3 | 12 000 | **0,909** | 0,980 |

**Validation croisée 3 folds sur le train** (cible `reentrance`, seuil 0,5) :

| Modèle | F1 moyen | Écart-type | ROC-AUC moyen |
|---|---:|---:|---:|
| Random Forest | 0,883 | 0,005 | 0,971 |
| XGBoost | 0,891 | 0,003 | 0,973 |
| SVM linéaire | 0,830 | 0,006 | 0,931 |

**One-vs-rest multi-label** (F1 test) :

| Modèle | reentrance | arithm | unchecked | access_control |
|---|---:|---:|---:|---:|
| Random Forest | 0,901 | 0,755 | 0,754 | 0,801 |
| XGBoost | **0,906** | **0,769** | **0,773** | **0,808** |
| SVM linéaire | 0,861 | 0,713 | 0,720 | 0,700 |

- Fichiers : `baselines/ngram_metrics.csv`, `baselines/cv_metrics.csv`,
  `baselines/multilabel_metrics.csv`, `baselines/extended_summary.json`.
- Prédictions multi-label : `predictions/{random_forest,xgboost,svm_lineaire}_multilabel_test.csv`.
- Figures : `fig12_ngram_comparison.png`, `fig13_multilabel_f1.png`, `fig14_cv_f1.png`.

### Baseline historique sur `final.csv` (splits v1)

Pour répondre à la consigne « commencer sur `final.csv` », `scripts/09_baseline_final_csv.py`
rejoue RF / XGBoost / SVM sur les splits v1 (84/12/25 contrats, cible `reentrance`). Résultat :
F1 = 1,000 (RF et XGBoost) et 0,980 (SVM), avec un test de **25 contrats dont 24 positifs**.
Ce résultat n'est **pas** une performance réelle : il illustre l'instabilité et le biais de
`final.csv`. Les chiffres de référence restent ceux des splits v2 ci-dessus.
Fichiers : `baselines/final_csv_baseline_metrics.csv`,
`baselines/final_csv_baseline_summary.json`, `fig15_final_csv_baseline.png`.

## Bloc B — Bi-LSTM, fusion hybride et démo

Modèle volontairement compact (CPU, 4 threads, seed 42, `max_len=256`, 1 couche, hidden 96,
3 epochs). Vocabulaire appris sur le train uniquement (144 tokens) ; seuils choisis sur la
validation ; test utilisé une seule fois. Détail : `scripts_b/README.md` et
`docs/B_deeplearning_hybride_demo/rapport_section.md`.

### Bi-LSTM `reentrance` (test v2)

| Modèle | Précision | Rappel | F1 | ROC-AUC | ms/contrat |
|---|---:|---:|---:|---:|---:|
| **Bi-LSTM (256 opcodes)** | 0,671 | 0,855 | 0,752 | 0,875 | 1,87 |
| XGBoost (n-grammes, rappel) | 0,899 | 0,913 | **0,906** | 0,979 | — |

Le Bi-LSTM est **en dessous** de la baseline XGBoost : troncature à 256 opcodes alors que 98 % des
contrats sont plus longs, budget CPU réduit, pas d'Op2Vec pré-entraîné. Résultat assumé.

### Multi-label (test v2, F1)

| `vulnerable` | `reentrance` | `arithm` | `unchecked` | `access_control` | macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 0,848 | 0,750 | 0,440 | 0,397 | 0,443 | **0,576** |

### Fusion hybride et fuite de label

`n_reentrance` (feature statique Slither) est exactement `label_reentrance` : un modèle qui
l'utilise atteint F1 = 1,000 **par construction**. C'est une fuite, pas une performance. Ablation
sans `n_reentrance` ni `n_detecteurs_total` (test) :

| Variante | Précision | Rappel | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| Bi-LSTM seul | 0,671 | 0,855 | 0,752 | 0,875 |
| statique hors réentrance | 0,799 | 0,823 | 0,811 | 0,939 |
| **hybride hors réentrance** | 0,771 | 0,919 | **0,839** | 0,955 |

La fusion apporte +0,087 au Bi-LSTM, mais les features restantes viennent du même outil que les
labels : le gain reste structurellement favorisé.

- Métriques : `baselines/bilstm_reentrance_metrics.json`, `baselines/bilstm_multilabel_metrics.json`,
  `baselines/hybrid_ablation.csv`, `baselines/hybrid_summary.json`, `baselines/external_metrics.csv`.
- Prédictions : `predictions/bilstm_test.csv`, `predictions/bilstm_multilabel_test.csv`,
  `predictions/hybrid_test.csv` (variante hors réentrance, seuil 0,31).
- Modèles : `models/bilstm_reentrance.pt` (2,4 Mo), `models/bilstm_multilabel.pt`,
  `models/hybrid_fusion.joblib`.
- Démo : `app.py` (Streamlit), testée headless (HTTP 200) et via `AppTest`.

## Reproductibilité

Chaque expérience note : seed, hyperparamètres, version du dataset, commit Git.
Aucun chiffre du rapport sans fichier de résultats versionné.

Ordre d'exécution :

```powershell
.venv\Scripts\python.exe scripts\01_inspect_final.py          # v1, historique
.venv\Scripts\python.exe scripts\02_make_splits_v1.py         # v1, historique
.venv\Scripts\python.exe scripts\03_build_dataset_slither.py  # dataset + splits v2
.venv\Scripts\python.exe scripts\04_slither_benchmark.py      # analyse statique
.venv\Scripts\python.exe scripts\05_baselines.py              # RF / XGBoost / SVM
.venv\Scripts\python.exe scripts\06_evaluate_predictions.py predictions\bilstm_test.csv
.venv\Scripts\python.exe scripts\07_dataset_stats.py          # statistiques
.venv\Scripts\python.exe scripts\08_baselines_extended.py     # n-grammes 1-3, CV, multi-label
.venv\Scripts\python.exe scripts\09_baseline_final_csv.py     # baseline historique final.csv (v1)
# Bloc B
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task reentrance --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 30
.venv\Scripts\python.exe scripts_b\train_bilstm.py --task multilabel --epochs 3 --max-len 256 `
  --hidden 96 --layers 1 --threads 4 --batch-size 64 --patience 2 --max-minutes 35 `
  --init-from models\bilstm_reentrance.pt
.venv\Scripts\python.exe scripts_b\hybrid_fusion.py
.venv\Scripts\streamlit.exe run app.py
.venv\Scripts\python.exe scripts\10_assemble_final_report.py   # rapport final A + B
```

## État d'avancement

- [x] Structure du dépôt et documentation initiale
- [x] Environnement Python (`.venv`, voir `requirements.txt`)
- [x] Inspection de `final.csv` (dépôt Demir) — biais majeur documenté
- [x] Splits v1 sans fuite de données (par contrat unique) — historique dans `data/splits_v1/`
- [x] Dataset v2 élargi + splits définitifs (11 497 contrats uniques)
- [x] Analyse statique Slither + `static_features.csv` + benchmark de temps
- [x] Baselines RF / XGBoost / SVM + prédictions au format d'échange
- [x] Compléments baselines : n-grammes 1–3, validation croisée, multi-label one-vs-rest
- [x] Baseline historique sur `final.csv` (v1) documentée comme biaisée
- [x] Protocole d'évaluation des prédictions de la Personne B
- [x] Chapitres Données / Analyse statique / Baselines (`rapport_final_A.md`) + diapositives
- [x] Bi-LSTM `reentrance` + multi-label, évalués au format d'échange
- [x] Fusion hybride + ablation « hors réentrance » (fuite de label documentée)
- [x] Démo Streamlit (`app.py`) + chapitre B (`rapport_section.md`)

## Données et versions

| Élément | Version / date | Source |
|---|---|---|
| `final.csv` | récupéré le 2026-12-06 | dépôt Demir |
| Dataset v2 | généré le 2026-12-06 | Hugging Face `mwritescode/slither-audited-smart-contracts` |
| Splits v1 | seed 42 | `data/splits_v1/split_metadata.json` |
| Splits v2 | seed 42 | `data/splits/split_metadata_v2.json` |
| Slither | 0.11.6 + solc 0.8.19 | environnement local |
| Python | 3.12.10 | `.venv` |

## Limites connues

1. `final.csv` (article de base) n'est pas exploitable tel quel : 1 248 lignes pour 122 contrats
   uniques, dont 8 clean uniques répétés ~126 fois. D'où le dataset v2.
2. Les labels v2 sont générés par Slither : **labels circulaires**, l'accord outil/dataset est
   mécaniquement élevé (voir `static/slither_agreement.csv`).
3. Une seule version de `solc` (0.8.19) est disponible localement : les contrats 0.4–0.7 ne sont pas
   mesurés par le benchmark de temps.
4. Les baselines utilisent des n-grammes d'opcodes : elles capturent la forme du bytecode, pas la
   sémantique ; les scores élevés doivent être interprétés avec la limite des labels.
5. Aucun rééquilibrage n'a été appliqué ; la classe positive reste minoritaire pour `reentrance`.
6. Le Bi-LSTM ne voit que 256 opcodes par contrat, alors que 98 % des contrats sont plus longs :
   la performance du bloc B est plafonnée par cette troncature.
7. `n_reentrance` (feature statique) est identique à `label_reentrance` : toute fusion qui
   l'inclut obtient F1 = 1,000 par construction. Seule l'ablation « hors réentrance » est
   interprétable, et elle reste favorisée par la source commune (Slither).

## Licence / usage

Projet académique. Les datasets et outils tiers conservent leurs licences respectives.

## Revue et vérification du 13 décembre 2026

La comparaison détaillée avec le plan initial, l'historique des contributions et le plan
ordonné sont dans [docs/revue_et_plan_2026-12-13.md](docs/revue_et_plan_2026-12-13.md).
Les résultats précédents sont conservés. La démo utilise désormais le score binaire pour
la fusion et les seuils propres à chaque modèle, accepte le bytecode et exporte un JSON.
La saisie des résultats statiques reste manuelle et doit être activée explicitement.

### Démarrer depuis un clone neuf

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-demo.txt
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m streamlit run app.py
```

`requirements-demo.txt` fixe scikit-learn à 1.9.1, version inscrite dans le modèle hybride
livré. `requirements.txt` reste l'environnement étendu pour les scripts historiques et Slither.
L'absence de données brutes n'empêche pas d'utiliser les checkpoints ni de vérifier les CSV.

Pour restaurer les 11 497 séquences nécessaires à l'entraînement ou au rejeu des modèles :

```powershell
.venv\Scripts\python scripts\11_restore_opcodes.py
.venv\Scripts\python scripts\12_verify_repository.py
.venv\Scripts\python scripts\13_replay_inference.py
```

La restauration télécharge environ 207 Mo de Parquet depuis la révision HF
`13594107c7afa216cb0c126f38b8ff6548112dcf`, conserve les splits, vérifie les longueurs
et produit un manifeste local dans `.tools/`. Les données téléchargées ne sont pas commitées.
Le script 12 recalcule les métriques publiées et les intervalles bootstrap ; le script 13
rejoue les checkpoints sur tout le test pour comparer aux prédictions versionnées.

### Portée scientifique à respecter

- `arithm` désigne ici `divide-before-multiply`, pas une détection d'overflow/underflow.
- `reentrance` inclut des alertes bénignes selon le mapping historique.
- L'échantillonnage uniforme conserve 256 positions réparties sur le contrat : ce n'est pas
  une coupe des 256 premiers opcodes et il ne conserve pas toutes les relations locales.
- Zéro chevauchement d'identifiants ne garantit pas l'absence de familles de clones proches.
- `severite_max` reste dérivée de toutes les alertes, y compris celles de réentrance ;
  l'ablation historique n'élimine donc pas toute information dérivée du label cible.
- Les scores de base utilisés pour entraîner la fusion ne sont pas hors pli. Le stacking
  doit être refait avec un protocole dédié avant toute nouvelle conclusion scientifique.
- Un diagnostic indépendant CGT est maintenant disponible : 123 contrats, F1 du Bi-LSTM
  0,346 au seuil figé 0,38. Il montre une faible généralisation sur cet échantillon.
  Le benchmark indépendant élargi, Op2Vec fidèle et Mythril/SmartCheck restent à réaliser.


Pour reproduire le diagnostic externe (après restauration) :

```powershell
.venv\Scripts\python scripts\14_external_cgt.py
```

Le corpus CGT est fixé à une révision Git et les labels proviennent des évaluations
manuelles consolidées de ses auteurs. Les 128 candidats sont tirés avant les exclusions ;
123 restent après contrôle des correspondances exactes. Les résultats ne sont pas
comparables directement à ceux du test interne : population, bytecode et définition de
la réentrance diffèrent. Le lecteur historique est basé sur le fork EVM Istanbul.

## Travaux de recherche démarrés après la publication initiale

Le bilan est généré dans [docs/recherche_2026-12-13.md](docs/recherche_2026-12-13.md)
à partir des résultats de `experiments/`. Ces expériences conservent les résultats historiques.

```powershell
python -m pip install -r requirements-research.txt
python scripts/15_hybrid_holdout.py                 # réentraînement + fusion sur partitions disjointes
python scripts/16_demir_reference.py --profile audit # audit du notebook auteur et des vecteurs fournis
python scripts/16_demir_reference.py --profile smoke # test de démarrage seulement, backend torch
python scripts/17_external_comparison.py             # CGT élargi + comparaison Bi-LSTM / XGBoost
python scripts/21_research_report.py                  # bilan factuel à jour
```

La fusion v3 réentraîne le modèle de base : sélection, méta-entraînement et calibration
utilisent trois sous-ensembles distincts de la validation. Les checkpoints et résultats
légers se trouvent dans `experiments/hybrid_holdout_v3/`. Le corpus d'opcodes peut être
chargé depuis un cache gzip local, dérivé des Parquet épinglés, pour éviter les milliers
+d'accès à de petits fichiers. La démo conserve la variante historique tant que la nouvelle
approche n'a pas été intégrée explicitement.

### Profil complet du notebook auteur

Un environnement TensorFlow séparé évite les conflits des backends et de leurs dépendances :

```powershell
python -m venv .venv-tf
.venv-tf\Scripts\python -m pip install -r requirements-demir-tensorflow.txt
.venv-tf\Scripts\python scripts/16_demir_reference.py --profile notebook --backend tensorflow
```

Le test `smoke` tronque les séquences et émet des avertissements de masquage sous Keras/torch :
il ne valide pas une reproduction de l'article. Le runner du notebook utilise les embeddings
fournis par les auteurs ; leur corpus d'entraînement Skip-Gram de 15 000 contrats est absent.
Il documente également les doublons du split original et l'index zéro correspondant à PUSH.

### Diagnostic comparatif des outils statiques, sous Windows

```powershell
python scripts/20_prepare_static_tools.py
npm install --prefix .tools/smartcheck @smartdec/smartcheck@2.0.1 --ignore-scripts
python scripts/18_static_prerequisites.py
python scripts/19_static_paired.py
```

Les archives officielles de Solidity 0.8.19, 0.4.26 et du JRE 8 sont vérifiées par SHA-256
et extraites sous `.tools/`. Le Java système et le PATH restent inchangés. La comparaison
appariée concerne SWC-104 (appels non vérifiés), pas la réentrance : SmartCheck ne comporte
pas de règle explicite de réentrance dans cette version. Les cas de compilation ou d'analyse
en échec ne sont jamais assimilés à des contrats sains. Les sources téléchargées ne sont
pas republiées ; seuls leurs identifiants, labels et résultats sont versionnés.
