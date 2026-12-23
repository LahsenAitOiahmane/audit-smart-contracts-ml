# Partie III — Modèle retenu, validation externe et plateforme locale

## 1. Ce que nous avons entraîné nous-mêmes

Le projet a entraîné des **modèles propres** sur les données du module :
Random Forest, XGBoost et SVM à partir de n-grammes d'opcodes, puis un
Bi-LSTM sur les séquences d'opcodes. Il a également testé une fusion du
Bi-LSTM avec des caractéristiques statiques. Ces modèles sont distincts des
checkpoints Hugging Face évalués plus tard.

Le corpus v2 contient **11 497 contrats uniques**, répartis en 8 047
contrats d'entraînement, 1 150 de validation et 2 300 de test, sans contrat
identique dans plusieurs partitions. Les labels `reentrance`, `arithm`,
`unchecked` et `access_control` sont dérivés de sorties Slither : cette
origine rend le test interne utile pour la reproductibilité, mais ne
constitue pas une vérité indépendante sur l'exploitabilité.

Le Bi-LSTM binaire a un embedding de 64 dimensions, une couche bidirectionnelle
de taille cachée 96 par direction, un dropout de 0,3, un pooling moyen et
maximal, puis une sortie binaire. Il voit **256 opcodes** par contrat après
échantillonnage uniforme ; la plupart des séquences sont plus longues. Les
paramètres ont été ajustés pendant trois epochs sur CPU avec AdamW
(`lr=0,001`, `weight_decay=0,0001`), batch 64, `BCEWithLogitsLoss` pondérée
et clipping du gradient à 1,0. Le seuil vient de la validation, pas du test.
Dans l'expérience initiale, il atteint F1 **0,752** sur le test interne ;
XGBoost atteint **0,906** sur la même cible et le même test. La variante
multi-label possède cinq sorties indépendantes, dont les résultats par classe
sont détaillés en partie II.

La validation plus stricte v4 a répété l'entraînement pour les seeds
**7, 21 et 42**, avec séparation par groupes de contrats proches et rôles
distincts pour l'entraînement, le choix de modèle, la calibration et le
test. Sur **2 585 exemples de test** et 1 037 groupes, le F1 moyen du
Bi-LSTM est **0,808** ; la fusion avec les trois caractéristiques statiques
hors réentrance donne **0,803**. Le gain de la fusion n'est pas robuste entre
les seeds. Les fichiers de référence sont
`experiments/validation_v4/protocol.json` et
`experiments/validation_v4/multi_seed_summary.json`. Le corpus original
distinct de 15 000 contrats utilisé pour apprendre l'Op2Vec de l'article
n'est pas publié ; sa reproduction intégrale n'a pas été affirmée.

## 2. Pourquoi un modèle spécialisé supplémentaire

Les bons scores internes sur labels Slither ne se transposent pas de façon
fiable aux contrats externes. Pour améliorer le **triage sur code Solidity**,
nous avons téléchargé et évalué le checkpoint
[SmartBERTv2](https://huggingface.co/FrancoMorales1/SmartBERTv2-Vulnerability-Detection),
déjà pré-entraîné et ajusté par ses auteurs. **Nous n'avons pas entraîné ni
réentraîné SmartBERTv2.** Il classe chaque fonction dans cinq classes,
dont « Re-entrancy » et « Safe ». Nous retirons les commentaires, formatons
la fonction comme décrit par sa carte, limitons l'entrée à 510 tokens et
utilisons le modèle ONNX sur CPU. Une source est signalée si au moins une
fonction reçoit la classe réentrance.

Le checkpoint [TrustChainAI](https://huggingface.co/emekaphilians/trustchainai-codebert)
a aussi été testé comme comparateur. Il lit le début du contrat dans une
fenêtre de 512 tokens et n'a pas été retenu pour la décision principale :
sur trois grandes sources positives BlockBench, les fonctions annotées
commencent bien après cette fenêtre. Il peut désormais être sélectionné
comme sortie comparative dans la plateforme. Le pilote NVIDIA Decision 8B
reste un autre comparateur archivé ; il n'est pas nécessaire à la détection locale.

## 3. Analyse statique ajoutée à SmartBERTv2

La décision expérimentale de la démonstration est : **alerte SmartBERT ET
interaction externe plausible repérée par `call_graph_gate_v2` dans la
source**. Le filtre repère un appel direct, une création de contrat, un
callback typé ou un helper local menant à une interaction externe. Il est
approximatif et opère au niveau du fichier : il peut confirmer une alerte
pour une autre fonction que celle signalée par SmartBERT. La plateforme
affiche donc séparément le score du modèle, la fonction la mieux classée et
les fonctions d'interaction externe. Une alerte reste une demande d'audit
humain, pas une preuve de faille.

| Cohorte | SmartBERT seul | SmartBERT + filtre statique | Limite majeure |
| --- | --- | --- | --- |
| RSD, 71 positifs / 72 négatifs | 61 TP, 42 FP, F1 **0,701** | 61 TP, 40 FP, F1 **0,709** | Cohorte déjà consultée pendant le projet. |
| BlockBench v2, 3 sources positives / 97 négatives | 3 TP, 21 FP, F1 descriptif **0,222** | 3 TP, 15 FP, F1 descriptif **0,286** | Trois positifs seulement ; labels négatifs sans référence d'audit par fichier. |

Ces résultats ont servi à choisir la règle : ils ne sont pas une validation
indépendante de la règle choisie. Sur BlockBench, SmartBERT reconnaît 3/3
**fichiers** positifs, mais une vérification postérieure des fonctions
annotées n'en classe que 2/3 comme réentrantes. Aucun score externe F1
**0,85** n'a été démontré. Protocoles, hashes et prédictions figurent dans
`experiments/hf_specialists_v1/`, `experiments/blockbench_hf_v1/` et
`experiments/hybrid_strategy_v1/`.

## 4. Plateforme et LLM explicatif

La plateforme principale est composée d'un site Next.js (`web/`) et d'une
API FastAPI (`api_platform.py`). Elle permet la création de comptes,
la connexion, un fil d'audit, le dépôt ou collage de code `.sol`,
l'analyse CPU, l'historique SQLite, l'export JSON, l'explication et le chat
attaché à une analyse. Le frontend communique avec l'API par un proxy
Next.js sur la même origine ; la session est signée et conservée dans un
cookie HTTP-only. L'ancienne interface `app_platform.py` reste un prototype
Streamlit utilisable séparément.
Le code source, les résultats et les messages sont conservés dans
`.tools/audit_platform.sqlite`, ignoré par Git. Les mots de passe sont
salés et hachés avec PBKDF2-HMAC-SHA256 ; les requêtes SQL sont paramétrées.
Il s'agit d'un prototype académique pour accès local, pas d'un service
multi-utilisateur exposé à Internet.

Le module NVIDIA est **optionnel** et intervient **après** la détection.
Le modèle par défaut est `nvidia/nemotron-3.5-lightning-30b-a3b`,
configurable par `NVIDIA_CHAT_MODEL`.
Une action explicite envoie à l'API NVIDIA Chat Completions le résultat, des extraits
limités de fonctions pertinentes et jusqu'à trois passages retrouvés par
recherche lexicale dans la documentation versionnée du projet. Ce RAG local
léger ne nécessite ni embeddings ni base vectorielle. Le LLM
explique les observations et répond aux questions, mais ne modifie pas la
classification. Sans `NVIDIA_API_KEY`, l'analyse, l'historique et l'export
fonctionnent ; les boutons d'explication et de chat indiquent la
configuration manquante. L'intégration a été vérifiée avec un transport
simulé et par un appel NVIDIA réel sur un contrat synthétique. **La qualité
des explications sur les contrats réels de l'utilisateur n'a pas été
évaluée.** Une réponse NVIDIA ne constitue pas une seconde validation de
la détection.

La nouvelle interface utilise shadcn/ui et des jetons visuels documentés dans
`web/DESIGN.md`. Le dossier `test_contracts/` fournit six cas de démonstration
chargés depuis le site : deux positifs, deux négatifs pour leur chemin décrit
et deux ambigus. Le triage signale les deux positifs et laisse sans alerte le
cas CEI. Il signale aussi le contrat protégé par verrou (score de classe
0,998), une fausse alerte dans ce contexte. Le hook externe donne un signal
sans exposition statique repérée ; l'autre cas ambigu donne une alerte. Ces
résultats exposent les limites du filtre et du score et ne constituent pas un
benchmark indépendant. Le tableau et les sources sont dans
`test_contracts/README.md`.

Le parcours principal est un fil de conversation. « Nouvel audit » ouvre
un fil vide, sans saisie de message ; le dépôt d'un `.sol` affiche l'attente puis le résultat du
détecteur. Les échanges de chaque contrat restent accessibles dans
l'historique latéral. L'explication NVIDIA ouvre ensuite le chat : le message
saisi apparaît aussitôt à droite, un indicateur d'attente à gauche, puis la
réponse. Un simple salut demande une réponse brève liée au contrat plutôt
qu'une nouvelle fiche d'audit.
Un PDF texte contenant du code Solidity peut aussi être importé : le texte
extrait est montré et modifiable avant toute analyse. Un PDF image sans texte
extractible n'est pas pris en charge.

Avant chaque explication NVIDIA, le site affiche les données envoyées et
demande un accord pour l'explication et les questions suivantes. Les questions
et l'historique récent sont transmis comme messages de conversation. Il accueille l'utilisateur avec le nom du contrat,
le triage et le score. Les réponses Markdown sont rendues en titres, listes
et blocs de code. Le prompt d'explication impose quatre rubriques : résultat,
indices, limites et vérifications humaines. Cette présentation aide à lire
l'analyse, sans transformer le LLM en preuve de vulnérabilité.

### Extension multi-modèles de la plateforme

La version actuelle permet de sélectionner, pour les nouveaux audits, le
modèle `mixed_source_v1` entraîné dans le projet, SmartBERTv2 et TrustChainAI.
Ils sont exécutés successivement sur le code Solidity ; la progression compte
les étapes terminées, y compris le filtre statique et la décision. L'interface
maintient chaque étape visible au moins 3,5 secondes pour la démonstration,
sans retarder le worker ni inventer une étape terminée. Elle affiche leurs décisions, scores et statuts
séparément, ainsi que les désaccords. Le modèle du projet utilisé ici est une
régression logistique sur caractéristiques source ; le Bi-LSTM historique
attend des opcodes et n'est pas appliqué directement au fichier `.sol`.

La règle principale est fixée avant l'inférence : SmartBERTv2 si sélectionné,
sinon le modèle du projet, sinon TrustChainAI. L'alerte nécessite également
une interaction externe détectée par le filtre statique. Un modèle principal
indisponible rend l'analyse non évaluable, sans remplacement silencieux.
Un panneau de code montre les lignes candidates du filtre et la fonction
classée par SmartBERT. Ces positions facilitent la revue humaine, sans
constituer une localisation prouvée de la vulnérabilité ; un appel indirect
est indiqué à l'entrée de sa fonction auxiliaire. Le code extrait d'un PDF
est examiné après confirmation par l'utilisateur, avec sa propre numérotation.
Les scores de classe ne sont ni calibrés entre modèles ni additionnés. Le
LLM reste réservé, après consentement, à l'explication de cet audit et au
chat ; il n'attribue aucun vote à la décision finale. Les nouveaux modes
de sélection n'ont **pas encore de benchmark externe indépendant**.
Le protocole technique, les tâches asynchrones locales et l'option Celery
pour Linux sont décrits dans `docs/plateforme_multimode.md`.

## 5. Reproduction de la plateforme

```powershell
python -m pip install -r requirements-multimode.txt
python scripts/91_fetch_hf_specialists.py smartbert
python scripts/91_fetch_hf_specialists.py trustchain
python -m uvicorn api_platform:app --host 127.0.0.1 --port 8000
```

Dans un second terminal :

```powershell
cd web
npm ci
npm run dev
```

Ouvrir `http://127.0.0.1:3000`. Le guide complet se trouve dans
`docs/plateforme_next_fastapi.md`. L'API et le site ont été testés de
bout en bout avec un vrai checkpoint SmartBERTv2 sur un contrat Solidity de
réentrance ; le résultat était « À examiner ». Ce contrôle est un essai
fonctionnel, pas une nouvelle mesure de précision.

Au premier lancement, créer le compte local dans l'interface. Pour activer
les explications et le chat, définir `NVIDIA_API_KEY` dans l'environnement
ou dans le fichier `.env` non versionné. Le modèle SmartBERT occupe environ
498 Mo sur disque et son processus est resté sous 1 Go de RAM lors des
benchmarks. Les grosses données d'entraînement supprimées ne sont pas
nécessaires à l'inférence de la plateforme.
