# Parcours multi-modèles de la plateforme

## Périmètre et objectif

La plateforme accepte un fichier `.sol` ou du code Solidity extrait d'un PDF texte et confirmé par l'utilisateur. Elle recherche **uniquement des signaux de réentrance**. Un fichier audio ou un PDF scanné sans texte Solidity n'est pas analysable. Ce prototype académique ne certifie ni la vulnérabilité ni l'absence de faille.

L'interface peut activer, pour les **nouveaux** audits, un ou plusieurs détecteurs :

| Détecteur | Provenance | Entrée | Rôle |
| --- | --- | --- | --- |
| Modèle du projet | `experiments/mixed_source_v1/model.joblib`, entraîné dans ce projet | Onze caractéristiques lexicales du code source | Montrer et évaluer notre modèle ; transfert externe limité |
| SmartBERTv2 | Checkpoint préentraîné par des tiers, ONNX local | Fonctions Solidity nommées | Détecteur principal si sélectionné |
| TrustChainAI | Checkpoint préentraîné par des tiers, local | Source tronquée à 512 tokens | Comparaison expérimentale ; son test externe était moins convaincant |
| Filtre statique v2 | Règle locale du projet | Interactions externes dans le fichier | Condition nécessaire pour afficher « À examiner » |

Chaque sortie est conservée séparément avec son statut, sa décision, son score de classe et l'empreinte SHA-256 du checkpoint. Les scores **ne sont pas calibrés entre modèles** et ne forment pas une probabilité globale. Un checkpoint absent ou une erreur reste visible comme tel. Les modèles sont chargés l'un après l'autre pour limiter la mémoire.

Le modèle du projet appelé ici est une régression logistique entraînée sur des caractéristiques Solidity (`mixed_source_v1`). Le Bi-LSTM du projet a été entraîné sur des opcodes EVM : il ne peut pas être appliqué directement au fichier `.sol` importé sans compilation ou bytecode correspondant. L'interface ne prétend donc pas exécuter le Bi-LSTM sur ces sources.

## Règle de triage figée

La priorité est `SmartBERTv2 > modèle du projet > TrustChainAI`, parmi les modèles **sélectionnés**. Si le modèle principal manque ou échoue, le triage est `non analysable` ; l'application ne remplace pas silencieusement sa décision par celle d'un autre. Un signal positif du principal **et** une interaction externe reconnue donnent `À examiner`. Un signal positif sans cette interaction donne `Signal incertain`. Sinon, l'interface montre `Aucune alerte`. Les désaccords entre détecteurs sont signalés séparément.

La règle reprend le filtre SmartBERT + statique retenu dans [`strategie_hybride_pour_demo_2026-12-18.md`](strategie_hybride_pour_demo_2026-12-18.md). Les modes où SmartBERT n'est pas sélectionné et les comparaisons des trois sorties sont **expérimentaux** : leur performance combinée n'a pas été validée sur un nouveau jeu externe fermé. Aucune amélioration de F1, ni un F1 de 0,85, n'est revendiquée. Une éventuelle fusion pondérée doit d'abord fixer ses poids sur un jeu de développement distinct puis les évaluer sur un test externe intact.

## Tâches et progression

`POST /api/audit-jobs` crée une tâche propre au compte. Le client interroge `GET /api/audit-jobs/{id}` ; chaque étape annoncée correspond à un modèle sélectionné, au filtre statique, puis à la décision et à la sauvegarde. `completed / total` compte les étapes réellement terminées ; il ne mesure pas le temps restant. L'interface garde chaque étape affichée au moins 3,5 secondes, même si le serveur a déjà terminé : ce délai sert uniquement à rendre le parcours lisible et ne ralentit pas le worker. L'étape suivante n'est affichée qu'une fois réellement terminée par le serveur. Une tâche en erreur reste en état `failed`. Le code source temporaire est effacé de la table des tâches après succès ou échec ; l'audit terminé garde le code dans la base locale comme auparavant. Les résultats et les tâches sont isolés par identifiant utilisateur.

Après le triage, le panneau latéral « preuves du code » affiche le code source numéroté. Il pointe vers les lignes où le filtre trouve un appel externe, une création de contrat ou un callback typé ; pour un chemin indirect, il pointe vers l'entrée de la fonction auxiliaire. Il peut également mettre en avant la fonction classée par SmartBERT. Ce sont des **indices à vérifier**, pas des lignes dont la vulnérabilité serait démontrée. La localisation concerne le code Solidity confirmé après extraction d'un PDF ; elle peut différer de la pagination du PDF original. Le bouton de demande d'explication apparaît sous les résultats par modèle.

Par défaut, un seul worker local traite les tâches successivement sur Windows. Pour un déploiement Linux disposant de Redis et d'une base SQLite partagée entre API et worker :

```bash
python -m pip install -r requirements-worker.txt
export AUDIT_TASK_BACKEND=celery
export AUDIT_CELERY_BROKER=redis://localhost:6379/0
celery -A scripts_b.audit_jobs:celery_app worker --loglevel=info --concurrency=1
```

Le serveur FastAPI doit recevoir les mêmes variables. Le mode Celery est optionnel ; le broker et le worker doivent être opérationnels avant de soumettre un audit. Garder une concurrence de un tant que la consommation RAM des trois modèles n'a pas été mesurée sur la machine cible.

## Assistant et confidentialité

La détection locale ne sollicite pas le LLM. Après consentement explicite, l'assistant reçoit le résultat de **cet audit** et jusqu'à quatre extraits de fonctions pertinents pour expliquer les signaux et répondre aux questions. Il ne contribue pas au triage. Son opinion peut être erronée et ne constitue pas une validation indépendante. Le consentement existant reste requis ; aucun autre audit ni donnée de compte n'est ajouté au contexte.

## Reproduction et limites

Le bundle du modèle du projet est versionné. Les checkpoints SmartBERT et TrustChain sont téléchargés séparément via `scripts/91_fetch_hf_specialists.py` et gardés sous `.tools/`, ignoré par Git. L'API `/api/models` indique leur disponibilité sur la machine. Les anciens audits gardent leur résultat initial ; un changement de sélection ne les recalcule pas. L'export JSON conserve les sorties et la règle utilisée.

Pour une nouvelle installation, utiliser `python -m pip install -r requirements-multimode.txt`, puis télécharger les checkpoints avec `python scripts/91_fetch_hf_specialists.py smartbert` et `python scripts/91_fetch_hf_specialists.py trustchain`. Ici, l'environnement local `.tools/venv_hf` et les checkpoints étaient déjà présents. En cas de bibliothèque d'inférence ou de checkpoint absent, la sortie du modèle porte `error` ou `unavailable` ; elle n'est jamais présentée comme un résultat négatif.

Les tests de l'API et de la règle vérifient les étapes, la séparation des sorties, la priorité du modèle principal et l'isolation des comptes. Ils ne remplacent pas un nouveau benchmark externe annoté. Avant de parler de produit commercial : établir un protocole d'évaluation externe, étendre le périmètre au-delà de la réentrance et faire examiner la sécurité du service et de son hébergement.
