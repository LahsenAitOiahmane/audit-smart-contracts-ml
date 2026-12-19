# Ancien prototype Streamlit — guide de lancement

La plateforme principale Next.js + FastAPI est décrite dans
[`plateforme_next_fastapi.md`](plateforme_next_fastapi.md). Ce guide conserve
les commandes de l'interface Streamlit précédente.

## Démarrer

Depuis la racine du dépôt, sur Windows :

```powershell
python -m pip install -r requirements-platform.txt
python scripts/91_fetch_hf_specialists.py smartbert
python -m streamlit run app_platform.py --server.address localhost
```

Le premier écran crée un compte local. Choisir un mot de passe de 12
caractères minimum, puis utiliser la page de connexion. D'autres comptes
locaux peuvent ensuite être créés ; chacun ne voit que ses analyses. La base SQLite se
trouve dans `.tools/audit_platform.sqlite` et n'est pas versionnée. Pour
changer son emplacement, définir `AUDIT_PLATFORM_DB` avant le lancement.
Le checkpoint SmartBERT reste dans `.tools/hf_specialists/smartbert/` : les
grosses données d'entraînement ne sont pas nécessaires à la démo.

## Parcours utilisateur

1. **Nouvelle analyse** : déposer un `.sol` ou coller du code, puis lancer
   le triage local SmartBERTv2 + analyse statique. Taille maximale : 1 Mo.
2. **Vue d'ensemble** : consulter le nombre d'analyses et les cas à revoir.
3. **Historique** : rouvrir le code, les indices et l'explication ; exporter
   un JSON ou supprimer l'analyse et ses messages.
4. **Assistant** : poser des questions sur l'analyse sélectionnée. Le chat
   utilise le résultat, des extraits de code, les derniers messages et
   jusqu'à trois passages récupérés dans la documentation du projet.
5. **Méthode** : lire le protocole, les scores et leurs limites.

Le compte est protégé par un mot de passe salé et haché. Ce mécanisme est
destiné à un usage **sur la machine locale** ; il ne constitue pas un
service d'authentification pour un déploiement public.

## Activer NVIDIA pour l'explication et le chat

Ajouter dans le fichier `.env` non versionné :

```text
NVIDIA_API_KEY=votre_cle_ici
NVIDIA_CHAT_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

Une variable d'environnement `NVIDIA_API_KEY` peut aussi être utilisée.
Sans clé, l'analyse et l'historique fonctionnent ; les réponses NVIDIA
restent indisponibles. Le modèle est configurable, sans changement du détecteur.

Le code source complet est enregistré **localement** dans SQLite. Il n'est
envoyé ni pendant la détection ni pendant la connexion. Une action
« Expliquer avec NVIDIA » ou une question dans le chat transmet le résultat
et quelques extraits pertinents du code. Le LLM peut mal interpréter ces éléments : son texte est une
explication, pas une preuve ni une nouvelle classification.

## Vérification réalisée

- Création du compte, connexion, analyse d'un code Solidity, sauvegarde,
  historique, pages du dashboard et chat désactivé sans clé ont été rejoués
  avec `streamlit.testing.v1.AppTest` sans exception.
- Le stockage SQLite et l'isolement des analyses par identifiant utilisateur
  sont couverts par des tests.
- La construction de l'appel NVIDIA a été testée avec un transport simulé.
  Un appel réel sur un contrat synthétique a confirmé l'accès au modèle.
