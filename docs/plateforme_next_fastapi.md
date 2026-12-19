# Plateforme locale Next.js + FastAPI

## Lancement sur Windows

Depuis la racine du dépôt, installer les dépendances et le checkpoint
SmartBERTv2 une fois :

```powershell
python -m pip install -r requirements-api.txt
python scripts/91_fetch_hf_specialists.py smartbert
```

Dans le premier terminal, démarrer l'API Python :

```powershell
python -m uvicorn api_platform:app --host 127.0.0.1 --port 8000
```

Dans le second terminal, démarrer le site :

```powershell
cd web
npm ci
npm run dev
```

Ouvrir <http://127.0.0.1:3000>. Créer le premier compte local avec un mot de
passe d'au moins 12 caractères. Le site transmet `/api/*` au serveur FastAPI
par une réécriture Next.js ; le navigateur utilise donc la même origine pour
la session. L'API peut être consultée directement sur
<http://127.0.0.1:8000/docs>.

## Fonctionnement

- **Nouvelle analyse** accepte un fichier `.sol` ou du code collé, limité à
  1 Mo. L'API exécute SmartBERTv2 ONNX sur CPU et le filtre statique
  d'interaction externe ; elle enregistre le résultat.
- **Historique** affiche les fonctions examinées, les indices, le code
  conservé localement, l'export JSON et la suppression.
- **Assistant** répond sur une analyse enregistrée. **Méthode** précise que
  Random Forest, XGBoost, SVM et Bi-LSTM ont été entraînés dans le projet
  mais ne participent pas à cette inférence. Le détecteur actif traite
  uniquement les signaux de réentrance.
- Les comptes, contrats, résultats et messages sont enregistrés dans
  `.tools/audit_platform.sqlite`, ignoré par Git. `AUDIT_PLATFORM_DB`
  permet de changer ce chemin avant le démarrage de l'API.

L'API lie chaque analyse à un compte. Les mots de passe sont salés et hachés
avec PBKDF2 ; les sessions sont signées et envoyées dans un cookie HTTP-only.
L'ensemble est conçu pour un usage **local** sur `127.0.0.1`, sans exposition
publique ni gestion d'utilisateurs à grande échelle.

## Explication OpenAI optionnelle

Ajouter dans le `.env` non versionné à la racine :

```text
OPENAI_API_KEY=votre_cle_ici
OPENAI_MODEL=gpt-6-luna
```

Redémarrer l'API. L'explication et le chat envoient le résultat, quelques
extraits de code pertinents et au plus trois passages de la documentation
locale, avec `store=False`. Le code complet reste enregistré localement.
L'API OpenAI peut être facturée séparément. Sans clé, la détection, le
tableau de bord, l'historique et l'export restent utilisables. Aucun appel
OpenAI réel n'a encore été validé dans cet environnement.

## Vérifications

`python -m pytest -q` couvre notamment l'authentification, l'isolement des
analyses par compte et les routes FastAPI. `npm run lint` et `npm run build`
vérifient le site. Un parcours Playwright local a créé un compte de test,
analysé un contrat de réentrance avec le vrai checkpoint, affiché le résultat
« À examiner », puis ouvert l'historique, l'assistant et la méthode. L'écran
mobile a été contrôlé sans débordement horizontal.
