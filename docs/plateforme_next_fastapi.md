# Plateforme locale Next.js + FastAPI

## Lancement sur Windows

Depuis la racine du dépôt, installer les dépendances et les checkpoints
des deux modèles préentraînés une fois :

```powershell
python -m pip install -r requirements-multimode.txt
python scripts/91_fetch_hf_specialists.py smartbert
python scripts/91_fetch_hf_specialists.py trustchain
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

- **Nouvel audit** ouvre une conversation vide. Le champ de message reste
  désactivé ; déposer un `.sol` ou choisir un exemple lance l'analyse et affiche d'abord l'attente,
  puis le résultat dans ce même fil. L'historique des fils est à gauche sur
  PC et dans un tiroir sur mobile. Le pied de la barre latérale contient
  **Méthode** et un menu de compte (Profil, Paramètres, Déconnexion).
- Sur PC, la séparation de la barre latérale se tire pour régler sa largeur
  entre 220 et 440 px. Une traction sous 160 px la replie ; le bouton de
  l'en-tête la rouvre. Le séparateur est aussi utilisable au clavier.
- Un PDF texte contenant du Solidity (2 Mo et 20 pages au maximum) est lu
  localement. L'application affiche le code extrait dans un dialogue éditable :
  l'utilisateur le vérifie avant de lancer l'analyse. Un PDF scanné sans texte
  extractible doit être converti en `.sol` ; aucun OCR n'est appliqué.
- **Demander une explication** apparaît sous le résultat. Un dialogue détaille
  les données transmises et demande l'accord avant l'appel. Le fil affiche
  « Explique ce contrat » à droite. Une fois l'explication reçue, le
  compositeur du fil accepte les questions. Le message de l'utilisateur
  apparaît immédiatement à droite ; l'attente et la réponse sont à gauche.
- Le compositeur accepte un fichier `.sol`, limité à
  1 Mo, ou le PDF décrit ci-dessus. L'API lance les modèles sélectionnés
  l'un après l'autre, affiche leur progression réelle, puis applique le filtre
  statique d'interaction externe et enregistre leurs sorties séparées. Six exemples
  chargent les fichiers de `test_contracts/` ; leurs étiquettes
  décrivent la lecture humaine et non une vérité garantie par le modèle.
- Le fil affiche les fonctions examinées, les indices, le code conservé
  localement, l'export JSON et la suppression.
- L'assistant répond sur l'analyse enregistrée. Les demandes hors sujet ou
  visant un autre compte, audit ou contrat sont refusées avant tout appel au
  service externe. **Méthode** présente les modèles disponibles, la règle de
  triage et ses limites. Le modèle source `mixed_source_v1` a été entraîné
  dans le projet ; le Bi-LSTM historique prend des opcodes et n'est pas
  exécuté sur le fichier `.sol`. L'analyse traite uniquement la réentrance.
- Français, anglais et arabe sont disponibles à la connexion et dans les
  paramètres. L'arabe utilise une mise en page RTL. L'explication de l'assistant
  suit la langue choisie ; chaque réponse du chat suit la langue de la
  dernière question, même si l'interface utilise une autre langue.
- Dans **Profil**, l'utilisateur peut changer son identifiant, son mot de
  passe avec confirmation de l'ancien, et choisir une initiale ou l'un des
  cinq avatars fournis. Aucun téléversement d'avatar n'est proposé. Les
  **Paramètres** permettent de choisir les modèles pour les prochains audits,
  de supprimer tous les audits ou de supprimer le compte.
- Le site utilise shadcn/ui et les jetons de `web/DESIGN.md`. Il adapte la
  conversation, l'historique et le compositeur aux écrans PC, tablette et mobile.
- Les comptes, contrats, résultats et messages sont enregistrés dans
  `.tools/audit_platform.sqlite`, ignoré par Git. `AUDIT_PLATFORM_DB`
  permet de changer ce chemin avant le démarrage de l'API.

L'API lie chaque analyse à un compte. Les mots de passe sont salés et hachés
avec PBKDF2 ; les sessions sont signées et envoyées dans un cookie HTTP-only.
L'ensemble est conçu pour un usage **local** sur `127.0.0.1`, sans exposition
publique ni gestion d'utilisateurs à grande échelle.

## Explication NVIDIA optionnelle

Ajouter dans le `.env` non versionné à la racine :

```text
NVIDIA_API_KEY=votre_cle_ici
NVIDIA_CHAT_MODEL=nvidia/nemotron-3.5-lightning-30b-a3b
```

Redémarrer l'API. L'explication et le chat envoient au service externe le
résultat du contrat actif et au plus quatre extraits de code pertinents.
Aucun autre audit, message d'un autre audit ou donnée de compte n'entre dans
la requête. Le code complet reste enregistré localement ; seuls les extraits
retenus partent lors d'une action explicite. Le modèle utilise
`https://integrate.api.nvidia.com/v1/chat/completions`. Sans clé, la
détection, l'historique et l'export restent utilisables.
Avant l'explication, un dialogue décrit le triage, le score et les extraits
transmis, ainsi que la transmission à un service externe.
L'utilisateur peut annuler. L'accord est donné une fois dans ce dialogue pour
l'explication et les questions suivantes sur ce contrat. Les questions dans
le périmètre sont envoyées avec le contexte de cet audit et au plus six
messages récents de ce même audit ; l'assistant répond à la dernière question au lieu de
réécrire la fiche d'audit. Les messages des deux côtés peuvent être copiés.
L'interface ne publie ni le fournisseur ni le nom du modèle de génération.
Les réponses sont affichées comme Markdown structuré
(titres, listes, code et liens) ; le prompt d'explication demande les rubriques
« Résultat observé », « Indices dans le code », « Limites et incertitudes » et
« Vérifications conseillées ».
Un appel réel sur un **contrat synthétique**, sans données de l'utilisateur,
a validé l'endpoint. L'explication peut se tromper et ne change pas la
classification. La disponibilité et les conditions de l'endpoint NVIDIA
peuvent évoluer.

## Vérifications

`python -m pytest -q` couvre notamment l'authentification, l'isolement des
analyses par compte et les routes FastAPI. `npm run lint` et `npm run build`
vérifient le site. Un parcours Playwright local a créé un compte de test,
analysé un contrat de réentrance avec le vrai checkpoint, affiché le résultat
« À examiner », puis ouvert l'historique, l'assistant et la méthode. L'écran
mobile a été contrôlé sans débordement horizontal. Pour `neg_110.sol`,
la plateforme a observé un score SmartBERT de classe réentrance de 0,013
et aucune interaction externe statique, d'où « Aucune alerte ». Ce score
n'est pas une probabilité de sûreté.

Les six exemples ont été exécutés avec le vrai checkpoint. Les deux cas
positifs sont signalés et le cas CEI reçoit « Aucune alerte ». Le cas protégé
par verrou reçoit pourtant « À examiner » avec un score 0,998 : c'est une
fausse alerte pour le chemin décrit. Les deux cas ambigus restent à analyser
humainement. Le tableau détaillé figure dans `test_contracts/README.md` ;
ce petit lot n'est pas une mesure de précision statistique.

# Extension multi-modèles

Le parcours avec sélection des modèles, tâches suivies et résultats séparés est décrit dans [plateforme_multimode.md](plateforme_multimode.md). La règle de triage reste expérimentale et l'assistant ne modifie pas sa décision.
