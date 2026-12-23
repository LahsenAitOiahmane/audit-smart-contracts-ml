# SC Audit — règles visuelles

## Direction

Un établi d'audit académique : calme, lisible, avec les preuves et limites
avant l'assistant. Le site reste clair, sans grand aplat bleu ni décoration
crypto. L'interface s'adresse à un étudiant ou auditeur qui examine un
contrat, compare les indices et rédige une conclusion prudente.

Bibliothèque de composants unique : **shadcn/ui**. `lucide-react` fournit
les icônes ; `react-markdown` rend le texte de l'assistant. Ces deux
packages ne sont pas des bibliothèques de composants concurrentes.

## Couleurs

| Jeton | Valeur | Usage |
| --- | --- | --- |
| `--canvas` | `#FAF9F6` | Fond principal |
| `--surface` | `#FFFFFF` | Panneaux et dialogues |
| `--ink` | `#202521` | Titres et texte principal |
| `--muted-ink` | `#667067` | Texte secondaire |
| `--line` | `#E4E6DF` | Séparations |
| `--action` | `#23644D` | Action principale, navigation active |
| `--safe` | `#2D7458` | Absence d'alerte, sans garantie |
| `--caution` | `#A16B16` | Incertain |
| `--danger` | `#B34E42` | À examiner, suppression |

Fond d'état : `#EBF4EE` (vert), `#FFF4DC` (ambre), `#FCEBE8` (corail).
Les états utilisent aussi du texte explicite ; la couleur seule ne porte
jamais la signification.

## Typographie et espacements

- UI : **Manrope**, poids 400/500/600/700. Code et empreintes : **IBM Plex Mono**.
- Titres : 40/48 px sur PC, 30/38 px sur mobile. Sections : 24/32 px.
  Corps : 15/24 px. Métadonnées : 12/18 px.
- Échelle d'espacement : 4, 8, 12, 16, 24, 32, 48, 64 px.
- Largeur de contenu : 1240 px maximum. Texte long : 76 caractères environ.
- Boutons : hauteur 40 px, coins 9 px. Focus visible : contour de 2 px
  `#23644D` avec décalage de 2 px.

## Composition — conversation d'audit

La progression de l'audit devient une séquence lisible de vrais jalons, avec
un rail `#E3E9E2`, les étapes terminées en vert forêt `#2D7458` et l'étape
présentée en ambre `#A16B16`. Un panneau de preuves s'ouvre à droite sur PC
et couvre l'écran sur mobile. Le code utilise IBM Plex Mono, des numéros de
ligne et des repères corail `#B34E42` pour les interactions externes. La
fonction mise en avant par le modèle reçoit un repère ambre distinct. Le
panneau nomme ces repères « indices » : aucune ligne n'est présentée comme
une vulnérabilité démontrée.

PC : barre latérale de 280 px avec « Nouvel audit », recherche locale,
historique des contrats et méthode. Le profil en pied ouvre un menu
Profil, Paramètres et Déconnexion. Le centre
est un fil unique de 760 px maximum, sans grille de cartes ni tableau de
bord. Le compositeur reste en bas. Les messages de l'utilisateur sont à
droite ; ceux de l'analyseur et de l'assistant sont à gauche.

Sur PC, la limite de la barre latérale se tire à la souris de 220 à 440 px.
Une traction sous 160 px la replie ; le bouton du haut la rouvre à la
dernière largeur utilisée. Le séparateur est aussi utilisable au clavier.
Sur mobile, le bouton conserve le tiroir existant et le redimensionnement
est désactivé.

```text
┌───────────┬────────────────────────────────────────────┐
│ historique│ titre du contrat                            │
│ + profil  ├────────────────────────────────────────────┤
│           │ fil : dépôt → analyse → résultat → LLM     │
│           ├────────────────────────────────────────────┤
│           │ compositeur fixé au bas                    │
└───────────┴────────────────────────────────────────────┘
```

Tablette et mobile : historique dans un tiroir ouvrable depuis l'en-tête ;
fil et compositeur occupent la largeur. Aucun défilement horizontal de la
page ; code et longs messages défilent dans leurs propres conteneurs.

## Interaction et contenu

L'interface est disponible en français, anglais et arabe. La langue du
compte est enregistrée ; l'arabe utilise une direction RTL. Les messages
du chat restent séparés entre utilisateur à droite et assistant à gauche.
L'assistant répond dans la langue de la dernière question, même si
la langue de l'interface est différente. L'explication initiale suit la
langue choisie dans les paramètres.

L'interface nomme seulement « Assistant d'audit » et ne montre pas le
fournisseur ou le modèle de génération. Le consentement indique que des
extraits pertinents sont transmis à un service externe. Les échanges
restent liés à un seul audit ; les demandes hors périmètre et celles
d'accès à d'autres audits reçoivent une réponse courte.

Le profil permet de changer l'identifiant, le mot de passe (avec mot de
passe actuel) et l'avatar parmi cinq portraits intégrés ou l'initiale.
Les paramètres permettent de changer la langue et de supprimer les audits
ou le compte après confirmation. La méthode reste accessible par dialogue.

1. « Nouvel audit » ouvre un fil vide qui tient dans la fenêtre, sans
   défilement. Le champ de message est désactivé ; l'importation d'un contrat
   `.sol` ou les six démonstrations lancent l'analyse. Un PDF contenant du
   Solidity passe d'abord par un aperçu du texte extrait, modifiable avant
   analyse. Le contrat apparaît à droite et l'attente à gauche.
2. Le résultat apparaît dans le même fil : décision, score de classe,
   indices statiques et limites. Le score n'est jamais une probabilité de
   sûreté. « Expliquer » ouvre le dialogue de consentement au service externe, avec une case
   d'accord requise. Le fil montre « Explique ce contrat » à droite.
3. Après une explication, le compositeur devient un champ de question sans
   nouvelle case d'accord. Le message saisi apparaît immédiatement à droite
   et un indicateur d'attente apparaît à gauche jusqu'à la réponse Markdown.
   Une action de copie est disponible sous chaque message au survol et au
   focus clavier. Le chat répond directement à la question reçue.
4. Les animations ne concernent que les attentes réelles. Respecter
   `prefers-reduced-motion` et annoncer les états avec `aria-live`.

## Revue visuelle

Captures à 1440 × 900, 768 × 1024 et 390 × 844. Contrôler l'absence de
débordement, le contraste, les états vides, l'historique, la lecture du
Markdown et l'ouverture du dialogue de consentement. Respecter `prefers-reduced-motion`.
