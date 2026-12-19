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

## Composition

PC : navigation latérale compacte, zone principale avec titre et contenu.
Dans l'historique, liste à gauche et dossier d'audit à droite. L'analyse
et le chat occupent une colonne large et lisible.

```text
┌───────────┬────────────────────────────────────────────┐
│ navigation│ titre + action                             │
│           ├────────────────────────────────────────────┤
│           │ indices et contenu                         │
│           │                                             │
└───────────┴────────────────────────────────────────────┘
```

Tablette : navigation horizontale en haut, contenu sur une colonne.
Mobile : navigation horizontale défilante, aucun défilement horizontal
de la page ; panneaux empilés. Le code et les messages défilent dans
leurs propres conteneurs.

## Interaction et contenu

1. L'écran de résultat donne d'abord la décision, son périmètre, les indices
   concrets et les limites. Le score SmartBERT est un score de classe,
   jamais une probabilité de sûreté.
2. L'action d'explication ouvre un dialogue décrivant précisément les
   informations envoyées à NVIDIA ; l'utilisateur confirme l'envoi.
3. Le chat commence par un accueil lié au contrat sélectionné, son état et
   son score. Trois questions suggérées aident à démarrer. Les réponses
   Markdown ont des titres, listes, liens et code lisibles.
4. Les mouvements servent à confirmer une action ou ouvrir un détail.
   Pas d'animation permanente ni de défilement forcé.

## Revue visuelle

Captures à 1440 × 900, 768 × 1024 et 390 × 844. Contrôler l'absence de
débordement, le contraste, les états vides, l'historique, la lecture du
Markdown et l'ouverture du dialogue NVIDIA. Respecter `prefers-reduced-motion`.
