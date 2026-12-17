# Protocole d'annotation pour la prochaine amélioration

**Situation actuelle :** la double revue ci-dessous reste un protocole de
référence, mais aucun second relecteur n'est disponible. La
[revue solo du pilote](revue_solo_pilote_2026-12-17.md) fournit seulement des
preuves de triage ; elle ne produit pas de labels indépendants ni de nouveau
benchmark. Ne pas remplir les deux formulaires avec le même avis.

## Objet

Constituer des labels **indépendants des sorties du modèle et de Slither** pour
une seule cible : la réentrance susceptible de modifier un état ou un solde de
manière contraire au comportement attendu. Le label concerne un contrat
identifié dans un fichier source, pas automatiquement tous les contrats de ce
fichier. Les cas bénins et en lecture seule sont conservés comme sous-types
distincts ; ils ne deviennent positifs pour la cible principale que si le
protocole d'évaluation les inclut explicitement avant l'entraînement.
Les anciens labels Slither, CGT, Ca' Foscari et Salzano doivent être rapprochés
de cette définition avant leur réutilisation dans un nouveau train : leur
nom commun « reentrancy » ne garantit pas une signification identique.

## Sélection des sources

1. Choisir la provenance, la période et la méthode de tirage **avant** de
   consulter les prédictions du projet. Conserver aussi les sources écartées
   et leur motif. Réunir des contrats de plusieurs provenances et versions.
2. Vérifier le hash SHA-256 du fichier, l'identité du contrat cible et la
   disponibilité des dépendances. Si le code ne permet pas un jugement
   raisonnable, marquer `incertain` ; ne pas inventer un label négatif.
3. Grouper les doublons exacts et les clones proches avant les partitions.
   Garder les familles entières dans un seul rôle : `development`,
   `calibration` ou `held_out`. Réserver le dernier rôle avant de choisir les
   caractéristiques, le modèle et le seuil.

## Revue des labels

- Deux personnes examinent séparément chaque contrat, sans voir la sortie du
  modèle. Elles consignent `positif`, `negatif` ou `incertain`, le sous-type,
  la fonction et les lignes justifiant leur jugement.
- `positif` : elles identifient un chemin d'appel externe et de réentrée
  pertinent pour un effet d'état ou de solde dans le contrat cible.
- `negatif` : aucun chemin correspondant n'est identifié dans le périmètre
  examiné. Cela signifie « pas de réentrance constatée sous cette définition »,
  pas une certification générale de sécurité.
- `incertain` : dépendance manquante, contrat cible ambigu, contexte de
  déploiement indispensable ou désaccord non résolu.
- Les désaccords sont discutés et documentés. Une troisième revue tranche si
  nécessaire ; sinon le cas reste `incertain` et est exclu du binaire tout en
  restant compté dans l'inventaire.

Le fichier [modèle d'annotation](../data/manual_annotation_template.csv) contient
les colonnes à remplir. Les identifiants des relecteurs peuvent être des codes
internes. Ne pas publier de données personnelles. Les sources et licences
de tiers sont conservées séparément ; le dépôt versionne les métadonnées et
les références nécessaires à la reproductibilité.

## Évaluation

Le développement peut enrichir volontairement la classe positive, en le
déclarant. Le **test final** doit conserver sa méthode de sélection fixée et
rapporter la prévalence observée. Choisir le seuil uniquement sur la
calibration. Publier TP, FP, FN, TN, précision, rappel, F1, balanced accuracy,
AUC, average precision et intervalles d'incertitude. Comparer le modèle
nouveau à l'ancien sur **exactement les mêmes contrats**, puis détailler les
erreurs par provenance et sous-type. Ne pas réutiliser le test Salzano
`salzano_transfer_v1` pour choisir un modèle : ses résultats sont désormais
connus.

Commencer par un petit lot pilote revu en double pour vérifier que les
annotateurs comprennent les mêmes règles. Ensuite, élargir les positifs
réels et les négatifs comparables ; la taille finale doit permettre des
intervalles d'incertitude suffisamment étroits pour la décision du projet.

## Premier lot prêt pour la revue

Le lot `experiments/annotation_pilot_v1/` contient **60 sources SmartBugs Wild**
sélectionnées sans label ni score du modèle : 30 présentent un marqueur lexical
d'interaction externe et 30 n'en présentent pas. La sélection enrichit le lot
de développement ; elle ne reflète pas la fréquence des vulnérabilités parmi
les contrats déployés. Les fichiers sources restent chez leurs auteurs et sont
accessibles par des liens à une révision Git fixée. Chaque source conserve sa
licence d'origine. Le contrôle des clones, des sources connues et des exclusions
est dans `queue_audit.csv` et `queue_inventory.json`.

Donner `reviewer_1_blank.csv` à la première personne et
`reviewer_2_blank.csv` à la seconde. Les deux fichiers contiennent les mêmes
60 sources dans des ordres différents. Chacun remplit seulement les colonnes
vides : `reviewer_code`, `contract_name`, `label` (`positif`, `negatif` ou
`incertain`), `subtype`, `function_lines`, `reason`. Le second relecteur ne
doit pas consulter la feuille du premier avant de soumettre la sienne. Un
label positif doit citer la fonction et les lignes pertinentes ; un cas
incertain doit expliquer ce qui empêche la décision. Les formulaires remplis
ne sont pas des labels finaux : une résolution documentée des désaccords et
le contrôle des dépendances suivent la double revue.

Une fois les deux formulaires remplis, vérifier leur intégrité et générer la
liste des désaccords avec :

```powershell
python scripts/77_check_review_forms.py --reviewer-one chemin/vers/reviewer_1.csv --reviewer-two chemin/vers/reviewer_2.csv
```

La commande écrit `agreement.csv` et `summary.json` dans
`.tools/annotation_pilot_v1_review_status/`. Toute ligne incertaine ou en
désaccord demande une adjudication documentée ; l'accord seul ne transforme
pas les avis des relecteurs en vérité terrain.
