# Attaques Sereum rapprochées de sources vérifiables — 17 décembre 2026

Le [jeu de recherche Sereum](https://github.com/uni-due-syssec/sereum-results)
signale explicitement les contrats dont une attaque par réentrance a été
vérifiée par ses auteurs. À sa révision
`edefcfe4681ca9a9bab210057730009de64b2f3b`, `contracts.yaml` contient
**18** entrées `attack: Yes` sur 30 contrats. Les adresses ont été rapprochées
des fichiers sources de [SmartBugs Wild](https://github.com/smartbugs/smartbugs-wild)
à la révision `91ec17573d3e0f42cc7d4a6d2883b941901c26e5` ; chaque blob
téléchargé est vérifié avec son SHA-1 Git. Les sources ne sont pas republiées.

Le script `scripts/83_inventory_sereum_attacks.py` exclut **7** sources proches
des corpus de développement ou de labels déjà inspectés (779 sources mixtes,
2 181 Salzano et 24 InPlus). **7** adresses n'ont pas de source dans cet
instantané. Il reste **4 fichiers candidats** ; ce nombre ne vaut pas quatre
familles indépendantes. Leurs identifiants, empreintes et motifs d'exclusion
figurent dans `experiments/sereum_attacks_v1/`.

## Revue ciblée des quatre fichiers

| Source | Preuve dans le code | Interprétation |
|---|---|---|
| [PrivateBank `0x463f…`](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x463f235748bc7862deaa04d85b4b16ac8fafef39.sol) | `CashOut` envoie avec `msg.sender.call.value(_am)()` ligne 39, puis réduit `balances[msg.sender]` ligne 41. | Chemin de réentrée au niveau source. Le contrat est nommé « honeypot » dans Sereum ; la revue ne démontre pas un gain réalisable pour l'attaquant à cette adresse ni le comportement de la dépendance `TransferLog` déployée. |
| [PrivateBank `0xbabf…`](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0xbabfe0ae175b847543724c386700065137d30e3b.sol) | Même ordre dans `CashOut`, lignes 39–42. | Les shingles de la fonction `CashOut` ont un Jaccard de **1,0** avec le premier PrivateBank : **une seule famille de fonction** pour l'analyse. |
| [HODLWallet](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x4a8d3a662e0fd6a8bd39ed0f91e4c1b729c81a38.sol) | `doWithdraw` contrôle `withdrawalCount[from] < 3` ligne 85, réduit `balances[from]` ligne 87, appelle `to.call.value(amount)()` ligne 89, puis augmente le compteur ligne 91. | Un destinataire contractuel peut réentrer avant l'incrément et dépasser la limite de trois retraits, dans la limite du solde restant. Sous-type distinct : **compteur de limite mis à jour après callback**. |
| [TheDAO](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0xbb9bc244d798123fde783fcc1c72d3bb8c189413.sol) | `splitDAO` appelle `newDAO.createTokenProxy.value(...)` ligne 985 avant la remise de `balances[msg.sender]` à zéro ligne 1011. | Chemin historique de transfert intercontrat avant consommation des droits ; il exige une analyse de plusieurs contrats et ne se réduit pas au motif `.call` dans la même fonction. |

L'ancien modèle `mixed_source_v1`, au seuil **0,75 inchangé**, signale les deux
PrivateBank (scores 0,8489 et 0,8455) et TheDAO (score 1,0000). Il manque
**HODLWallet** avec 0,7466, juste sous le seuil. Les scores et les hashes du
modèle sont dans `novel_attack_screen.csv` et `screen.json`. Le seuil n'a pas
été déplacé après l'observation de ce cas.

Ces sources sont un **vivier de développement** déjà consulté, pas un nouveau
test aveugle. Trois familles de fonctions méritent l'analyse, dont une est
manquée au seuil actuel. Leur petite taille, la parenté des PrivateBank et le
caractère historique de TheDAO empêchent de conclure à un taux de détection
généralisable. Les labels Sereum portent sur une attaque signalée ; le lien
exact entre le fichier source, le bytecode déployé et l'effet économique doit
être contrôlé avant une affirmation de vulnérabilité exploitable par source.

## Conflit de label InPlusLab / Ca' Foscari

Le code `ArbitraryCaller` à l'adresse
`0x4c67b3db1d4474c0ebb2db8bec4e345526d9e2fd` est étiqueté positif
dans InPlusLab et sûr dans l'entraînement Ca' Foscari. Les deux versions
diffèrent surtout par la mise en forme et des commentaires (Jaccard de tokens
**1,0**). La seule fonction `sendCall` relaie un appel arbitraire et retourne
de l'ether non dépensé ; elle ne déclare aucun état persistant local à mettre
à jour après un callback. Sous la cible stricte du projet — réentrée causant
un effet d'état ou de solde contraire au comportement attendu — la preuve
actuelle ne permet pas de confirmer le label positif. **Décision : mise en
quarantaine pour tout nouvel entraînement et toute évaluation**, jusqu'à
obtention du contexte de déploiement ou d'un exploit démontré. L'ancien modèle
contient toujours la version Ca' Foscari comme négatif ; son benchmark figé
n'est pas réécrit rétrospectivement. Les deux empreintes à exclure sont
consignées dans `data/label_quarantine.csv`.
