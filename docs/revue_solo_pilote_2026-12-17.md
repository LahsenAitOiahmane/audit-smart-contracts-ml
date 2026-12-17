# Revue solo du premier lot SmartBugs Wild — 17 décembre 2026

Le lot de 60 sources est un **lot de développement sans labels**. Il est
maintenant traité par une seule revue avec preuves, puisque deux relecteurs
indépendants ne sont pas disponibles. Les deux anciens formulaires vierges
restent archivés, mais ne doivent pas être remplis par une même personne sous
deux identités. Aucun résultat du modèle n'a servi au triage ci-dessous.

`scripts/78_triage_wild_pilot.py` vérifie les SHA-256 des 60 sources récupérées
à la révision fixée, extrait les fonctions et repère les appels externes suivis
d'une affectation. Il produit `triage_functions.csv`, `triage_sources.csv` et
`triage_inventory.json`. Sur **1 250 fonctions**, **8 fonctions dans 4 sources**
ont ce signal lexical. Aucune fonction n'a un appel suivi d'une écriture de
mapping dans la même fonction selon ce repérage. Ce décompte n'est ni une
prévalence de réentrance ni une mesure de performance.

## Examen du code des quatre sources signalées

| Source | Fonctions et lignes | Observation | Décision limitée au signal |
|---|---|---|---|
| [BiddingUnique](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x312cb5dfc8e5414422568d017b475a40a5fc4faf.sol) | `abort` 320–340 ; `bid` 363–403 | L'état de l'enchère est modifié avant `send`. Les écritures après `send` comptabilisent un remboursement seulement si l'envoi échoue. `send` impose une allocation de gaz limitée. | Le motif « appel puis écriture » seul ne prouve pas une réentrance exploitable. Pas de label binaire attribué au fichier. |
| [Airdrop](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0xe90fa54501eda9a65bc152f3b567f5e86ed79f97.sol) | `airdrop` 58–64 ; `airdropSameAmount` 67–73 | L'affectation après `token.transfer` incrémente seulement la variable locale de boucle `i`. | Faux signal lexical pour ces fonctions. Pas de label binaire attribué au fichier. |
| [ICOCustomerDeposit](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x5d67888188772df8ed420e5be43820c9d98a8ef5.sol) | `customerDepositedEther` 65–73 | `totalDeposits` est augmenté avant les trois `send`. Les affectations intercalées calculent des montants locaux. | Faux signal lexical pour les affectations après appel. Pas de label binaire attribué au fichier. |
| [Multipliers](https://github.com/smartbugs/smartbugs-wild/blob/91ec17573d3e0f42cc7d4a6d2883b941901c26e5/contracts/0x40d149f29f27d5da19b580ff642283b3c5753cea.sol) | `withdrawPrize` 265–290 ; fallback 154–176 | `FATHER.call.value(donation).gas(250000)()` est exécuté avant `prizeAmount = 0` et le passage au stade suivant. Le fallback peut rappeler `withdrawPrize` avec une valeur nulle. Le code du contrat `FATHER` à l'adresse fixée n'est pas fourni ici. | Chemin de réentrée plausible, exploitation et effet à confirmer avec le code ou le bytecode de `FATHER`. Cas **incertain**, pas un positif vérifié. |

Ce premier examen révèle pourquoi un simple signal d'appel suivi d'écriture
produit des erreurs : il mélange variables locales, écritures conditionnelles
après échec de `send` et véritables effets d'état après un appel riche en gaz.
Les 60 sources restent sans vérité terrain. Les fichiers de triage servent à
prioriser la revue et à améliorer les caractéristiques, **pas à entraîner ni
évaluer le modèle** tant que les dépendances et les labels ne sont pas vérifiés.
