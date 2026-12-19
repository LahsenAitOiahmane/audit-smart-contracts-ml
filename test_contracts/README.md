# Contrats de test pour la plateforme

Déposez un fichier `.sol` à la fois dans **Nouvelle analyse**. Ces exemples
sont courts, autonomes et conçus pour examiner le triage de **réentrance**.
Ils ne couvrent pas toutes les vulnérabilités des smart contracts.

| Fichier | Lecture humaine attendue | Point à vérifier |
| --- | --- | --- |
| `01_vault_reentrant.sol` | Positif | `withdraw` envoie l'Ether avant de remettre le solde à zéro ; le destinataire peut rappeler `withdraw`. |
| `02_refund_reentrant.sol` | Positif | `claimRefund` envoie le remboursement avant de vider `refunds[msg.sender]`. |
| `03_vault_cei.sol` | Négatif pour ce chemin | `withdraw` remet le solde à zéro avant l'appel externe. |
| `04_vault_locked.sol` | Négatif pour ce chemin | Le verrou est actif durant l'appel externe et bloque un rappel de `withdraw`. |
| `05_external_hook_uncertain.sol` | À revoir | Le hook externe est appelé avant la remise à zéro du crédit, mais le code seul ne montre pas de transfert d'Ether ni le comportement du hook. |
| `06_external_call_no_balance.sol` | À revoir | Un appel arbitraire précède une écriture d'état ; aucune perte de fonds n'est démontrée sans connaître la cible et les invariants attendus. |

Les deux derniers fichiers sont **ambigus** : la présence d'un appel externe
ne suffit pas à établir une vulnérabilité exploitable. « Négatif » signifie
seulement que le chemin de réentrance décrit ne donne pas d'exploitation
évidente dans ce petit exemple. Un résultat du modèle peut différer de cette
lecture humaine ; conservez cet écart dans le rapport au lieu de le masquer.

Les fichiers ne contiennent ni clé ni dépendance externe. Ils sont destinés
à l'apprentissage et à la démonstration, pas au déploiement.

## Résultat réellement observé avec SmartBERTv2 + filtre statique

| Fichier | Triage | Score de classe réentrance | Interaction externe repérée |
| --- | --- | ---: | --- |
| `01_vault_reentrant.sol` | À examiner | 0,997 | Oui |
| `02_refund_reentrant.sol` | À examiner | 0,998 | Oui |
| `03_vault_cei.sol` | Aucune alerte | 0,170 | Oui |
| `04_vault_locked.sol` | À examiner | 0,998 | Oui |
| `05_external_hook_uncertain.sol` | Signal incertain | 0,966 | Non |
| `06_external_call_no_balance.sol` | À examiner | 0,988 | Oui |

L'exemple verrouillé montre une **fausse alerte** dans ce contexte, malgré
un score de classe élevé. Le score ne mesure pas directement la probabilité
d'exploitabilité. Les six cas servent à apprendre les limites et à tester
l'interface ; ils ne constituent pas un benchmark statistique.
