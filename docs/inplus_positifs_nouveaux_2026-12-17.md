# Audit des positifs InPlusLab encore nouveaux — 17 décembre 2026

Le [jeu InPlusLab](https://github.com/InPlusLab/ReentrancyStudy-Data) marque
`true_positive=1` pour des contrats dont un signal de réentrance a été revu
manuellement à l'emplacement indiqué par les outils. Cela ne signifie pas que
chaque fichier est audité entièrement. Le protocole d'inventaire existant
retient **12 sources positives** après exclusions exactes. L'audit
`scripts/81_audit_inplus_positive_novelty.py` compare leurs shingles de huit
tokens (Jaccard ≥ 0,90) entre eux et avec **779** sources de l'ancien
développement et **2 181** sources Salzano.

Résultat : les 12 sources forment **5 familles** ; **8 sources** sont des
variantes proches de `PIG_BANK`. Trois familles ont déjà une source très proche
dans le corpus connu. Il reste **2 familles sans voisin trouvé**. La recherche
de voisins est approximative et n'est pas une preuve d'absence absolue de
clones. Les détails et hashes sont dans `positive_novelty_audit.csv` et
`positive_novelty_inventory.json`.

Une discordance de labels est manifeste : l'adresse
`0x4c67b3db1d4474c0ebb2db8bec4e345526d9e2fd` est positive chez InPlusLab,
mais son code presque identique est classé **sûr** dans Ca' Foscari et figure
dans l'entraînement `mixed_source_v1`. Le Jaccard de tokens est **1,0** ; les
différences sont de présentation et de commentaires. Cette source doit être
exclue d'un nouvel apprentissage tant que la cible et le label ne sont pas
réconciliés.

## Revue des deux familles nouvelles

| Famille | Preuve dans le code | Modèle actuel |
|---|---|---|
| [`PIG_BANK`](https://github.com/InPlusLab/ReentrancyStudy-Data/blob/e3e089c4d119ac4de1398345c525f06dc4f2ef96/deduplicated_smart_contracts/0x039963c07e62eb7af39eeeb871cb2de9cbc65d78.sol), 8 sources proches | Dans `Collect`, le solde `Acc[msg.sender]` est lu lignes 21–22 ; `msg.sender.call.value(_am)()` transmet le contrôle ligne 24 ; `acc.balance -= _am` n'arrive qu'à la ligne 26. Un destinataire contractuel peut rappeler `Collect` avant la diminution du solde, sous réserve du solde disponible du contrat et des conditions de temps. C'est un chemin de réentrance crédible et distinct des simples signaux lexicaux. | Score **0,7953**, seuil **0,75** : détecté. |
| [Ensemble Crowdsale / PendingContributions](https://github.com/InPlusLab/ReentrancyStudy-Data/blob/e3e089c4d119ac4de1398345c525f06dc4f2ef96/deduplicated_smart_contracts/0x7c4393ee129d7856b5bd765c2d20b66f464ccd0f.sol), 1 source | `retry` appelle `gateway.fund.value(toTransfer)` ligne 172 et remet `contributions[contributor]` à zéro ligne 173. Le gateway est créé par le crowdsale et transmet la valeur au vault avec `.transfer` ligne 239. Le chemin de callback exploitable et le contrat cible de l'annotation InPlusLab ne sont pas établis par cette seule revue ; **label de source non confirmé** pour notre cible. | Score **0,0466**, seuil **0,75** : non détecté. |

Les scores viennent du modèle `mixed_source_v1` inchangé et sont conservés
dans `novel_positive_screen.csv`. Cette sélection a été consultée et est trop
petite pour un F1 ou un nouveau benchmark indépendant. `PIG_BANK` apporte au
plus **une famille positive distincte** pour le développement, que l'ancien
modèle détecte déjà. Elle ne justifie donc pas, seule, un réentraînement ni
une affirmation de meilleure généralisation. La deuxième famille demande
encore une adjudication au niveau du contrat et de la fonction.
