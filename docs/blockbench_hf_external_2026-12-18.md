# Contrôle externe BlockBench v2 — 18 décembre 2026

## Cohorte et précautions

Le benchmark [BlockBench](https://github.com/Block-Bench/base) a été figé à
`ed3e52800e2b0a171a69aeb9eee95a8eb068e54a`. Avant de calculer les
prédictions, le protocole a retenu les quatre signalements « reentrancy » du
Gold Standard v2 et les 100 sources « negative » déclarées saines par le
benchmark. Une source positive était identique à une autre : 4 signalements
correspondent à **3 sources distinctes**. Trois négatifs ne contiennent
aucune fonction nommée analysable. Le manifeste final a donc **3 positifs et
97 négatifs**, avec hash SHA-256 et motif de chaque exclusion. Aucun hash de
source retenue ne correspond à ceux présents dans les CSV d'expériences
antérieures du dépôt. Le contrôle des clones proches reste incomplet.

Les positifs proviennent de signalements d'audit récents ; les métadonnées
des négatifs les décrivent comme des contrats de production audités, mais ne
donnent **aucune référence d'audit par fichier**. Nous utilisons ces labels
comme labels *du benchmark*, sans certification de sûreté indépendante. La
cohorte est construite pour éprouver le détecteur : sa prévalence de 3 % ne
représente pas celle des contrats déployés. Les métriques sur les positifs
sont très incertaines avec seulement trois sources.

## Résultats sans ajustement

Les poids, le traitement des entrées et les décisions de SmartBERTv2 et
TrustChainAI sont les mêmes que dans le [test RSD](hf_specialists_comparison_2026-12-18.md).
Les règles ET et OU ont été définies avant l'inférence. Aucun appel NVIDIA.

| Décision | TP / 3 | FP / 97 | FN | TN | Rappel positif | Taux de fausses alertes | F1 descriptif |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmartBERTv2 | 3 | 21 | 0 | 76 | 1,000 | 0,216 | 0,222 |
| TrustChainAI | 0 | 0 | 3 | 97 | 0,000 | 0,000 | 0,000 |
| SmartBERT ET TrustChain | 0 | 0 | 3 | 97 | 0,000 | 0,000 | 0,000 |
| SmartBERT OU TrustChain | 3 | 21 | 0 | 76 | 1,000 | 0,216 | 0,222 |

Pour SmartBERT, l'intervalle binomial exact à 95 % du rappel 3/3 est
**[0,292 ; 1,000]** ; celui du taux de fausses alertes 21/97 est
**[0,139 ; 0,312]**. Le F1 0,222 dépend fortement de la prévalence de cette
cohorte artificielle et ne mesure pas la performance attendue en production.
Les 21 alertes SmartBERT se répartissent surtout sur MakerDAO (8), Lido (5)
et Compound v3 (4). La médiane d'inférence est de 2,022 s pour SmartBERT et
1,513 s pour TrustChain ; les pics de mémoire par processus sont respectivement
801 et 849 Mo.

## Vérification de localisation et de troncature

La classification d'un **fichier** positif ne suffit pas à localiser la faille.
Sur les trois fichiers positifs, la fonction de plus forte probabilité
« reentrancy » de SmartBERT diffère à chaque fois de la fonction signalée
par le benchmark. Une vérification postérieure, en donnant directement les
trois fonctions annotées au même modèle, en classe **2/3** comme réentrantes :
`StakingBase._withdraw` est manquée ; `ServiceManager.create` et
`CollateralTracker.settleLiquidation` sont détectées. Cette vérification
utilise les noms des fonctions du label et n'est **pas** une méthode de
détection utilisable sur un contrat inconnu.

TrustChain prend les 512 premiers tokens du fichier. Les fonctions annotées
commencent après environ **15 063**, **2 539** et **20 752** tokens dans
ces trois fichiers. Il ne les voit donc pas dans cette configuration. Cela
explique une limite structurelle de l'entrée ; cela ne prouve pas qu'une
variante par fenêtres identifierait correctement ces failles.

## Reproduction et décision

Le dépôt tiers complet n'est pas nécessaire. Dans `audit-smart-contracts-ml` :

```powershell
git clone --filter=blob:none --depth 1 --sparse https://github.com/Block-Bench/base.git .tools/blockbench
git -C .tools/blockbench fetch --depth 1 origin ed3e52800e2b0a171a69aeb9eee95a8eb068e54a
git -C .tools/blockbench checkout ed3e52800e2b0a171a69aeb9eee95a8eb068e54a
git -C .tools/blockbench sparse-checkout set data/v2/datasets/gs/metadata data/v2/datasets/gs/contracts data/v2/datasets/negative
python scripts/95_blockbench_hf_external.py prepare
python scripts/95_blockbench_hf_external.py smartbert
python scripts/95_blockbench_hf_external.py trustchain
python scripts/95_blockbench_hf_external.py summary
python scripts/95_blockbench_hf_external.py target_check
```

Les checkpoints locaux doivent déjà avoir été téléchargés selon le protocole
RSD. Les sources BlockBench occupent moins de 2 Mo dans ce checkout partiel ;
aucun grand corpus n'est recréé.

**Décision :** cette nouvelle épreuve ne valide ni TrustChainAI ni la fusion.
SmartBERT fournit un signal exploratoire mais ses 21 alertes sur 97 négatifs
et sa localisation imparfaite demandent une revue humaine et davantage de
positifs externes distincts. Aucune règle n'est ajoutée à la décision de la
démonstration sur la base de ces résultats.
