# SmartBERTv2 et TrustChainAI sur les mêmes contrats — 18 décembre 2026

## Question et protocole

Peut-on exécuter deux modèles spécialisés sur Windows sans GPU, avec moins de
5 Go de RAM, puis améliorer la détection de réentrance en les combinant ? Oui
pour l'exécution ; le gain de détection n'est pas confirmé ici.

Les 143 scénarios RSD (71 réentrants, 72 sûrs) proviennent de la révision
`d7c9496121931cff7c55b2047d18fb048fefe2cb` du benchmark
[`reentrancy-detection-llms`](https://github.com/ca-foscari-reentrancy-research-group/reentrancy-detection-llms).
Les sources sont téléchargées une par une et ne sont pas conservées. Le calcul
apparie chaque prédiction par nom, label et SHA-256 de la source. Il compare
également les prédictions NVIDIA Decision 8B déjà enregistrées sur **ces mêmes
143 sources**. La cible est uniquement la réentrance, même si les deux modèles
possèdent d'autres classes.

SmartBERTv2 reçoit chaque fonction nommée, sans commentaires, formatée avec
js-beautify puis limitée à 510 tokens. Une source est déclarée réentrante si
au moins une fonction est classée « Re-entrancy » par argmax. TrustChainAI
reçoit le contrat sans commentaires, limité à 512 tokens ; seule la classe
argmax « reentrancy » vaut positif. On n'a entraîné ni recalibré les modèles.
Les fusions ET, OU et vote majoritaire sont des règles fixées sans
entraînement. Leur comparaison sur RSD est exploratoire.

## Résultats appariés

| Décision | TP | FP | FN | TN | Précision | Rappel | F1 | Balanced accuracy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SmartBERTv2 | 61 | 42 | 10 | 30 | 0,592 | 0,859 | **0,701** | 0,638 |
| TrustChainAI | 59 | 60 | 12 | 12 | 0,496 | 0,831 | 0,621 | 0,499 |
| NVIDIA Decision 8B (archives) | 30 | 8 | 41 | 64 | 0,789 | 0,423 | 0,550 | 0,656 |
| SmartBERT ET TrustChain | 51 | 37 | 20 | 35 | 0,580 | 0,718 | 0,642 | 0,602 |
| SmartBERT OU TrustChain | 69 | 65 | 2 | 7 | 0,515 | 0,972 | 0,673 | 0,535 |
| SmartBERT ET Decision 8B | 27 | 4 | 44 | 68 | 0,871 | 0,380 | 0,529 | 0,662 |
| SmartBERT OU Decision 8B | 64 | 46 | 7 | 26 | 0,582 | 0,901 | **0,707** | 0,631 |
| Majorité des trois | 59 | 41 | 12 | 31 | 0,590 | 0,831 | 0,690 | 0,631 |

L'OU avec Decision 8B gagne seulement **0,006** de F1 par rapport à
SmartBERT seul et perd en balanced accuracy. L'ET avec Decision 8B donne une
précision de 0,871 mais manque 44 des 71 vulnérabilités. Aucune combinaison
ne franchit F1 0,85. Il serait trompeur d'annoncer que cette fusion améliore
le détecteur du projet sur de nouveaux contrats.

Les scores de réentrance continus ont une AUC ROC de 0,678 pour SmartBERT,
0,401 pour TrustChain et 0,755 pour Decision 8B. Pour TrustChain, le score
`P(reentrancy)` est une composante d'un classifieur à 14 classes ; il ne se
substitue pas à un score binaire calibré. Sur ce corpus, TrustChain classe 60
des 72 sources sûres comme réentrantes.

## Ressources et comparaison aux scores publiés

| Modèle | Checkpoint | Pic RSS mesuré | Latence médiane d'inférence |
| --- | ---: | ---: | ---: |
| SmartBERTv2 ONNX | 498 Mo | 636 Mo | 0,383 s par contrat |
| TrustChainAI safetensors | 499 Mo | 844 Mo | 0,936 s par contrat |

Ces chiffres proviennent de deux processus CPU séparés (2 threads chacun),
sur Windows 11. Le téléchargement total des poids et tokenizers est proche
de 1 Go. Les fichiers restent dans `.tools/`, ignoré par Git. Le temps de
téléchargement et de chargement du modèle est exclu des latences ci-dessus.
Le pilote NVIDIA exige Internet et une clé ; les deux modèles Hugging Face
fonctionnent hors ligne une fois les poids téléchargés. Leurs pages indiquent
qu'aucun Inference Provider Hugging Face ne les héberge actuellement.

La [carte SmartBERTv2](https://huggingface.co/FrancoMorales1/SmartBERTv2-Vulnerability-Detection)
annonce F1 macro 0,919 sur 5 650 **fonctions** SolidiFI + Safe ; la
[carte TrustChainAI](https://huggingface.co/emekaphilians/trustchainai-codebert)
annonce F1 pondéré 0,986 sur 1 032 **contrats** de son test. Ce ne sont ni
la même métrique ni la même unité, ni la même population que le F1 binaire de
réentrance calculé ici. Les labels SmartBERT viennent en partie de Slither ;
TrustChain indique une augmentation synthétique et une séparation stratifiée
par classe. Les cartes ne démontrent donc pas un F1 supérieur à 0,85 sur les
contrats externes de notre projet.

## Reproduction et décision

Dans un environnement Python avec `numpy`, `psutil`, `requests`,
`tree-sitter`, `tree-sitter-solidity`, `jsbeautifier`, `tokenizers`,
`onnxruntime`, `torch`, `transformers` et `scikit-learn` :

Versions utilisées : Python 3.13.5, transformers 4.57.6, onnxruntime 1.32.0,
jsbeautifier 2.0.3, tokenizers 0.22.2, torch 2.15.0+cpu,
tree-sitter 0.25.2 et tree-sitter-solidity 1.2.13.

```powershell
python scripts/91_fetch_hf_specialists.py smartbert
python scripts/91_fetch_hf_specialists.py trustchain
python scripts/92_evaluate_hf_specialists.py smartbert --suite all --max-cases 143
python scripts/92_evaluate_hf_specialists.py trustchain --suite all --max-cases 143
python scripts/93_summarize_hf_specialists.py
python scripts/94_audit_solidity_hf.py contrat.sol
```

Les checkpoints sont figés aux révisions
`7c6826e1d3a2e55fa05b47c2323913ccc7b8093d` (SmartBERT) et
`4b8fccb9d3f6ad981091b3e88b25c25866bebeb0` (TrustChain). Le script
de téléchargement contrôle la taille des fichiers. Le calcul des métriques
refuse toute différence de source, label ou statut entre les trois fichiers
de prédictions.

**Décision :** conserver SmartBERT et TrustChain comme comparateurs
expérimentaux exécutables, sans remplacer la décision de la démonstration.
RSD avait déjà été consulté pendant le développement du projet ; cette
comparaison est rétrospective et ne prouve pas une généralisation indépendante.
Une étape future serait de construire un corpus externe neuf, avec labels
revus manuellement et provenance distincte, puis d'y fixer à l'avance la
règle de combinaison avant tout ajustement.
