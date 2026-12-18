# Stratégie retenue pour la démonstration — 18 décembre 2026

## Décision

Utiliser **SmartBERTv2 sur les fonctions Solidity**, puis conserver l'alerte
seulement si le filtre statique `call_graph_gate_v2` repère, quelque part dans
la source, un appel externe direct, une création de contrat, un callback typé
ou un helper local qui y mène. Cette combinaison correspond au titre « ML et
analyse statique », tourne sur CPU et ne requiert pas l'API NVIDIA. C'est
un outil de **triage expérimental** : une alerte désigne un examen manuel,
pas une vulnérabilité prouvée. L'absence d'alerte ne certifie pas la sûreté.

Le filtre statique est au niveau du fichier. Il peut valider une alerte
SmartBERT pour la mauvaise fonction ; il ne prouve pas que la fonction
signalée est exploitable. Pour cette raison, l'interface affiche séparément
la fonction SmartBERT et les fonctions où l'interaction externe est reconnue.

## Pourquoi cette option parmi celles essayées

| Cohorte | SmartBERT seul | SmartBERT + filtre statique v2 | Ce que l'on peut conclure |
| --- | --- | --- | --- |
| RSD, 71 positifs + 72 négatifs | 61 TP, 42 FP, F1 **0,701** | 61 TP, 40 FP, F1 **0,709** | Gain de 2 fausses alertes ; RSD a déjà été inspecté. |
| BlockBench v2, 3 positifs + 97 négatifs | 3 TP, 21 FP, F1 descriptif **0,222** | 3 TP, 15 FP, F1 descriptif **0,286** | Six alertes retirées ; trois positifs sont trop peu pour estimer le rappel. |

Le modèle statique `call_graph_v1` seul émet **94 alertes sur 97 négatifs**
BlockBench ; sa fusion ET avec SmartBERT n'en retire qu'une. TrustChainAI
manque les trois positifs BlockBench et sa fusion ET les manque également.
La fusion OU avec NVIDIA Decision 8B n'apporte qu'un gain de F1 de 0,006
sur RSD et nécessite un endpoint. Le filtre statique v2 est donc le choix
le plus défendable **parmi ces candidats** pour la démonstration locale.

Ces scores ont servi à choisir la stratégie : ils ne forment pas un test neuf
de la stratégie sélectionnée. Sur BlockBench, la source positive est reconnue
3/3 au niveau du fichier, mais SmartBERT reconnaît directement seulement
2/3 des fonctions annotées lors d'un diagnostic postérieur. Le taux de
fausses alertes 15/97 est de 15,5 % par rapport aux labels du benchmark ;
les négatifs ne fournissent pas de lien d'audit individuel. **Aucun F1 de
0,85 n'a été démontré.** Le résultat ne justifie pas une affirmation de
fiabilité en production.

## Exécution demain

Dans un environnement Python sur Windows avec moins de 5 Go de RAM :

```powershell
python -m pip install -r requirements-hybrid.txt
python scripts/91_fetch_hf_specialists.py smartbert
python scripts/97_audit_solidity_hybrid.py contrat.sol
python -m streamlit run app_hybrid.py
```

Le checkpoint ONNX SmartBERT est d'environ **498 Mo** et le processus a
atteint au maximum **801 Mo de RAM** pendant le contrôle externe. Le cache
est dans `.tools/`, ignoré par Git. Après téléchargement du checkpoint,
l'inférence ne nécessite ni GPU ni clé API. L'interface n'appelle aucun
service distant et ne transmet pas le code du contrat.

Pour la présentation, montrer au moins un scénario vulnérable et un scénario
sûr préalablement connus, puis expliquer les deux types d'erreur : alerte
injustifiée et vulnérabilité manquée. Afficher les comptes TP/FP/FN/TN, la
provenance des labels et le caractère rétrospectif des scores. Le calcul est
reproductible avec `python scripts/96_compare_hybrid_blockbench.py` et
`python scripts/98_summarize_hybrid_strategy.py`.

## Suite nécessaire pour viser un score plus élevé

La prochaine amélioration crédible est **la qualité et la diversité des
positifs externes**, pas un seuil choisi après lecture du test. Constituer
un ensemble nouveau avec davantage de contrats réellement réentrants,
des fonctions et chemins d'attaque annotés, des négatifs du même contexte,
et des contrôles de clones. Fixer avant scoring les métriques et la règle
de combinaison. Une lecture par segments de TrustChainAI peut être testée
sur un *jeu de développement distinct*, car son entrée actuelle de 512
tokens perd les fonctions profondes dans les grands fichiers. Ne promouvoir
cette variante que si elle améliore un autre test resté fermé.
