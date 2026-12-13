"""Assemble un bilan factuel à partir des résultats expérimentaux disponibles."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]


def read(name):
    path=ROOT/name
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None


def main():
    lines=['# Démarrage des trois travaux de recherche — 13 décembre 2026',
           '', 'Les commits 288a956, 35d43d3 et 02b49b5 ont été poussés sur la branche',
           '`fix/reproducibility-and-inference`. La CI de cette publication a réussi.',
           '', '## 1. Fusion à partitions disjointes', '',
           '`scripts/15_hybrid_holdout.py` réentraîne le Bi-LSTM sur les 8 047 contrats du train.',
           'La validation est divisée en sélection du modèle de base, entraînement du méta-modèle',
           'et calibration des seuils. Aucun de ces ensembles ne sert à entraîner les poids du Bi-LSTM.',
           'La fusion conserve uniquement n_arithm, n_unchecked et n_access_control ;',
           'n_reentrance, n_detecteurs_total et severite_max sont exclus. Le méta-modèle est',
           'une régression logistique standardisée ajustée exclusivement sur meta_fit.']
    summary=read('experiments/hybrid_holdout_v3/summary.json')
    if summary:
        lines+=['',f"Exécution : {summary['epochs']} epochs, seed {summary['seed']}.",
                f"Partitions : {summary['role_counts']}.", '', '| Modèle | F1 test interne | Seuil calibration |','|---|---:|---:|']
        for name,value in summary['results'].items():
            m=value['test'];lines.append(f"| {name} | {m['f1']:.3f} | {m['threshold']:.2f} |")
        gain=read('experiments/hybrid_holdout_v3/paired_gain.json')
        if gain:
            low,high=gain['bootstrap_95']
            lines+=['',f"Gain de F1 : {gain['delta_f1']:.4f}, intervalle bootstrap apparié 95 % [{low:.4f} ; {high:.4f}].",
                    'Cet intervalle contient zéro : cette expérience ne démontre pas un gain robuste.']
    else:lines+=['','L’entraînement est en cours ; aucune métrique de fusion v3 n’est encore publiée.']
    lines+=['','Le test interne a déjà été consulté lors des travaux précédents : cette expérience reste',
            'exploratoire. Les compteurs hors cible et les labels viennent toujours de Slither ;',
            'les partitions disjointes ne corrigent ni le bruit des labels ni les familles de clones proches.',
            '', '## 2. Reproduction de la référence Op2Vec + Bi-LSTM', '',
            'Référence primaire : [dépôt des auteurs](https://github.com/miralab-ai/blockchain-vulnerability-detection),',
            'révision `7a2f33943a65ef95852e7faf37c6a9d43b1a5eed`.',
            'Le runner scripts/16_demir_reference.py cible les cellules 18–29 du notebook,',
            'avec embeddings fournis gelés, Bi-LSTM de 100 unités, softmax, Adam, batch 16,',
            'longueur 14 638 et 10 epochs pour le profil notebook. Les hashes des trois fichiers',
            'sources sont enregistrés dans l’audit.']
    audit=read('experiments/demir_smoke/audit.json')
    if audit:
        lines+=['', f"Le filtre du notebook retient {audit['selected_rows']} lignes : {audit['label_counts']}.",
                f"Elles représentent {audit['unique_normalized_contracts']} séquences normalisées uniques.",
                f"Chevauchements de séquences : {audit['opcode_overlap_counts']}.",
                f"Les vecteurs ont {audit['vocabulary_size']} entrées de dimension {audit['embedding_dimension']}.",
                f"L’index zéro est {audit['masked_opcode_at_index_zero']}, alors que mask_zero=True."]
    lines+=['', 'L’itération positionnelle après filtrage corrige une erreur d’index du notebook sans',
            'changer les lignes sélectionnées. Le profil smoke a entraîné une epoch sur une version',
            'tronquée, uniquement pour vérifier l’exécution. Keras 3 avec le backend torch émet',
            'des avertissements sur le masquage : son équivalence n’est pas validée.',
            'Le profil notebook impose donc --backend tensorflow. Le téléchargement de TensorFlow',
            'a échoué par timeout sur cette machine ; aucune reproduction complète ni confirmation',
            'du chiffre de 96 % n’est annoncée. Le corpus séparé des 15 000 contrats utilisé pour',
            'entraîner Skip-Gram n’est pas fourni : réutiliser vectors_v2.kv ne reproduit pas cette étape.',
            '', '## 3. Évaluation externe et comparaison des outils', '',
            'Source : [Consolidated Ground Truth](https://github.com/gsalzer/cgt), révision',
            '`f8cd72cf7fbbfebc809c454667eee271706a4b2b`. Ses auteurs décrivent des labels',
            'manuellement vérifiés ; ils ne proviennent pas de nos propres audits.',
            'Le benchmark étendu exclut les exemples du premier diagnostic ainsi que les correspondances',
            'exactes avec les données internes. Les désaccords d’annotations sont exclus.']
    external=read('experiments/cgt_extended_v3/summary.json')
    if external:
        lines+=['',f"Sélection : {external['counts']}.",'', '| Modèle | N | Positifs | F1 | ROC-AUC |','|---|---:|---:|---:|---:|']
        for name,m in external['results'].items():lines.append(f"| {name} | {m['n']} | {m['positives']} | {m['f1']:.3f} | {m['roc_auc']:.3f} |")
    lines+=['', 'Les seuils sont choisis sur validation interne, jamais sur CGT. XGBoost est réentraîné',
            'avec la version installée, sans supposer que ses poids sont ceux de l’expérience historique.',
            'SWC-107 diffère du groupe Slither qui inclut la réentrance bénigne ; les distributions',
            'et le bytecode de création diffèrent également. Les faibles scores ne permettent pas',
            'd’isoler une cause unique, mais empêchent de revendiquer une généralisation fiable.',
            '', '### Comparaison statique appariée', '',
            'Slither 0.11.6 et Solidity 0.8.19 ont passé un smoke test sur un petit contrat local.',
            'Solidity 0.4.26 fonctionne aussi. SmartCheck 2.0.1 fonctionne avec un JRE 8 isolé ;',
            'le Java système n’a pas été modifié. Les exécutables et archives sont vérifiés par SHA-256',
            'et restent dans .tools/. scripts/20_prepare_static_tools.py reproduit cette préparation Windows.',
            'SmartCheck ne contient pas de règle explicite SOLIDITY_REENTRANCY : la comparaison porte',
            'sur les appels non vérifiés (SWC-104), avec une correspondance explicite des règles.',
            'Mythril reste absent ; les distributions WSL présentes ne démarrent pas car leurs disques',
            'virtuels sont introuvables. Aucun chiffre Mythril n’est inventé.']
    paired=read('experiments/static_paired_v3/summary.json')
    if paired:
        lines+=['','| Outil | Succès / tentatives | N apparié | F1 SWC-104 |','|---|---:|---:|---:|']
        for name,m in paired['metrics'].items():
            p=m['paired'];score=f"{p['f1']:.3f}" if p else 'indisponible';lines.append(f"| {name} | {m['success']} / {m['attempts']} | {p['n'] if p else 0} | {score} |")
    lines+=['', 'Ce diagnostic statique est petit et sélectionné pour la compatibilité du compilateur.',
            'Les labels CGT portent sur des contrats et les outils analysent les fichiers ; les règles',
            'ne sont pas strictement équivalentes. Le temps inclut le lancement des outils. Les erreurs',
            'sont comptées séparément et ne deviennent jamais des labels négatifs. Les temps ont été',
            'mesurés pendant un entraînement CPU concurrent ; ils ne constituent pas un benchmark isolé.',
            '', '## Vérification et suite scientifique', '',
            '21 tests ont passé localement : partitions disjointes, features autorisées, normalisation',
            'de référence, gestion du padding, checkpoints et démo. Les résultats expérimentaux complets',
            'sont dans experiments/ ; les données brutes et outils tiers restent en cache local.',
            'Restent : reproduction complète sous TensorFlow compatible, corpus Op2Vec original,',
            'plusieurs seeds pour la fusion, contrôle des familles de clones et benchmark statique élargi.',
            'Ces étapes ne sont pas déclarées terminées par le seul ajout de scripts.']
    (ROOT/'docs/recherche_2026-12-13.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')


if __name__=='__main__':main()
