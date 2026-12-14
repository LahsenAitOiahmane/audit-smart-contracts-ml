"""Check committed validation evidence and assemble the final academic validation report."""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from scripts_b.csv_io import read_contract_csv
from scripts_b.protocols import binary_metrics, fingerprint, save_json


def read(relative):
    return json.loads((ROOT/relative).read_text(encoding='utf-8'))


def validate():
    root=ROOT/'experiments/validation_v4'
    protocol=read('experiments/validation_v4/protocol.json')
    digest=fingerprint(root/'protocol.json')
    grouping=read('experiments/validation_v4/groups_summary.json')
    assert grouping['protocol_sha256']==digest
    groups=read_contract_csv(root/'groups.csv')
    original=read_contract_csv(ROOT/'data/processed/dataset_v2.csv')
    assert not groups.id.duplicated().any() and set(groups.id)==set(original.id)
    assert groups.groupby('group').role.nunique().max()==1
    for role in protocol['fold_roles']:
        split=read_contract_csv(root/f'splits/{role}.csv')
        assert set(split.id)==set(groups.loc[groups.role==role,'id'])
    multi=read('experiments/validation_v4/multi_seed_summary.json')
    assert multi['protocol_sha256']==digest and multi['seeds']==protocol['training_seeds']
    test=read_contract_csv(root/'splits/test.csv')
    for seed in protocol['training_seeds']:
        folder=root/f'seeds/seed_{seed}'
        summary=json.loads((folder/'summary.json').read_text())
        assert summary['protocol_sha256']==digest and summary['epochs']==protocol['epochs']
        assert summary['static_columns']==protocol['static_features']
        assert summary['implementation']==protocol['execution']['implementation']
        for role,expected in summary['split_hashes'].items():
            assert fingerprint(root/f'splits/{role}.csv')==expected
        for model in ['bilstm','hybrid','static_only']:
            pred=read_contract_csv(folder/f'{model}_test.csv')
            assert pred.id.tolist()==test.id.tolist()
            p=pred.p_reentrance.to_numpy()
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            metrics=binary_metrics(test.label_reentrance,p,summary['results'][model]['test']['threshold'])
            assert abs(metrics['f1']-summary['results'][model]['test']['f1'])<1e-10
    reference=read('experiments/validation_v4/reference/execution.json')
    verification=read('experiments/validation_v4/reference/verification.json')
    assert reference['epochs']==10 and reference['profile']=='notebook'
    assert reference['backend']=='tensorflow' and reference['masking_equivalence_validated']
    assert verification['verified'] and verification['n_test']==50
    assert fingerprint(root/'reference/last.keras')==verification['keras_checkpoint_sha256']
    assert fingerprint(root/'reference/test_predictions.csv')==verification['predictions_sha256']
    predictions=read_contract_csv(root/'reference/test_predictions.csv')
    assert len(predictions)==50 and not predictions.row_position.duplicated().any()
    direct=float(np.mean(predictions[['p_clean','p_reentrancy']].to_numpy().argmax(axis=1)==predictions.label))
    assert abs(direct-reference['evaluation']['accuracy'])<1e-5
    cohort=read('experiments/validation_v4/external/cohort_summary.json')
    external=read('experiments/validation_v4/external/evaluation.json')
    assert cohort['protocol_sha256']==digest and external['seeds']==protocol['training_seeds']
    assert fingerprint(root/'external/cohort.csv')==cohort['cohort_sha256']==external['cohort_sha256']
    frame=read_contract_csv(root/'external/cohort.csv');pred=read_contract_csv(root/'external/predictions.csv')
    assert frame.id.tolist()==pred.id.tolist() and len(frame)==cohort['retained']
    assert frame.label_reentrance.tolist()==pred.label_reentrance.tolist()
    for name,metrics in external['results'].items():
        p=pred[f'p_{name}'].to_numpy()
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        measured=binary_metrics(frame.label_reentrance,p,metrics['threshold'])
        assert abs(measured['f1']-metrics['f1'])<1e-10
    train=read_contract_csv(root/'splits/train.csv')
    naive=binary_metrics(frame.label_reentrance,np.full(len(frame),train.label_reentrance.mean()),.5)
    status={'validation_date':'2026-12-14','protocol_sha256':digest,
            'reference_notebook_replay_complete':True,'three_seed_campaign_complete':True,
            'clone_controlled_external_evaluation_complete':True,
            'all_available_validation_workflows_complete':True,
            'original_skipgram_training_reproduced':False,
            'original_skipgram_blocker':'Original separate 15000-contract embedding corpus is not published.',
            'hybrid_improvement_demonstrated':multi['hierarchical_bootstrap_95'][0]>0,
            'external_naive_train_prior':naive,
            'conclusion':'Validation workflows completed. No robust hybrid gain or reliable external generalization demonstrated.'}
    return status,grouping,multi,reference,external,cohort


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    status,groups,multi,reference,external,cohort=validate()
    if args.check_only:
        print('Validation evidence: consistent across reference, seeds, roles, predictions and manifests.')
        return
    save_json(ROOT/'experiments/validation_v4/validation_status.json',status)
    low,high=multi['hierarchical_bootstrap_95']
    rows=[
        '# Validation finale des expériences — 14 décembre 2026', '',
        'Les trois procédures de validation exécutables sont terminées : rejeu du classifieur',
        'de référence, campagne à trois seeds et évaluation externe avec contrôle des clones.',
        'Les résultats négatifs font partie du bilan. Ils ne sont pas remplacés par les scores',
        'historiques plus favorables.', '',
        '## 1. Rejeu de référence Op2Vec + Bi-LSTM', '',
        'Le notebook publié par les auteurs de Demir et al. a été rejoué avec leurs vecteurs',
        'Op2Vec gelés, un Bi-LSTM de 100 unités, Adam, batch 16, 10 epochs et une limite',
        'de 14 638 indices avant masquage. La révision des sources et leurs SHA-256 figurent',
        'dans `experiments/validation_v4/reference/audit.json`.', '',
        'L’environnement TensorFlow 2.22.0 / Keras 3.16.0 est isolé de l’environnement PyTorch.',
        'Le téléchargement du wheel est vérifié par SHA-256. Les adaptations comprennent',
        'l’itération positionnelle corrigeant le filtrage du notebook et la compaction des',
        'indices masqués. La compaction conserve l’ordre des tokens non masqués après la',
        'troncature originale ; un contrôle TensorFlow vérifie sorties et gradients.',
        'Le mélange des mini-batches est déterministe (NumPy, seed 42) ; il ne prétend pas',
        'reconstituer un état aléatoire non publié par les auteurs.', '',
        f"Résultat : accuracy **{reference['evaluation']['accuracy']:.1%} sur 50 lignes**.",
        'Ce résultat a été recalculé indépendamment à partir du checkpoint et des 50',
        'prédictions sauvegardées, avec contrôle de l’agrégation sur tous les mini-batches.', '',
        '**Interprétation :** les 247 lignes sélectionnées ne représentent que 122 séquences',
        'normalisées uniques, et des séquences sont communes à train et test. Le masquage',
        'de l’index zéro masque aussi PUSH. Cette accuracy élevée ne prouve aucune capacité',
        'de généralisation. Elle ne constitue pas une confirmation du chiffre de 96 % de',
        'l’article sur un protocole identique.', '',
        '**Limite matérielle restante :** le corpus séparé de 15 000 contrats qui a servi',
        'à entraîner les embeddings n’est pas publié. Le classifieur à vecteurs fournis est',
        'rejoué ; l’entraînement original complet de Skip-Gram n’est pas reproductible avec',
        'les ressources disponibles. Cette distinction figure dans le statut machine.', '',
        '## 2. Validation de la fusion sur trois seeds', '',
        f"Les {groups['n_contracts']:,} contrats ont été répartis en {groups['n_groups']:,} groupes heuristiques.",
        f"**{groups['historical_cross_split_groups']} groupes** avaient des membres dans plusieurs anciennes partitions.",
        'La nouvelle répartition utilise des folds de groupes : un groupe ne traverse jamais',
        'les rôles train, sélection du modèle de base, méta-entraînement, calibration et test.',
        'La stratification porte sur la réentrance ; les proportions de lignes sont donc',
        'approximatives. Ces validations ne couvrent pas toutes les classes multi-label.', '',
        'La méthode enlève uniquement les métadonnées CBOR Solidity reconnues, propose des',
        'candidats par MinHash/LSH (128 permutations, seed 42, seuil candidat 0,8), puis',
        'vérifie un Jaccard d’au moins 0,9 sur les ensembles de 8-grammes d’opcodes hachés.',
        'Les composantes connexes définissent les groupes. La méthode est conservatrice',
        'et approximative ; elle ne garantit pas de retrouver tous les clones sémantiques.', '',
        '| Rôle | Contrats | Positifs | Groupes |', '|---|---:|---:|---:|']
    for role,count in groups['role_counts'].items():
        rows.append(f"| {role} | {count['n']} | {count['positives']} | {count['groups']} |")
    rows += ['', 'Les seeds **7, 21 et 42** utilisent exactement les mêmes partitions, 3 epochs',
             'et 256 opcodes. Elles sont toutes publiées ; aucune meilleure seed n’est retenue.',
             'La fusion utilise uniquement n_arithm, n_unchecked et n_access_control. Ses poids',
             'sont appris sur meta_fit et les seuils sur calibration. Les colonnes de réentrance,',
             'le total des détecteurs et la sévérité globale sont exclus.', '',
             '| Modèle | F1 moyen | Écart-type entre seeds |','|---|---:|---:|']
    for model in ['bilstm','hybrid','static_only']:
        metric=multi['aggregate'][model]['f1']
        rows.append(f"| {model} | {metric['mean']:.3f} | {metric['sample_std']:.3f} |")
    rows += ['', 'static_only désigne une régression sur les trois compteurs hors cible,',
             'pas une mesure de Slither comme analyseur de réentrance.', '',
             f"Gain moyen de fusion : **{multi['mean_gain_f1']:+.4f}**, intervalle bootstrap hiérarchique 95 %",
             f"**[{low:+.4f} ; {high:+.4f}]**, avec rééchantillonnage des seeds et des groupes.",
             '**Conclusion : aucun gain robuste de la fusion n’est démontré.** Trois seeds',
             'ne suffisent pas à estimer précisément toutes les sources de variance.', '',
             'Les scores ne sont pas directement comparables aux anciens tests : les partitions',
             'et la représentation nettoyée ont changé. Le corpus et ses résultats avaient déjà',
             'été examinés : la répartition v4 reste une validation exploratoire, pas un test aveugle.', '',
             '## 3. Généralisation externe et contrôle des clones', '',
             f"Le sous-ensemble CGT SWC-107 disponible contient {cohort['unique_bytecodes_before_clone_check']} bytecodes uniques après exclusion",
             f"de {cohort['conflicting_bytecodes_removed']} identifiants dont les annotations se contredisent.",
             'Aucun quota de classes ni sélection fondée sur les prédictions n’est appliqué.',
             'Les métadonnées sont nettoyées comme pour les données internes. Les correspondances',
             'proches avec le corpus interne, les séquences externes identiques et les labels',
             'contradictoires pour une entrée identique sont écartés et consignés.', '',
             f"Cohorte finale : **{cohort['retained']} contrats**, dont **{cohort['positives']} positifs**,",
             f"répartis en **{cohort['groups']} groupes** pour les intervalles d’incertitude.", '',
             '| Modèle | F1 | Rappel | ROC-AUC | Intervalle F1 par groupes |', '|---|---:|---:|---:|---|']
    for name,metric in external['results'].items():
        a,b=metric['clone_cluster_bootstrap_f1_95']
        rows.append(f"| {name} | {metric['f1']:.3f} | {metric['recall']:.3f} | {metric['roc_auc']:.3f} | [{a:.3f} ; {b:.3f}] |")
    rows += ['', 'Les seuils restent ceux de la calibration interne. Le modèle XGBoost utilise',
             'les n-grammes entraînés sur le train groupé et ses paramètres fixes documentés.',
             'Les labels externes ne servent ni à ajuster les modèles ni à sélectionner leurs seuils.',
             f"Le prédicteur naïf issu de la classe majoritaire du train obtient une accuracy de {status['external_naive_train_prior']['accuracy']:.3f}",
             'et un F1 nul : l’accuracy seule serait particulièrement trompeuse sur cette cohorte.', '',
             '**Conclusion : la généralisation externe reste faible.** La définition SWC-107,',
             'la population historique de CGT et le bytecode de création diffèrent du contexte',
             'd’apprentissage. Ces différences et les limites des labels empêchent d’attribuer',
             'la baisse à une cause unique. La fusion n’est pas évaluée sur CGT, faute de features',
             'statiques comparables. L’ancien diagnostic Slither/SmartCheck sur 16 sources SWC-104',
             'reste un diagnostic exploratoire distinct.', '',
             '## Contrôles et état de clôture', '',
             '- 30 tests passent localement ; les contrôles de masquage TensorFlow et de gradients sont exécutés.',
             '- Les prédictions, seuils, splits et hashes des artefacts sont vérifiés indépendamment.',
             '- Les trois workflows disponibles sont terminés, avec des résultats positifs et négatifs conservés.',
             '- L’entraînement original des embeddings reste non reproduit, faute du corpus publié.',
             '- Les résultats ne justifient ni un avantage de la fusion ni une fiabilité générale du détecteur.', '',
             'Le livrable académique peut présenter un prototype reproductible et une analyse',
             'critique fondée sur ces expériences. Les limites documentées ne doivent pas être',
             'remplacées par une affirmation de détection fiable sur tout contrat inconnu.', '',
             '## Reproduire les validations', '',
             '```powershell',
             'python -m pip install -r requirements-research.txt',
             'python scripts/11_restore_opcodes.py',
             'python scripts/22_build_clone_groups.py',
             'python scripts/24_multi_seed_validation.py',
             'python scripts/25_external_clone_validation.py',
             'py -3.12 -m venv .venv-tf',
             'python scripts/23_download_reference_runtime.py # secours au téléchargement standard, Windows/Python 3.12',
             '.venv-tf\\Scripts\\python -m pip install .tools/tensorflow_wheel/tensorflow-2.22.0-cp312-cp312-win_amd64.whl -r requirements-demir-tensorflow.txt',
             '.venv-tf\\Scripts\\python scripts/16_demir_reference.py --profile notebook --backend tensorflow --compact-masked --output experiments/validation_v4/reference',
             '.venv-tf\\Scripts\\python scripts/27_verify_reference_predictions.py',
             'python scripts/26_finalize_validation.py', '```', '',
             'Le téléchargement de secours ci-dessus cible Windows et Python 3.12. Sur un autre OS,',
             'installer directement requirements-demir-tensorflow.txt avec le Python compatible.',
             'Le lanceur py doit désigner une installation Python 3.12 ; un chemin explicite convient aussi.', '',
             'Pour vérifier les preuves déjà versionnées sans réentraîner :', '',
             '```powershell', 'python scripts/26_finalize_validation.py --check-only', '```', '',
             'Sources : [code des auteurs Demir](https://github.com/miralab-ai/blockchain-vulnerability-detection),',
             '[CGT](https://github.com/gsalzer/cgt), [documentation MinHash/LSH](https://ekzhu.com/datasketch/lsh.html).']
    (ROOT/'docs/validation_finale_2026-12-14.md').write_text('\n'.join(rows)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(status,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
