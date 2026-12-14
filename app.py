"""Démo académique : streamlit run app.py."""
import json
from pathlib import Path
import pandas as pd
import streamlit as st
import torch
from scripts_b.inference import load_checkpoint, parse_input, predict_hybrid, predict_single

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / 'models'
torch.set_num_threads(4)
load_cached = st.cache_resource(load_checkpoint)
st.set_page_config(page_title='Détection de vulnérabilités', page_icon='🛡️', layout='wide')
st.title('Détection de vulnérabilités dans les smart contracts')
st.caption('Prototype académique. Scores appris sur des labels Slither, sans garantie de sécurité.')
st.warning("Validation externe CGT (1 162 contrats) : F1 de 0,076 à 0,136 selon le modèle. "
           "Le signal est exploratoire ; une analyse de sécurité exige une vérification indépendante.")
input_format = st.radio("Format d'entrée", ['opcodes', 'bytecode'], horizontal=True)
uploaded = st.file_uploader('Fichier texte', type=['txt', 'asm', 'evm', 'hex'])
text = st.text_area('Séquence du contrat', value=uploaded.getvalue().decode('utf-8') if uploaded else '', height=200)
has_static = st.checkbox('Je dispose de résultats statiques pour ce contrat')
values = {}
if has_static:
    st.caption("Saisie manuelle des résultats Slither. Cette démo n'exécute pas Slither.")
    for name in ('n_arithm', 'n_unchecked', 'n_access_control'):
        values[name] = st.number_input(name, min_value=0, step=1)
    values['severite_max'] = st.slider('Sévérité maximale', 0, 3, 0)
if st.button('Analyser le contrat', type='primary'):
    try:
        tokens = parse_input(text, input_format)
        report = {'format': input_format, 'models': {}, 'label_source': 'Slither',
                  'usage_limit': 'Signal exploratoire ; faible généralisation sur CGT SWC-107.'}
        for task in ('reentrance', 'multilabel'):
            path = MODELS / f'bilstm_{task}.pt'
            if not path.exists():
                st.warning(f'Modèle {task} absent.')
                continue
            ckpt, model = load_cached(str(path))
            result = predict_single(ckpt, model, tokens)
            report['models'][task] = result
            st.subheader(f'Bi-LSTM : {task}')
            st.dataframe(pd.DataFrame([
                {'Classe': name, 'Score': p, 'Seuil': result['thresholds'][name],
                 'Signal': p >= result['thresholds'][name]}
                for name, p in result['scores'].items()]), hide_index=True)
            st.caption(f"{result['used_tokens']} opcodes utilisés sur {result['input_tokens']} ; "
                       f"{result['unknown_tokens']} inconnus ; inférence {result['inference_s']:.4f} s.")
        if has_static and 'reentrance' in report['models']:
            import joblib
            path = MODELS / 'hybrid_fusion.joblib'
            if path.exists():
                report['hybrid'] = predict_hybrid(joblib.load(path), report['models']['reentrance'], values)
                report['static_inputs'] = values
                st.subheader('Fusion hybride — réentrance')
                st.json(report['hybrid'])
                st.caption('Sans n_reentrance ni n_detecteurs_total. Source commune des labels et des features : Slither.')
            else:
                st.warning('Modèle hybride absent.')
        if report['models']:
            st.download_button('Télécharger le rapport JSON', json.dumps(report, ensure_ascii=False, indent=2),
                               file_name='rapport_vulnerabilites.json', mime='application/json')
    except ValueError as exc:
        st.error(str(exc))
st.info("Un signal peut être erroné. L'absence de signal ne prouve pas l'absence de vulnérabilité. "
        'Les séquences longues sont échantillonnées uniformément à 256 opcodes par les modèles livrés.')

st.divider()
st.subheader("Modèle expérimental sur le code d'exécution")
st.caption("Coller le bytecode runtime déployé (hex), puis lancer une analyse distincte. "
           "Benchmark CGT sur la source eThor tenue à l'écart : précision 0,267, rappel 0,387, F1 0,316.")
runtime_text = st.text_area('Bytecode runtime', height=120)
if st.button('Analyser le bytecode runtime'):
    try:
        from scripts_b.runtime_inference import predict_runtime_hex
        result = predict_runtime_hex(runtime_text, ROOT / 'experiments/runtime_source_v1/model.joblib')
        st.json(result)
    except (ValueError, FileNotFoundError) as exc:
        st.error(str(exc))

st.divider()
st.subheader('Repérage structurel dans le code Solidity')
st.caption('Recherche un appel externe suivi, dans la même fonction, d’une écriture dans une mapping. '
           'F1 0,689 sur RSD, puis 0,444 sur le jeu indépendant de Fürst '
           '(balanced accuracy 0,50). Cette lecture lexicale ne vérifie ni tous '
           'les chemins d’exécution ni les protections : un signal demande un audit.')
source_text = st.text_area('Code source Solidity', height=180)
if st.button('Repérer le motif dans la source'):
    try:
        from scripts_b.source_structure import screen_source
        st.json(screen_source(source_text))
    except ValueError as exc:
        st.error(str(exc))
