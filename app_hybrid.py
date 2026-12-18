"""Source-level local demonstration: streamlit run app_hybrid.py."""

import importlib.util
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("hybrid_source", ROOT / "scripts/97_audit_solidity_hybrid.py")
hybrid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hybrid)


@st.cache_resource
def load_smartbert():
    return hybrid.specialists.smartbert()


st.set_page_config(page_title="Audit Solidity local", page_icon="🛡️")
st.title("Audit intelligent des Smart Contracts")
st.caption("Triage expérimental de réentrance sur code Solidity : SmartBERTv2 et analyse statique, exécutés localement sur CPU.")
st.info("Une alerte demande une revue humaine. Aucun résultat ne certifie qu'un contrat est sûr ou exploitable.")

uploaded = st.file_uploader("Contrat Solidity (.sol)", type=["sol"])
source = st.text_area("Ou coller le code Solidity", height=250)

if st.button("Analyser", type="primary"):
    try:
        raw = source.encode("utf-8") if source.strip() else uploaded.getvalue() if uploaded else b""
        if not raw.strip():
            raise ValueError("Ajoutez un fichier .sol ou collez son code.")
        result = hybrid.analyze(raw, predictor=load_smartbert())
        if result["triage"] == "review":
            st.warning("Interaction externe plausible et signal SmartBERT : examen manuel recommandé.")
        elif result["triage"] == "model_signal_without_static_exposure":
            st.warning("SmartBERT signale une fonction, sans interaction externe reconnue par le filtre ; résultat incertain.")
        elif result["triage"] == "no_alert":
            st.info("Aucune alerte selon cette combinaison ; cela ne prouve pas la sûreté du contrat.")
        else:
            st.error(result["reason"])
        st.json(result)
    except (ValueError, UnicodeError, OSError, RuntimeError) as exc:
        st.error(str(exc))

st.caption("Checkpoint local requis : `python scripts/91_fetch_hf_specialists.py smartbert`. "
           "Résultats exploratoires : F1 0,709 sur RSD ; trois positifs seulement sur le contrôle BlockBench v2.")
