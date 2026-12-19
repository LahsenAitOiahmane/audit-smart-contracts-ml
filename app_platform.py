"""Plateforme locale d'audit : streamlit run app_platform.py --server.address localhost."""

import importlib.util
import json
from pathlib import Path

import streamlit as st

from scripts_b.audit_explainer import answer_question, api_key, explain
from scripts_b.audit_platform_store import AuditStore


ROOT = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("hybrid_source", ROOT / "scripts/97_audit_solidity_hybrid.py")
hybrid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hybrid)


@st.cache_resource
def store():
    return AuditStore()


@st.cache_resource
def predictor():
    return hybrid.specialists.smartbert()


def result_label(result):
    return {
        "review": "À examiner",
        "model_signal_without_static_exposure": "Signal incertain",
        "no_alert": "Aucune alerte",
        "not_evaluable": "Non analysable",
    }.get(result.get("triage"), "Inconnu")


def open_audit(audit_id):
    st.session_state.selected_audit = audit_id
    st.session_state.nav = "Historique"


def show_audit(audit, user_id):
    result = audit["result"]
    st.subheader(audit["filename"])
    st.caption(f"Analysé le {audit['created_at']} · SHA-256 {audit['source_sha256'][:16]}…")
    st.metric("Résultat du triage", result_label(result))
    cols = st.columns(3)
    cols[0].metric("Fonctions examinées", result.get("named_functions", 0))
    cols[1].metric("Signal SmartBERT", "Oui" if result.get("smartbert", {}).get("decision") else "Non")
    cols[2].metric("Interaction externe", "Oui" if result.get("static", {}).get("external_interaction_found") else "Non")
    st.caption("L'alerte appelle une revue humaine. Aucun score ne prouve une exploitation ou une absence de faille.")
    with st.expander("Indices techniques"):
        st.json(result)
    with st.expander("Code source conservé localement"):
        st.code(audit["source_text"], language="solidity")
    if audit["explanation"]:
        st.markdown("#### Explication")
        st.write(audit["explanation"])
    elif api_key():
        st.caption("L'explication envoie au service OpenAI le résultat et des extraits de fonctions. "
                   "L'analyse locale ne le fait pas. L'API OpenAI peut être facturée séparément.")
        if st.button("Expliquer avec OpenAI", key=f"explain_{audit['id']}"):
            try:
                with st.spinner("Rédaction de l'explication…"):
                    text = explain(audit)
                store().set_explanation(user_id, audit["id"], text)
                st.rerun()
            except Exception as exc:
                st.error(f"Explication indisponible : {exc}")
    else:
        st.info("Pour ajouter une explication LLM, configurez OPENAI_API_KEY dans .env ou dans l'environnement.")
    export = {
        "filename": audit["filename"], "created_at": audit["created_at"],
        "source_sha256": audit["source_sha256"], "source": audit["source_text"],
        "result": result, "explanation": audit["explanation"],
        "messages": store().list_messages(user_id, audit["id"]),
    }
    st.download_button("Télécharger l'analyse JSON", json.dumps(export, ensure_ascii=False, indent=2),
                       file_name=f"audit_{audit['id'][:8]}.json", mime="application/json",
                       key=f"export_{audit['id']}")
    if st.button("Supprimer cette analyse", key=f"delete_{audit['id']}"):
        store().delete_audit(user_id, audit["id"])
        st.session_state.pop("selected_audit", None)
        st.rerun()


def login():
    st.markdown("<div class='hero'><span class='brand'>SC / AUDIT</span><h1>Les contrats sous examen.</h1>"
                "<p>Une plateforme locale pour analyser, documenter et discuter les signaux de réentrance.</p></div>",
                unsafe_allow_html=True)
    if not store().has_users():
        st.subheader("Créer le compte local")
        st.caption("Premier démarrage uniquement. Les analyses et le compte restent dans .tools/audit_platform.sqlite.")
        with st.form("create_account"):
            username = st.text_input("Identifiant")
            password = st.text_input("Mot de passe (12 caractères minimum)", type="password")
            submitted = st.form_submit_button("Créer le compte")
        if submitted:
            try:
                user_id = store().register_first_user(username, password)
                st.session_state.user = {"id": user_id, "username": username.strip()}
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))
    else:
        tab_login, tab_signup = st.tabs(["Connexion", "Créer un compte"])
        with tab_login:
            with st.form("login"):
                username = st.text_input("Identifiant")
                password = st.text_input("Mot de passe", type="password")
                submitted = st.form_submit_button("Se connecter")
            if submitted:
                user = store().authenticate(username, password)
                if user:
                    st.session_state.user = user
                    st.rerun()
                else:
                    st.error("Identifiant ou mot de passe incorrect.")
        with tab_signup:
            with st.form("signup"):
                new_username = st.text_input("Nouvel identifiant")
                new_password = st.text_input("Nouveau mot de passe (12 caractères minimum)", type="password")
                confirm = st.text_input("Confirmer le mot de passe", type="password")
                create = st.form_submit_button("Créer un compte local")
            if create:
                try:
                    if new_password != confirm:
                        raise ValueError("Les mots de passe ne correspondent pas.")
                    user_id = store().register_user(new_username, new_password)
                    st.session_state.user = {"id": user_id, "username": new_username.strip()}
                    st.rerun()
                except ValueError as exc:
                    st.error(str(exc))


def dashboard(user_id):
    st.header("Vue d'ensemble")
    audits = store().list_audits(user_id)
    counts = {name: sum(a["result"].get("triage") == name for a in audits)
              for name in ("review", "model_signal_without_static_exposure", "no_alert")}
    c1, c2, c3 = st.columns(3)
    c1.metric("Analyses enregistrées", len(audits))
    c2.metric("À examiner", counts["review"])
    c3.metric("Signaux incertains", counts["model_signal_without_static_exposure"])
    st.subheader("Analyses récentes")
    if not audits:
        st.info("Commencez par « Nouvelle analyse » pour enregistrer un contrat Solidity.")
    for audit in audits[:8]:
        left, right = st.columns([4, 1])
        left.write(f"**{audit['filename']}** — {result_label(audit['result'])} · {audit['created_at']}")
        right.button("Ouvrir", key=f"dashboard_{audit['id']}", on_click=open_audit,
                     args=(audit["id"],))


def new_audit(user_id):
    st.header("Nouvelle analyse")
    st.write("Déposez un fichier `.sol` ou collez son code. L'analyse s'exécute sur cette machine.")
    uploaded = st.file_uploader("Fichier Solidity", type=["sol"])
    source = st.text_area("Code Solidity", height=260, placeholder="pragma solidity ^0.8.0; …")
    if st.button("Analyser et enregistrer", type="primary"):
        try:
            from_upload = not source.strip()
            raw = uploaded.getvalue() if from_upload and uploaded else source.encode("utf-8")
            if not raw.strip():
                raise ValueError("Ajoutez un fichier .sol ou collez du code Solidity.")
            with st.spinner("Analyse du contrat sur CPU…"):
                result = hybrid.analyze(raw, predictor=predictor())
            audit_id = store().add_audit(user_id, uploaded.name if from_upload and uploaded else "code_colle.sol",
                                         raw.decode("utf-8"), result)
            st.session_state.selected_audit = audit_id
            st.success("Analyse enregistrée dans l'historique local.")
            show_audit(store().get_audit(user_id, audit_id), user_id)
        except (ValueError, UnicodeError, OSError, RuntimeError) as exc:
            st.error(str(exc))


def history(user_id):
    st.header("Historique")
    audits = store().list_audits(user_id)
    if not audits:
        st.info("Aucune analyse enregistrée. Déposez d'abord un contrat.")
        return
    ids = [audit["id"] for audit in audits]
    selected = st.session_state.get("selected_audit")
    index = ids.index(selected) if selected in ids else 0
    audit_id = st.selectbox("Choisir une analyse", ids, index=index,
                            format_func=lambda value: next(
                                f"{a['filename']} — {a['created_at']} — {result_label(a['result'])}"
                                for a in audits if a["id"] == value))
    st.session_state.selected_audit = audit_id
    show_audit(store().get_audit(user_id, audit_id), user_id)


def chat(user_id):
    st.header("Questions sur une analyse")
    audits = store().list_audits(user_id)
    if not audits:
        st.info("Enregistrez une analyse pour poser des questions sur son résultat.")
        return
    ids = [a["id"] for a in audits]
    selected = st.session_state.get("selected_audit")
    index = ids.index(selected) if selected in ids else 0
    audit_id = st.selectbox("Contrat concerné", ids, index=index,
                            format_func=lambda value: next(a["filename"] for a in audits if a["id"] == value))
    st.session_state.selected_audit = audit_id
    audit = store().get_audit(user_id, audit_id)
    st.caption(f"Résultat : {result_label(audit['result'])}. Le chat explique l'analyse ; il ne relance pas la détection.")
    messages = store().list_messages(user_id, audit_id)
    for item in messages:
        with st.chat_message(item["role"]):
            st.write(item["body"])
    if not api_key():
        st.info("Ajoutez OPENAI_API_KEY pour activer le chat. Les analyses locales restent disponibles.")
    question = st.chat_input("Posez une question sur ce contrat", disabled=not api_key())
    if question:
        try:
            with st.spinner("Recherche dans les indices de l'analyse…"):
                response = answer_question(audit, question, messages)
            store().add_message(user_id, audit_id, "user", question)
            store().add_message(user_id, audit_id, "assistant", response)
            st.rerun()
        except Exception as exc:
            st.error(f"Réponse indisponible : {exc}")


def method():
    st.header("Méthode et limites")
    st.markdown((ROOT / "docs/strategie_hybride_pour_demo_2026-12-18.md").read_text(encoding="utf-8"))
    st.info("Le LLM sert uniquement à expliquer le résultat. Il ne modifie pas la classification.")


st.set_page_config(page_title="SC / AUDIT", page_icon="🛡️", layout="wide")
st.markdown("""<style>
    :root { --ink:#17324d; --blue:#245cc5; --teal:#168f9b; --paper:#f4f7fa; }
    .stApp { background: var(--paper); color: var(--ink); font-family: 'Segoe UI', 'Arial', sans-serif; }
    [data-testid="stSidebar"] { background: #e9f0f6; border-right: 1px solid #c8d8e5; }
    .block-container { max-width: 1150px; padding-top: 2rem; }
    h1, h2, h3 { color: var(--ink); letter-spacing: -0.025em; }
    .brand { display:inline-block; font: 700 0.9rem Consolas, monospace; color:var(--blue); margin-bottom:0.8rem; }
    .hero { border-left: 5px solid var(--teal); padding: 1.3rem 1.8rem; background: #fff;
            max-width: 760px; margin: 1.4rem 0 2rem; }
    .hero h1 { font-size: clamp(2rem, 4vw, 3.2rem); margin:0 0 0.4rem; }
    .hero p { font-size:1.1rem; margin:0; color:#4b6275; }
    div.stButton > button[kind="primary"] { background: var(--blue); border-color: var(--blue); }
    :focus-visible { outline: 3px solid var(--teal) !important; outline-offset: 2px; }
</style>""", unsafe_allow_html=True)

if "user" not in st.session_state:
    login()
else:
    with st.sidebar:
        st.markdown("<span class='brand'>SC / AUDIT</span>", unsafe_allow_html=True)
        st.caption(f"Compte local : {st.session_state.user['username']}")
        page = st.radio("Navigation", ["Vue d'ensemble", "Nouvelle analyse", "Historique",
                                        "Assistant", "Méthode"], key="nav")
        st.divider()
        if st.button("Se déconnecter"):
            st.session_state.clear()
            st.rerun()
    user_id = st.session_state.user["id"]
    if page == "Vue d'ensemble":
        dashboard(user_id)
    elif page == "Nouvelle analyse":
        new_audit(user_id)
    elif page == "Historique":
        history(user_id)
    elif page == "Assistant":
        chat(user_id)
    else:
        method()
