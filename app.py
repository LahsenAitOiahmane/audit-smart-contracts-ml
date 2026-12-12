"""
app.py — Démo Streamlit : audit d'un smart contract à partir de ses opcodes.

Lancement :
  .venv\\Scripts\\streamlit.exe run app.py

La démo charge les modèles Bi-LSTM entraînés dans `models/`. Si un modèle est
absent, elle affiche les instructions pour l'entraîner.

Avertissement : ce prototype illustre la chaîne ML + analyse statique. Ce n'est
pas un audit de sécurité certifié ; les labels d'entraînement viennent de Slither.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts_b"))

from model import BiLSTMClassifier, encode_tokens  # noqa: E402

MODELS = ROOT / "models"
torch.set_num_threads(8)

st.set_page_config(
    page_title="Audit intelligent de smart contracts",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_checkpoint(path: str):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = BiLSTMClassifier(
        vocab_size=len(ckpt["vocab"]),
        emb_dim=cfg["emb_dim"],
        hidden_size=cfg["hidden_size"],
        num_layers=cfg["num_layers"],
        num_classes=cfg["num_classes"],
        dropout=cfg["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return ckpt, model


def predict_single(ckpt, model, tokens):
    ids = encode_tokens(tokens, ckpt["vocab"], ckpt["config"]["max_len"])
    x = torch.tensor([ids], dtype=torch.long)
    lengths = torch.tensor([len(ids)], dtype=torch.long)
    with torch.no_grad():
        logits = model(x, lengths)
        probs = torch.sigmoid(logits).numpy()[0]
    if ckpt["config"]["num_classes"] == 1:
        return {"reentrance": float(probs)}
    names = ckpt["config"]["names"]
    return {name: float(p) for name, p in zip(names, probs)}


st.title("🛡️ Audit intelligent de smart contracts")
st.caption(
    "Prototype académique — Bi-LSTM sur opcodes + features statiques Slither. "
    "Ne remplace pas un audit de sécurité professionnel."
)

reentrance_path = MODELS / "bilstm_reentrance.pt"
multilabel_path = MODELS / "bilstm_multilabel.pt"
hybrid_path = MODELS / "hybrid_fusion.joblib"

col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("1. Entrer les opcodes du contrat")
    uploaded = st.file_uploader("Fichier texte d'opcodes (.txt)", type=["txt", "asm", "evm"])
    default_text = ""
    if uploaded is not None:
        default_text = uploaded.read().decode("utf-8", errors="ignore")
    text = st.text_area(
        "Ou collez directement la séquence d'opcodes (séparés par des espaces ou des retours ligne)",
        value=default_text,
        height=220,
        placeholder="PUSH1 0x80 PUSH1 0x40 MSTORE CALLVALUE DUP1 ISZERO ...",
    )

with col_right:
    st.subheader("2. Contexte statique (optionnel)")
    st.caption("Utilisé uniquement pour la fusion hybride si le modèle est disponible.")
    n_detecteurs = st.number_input("Détecteurs Slither", min_value=0, value=0, step=1)
    n_reentrance = st.number_input("Détecteurs réentrance", min_value=0, value=0, step=1)
    n_arithm = st.number_input("Détecteurs arithmétiques", min_value=0, value=0, step=1)
    n_unchecked = st.number_input("Détecteurs unchecked", min_value=0, value=0, step=1)
    n_access = st.number_input("Détecteurs contrôle d'accès", min_value=0, value=0, step=1)
    severite = st.slider("Sévérité maximale", 0, 3, 0)

run = st.button("🔍 Analyser le contrat", type="primary", use_container_width=True)

if not (reentrance_path.exists() or multilabel_path.exists()):
    st.error(
        "Aucun modèle trouvé dans `models/`. Entraînez d'abord :\n\n"
        "```powershell\n"
        ".venv\\Scripts\\python.exe scripts_b\\train_bilstm.py --task reentrance --epochs 3 "
        "--max-len 256 --hidden 96 --layers 1 --threads 4\n"
        ".venv\\Scripts\\python.exe scripts_b\\train_bilstm.py --task multilabel --epochs 3 "
        "--max-len 256 --hidden 96 --layers 1 --threads 4 --init-from models\\bilstm_reentrance.pt\n"
        "```"
    )

if run:
    tokens = text.split()
    if len(tokens) < 3:
        st.warning("La séquence est vide ou trop courte (moins de 3 opcodes).")
    else:
        results = {}
        infos = []
        if reentrance_path.exists():
            ckpt, model = load_checkpoint(str(reentrance_path))
            results["reentrance"] = predict_single(ckpt, model, tokens)["reentrance"]
            infos.append(("Bi-LSTM réentrance", ckpt["thresholds"]["reentrance"]))
        if multilabel_path.exists():
            ckpt, model = load_checkpoint(str(multilabel_path))
            for name, p in predict_single(ckpt, model, tokens).items():
                results[name] = p
            infos.append(("Bi-LSTM multi-label", ckpt["thresholds"].get("reentrance", 0.5)))

        st.subheader("3. Rapport d'audit")
        if "reentrance" in results:
            p = results["reentrance"]
            th = dict(infos).get("Bi-LSTM réentrance", 0.5)
            c1, c2, c3 = st.columns(3)
            c1.metric("Probabilité de réentrance", f"{p:.1%}")
            c2.metric("Seuil de décision", f"{th:.2f}")
            c3.metric("Verdict", "Vulnérable" if p >= th else "Pas de signal fort")
            st.progress(min(max(p, 0.0), 1.0))

        if len(results) > 1:
            plot = pd.DataFrame(
                {"Probabilité": [results.get(c, 0.0) for c in ["vulnerable", "reentrance", "arithm", "unchecked", "access_control"]]},
                index=["vulnerable", "reentrance", "arithm", "unchecked", "access_control"],
            )
            st.bar_chart(plot, height=260)

        # Fusion hybride si le modèle et les features statiques sont disponibles
        if hybrid_path.exists() and "reentrance" in results:
            try:
                import joblib

                bundle = joblib.load(hybrid_path)
                valeurs = {
                    "n_detecteurs_total": n_detecteurs,
                    "n_reentrance": n_reentrance,
                    "n_arithm": n_arithm,
                    "n_unchecked": n_unchecked,
                    "n_access_control": n_access,
                    "severite_max": severite,
                }
                # Par défaut, on utilise la variante sans les features qui
                # contiennent directement le label (sinon la sortie est tautologique).
                cols = bundle.get("static_cols_hors_reentrance") or bundle["static_cols"]
                scaler = bundle.get("static_scaler_hors_reentrance", bundle["static_scaler"])
                hybrid_model = bundle.get("model_hors_reentrance", bundle["model"])
                static_row = np.array([[valeurs[c] for c in cols]], dtype=np.float32)
                static_z = scaler.transform(static_row)
                x_hy = np.hstack([[results["reentrance"]], static_z[0]])
                p_hy = float(hybrid_model.predict_proba(x_hy.reshape(1, -1))[0, 1])
                st.metric("Probabilité hybride (Bi-LSTM + statique)", f"{p_hy:.1%}")
                st.caption(
                    "Variante sans `n_reentrance` ni `n_detecteurs_total` : ces colonnes "
                    "déterminent mécaniquement le label. Les features restantes viennent tout de "
                    "même de Slither, comme les labels — l'apport reste structurellement favorisé."
                )
            except Exception as exc:  # pragma: no cover - dépend de l'artefact
                st.info(f"Fusion hybride indisponible : {exc}")

        st.markdown(
            """
**Lecture du résultat**

- `vulnerable` : au moins une des quatre classes cibles.
- `reentrance` : réentrance au sens des détecteurs Slither.
- Les probabilités sont des scores du modèle, pas une preuve de vulnérabilité.
- Un contrat peut être signalé à tort (faux positif) ou manqué (faux négatif).
- Les labels d'entraînement sont générés par Slither : circularité assumée.
"""
        )

st.sidebar.header("État des modèles")
for label, path in [
    ("Bi-LSTM réentrance", reentrance_path),
    ("Bi-LSTM multi-label", multilabel_path),
    ("Fusion hybride", hybrid_path),
]:
    st.sidebar.write(f"{'✅' if path.exists() else '❌'} {label}")

st.sidebar.header("Repères")
st.sidebar.markdown(
    """
- Baselines test v2 : XGBoost **0,906** (réentrance), **0,937** (vulnérable).
- Splits : 8 047 / 1 150 / 2 300, seed 42, zéro chevauchement.
- Les opcodes sont échantillonnés à 256 tokens pour le modèle (contrainte CPU).
"""
)
