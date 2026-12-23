"""Local FastAPI service for the Next.js audit platform."""

import base64
import binascii
import hashlib
import hmac
import importlib.util
import io
import json
import re
import secrets
import time
from functools import lru_cache
from pathlib import Path

from fastapi import Cookie, Depends, FastAPI, HTTPException, Response
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from pydantic import BaseModel, Field

from scripts_b.audit_explainer import answer_question, api_key, explain
from scripts_b.audit_platform_store import AuditStore
from scripts_b.audit_jobs import dispatch
from scripts_b.multi_audit import ALLOWED, available


ROOT = Path(__file__).resolve().parent
COOKIE = "sc_audit_session"
SESSION_AGE = 7 * 24 * 60 * 60
SPEC = importlib.util.spec_from_file_location("hybrid_source", ROOT / "scripts/97_audit_solidity_hybrid.py")
hybrid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hybrid)
app = FastAPI(title="Smart Contract Audit API", version="1.0.0")


class Credentials(BaseModel):
    username: str
    password: str
    language: str = "fr"


class ProfileInput(BaseModel):
    username: str | None = None
    avatar: str | None = None
    language: str | None = None
    current_password: str | None = None
    new_password: str | None = None


class ExplanationInput(BaseModel):
    language: str = "fr"


class AuditInput(BaseModel):
    filename: str = "code_colle.sol"
    source: str = Field(min_length=1, max_length=1_000_000)


class AuditJobInput(AuditInput):
    selected_models: list[str] = Field(default_factory=lambda: list(ALLOWED), min_length=1, max_length=3)


class PdfInput(BaseModel):
    filename: str
    data_base64: str = Field(min_length=1, max_length=2_800_000)


class QuestionInput(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@lru_cache
def store():
    return AuditStore()


@lru_cache
def predictor():
    return hybrid.specialists.smartbert()


@lru_cache
def session_secret():
    path = ROOT / ".tools/platform_session_secret"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x", encoding="ascii") as handle:
            handle.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    return path.read_text(encoding="ascii").strip().encode("ascii")


def sign_session(user_id: int):
    payload = f"{user_id}.{int(time.time())}"
    digest = hmac.new(session_secret(), payload.encode(), hashlib.sha256).hexdigest()
    return f"{payload}.{digest}"


def current_user(sc_audit_session: str | None = Cookie(default=None), db: AuditStore = Depends(store)):
    try:
        user_id, issued, digest = (sc_audit_session or "").split(".")
        payload = f"{int(user_id)}.{int(issued)}"
        expected = hmac.new(session_secret(), payload.encode(), hashlib.sha256).hexdigest()
        now = time.time()
        if not hmac.compare_digest(digest, expected) or not 0 <= now - int(issued) <= SESSION_AGE:
            raise ValueError("invalid session")
        user = db.get_user(int(user_id))
        if user:
            return user
    except (TypeError, ValueError, AttributeError):
        pass
    raise HTTPException(status_code=401, detail="Connectez-vous pour accéder à cette page.")


def set_session(response: Response, user_id: int):
    response.set_cookie(COOKIE, sign_session(user_id), max_age=SESSION_AGE,
                        httponly=True, samesite="strict", path="/", secure=False)


def detail_or_404(db: AuditStore, user_id: int, audit_id: str):
    audit = db.get_audit(user_id, audit_id)
    if audit is None:
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    audit.pop("result_json", None)
    return audit


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/auth/status")
def auth_status(db: AuditStore = Depends(store)):
    return {"has_users": db.has_users(), "assistant_available": bool(api_key())}


@app.post("/api/auth/register")
def register(body: Credentials, response: Response, db: AuditStore = Depends(store)):
    try:
        user_id = db.register_user(body.username, body.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    set_session(response, user_id)
    if body.language in {"fr", "en", "ar"}:
        db.update_user(user_id, language=body.language)
    return db.get_user(user_id)


@app.post("/api/auth/login")
def login(body: Credentials, response: Response, db: AuditStore = Depends(store)):
    user = db.authenticate(body.username, body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Identifiant ou mot de passe incorrect.")
    set_session(response, user["id"])
    return user


@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(COOKIE, path="/")
    return {"status": "ok"}


@app.get("/api/auth/me")
def me(user: dict = Depends(current_user)):
    return user


@app.patch("/api/auth/profile")
def update_profile(body: ProfileInput, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    try:
        return db.update_user(user["id"], **body.model_dump(exclude_none=True))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/auth/audits")
def clear_history(user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    return {"deleted": db.delete_all_audits(user["id"])}


@app.delete("/api/auth/account")
def delete_account(response: Response, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    db.delete_user(user["id"])
    response.delete_cookie(COOKIE, path="/")
    return {"status": "deleted"}


@app.get("/api/models")
def models(user: dict = Depends(current_user)):
    return {
        "active": ["SmartBERTv2 (préentraîné par des tiers)", "Modèle du projet mixed_source_v1",
                   "TrustChainAI (préentraîné par des tiers)", "Filtre statique d'interaction externe"],
        "scope": "Réentrance uniquement",
        "trained_in_project": ["Random Forest", "XGBoost", "SVM", "Bi-LSTM"],
        "selectable": available(),
        "note": "L'analyse multi-modèles est expérimentale. Le modèle local est le candidat mixed_source_v1 ; les scores ne sont pas calibrés entre eux.",
    }


@app.post("/api/audit-jobs", status_code=202)
def create_audit_job(body: AuditJobInput, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    selected = body.selected_models
    if len(selected) != len(set(selected)) or any(name not in ALLOWED for name in selected):
        raise HTTPException(status_code=400, detail="Sélection de modèles invalide.")
    if not body.source.strip() or len(body.source.encode("utf-8")) > 1_000_000:
        raise HTTPException(status_code=400, detail="Code Solidity vide ou trop long.")
    job_id = db.create_job(user["id"], body.filename, body.source, selected)
    try:
        dispatch(job_id, str(db.path))
    except Exception as exc:
        db.update_job(job_id, "failed", 0, error=str(exc))
        raise HTTPException(status_code=503, detail="Service d'analyse indisponible.") from exc
    return db.get_job(user["id"], job_id)


@app.get("/api/audit-jobs/{job_id}")
def get_audit_job(job_id: str, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    job = db.get_job(user["id"], job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Analyse en cours introuvable.")
    return job


@app.get("/api/examples")
def examples(user: dict = Depends(current_user)):
    folder = ROOT / "test_contracts"
    manifest = json.loads((folder / "cases.json").read_text(encoding="utf-8"))
    return [
        {"filename": item["file"], "human_label": item["human_label"],
         "summary": item["summary"], "observed_triage": item["observed_triage"],
         "source": (folder / item["file"]).read_text(encoding="utf-8")}
        for item in manifest
    ]


@app.post("/api/pdf/extract")
def extract_pdf(body: PdfInput, user: dict = Depends(current_user)):
    if not body.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Choisissez un fichier PDF.")
    try:
        raw = base64.b64decode(body.data_base64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise HTTPException(status_code=400, detail="PDF encodé invalide.") from exc
    if len(raw) > 2_000_000:
        raise HTTPException(status_code=413, detail="Le PDF dépasse la limite de 2 Mo.")
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Le fichier n'est pas un PDF valide.")
    try:
        reader = PdfReader(io.BytesIO(raw), strict=False)
        if reader.is_encrypted:
            raise HTTPException(status_code=422, detail="Le PDF est chiffré. Exportez le code en .sol.")
        if len(reader.pages) > 20:
            raise HTTPException(status_code=413, detail="Le PDF dépasse 20 pages.")
        text = "\n".join(page.extract_text(extraction_mode="layout") or "" for page in reader.pages)
    except (PdfReadError, ValueError, TypeError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Impossible de lire le texte du PDF.") from exc
    text = text.replace("\u00a0", " ").replace("\r\n", "\n")
    start = re.search(r"\bpragma\s+solidity\b|\b(?:contract|interface|library)\s+[A-Za-z_]\w*\b", text)
    if not start or "{" not in text[start.start():] or "}" not in text[start.start():]:
        raise HTTPException(status_code=422, detail="Aucun code Solidity extractible. Pour un PDF scanné, fournissez un fichier .sol.")
    source = text[start.start():text.rfind("}") + 1].strip()
    if len(source.encode("utf-8")) > 1_000_000:
        raise HTTPException(status_code=413, detail="Le code extrait dépasse 1 Mo.")
    return {"source": source, "suggested_filename": body.filename[:-4] + ".sol",
            "pages": len(reader.pages)}


@app.get("/api/audits")
def list_audits(user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    return [{key: value for key, value in audit.items() if key != "result_json"}
            for audit in db.list_audits(user["id"])]


@app.post("/api/audits", status_code=201)
def create_audit(body: AuditInput, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    if not body.source.strip():
        raise HTTPException(status_code=400, detail="Ajoutez du code Solidity.")
    raw = body.source.encode("utf-8")
    if len(raw) > 1_000_000:
        raise HTTPException(status_code=413, detail="Le code dépasse la limite de 1 Mo.")
    try:
        result = hybrid.analyze(raw, predictor=predictor())
    except (ValueError, UnicodeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except (OSError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=f"Modèle indisponible : {exc}") from exc
    audit_id = db.add_audit(user["id"], body.filename, body.source, result)
    return detail_or_404(db, user["id"], audit_id)


@app.get("/api/audits/{audit_id}")
def get_audit(audit_id: str, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    audit = detail_or_404(db, user["id"], audit_id)
    audit["messages"] = db.list_messages(user["id"], audit_id)
    return audit


@app.delete("/api/audits/{audit_id}")
def delete_audit(audit_id: str, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    if not db.delete_audit(user["id"], audit_id):
        raise HTTPException(status_code=404, detail="Analyse introuvable.")
    return {"status": "deleted"}


@app.post("/api/audits/{audit_id}/explain")
def explain_audit(audit_id: str, body: ExplanationInput | None = None, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    audit = detail_or_404(db, user["id"], audit_id)
    if not api_key():
        raise HTTPException(status_code=503, detail="Assistant indisponible. Configurez le service dans l'API.")
    try:
        text = explain(audit, language=body.language if body else "fr")
    except (RuntimeError, OSError) as exc:
        raise HTTPException(status_code=502, detail="Explication temporairement indisponible.") from exc
    db.set_explanation(user["id"], audit_id, text)
    return {"explanation": text}


@app.get("/api/audits/{audit_id}/messages")
def messages(audit_id: str, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    detail_or_404(db, user["id"], audit_id)
    return db.list_messages(user["id"], audit_id)


@app.post("/api/audits/{audit_id}/messages")
def ask(audit_id: str, body: QuestionInput, user: dict = Depends(current_user), db: AuditStore = Depends(store)):
    audit = detail_or_404(db, user["id"], audit_id)
    if not api_key():
        raise HTTPException(status_code=503, detail="Assistant indisponible. Configurez le service dans l'API.")
    if not audit["explanation"]:
        raise HTTPException(status_code=409, detail="Demandez d'abord l'explication de cet audit.")
    history = db.list_messages(user["id"], audit_id)
    try:
        answer = answer_question(audit, body.question, history)
    except (RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(status_code=502, detail="Réponse temporairement indisponible.") from exc
    db.add_message(user["id"], audit_id, "user", body.question)
    db.add_message(user["id"], audit_id, "assistant", answer)
    return {"answer": answer}
