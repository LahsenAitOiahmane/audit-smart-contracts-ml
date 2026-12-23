"""Local SQLite accounts, audit history, and chat for the academic demo."""

import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = Path(os.getenv("AUDIT_PLATFORM_DB", ROOT / ".tools/audit_platform.sqlite"))


class AuditStore:
    def __init__(self, path: Path = DEFAULT_DB):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY,
                    username TEXT NOT NULL UNIQUE,
                    salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS audits (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    source_sha256 TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    explanation TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_audits_user_date ON audits(user_id, created_at DESC);
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY,
                    audit_id TEXT NOT NULL REFERENCES audits(id) ON DELETE CASCADE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK(role IN ('user', 'assistant')),
                    body TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS audit_jobs (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    filename TEXT NOT NULL,
                    source_text TEXT NOT NULL,
                    selected_json TEXT NOT NULL,
                    stage TEXT NOT NULL DEFAULT 'queued',
                    completed INTEGER NOT NULL DEFAULT 0,
                    total INTEGER NOT NULL,
                    audit_id TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );
                CREATE INDEX IF NOT EXISTS idx_audit_jobs_user ON audit_jobs(user_id);
            """)
            columns = {row["name"] for row in db.execute("PRAGMA table_info(users)")}
            if "language" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN language TEXT NOT NULL DEFAULT 'fr'")
            if "avatar" not in columns:
                db.execute("ALTER TABLE users ADD COLUMN avatar TEXT NOT NULL DEFAULT 'initial'")

    @contextmanager
    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def has_users(self):
        with self._connect() as db:
            return db.execute("SELECT EXISTS(SELECT 1 FROM users)").fetchone()[0] == 1

    def register_user(self, username: str, password: str):
        username = username.strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
            raise ValueError("Identifiant : 3 à 32 lettres, chiffres, _ ou -.")
        if len(password) < 12:
            raise ValueError("Le mot de passe doit contenir au moins 12 caractères.")
        salt = secrets.token_bytes(16)
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 310_000)
        with self._connect() as db:
            try:
                cursor = db.execute(
                    "INSERT INTO users(username, salt, password_hash) VALUES (?, ?, ?)",
                    (username, salt, digest),
                )
            except sqlite3.IntegrityError as exc:
                raise ValueError("Cet identifiant est déjà utilisé.") from exc
            return cursor.lastrowid

    def register_first_user(self, username: str, password: str):
        if self.has_users():
            raise ValueError("Le compte initial existe déjà.")
        return self.register_user(username, password)

    def authenticate(self, username: str, password: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE username=?", (username.strip(),)).fetchone()
        if row is None:
            return None
        digest = hashlib.pbkdf2_hmac("sha256", password.encode(), row["salt"], 310_000)
        return self.get_user(row["id"]) if hmac.compare_digest(
            digest, row["password_hash"]
        ) else None

    def get_user(self, user_id: int):
        with self._connect() as db:
            row = db.execute("SELECT id, username, language, avatar FROM users WHERE id=?", (user_id,)).fetchone()
        return dict(row) if row else None

    def update_user(self, user_id: int, username=None, avatar=None, language=None,
                    current_password=None, new_password=None):
        with self._connect() as db:
            row = db.execute("SELECT * FROM users WHERE id=?", (user_id,)).fetchone()
            if row is None:
                raise ValueError("Compte introuvable.")
            if username is not None:
                username = username.strip()
                if not re.fullmatch(r"[A-Za-z0-9_-]{3,32}", username):
                    raise ValueError("Identifiant : 3 à 32 lettres, chiffres, _ ou -.")
            if avatar is not None and avatar not in {"initial", "avatar1", "avatar2", "avatar3", "avatar4", "avatar5"}:
                raise ValueError("Avatar invalide.")
            if language is not None and language not in {"fr", "en", "ar"}:
                raise ValueError("Langue invalide.")
            if new_password:
                digest = hashlib.pbkdf2_hmac("sha256", (current_password or "").encode(), row["salt"], 310_000)
                if not hmac.compare_digest(digest, row["password_hash"]):
                    raise ValueError("Mot de passe actuel incorrect.")
                if len(new_password) < 12:
                    raise ValueError("Le nouveau mot de passe doit contenir au moins 12 caractères.")
                salt = secrets.token_bytes(16)
                password_hash = hashlib.pbkdf2_hmac("sha256", new_password.encode(), salt, 310_000)
                db.execute("UPDATE users SET salt=?, password_hash=? WHERE id=?", (salt, password_hash, user_id))
            try:
                db.execute("UPDATE users SET username=?, avatar=?, language=? WHERE id=?",
                           (username if username is not None else row["username"],
                            avatar if avatar is not None else row["avatar"],
                            language if language is not None else row["language"], user_id))
            except sqlite3.IntegrityError as exc:
                raise ValueError("Cet identifiant est déjà utilisé.") from exc
        return self.get_user(user_id)

    def delete_all_audits(self, user_id: int):
        with self._connect() as db:
            db.execute("DELETE FROM audit_jobs WHERE user_id=?", (user_id,))
            return db.execute("DELETE FROM audits WHERE user_id=?", (user_id,)).rowcount

    def create_job(self, user_id, filename, source, selected):
        job_id = uuid.uuid4().hex
        with self._connect() as db:
            db.execute("INSERT INTO audit_jobs(id,user_id,filename,source_text,selected_json,total) "
                       "VALUES (?,?,?,?,?,?)", (job_id, user_id, Path(filename).name[:120], source,
                                               json.dumps(selected), len(selected) + 1))
        return job_id

    def job_payload(self, job_id):
        with self._connect() as db:
            row = db.execute("SELECT user_id,filename,source_text,selected_json FROM audit_jobs WHERE id=?", (job_id,)).fetchone()
        return {**dict(row), "selected": json.loads(row["selected_json"])} if row else None

    def update_job(self, job_id, stage, completed, audit_id=None, error=None):
        with self._connect() as db:
            db.execute("UPDATE audit_jobs SET stage=?,completed=?,audit_id=?,error=?, "
                       "source_text=CASE WHEN ? IN ('done','failed') THEN '' ELSE source_text END WHERE id=?",
                       (stage, completed, audit_id, error, stage, job_id))

    def get_job(self, user_id, job_id):
        with self._connect() as db:
            row = db.execute("SELECT id,filename,stage,completed,total,audit_id,error,created_at "
                             "FROM audit_jobs WHERE id=? AND user_id=?", (job_id, user_id)).fetchone()
        return dict(row) if row else None

    def delete_user(self, user_id: int):
        with self._connect() as db:
            return db.execute("DELETE FROM users WHERE id=?", (user_id,)).rowcount == 1

    def add_audit(self, user_id: int, filename: str, source: str, result: dict):
        audit_id = uuid.uuid4().hex
        safe_name = Path(filename).name[:120] or "contrat.sol"
        with self._connect() as db:
            db.execute(
                "INSERT INTO audits(id, user_id, filename, source_sha256, source_text, result_json) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (audit_id, user_id, safe_name, result["source_sha256"], source,
                 json.dumps(result, ensure_ascii=False)),
            )
        return audit_id

    def list_audits(self, user_id: int):
        with self._connect() as db:
            rows = db.execute(
                "SELECT id, filename, source_sha256, result_json, created_at FROM audits "
                "WHERE user_id=? ORDER BY created_at DESC, rowid DESC", (user_id,)
            ).fetchall()
        return [{**dict(row), "result": json.loads(row["result_json"])} for row in rows]

    def get_audit(self, user_id: int, audit_id: str):
        with self._connect() as db:
            row = db.execute("SELECT * FROM audits WHERE id=? AND user_id=?", (audit_id, user_id)).fetchone()
        return {**dict(row), "result": json.loads(row["result_json"])} if row else None

    def set_explanation(self, user_id: int, audit_id: str, explanation: str):
        with self._connect() as db:
            cursor = db.execute("UPDATE audits SET explanation=? WHERE id=? AND user_id=?",
                                (explanation, audit_id, user_id))
            if cursor.rowcount != 1:
                raise ValueError("Analyse introuvable pour ce compte.")

    def add_message(self, user_id: int, audit_id: str, role: str, body: str):
        if role not in ("user", "assistant"):
            raise ValueError("Rôle de message invalide.")
        if not self.get_audit(user_id, audit_id):
            raise ValueError("Analyse introuvable pour ce compte.")
        with self._connect() as db:
            db.execute("INSERT INTO messages(audit_id, user_id, role, body) VALUES (?, ?, ?, ?)",
                       (audit_id, user_id, role, body))

    def list_messages(self, user_id: int, audit_id: str):
        if not self.get_audit(user_id, audit_id):
            return []
        with self._connect() as db:
            rows = db.execute("SELECT role, body, created_at FROM messages WHERE audit_id=? AND user_id=? "
                              "ORDER BY id", (audit_id, user_id)).fetchall()
        return [dict(row) for row in rows]

    def delete_audit(self, user_id: int, audit_id: str):
        with self._connect() as db:
            cursor = db.execute("DELETE FROM audits WHERE id=? AND user_id=?", (audit_id, user_id))
            return cursor.rowcount == 1
