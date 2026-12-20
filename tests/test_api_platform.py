"""End-to-end API checks with deterministic inference and a temporary database."""

import hashlib

from fastapi.testclient import TestClient

import api_platform
from scripts_b.audit_platform_store import AuditStore


def test_api_auth_audit_ownership_and_model_provenance(tmp_path, monkeypatch):
    database = AuditStore(tmp_path / "audit.sqlite")
    api_platform.app.dependency_overrides[api_platform.store] = lambda: database
    monkeypatch.setattr(api_platform, "predictor", lambda: object())
    monkeypatch.setattr(api_platform, "api_key", lambda: None)

    def fake_analyze(raw, predictor):
        return {
            "source_sha256": hashlib.sha256(raw).hexdigest(),
            "triage": "review", "named_functions": 1,
            "smartbert": {"decision": True, "score_reentrancy": 0.9},
            "static": {"external_interaction_found": True, "exposed_functions": []},
        }

    monkeypatch.setattr(api_platform.hybrid, "analyze", fake_analyze)
    try:
        with TestClient(api_platform.app) as alice, TestClient(api_platform.app) as bob:
            assert alice.get("/api/health").json() == {"status": "ok"}
            status = alice.get("/api/auth/status").json()
            assert "assistant_available" in status
            assert "llm_provider" not in status and "llm_model" not in status
            assert alice.get("/api/audits").status_code == 401
            assert alice.post("/api/auth/register", json={"username": "alice", "password": "password-alice-123"}).status_code == 200
            assert bob.post("/api/auth/register", json={"username": "bob", "password": "password-bob-123"}).status_code == 200
            assert alice.get("/api/auth/me").json()["username"] == "alice"
            created = alice.post("/api/audits", json={"filename": "vulnerable.sol", "source": "contract A {}"})
            assert created.status_code == 201
            audit_id = created.json()["id"]
            assert created.json()["result"]["triage"] == "review"
            assert len(alice.get("/api/audits").json()) == 1
            assert bob.get("/api/audits").json() == []
            assert bob.get(f"/api/audits/{audit_id}").status_code == 404
            assert bob.delete(f"/api/audits/{audit_id}").status_code == 404
            assert alice.post(f"/api/audits/{audit_id}/explain").status_code == 503
            assert alice.post(f"/api/audits/{audit_id}/messages", json={"question": "Pourquoi ?"}).status_code == 503
            info = alice.get("/api/models").json()
            assert "SmartBERTv2" in info["active"][0]
            assert "XGBoost" in info["trained_in_project"]
            examples = alice.get("/api/examples").json()
            assert len(examples) == 6
            assert examples[0]["source"].startswith("// SPDX-License-Identifier")
            assert examples[3]["human_label"] == "Négatif"
            assert alice.delete(f"/api/audits/{audit_id}").status_code == 200
            assert alice.get(f"/api/audits/{audit_id}").status_code == 404
            alice.post("/api/auth/logout")
            assert alice.get("/api/auth/me").status_code == 401
    finally:
        api_platform.app.dependency_overrides.clear()


def test_profile_language_history_and_account_deletion(tmp_path):
    database = AuditStore(tmp_path / "profile.sqlite")
    api_platform.app.dependency_overrides[api_platform.store] = lambda: database
    try:
        with TestClient(api_platform.app) as client:
            created = client.post("/api/auth/register", json={"username": "student", "password": "initial-password-123", "language": "ar"})
            assert created.json()["language"] == "ar"
            assert created.json()["avatar"] == "initial"
            bad = client.patch("/api/auth/profile", json={"avatar": "../mine.png"})
            assert bad.status_code == 400
            bad = client.patch("/api/auth/profile", json={"new_password": "replacement-password-123", "current_password": "wrong"})
            assert bad.status_code == 400
            changed = client.patch("/api/auth/profile", json={"username": "updated", "avatar": "avatar3", "language": "en",
                                                          "new_password": "replacement-password-123", "current_password": "initial-password-123"})
            assert changed.status_code == 200
            assert changed.json()["avatar"] == "avatar3"
            assert changed.json()["language"] == "en"
            assert database.authenticate("updated", "initial-password-123") is None
            assert database.authenticate("updated", "replacement-password-123")
            audit_id = database.add_audit(changed.json()["id"], "demo.sol", "contract C {}", {
                "source_sha256": "x", "triage": "review"})
            database.add_message(changed.json()["id"], audit_id, "user", "Hello")
            assert client.delete("/api/auth/audits").json() == {"deleted": 1}
            assert database.list_messages(changed.json()["id"], audit_id) == []
            assert client.delete("/api/auth/account").status_code == 200
            assert client.get("/api/auth/me").status_code == 401
    finally:
        api_platform.app.dependency_overrides.clear()


def test_chat_requires_current_audit_and_cannot_see_another_audits_messages(tmp_path, monkeypatch):
    database = AuditStore(tmp_path / "private.sqlite")
    api_platform.app.dependency_overrides[api_platform.store] = lambda: database
    monkeypatch.setattr(api_platform, "api_key", lambda: "configured")
    seen = []
    monkeypatch.setattr(api_platform, "answer_question", lambda audit, question, history: seen.append((audit, history)) or "Current audit only")
    try:
        with TestClient(api_platform.app) as alice, TestClient(api_platform.app) as bob:
            alice.post("/api/auth/register", json={"username": "alice", "password": "alice-password-123"})
            bob.post("/api/auth/register", json={"username": "bob", "password": "bob-password-123"})
            alice_id = alice.get("/api/auth/me").json()["id"]
            bob_id = bob.get("/api/auth/me").json()["id"]
            result = {"source_sha256": "x", "triage": "review"}
            active = database.add_audit(alice_id, "active.sol", "contract Active {}", result)
            other = database.add_audit(alice_id, "other.sol", "contract Other {}", result)
            foreign = database.add_audit(bob_id, "foreign.sol", "contract Foreign {}", result)
            database.add_message(alice_id, other, "user", "private other audit")
            database.add_message(bob_id, foreign, "user", "private foreign audit")
            assert alice.post(f"/api/audits/{active}/messages", json={"question": "Explain score"}).status_code == 409
            database.set_explanation(alice_id, active, "Brief")
            assert alice.post(f"/api/audits/{foreign}/messages", json={"question": "Explain score"}).status_code == 404
            assert alice.post(f"/api/audits/{active}/messages", json={"question": "Explain score"}).status_code == 200
            assert seen[0][0]["filename"] == "active.sol"
            assert seen[0][1] == []
            assert "private other audit" not in str(alice.get(f"/api/audits/{active}").json())
    finally:
        api_platform.app.dependency_overrides.clear()
