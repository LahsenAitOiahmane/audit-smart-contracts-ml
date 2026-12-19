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
