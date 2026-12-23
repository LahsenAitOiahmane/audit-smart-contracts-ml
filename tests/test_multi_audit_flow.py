"""The selected models remain separate and jobs never expose another account's result."""

import hashlib
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

import api_platform
from scripts_b import audit_jobs, multi_audit
from scripts_b.audit_platform_store import AuditStore
from scripts_b.call_graph_features import feature_rows


def test_primary_rule_and_disagreement(tmp_path, monkeypatch):
    paths = {name: tmp_path / name for name in multi_audit.ALLOWED}
    for path in paths.values():
        path.write_bytes(b"model")
    monkeypatch.setattr(multi_audit, "OWN_BUNDLE", paths["own"])
    monkeypatch.setattr(multi_audit, "SMARTBERT_FILE", paths["smartbert"])
    monkeypatch.setattr(multi_audit, "TRUSTCHAIN_FILE", paths["trustchain"])
    monkeypatch.setattr(multi_audit, "feature_rows", lambda raw: [(SimpleNamespace(contract="A", name="f", start_line=2, code="function f() public {}"), [0] * 16 + [1])])
    monkeypatch.setattr(multi_audit, "own_bundle", lambda: {"features": multi_audit.FEATURE_NAMES,
                       "threshold": 0.5, "model": SimpleNamespace(predict_proba=lambda x: np.asarray([[0.2, 0.8]]))})
    monkeypatch.setattr(multi_audit, "_specialists", lambda: SimpleNamespace(
        smartbert=lambda: lambda source: (0.7, 0, "f", "ok"),
        trustchain=lambda: lambda source: (0.4, 1, "reentrancy", "ok")))
    stages = []
    result = multi_audit.analyze(b"contract A { function f() public {} }", progress=lambda *args: stages.append(args))
    assert [row[0] for row in stages] == ["own", "smartbert", "trustchain", "static", "fusion"]
    assert result["primary_model"] == "smartbert"
    assert result["disagreement"] is True
    assert result["triage"] == "no_alert"
    assert result["models"]["own"]["decision"] is True
    assert result["models"]["trustchain"]["decision"] is True
    assert result["models"]["smartbert"]["decision"] is False


def test_candidate_lines_point_to_external_call_not_function_header():
    source = ("contract Vault {\n"
              "    function withdraw() external {\n"
              "        // fake.call();\n"
              "        (bool ok,) = msg.sender.call{value: 1}(\"\");\n"
              "        require(ok);\n"
              "        payable(msg.sender).send(1);\n"
              "    }\n"
              "}\n").encode()
    lines = multi_audit.interaction_lines(feature_rows(source))
    assert [(row["line"], row["kind"]) for row in lines] == [(4, "external_call"), (6, "external_call")]


def test_job_progress_and_account_isolation(tmp_path, monkeypatch):
    db = AuditStore(tmp_path / "jobs.sqlite")
    api_platform.app.dependency_overrides[api_platform.store] = lambda: db
    monkeypatch.setattr(audit_jobs, "analyze", lambda raw, selected, progress: (
        progress("own", 0, 3), progress("static", 1, 3), progress("fusion", 2, 3),
        {"source_sha256": hashlib.sha256(raw).hexdigest(), "triage": "review", "decision": True,
         "models": {"own": {"status": "ok", "decision": True}}, "primary_model": "own"})[-1])
    monkeypatch.setattr(api_platform, "dispatch", lambda job_id, path: audit_jobs.process(job_id, path))
    try:
        with TestClient(api_platform.app) as alice, TestClient(api_platform.app) as bob:
            alice.post("/api/auth/register", json={"username": "alice", "password": "password-alice-123"})
            bob.post("/api/auth/register", json={"username": "bob", "password": "password-bob-123"})
            response = alice.post("/api/audit-jobs", json={"filename": "a.sol", "source": "contract A {}", "selected_models": ["own"]})
            assert response.status_code == 202
            job = response.json()
            assert job["stage"] == "done" and job["completed"] == job["total"] == 3
            assert "source_text" not in job
            assert bob.get(f"/api/audit-jobs/{job['id']}").status_code == 404
            assert bob.get(f"/api/audits/{job['audit_id']}").status_code == 404
            assert alice.get(f"/api/audits/{job['audit_id']}").json()["result"]["primary_model"] == "own"
            assert alice.post("/api/audit-jobs", json={"source": "contract A {}", "selected_models": ["own", "own"]}).status_code == 400
    finally:
        api_platform.app.dependency_overrides.clear()
