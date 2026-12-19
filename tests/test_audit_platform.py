"""Local account ownership, persistence, and optional LLM request shape."""

import json
from types import SimpleNamespace

from scripts_b.audit_explainer import answer_question, explain
from scripts_b.audit_platform_store import AuditStore


def sample_result():
    return {"source_sha256": "a" * 64, "triage": "review", "named_functions": 1,
            "smartbert": {"decision": True, "highest_scoring_function": "withdraw"},
            "static": {"exposed_functions": [{"function": "withdraw"}]}}


def test_account_audit_history_and_chat_are_local_and_scoped(tmp_path):
    db = AuditStore(tmp_path / "audits.sqlite")
    assert not db.has_users()
    uid = db.register_first_user("etudiant", "motdepasse-long-123")
    assert db.has_users()
    assert db.authenticate("etudiant", "erreur") is None
    assert db.authenticate("etudiant", "motdepasse-long-123")["id"] == uid
    other_id = db.register_user("lecteur", "autre-motdepasse-123")
    aid = db.add_audit(uid, "contrat.sol", "contract C {}", sample_result())
    assert len(db.list_audits(uid)) == 1
    assert db.list_audits(other_id) == []
    assert db.get_audit(other_id, aid) is None
    db.set_explanation(uid, aid, "Résumé prudent")
    db.add_message(uid, aid, "user", "Pourquoi ?")
    db.add_message(uid, aid, "assistant", "À vérifier.")
    assert [m["role"] for m in db.list_messages(uid, aid)] == ["user", "assistant"]
    assert db.get_audit(uid, aid)["explanation"] == "Résumé prudent"
    assert not db.delete_audit(other_id, aid)
    assert db.delete_audit(uid, aid)
    assert db.list_messages(uid, aid) == []


class FakeResponses:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(output_text="Le signal nécessite une revue du code.")


def test_llm_explains_but_does_not_change_detector_decision():
    calls = FakeResponses()
    client = SimpleNamespace(responses=calls)
    audit = {"filename": "contrat.sol", "result": sample_result(),
             "source_text": "contract C { function withdraw() external { msg.sender.call(''); } }"}
    assert "revue" in explain(audit, client=client)
    assert "revue" in answer_question(audit, "Que signifie ce signal ?", client=client)
    assert len(calls.calls) == 2
    for request in calls.calls:
        assert request["store"] is False
        assert request["max_output_tokens"] == 800
        assert "Ne change pas la décision" in request["instructions"]
        payload = json.loads(request["input"])
        assert payload["audit"]["result"]["triage"] == "review"
        assert len(payload["project_documentation"]) <= 3
        assert all(item["source"].startswith("docs/") for item in payload["project_documentation"])
