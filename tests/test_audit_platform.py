"""Local account ownership, persistence, and optional LLM request shape."""

import json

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


class FakeNvidia:
    def __init__(self):
        self.calls = []

    def send(self, payload, key):
        self.calls.append(payload)
        return "Le signal nécessite une revue du code."


def test_llm_explains_but_does_not_change_detector_decision():
    calls = FakeNvidia()
    audit = {"filename": "contrat.sol", "result": sample_result(),
             "source_text": "contract C { function withdraw() external { msg.sender.call(''); } }"}
    assert "revue" in explain(audit, send=calls.send)
    assert "revue" in answer_question(audit, "Que signifie ce signal ?", send=calls.send)
    assert len(calls.calls) == 2
    explanation_task = json.loads(calls.calls[0]["messages"][1]["content"])["task"]
    assert all(heading in explanation_task for heading in (
        "## Résultat observé", "## Indices dans le code",
        "## Limites et incertitudes", "## Vérifications conseillées",
    ))
    for request in calls.calls:
        assert request["model"] == "nvidia/nemotron-3.5-lightning-30b-a3b"
        assert request["max_tokens"] == 800
        assert "Do not change the detector decision" in request["messages"][0]["content"]
        payload = json.loads(request["messages"][1]["content"])
        assert payload["audit"]["result"]["triage"] == "review"
        assert len(payload["project_documentation"]) <= 3
        assert all(item["source"].startswith("docs/") for item in payload["project_documentation"])
    assert calls.calls[1]["messages"][-1] == {
        "role": "user", "content": "Que signifie ce signal ?"}
    assert "Do not repeat the audit brief" in calls.calls[1]["messages"][0]["content"]


def test_simple_greeting_requests_short_contextual_reply():
    calls = FakeNvidia()
    audit = {"filename": "simple.sol", "result": sample_result(), "source_text": "contract C {}"}
    answer_question(audit, "hi", send=calls.send)
    assert calls.calls[0]["messages"][-1] == {"role": "user", "content": "hi"}
    assert "two short sentences" in calls.calls[0]["messages"][0]["content"]
    assert json.loads(calls.calls[0]["messages"][1]["content"])["project_documentation"] == []
    assert calls.calls[0]["max_tokens"] == 160


def test_chat_history_is_sent_as_conversation():
    calls = FakeNvidia()
    audit = {"filename": "simple.sol", "result": sample_result(), "source_text": "contract C {}"}
    history = [{"role": "user", "body": "Que signifie le score ?"},
               {"role": "assistant", "body": "C'est un score de classe."}]
    answer_question(audit, "Et la fonction withdraw ?", history=history, send=calls.send)
    assert calls.calls[0]["messages"][-3:] == [
        {"role": "user", "content": "Que signifie le score ?"},
        {"role": "assistant", "content": "C'est un score de classe."},
        {"role": "user", "content": "Et la fonction withdraw ?"},
    ]


def test_last_question_controls_answer_language_even_with_other_language_history():
    calls = FakeNvidia()
    audit = {"filename": "simple.sol", "result": sample_result(), "source_text": "contract C {}"}
    history = [{"role": "assistant", "body": "Voici le résultat en français."}]
    for question, expected in [("What does the score mean?", "English"),
                               ("ما معنى النتيجة؟", "Arabic"),
                               ("Pourquoi ce résultat ?", "French")]:
        answer_question(audit, question, history=history, send=calls.send)
        assert f"Respond in {expected}" in calls.calls[-1]["messages"][0]["content"]
    explain(audit, send=calls.send, language="ar")
    assert "Respond in Arabic" in calls.calls[-1]["messages"][0]["content"]
    count = len(calls.calls)
    greeting = answer_question(audit, "مرحبا", send=calls.send)
    assert "مرحبًا" in greeting and "simple.sol" in greeting
    assert len(calls.calls) == count
