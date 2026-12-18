"""Exercise the triage boundary without loading model weights."""

import importlib.util
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("hybrid", ROOT / "scripts/97_audit_solidity_hybrid.py")
hybrid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(hybrid)


def positive(_):
    return 0.9, 1, "withdraw", "ok"


def test_hybrid_requires_named_functions():
    result = hybrid.analyze(b"pragma solidity ^0.8.0;", predictor=positive)
    assert result["triage"] == "not_evaluable"
    assert result["decision"] is None


def test_hybrid_keeps_unsupported_model_signal_uncertain():
    source = b"contract C { function withdraw() external { x = 1; } uint x; }"
    result = hybrid.analyze(source, predictor=positive)
    assert result["triage"] == "model_signal_without_static_exposure"
    assert result["decision"] is False


def test_hybrid_requests_review_when_external_interaction_is_found():
    source = (b"contract C { function withdraw() external { "
              b"(bool ok,) = msg.sender.call{value: 1}(\"\"); require(ok); } }")
    result = hybrid.analyze(source, predictor=positive)
    assert result["triage"] == "review"
    assert result["decision"] is True
    assert result["static"]["exposed_function_count"] == 1
