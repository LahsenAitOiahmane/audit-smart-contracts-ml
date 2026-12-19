"""Small text PDF exercises the authenticated extraction preview route."""

import base64

from fastapi.testclient import TestClient

import api_platform
from scripts_b.audit_platform_store import AuditStore


def text_pdf(line: str) -> bytes:
    content = f"BT /F1 12 Tf 50 750 Td ({line}) Tj ET".encode("ascii")
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Length " + str(len(content)).encode() + b" >>\nstream\n" + content + b"\nendstream",
    ]
    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, 1):
        offsets.append(len(output))
        output += f"{number} 0 obj\n".encode() + obj + b"\nendobj\n"
    start_xref = len(output)
    output += f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode()
    for offset in offsets[1:]:
        output += f"{offset:010d} 00000 n \n".encode()
    output += f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{start_xref}\n%%EOF\n".encode()
    return bytes(output)


def test_pdf_extraction_requires_login_and_returns_editable_solidity(tmp_path):
    database = AuditStore(tmp_path / "audit.sqlite")
    api_platform.app.dependency_overrides[api_platform.store] = lambda: database
    try:
        with TestClient(api_platform.app) as client:
            pdf = base64.b64encode(text_pdf("pragma solidity ^0.8.20; contract Vault { }"))
            payload = {"filename": "vault.pdf", "data_base64": pdf.decode("ascii")}
            assert client.post("/api/pdf/extract", json=payload).status_code == 401
            client.post("/api/auth/register", json={"username": "pdf_test", "password": "long-test-password-123"})
            response = client.post("/api/pdf/extract", json=payload)
            assert response.status_code == 200, response.text
            assert response.json()["suggested_filename"] == "vault.sol"
            assert "contract Vault" in response.json()["source"]
            assert response.json()["pages"] == 1
            empty = base64.b64encode(text_pdf("Hello world")).decode("ascii")
            assert client.post("/api/pdf/extract", json={"filename": "empty.pdf", "data_base64": empty}).status_code == 422
            assert client.post("/api/pdf/extract", json={"filename": "wrong.pdf", "data_base64": "bm90IGEgcGRm"}).status_code == 400
    finally:
        api_platform.app.dependency_overrides.clear()
