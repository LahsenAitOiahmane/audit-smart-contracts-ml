"""Durable audit stages. Local worker by default; Celery/Redis for Linux deployments."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts_b.audit_platform_store import AuditStore
from scripts_b.multi_audit import analyze


_local_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sc-audit")


def process(job_id: str, database_path: str):
    db = AuditStore(Path(database_path))
    payload = db.job_payload(job_id)
    if not payload:
        return
    try:
        def progress(stage, completed, total):
            db.update_job(job_id, stage, completed)

        result = analyze(payload["source_text"].encode("utf-8"), payload["selected"], progress)
        db.update_job(job_id, "saving", len(payload["selected"]) + 1)
        audit_id = db.add_audit(payload["user_id"], payload["filename"], payload["source_text"], result)
        db.update_job(job_id, "done", len(payload["selected"]) + 2, audit_id=audit_id)
    except Exception as exc:
        db.update_job(job_id, "failed", 0, error=f"Analyse impossible : {str(exc)[:180]}")


def dispatch(job_id: str, database_path: str):
    if os.getenv("AUDIT_TASK_BACKEND", "local") == "celery":
        if celery_app is None:
            raise RuntimeError("Installez les dépendances Celery et configurez Redis.")
        celery_app.send_task("sc_audit.process", args=[job_id, database_path])
    else:
        _local_worker.submit(process, job_id, database_path)


try:
    from celery import Celery
except ImportError:
    celery_app = None
else:
    broker = os.getenv("AUDIT_CELERY_BROKER", "redis://localhost:6379/0")
    celery_app = Celery("sc_audit", broker=broker)

    @celery_app.task(name="sc_audit.process")
    def celery_process(job_id, database_path):
        process(job_id, database_path)
