"""RQ background worker (macOS-safe SimpleWorker) for training, pulls, evals, and exports."""

from __future__ import annotations

import os
import traceback
from datetime import datetime, timezone

from redis import Redis
from rq import Queue, SimpleWorker

from lab.config import LOGS_DIR, ensure_dirs, settings
from lab.db import init_db, session_scope
from lab.models import Job

os.environ.setdefault("OBJC_DISABLE_INITIALIZE_FORK_SAFETY", "YES")


def get_redis() -> Redis:
    return Redis.from_url(settings.redis_url)


def get_queue(name: str = "lab") -> Queue:
    return Queue(name, connection=get_redis(), default_timeout=86400)


def append_job_log(job_id: str, line: str) -> None:
    ensure_dirs()
    log_file = LOGS_DIR / f"{job_id}.log"
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(f"[{ts}] {line.rstrip()}\n")


def execute_job(job_id: str) -> dict[str, object]:
    """Unified RQ job entrypoint routing by Job.job_type across Phases 2-7."""
    init_db()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if job is None:
            raise ValueError(f"Job {job_id} not found")
        if job.status == "cancelled":
            return {"job_id": job_id, "status": "cancelled"}
        job_type = job.job_type
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        if not job.log_path:
            job.log_path = str(LOGS_DIR / f"{job_id}.log")
        session.add(job)
        session.commit()

    append_job_log(job_id, f"Starting job {job_id} (type={job_type})")
    try:
        if job_type == "pull":
            from lab.registry import run_pull_job

            result = run_pull_job(job_id)
        elif job_type == "train":
            from lab.training import run_training_job

            result = run_training_job(job_id)
        elif job_type == "eval":
            from lab.evals import run_eval_job

            result = run_eval_job(job_id)
        elif job_type in ("merge", "quantize", "export"):
            from lab.surgery import run_surgery_job

            result = run_surgery_job(job_id)
        elif job_type == "specialize":
            from lab.specializer import run_specializer_job

            result = run_specializer_job(job_id)
        elif job_type == "synthesize_dataset":
            from lab.synthesizer import run_synthesis_job

            result = run_synthesis_job(job_id)
        else:
            append_job_log(job_id, f"Completed no-op skeleton job ({job_type})")
            result = {"ok": True}

        with session_scope() as session:
            job = session.get(Job, job_id)
            if job and job.status != "cancelled":
                if isinstance(result, dict) and result.get("status") == "paused":
                    job.status = "cancelled"
                else:
                    job.status = "completed"
                    job.progress = 1.0
                job.finished_at = datetime.now(timezone.utc)
                session.add(job)
                session.commit()
        append_job_log(job_id, f"Job {job_id} completed successfully.")
        return {"job_id": job_id, "status": "completed", "result": result}
    except Exception as exc:
        tb = traceback.format_exc()
        append_job_log(job_id, f"ERROR: {exc}\n{tb}")
        with session_scope() as session:
            job = session.get(Job, job_id)
            if job:
                job.status = "failed"
                job.error_message = str(exc)
                job.finished_at = datetime.now(timezone.utc)
                session.add(job)
                session.commit()
        raise


def recover_orphaned_pull_jobs() -> int:
    """Re-enqueue any `pull` jobs left in `running`/`queued` without a live worker/queue entry after a restart."""
    from sqlmodel import select

    q = get_queue()
    queued_rq_ids = set(q.job_ids)
    recovered = 0
    with session_scope() as session:
        candidates = list(
            session.exec(
                select(Job).where(Job.job_type == "pull", Job.status.in_(["running", "queued"]))
            ).all()
        )
        orphaned_ids: list[str] = []
        for j in candidates:
            if j.status == "queued" and j.rq_job_id and j.rq_job_id in queued_rq_ids:
                continue
            alive = False
            if j.status == "running" and j.pid and j.pid > 0:
                try:
                    os.kill(j.pid, 0)
                    alive = True
                except OSError:
                    alive = False
            if not alive:
                j.status = "queued"
                j.pid = None
                session.add(j)
                orphaned_ids.append(j.id)
        session.commit()

    for jid in orphaned_ids:
        append_job_log(jid, "Worker restarted — automatically resuming pull from cached byte offset...")
        rq_job = q.enqueue("lab.worker.execute_job", jid, job_timeout=7200)
        with session_scope() as session:
            j = session.get(Job, jid)
            if j:
                j.rq_job_id = rq_job.id
                session.add(j)
                session.commit()
        recovered += 1
    return recovered


def run_worker() -> None:
    init_db()
    recover_orphaned_pull_jobs()
    conn = get_redis()
    worker = SimpleWorker(["lab"], connection=conn)
    worker.work(with_scheduler=False)


if __name__ == "__main__":
    run_worker()
