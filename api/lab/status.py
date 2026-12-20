"""Live health & service probe for `lab status` and `/api/status`."""

from __future__ import annotations

import json
import platform
import time
from typing import Any

import httpx
import psutil
from redis import Redis
from rq import Worker
from sqlmodel import func, select

from lab.config import DB_PATH, free_disk_gb, settings
from lab.db import get_app_setting, init_db, session_scope
from lab.models import (
    ComputeTarget,
    CostLedger,
    Dataset,
    EvalRun,
    Job,
    Model,
    ModelVersion,
    Recipe,
)
from lab.secrets import secret_inventory


def check_redis() -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        conn = Redis.from_url(settings.redis_url, socket_connect_timeout=1.5)
        ok = bool(conn.ping())
        workers = Worker.all(connection=conn)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "status": "up" if ok else "down",
            "url": settings.redis_url,
            "latency_ms": ms,
            "rq_workers": len(workers),
            "worker_names": [w.name for w in workers],
        }
    except Exception as exc:
        return {
            "status": "down",
            "url": settings.redis_url,
            "error": str(exc),
            "rq_workers": 0,
            "worker_names": [],
        }


def check_http(url: str, timeout: float = 2.0) -> dict[str, Any]:
    t0 = time.perf_counter()
    try:
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {
            "status": "up" if resp.status_code < 500 else "down",
            "url": url,
            "http_code": resp.status_code,
            "latency_ms": ms,
        }
    except Exception as exc:
        return {"status": "down", "url": url, "error": str(exc)}


def collect_status(include_self_http: bool = True) -> dict[str, Any]:
    init_db()
    redis_info = check_redis()
    worker_status = "up" if redis_info.get("rq_workers", 0) > 0 else "down"
    mlflow_info = check_http(f"{settings.mlflow_url}/health")
    web_info = check_http(settings.web_url)
    api_info = (
        check_http(f"{settings.api_url}/api/health")
        if include_self_http
        else {"status": "up", "url": settings.api_url, "http_code": 200}
    )

    with session_scope() as session:
        counts = {
            "models": session.exec(select(func.count()).select_from(Model)).one(),
            "model_versions": session.exec(select(func.count()).select_from(ModelVersion)).one(),
            "datasets": session.exec(select(func.count()).select_from(Dataset)).one(),
            "recipes": session.exec(select(func.count()).select_from(Recipe)).one(),
            "jobs": session.exec(select(func.count()).select_from(Job)).one(),
            "eval_runs": session.exec(select(func.count()).select_from(EvalRun)).one(),
        }
        targets = [
            {
                "id": t.id,
                "name": t.name,
                "kind": t.kind,
                "enabled": t.enabled,
                "status": t.status,
                "vram_gb": t.vram_gb,
                "ram_gb": t.ram_gb,
                "capabilities": json.loads(t.capabilities_json),
            }
            for t in session.exec(select(ComputeTarget)).all()
        ]
        settled_spend = session.exec(
            select(func.coalesce(func.sum(CostLedger.actual_usd), 0.0)).where(
                CostLedger.status.in_(["reserved", "settled"])
            )
        ).one()

    budget_cap = float(get_app_setting("monthly_budget_usd", settings.default_monthly_budget_usd))
    services = {
        "database": {"status": "up" if DB_PATH.exists() else "down", "path": str(DB_PATH)},
        "redis": redis_info,
        "rq_worker": {
            "status": worker_status,
            "workers": redis_info.get("rq_workers", 0),
            "names": redis_info.get("worker_names", []),
        },
        "mlflow": mlflow_info,
        "api": api_info,
        "web": web_info,
    }
    all_up = all(s["status"] == "up" for s in services.values())

    return {
        "ok": all_up,
        "services": services,
        "hardware": {
            "system": platform.system(),
            "arch": platform.machine(),
            "processor": platform.processor() or "arm64",
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 1),
            "ram_available_gb": round(psutil.virtual_memory().available / (1024**3), 1),
            "free_disk_gb": free_disk_gb(),
            "min_free_disk_gb": float(get_app_setting("min_free_disk_gb", settings.min_free_disk_gb)),
        },
        "budget": {
            "monthly_cap_usd": budget_cap,
            "spent_usd": round(float(settled_spend), 4),
            "remaining_usd": round(max(budget_cap - float(settled_spend), 0.0), 4),
        },
        "counts": counts,
        "compute_targets": targets,
        "secrets": secret_inventory(),
    }
