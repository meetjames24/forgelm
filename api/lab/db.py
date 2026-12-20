"""SQLite database initialization, WAL tuning, and default seed records."""

from __future__ import annotations

import json
import platform
from contextlib import contextmanager
from typing import Iterator

import psutil
from sqlalchemy import event
from sqlmodel import Session, SQLModel, create_engine, select

from lab.config import ensure_dirs, settings
from lab.models import AppSetting, ComputeTarget, utcnow
from lab.secrets import get_secret

ensure_dirs()

engine = create_engine(
    settings.sqlite_url,
    connect_args={"check_same_thread": False, "timeout": 30},
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_conn, _conn_record) -> None:
    cursor = dbapi_conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    cursor.execute("PRAGMA synchronous=NORMAL;")
    cursor.execute("PRAGMA foreign_keys=ON;")
    cursor.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    with Session(engine) as session:
        yield session


def get_session() -> Iterator[Session]:
    with Session(engine) as session:
        yield session


def init_db() -> None:
    ensure_dirs()
    SQLModel.metadata.create_all(engine)
    seed_defaults()


def seed_defaults() -> None:
    is_apple_silicon = platform.system() == "Darwin" and platform.machine() == "arm64"
    ram_gb = round(psutil.virtual_memory().total / (1024**3), 1)
    safe_mlx_gb = round(min(ram_gb * 0.6, ram_gb - 6.0), 1) if is_apple_silicon else 0.0
    cloud_configured = any(
        bool(get_secret(k)) for k in ("RUNPOD_API_KEY", "LAMBDA_API_KEY", "VAST_API_KEY")
    )

    targets = [
        ComputeTarget(
            id="local-mlx",
            name="Apple Silicon MLX / MPS (M1 16 GB)",
            kind="mlx",
            enabled=is_apple_silicon,
            status="ready" if is_apple_silicon else "unavailable",
            vram_gb=max(safe_mlx_gb, 0.0),
            ram_gb=ram_gb,
            capabilities_json=json.dumps(
                ["pretrain", "cpt", "sft", "lora", "qlora", "dpo", "eval", "quantize", "serve"]
            ),
            config_json=json.dumps(
                {"wired_limit_gb": round(ram_gb * 0.75, 1), "safe_training_gb": safe_mlx_gb}
            ),
        ),
        ComputeTarget(
            id="local-cpu",
            name="Local CPU (Eval, Conversion & Tooling Only)",
            kind="cpu",
            enabled=True,
            status="ready",
            vram_gb=0.0,
            ram_gb=ram_gb,
            capabilities_json=json.dumps(["eval", "tokenize", "contaminate_check", "gguf_convert"]),
            config_json=json.dumps({"training_allowed": False}),
        ),
        ComputeTarget(
            id="cloud-skypilot",
            name="Cloud GPUs via SkyPilot (RunPod / Lambda / Vast)",
            kind="skypilot",
            enabled=True,
            status="ready" if cloud_configured else "needs_credentials",
            vram_gb=80.0,
            ram_gb=128.0,
            capabilities_json=json.dumps(
                [
                    "pretrain",
                    "cpt",
                    "sft",
                    "lora",
                    "qlora",
                    "dpo",
                    "orpo",
                    "kto",
                    "simpo",
                    "grpo",
                    "distill",
                    "eval",
                    "awq",
                    "vllm",
                ]
            ),
            config_json=json.dumps(
                {
                    "autostop_minutes": settings.default_autostop_minutes,
                    "spot_recovery": True,
                }
            ),
        ),
    ]

    default_settings = {
        "monthly_budget_usd": settings.default_monthly_budget_usd,
        "skypilot_autostop_minutes": settings.default_autostop_minutes,
        "min_free_disk_gb": settings.min_free_disk_gb,
        "contamination_threshold": 0.05,
        "nightly_sync_enabled": True,
        "agpl_plugins_enabled": False,
        "auto_quick_eval_after_train": True,
    }

    with session_scope() as session:
        for t in targets:
            existing = session.get(ComputeTarget, t.id)
            if existing is None:
                session.add(t)
            else:
                existing.status = t.status
                existing.vram_gb = t.vram_gb
                existing.ram_gb = t.ram_gb
                existing.updated_at = utcnow()
                session.add(existing)

        for k, v in default_settings.items():
            if session.get(AppSetting, k) is None:
                session.add(AppSetting(key=k, value_json=json.dumps(v)))
        session.commit()


def get_app_setting(key: str, default=None):
    with session_scope() as session:
        row = session.get(AppSetting, key)
        if row is None:
            return default
        return json.loads(row.value_json)


def set_app_setting(key: str, value) -> None:
    with session_scope() as session:
        row = session.get(AppSetting, key)
        if row is None:
            row = AppSetting(key=key, value_json=json.dumps(value))
        else:
            row.value_json = json.dumps(value)
            row.updated_at = utcnow()
        session.add(row)
        session.commit()
