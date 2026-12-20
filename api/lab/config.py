"""Central configuration, path management, and runtime settings for LAB."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env", override=False)

RUNTIME_DIR = ROOT_DIR / ".runtime"
MODELS_DIR = ROOT_DIR / "models"
DATASETS_DIR = ROOT_DIR / "datasets"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
EXPORTS_DIR = ROOT_DIR / "exports"
ENGINES_DIR = ROOT_DIR / "engines"
PLUGINS_DIR = ROOT_DIR / "plugins"
LOGS_DIR = RUNTIME_DIR / "logs"
PIDS_DIR = RUNTIME_DIR / "pids"
DB_PATH = RUNTIME_DIR / "lab.db"


def ensure_dirs() -> None:
    for d in (
        RUNTIME_DIR,
        MODELS_DIR,
        DATASETS_DIR,
        CHECKPOINTS_DIR,
        EXPORTS_DIR,
        ENGINES_DIR,
        PLUGINS_DIR,
        LOGS_DIR,
        PIDS_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    host: str = os.getenv("LAB_HOST", "127.0.0.1")
    web_port: int = int(os.getenv("LAB_WEB_PORT", "3333"))
    api_port: int = int(os.getenv("LAB_API_PORT", "8333"))
    mlflow_port: int = int(os.getenv("MLFLOW_PORT", "5001"))
    redis_url: str = os.getenv("REDIS_URL", "redis://127.0.0.1:6379/0")
    min_free_disk_gb: float = float(os.getenv("LAB_MIN_FREE_DISK_GB", "20"))
    default_monthly_budget_usd: float = float(os.getenv("LAB_MONTHLY_BUDGET_USD", "25.0"))
    default_autostop_minutes: int = int(os.getenv("LAB_SKYPILOT_AUTOSTOP_MINUTES", "10"))

    @property
    def api_url(self) -> str:
        return f"http://{self.host}:{self.api_port}"

    @property
    def web_url(self) -> str:
        return f"http://localhost:{self.web_port}"

    @property
    def mlflow_url(self) -> str:
        return f"http://127.0.0.1:{self.mlflow_port}"

    @property
    def sqlite_url(self) -> str:
        return f"sqlite:///{DB_PATH}"


settings = Settings()


def free_disk_gb(path: Path = ROOT_DIR) -> float:
    usage = shutil.disk_usage(path)
    return round(usage.free / (1024**3), 2)


def assert_disk_headroom(extra_needed_gb: float = 0.0) -> float:
    avail = free_disk_gb()
    floor = settings.min_free_disk_gb + extra_needed_gb
    if avail < floor:
        raise RuntimeError(
            f"Disk headroom guard triggered: {avail:.1f} GiB free < required {floor:.1f} GiB "
            f"(floor={settings.min_free_disk_gb:.1f} GiB + job={extra_needed_gb:.1f} GiB)."
        )
    return avail
