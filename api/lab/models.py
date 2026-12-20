"""SQLModel database schema for LAB (Phases 1-8)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
import uuid

from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


class Model(SQLModel, table=True):
    __tablename__ = "models"

    id: str = Field(primary_key=True)  # e.g. "HuggingFaceTB/SmolLM2-135M"
    family: str = Field(default="unknown", index=True)
    params_b: float = Field(default=0.0, index=True)
    params_exact: int = Field(default=0)
    architecture: str = Field(default="unknown", index=True)
    context_length: int = Field(default=2048)
    license: str = Field(default="unknown", index=True)
    commercial_ok: bool = Field(default=False, index=True)
    gated: bool = Field(default=False, index=True)
    gated_license_url: Optional[str] = Field(default=None)
    downloads: int = Field(default=0, index=True)
    likes: int = Field(default=0)
    hf_updated_at: Optional[str] = Field(default=None)
    base_model: Optional[str] = Field(default=None)
    tags_json: str = Field(default="[]")
    supported_engines_json: str = Field(default="[]")
    memory_estimates_json: str = Field(default="{}")
    fits_targets_json: str = Field(default="{}")
    fits_mac: bool = Field(default=False, index=True)
    is_starter: bool = Field(default=False, index=True)
    starter_tier: Optional[str] = Field(default=None)
    pulled_status: str = Field(default="not_pulled", index=True)
    pull_progress: float = Field(default=0.0)
    local_path: Optional[str] = Field(default=None)
    pull_error: Optional[str] = Field(default=None)
    synced_at: datetime = Field(default_factory=utcnow)


class ModelVersion(SQLModel, table=True):
    __tablename__ = "model_versions"

    id: str = Field(default_factory=lambda: new_id("mv"), primary_key=True)
    model_id: Optional[str] = Field(default=None, foreign_key="models.id", index=True)
    name: str = Field(index=True)
    version_tag: str = Field(default="v1")
    parent_id: Optional[str] = Field(default=None, foreign_key="model_versions.id", index=True)
    secondary_parent_ids_json: str = Field(default="[]")
    stage: str = Field(default="base", index=True)  # base, pretrain, cpt, sft, dpo, grpo, distill, merge, quant
    quant_format: Optional[str] = Field(default="bf16")
    engine: str = Field(default="hf")
    local_path: Optional[str] = Field(default=None)
    size_bytes: int = Field(default=0)
    params_b: float = Field(default=0.0)
    architecture: str = Field(default="unknown")
    mlflow_run_id: Optional[str] = Field(default=None)
    elo_rating: float = Field(default=1200.0)
    arena_wins: int = Field(default=0)
    arena_losses: int = Field(default=0)
    arena_ties: int = Field(default=0)
    exports_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utcnow)


class Dataset(SQLModel, table=True):
    __tablename__ = "datasets"

    id: str = Field(default_factory=lambda: new_id("ds"), primary_key=True)
    name: str = Field(index=True)
    source_type: str = Field(default="local")  # hf | local
    source_ref: str = Field(default="")
    format: str = Field(default="alpaca", index=True)  # raw_text, alpaca, sharegpt, chatml, preference, grpo
    train_path: Optional[str] = Field(default=None)
    val_path: Optional[str] = Field(default=None)
    row_count: int = Field(default=0)
    train_rows: int = Field(default=0)
    val_rows: int = Field(default=0)
    token_stats_json: str = Field(default="{}")
    duplicate_count: int = Field(default=0)
    malformed_count: int = Field(default=0)
    pii_flagged_count: int = Field(default=0)
    pii_summary_json: str = Field(default="{}")
    contamination_max_overlap: float = Field(default=0.0)
    contamination_blocked: bool = Field(default=False)
    contamination_override: bool = Field(default=False)
    contamination_report_json: str = Field(default="{}")
    validation_report_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utcnow)


class Recipe(SQLModel, table=True):
    __tablename__ = "recipes"

    id: str = Field(default_factory=lambda: new_id("rcp"), primary_key=True)
    name: str = Field(index=True)
    version: int = Field(default=1)
    recipe_type: str = Field(default="sft", index=True)  # pretrain, cpt, sft, preference, grpo, distill, merge
    sub_method: str = Field(default="lora")  # full, lora, qlora, dpo, orpo, kto, simpo, grpo, linear, slerp, ties, dare
    model_id: Optional[str] = Field(default=None, index=True)
    parent_version_id: Optional[str] = Field(default=None)
    dataset_id: Optional[str] = Field(default=None)
    auto_engine: str = Field(default="mlx-tune")
    engine_override: Optional[str] = Field(default=None)
    compute_target: str = Field(default="local-mlx")
    yaml_content: str = Field(default="")
    config_json: str = Field(default="{}")
    created_at: datetime = Field(default_factory=utcnow)
    updated_at: datetime = Field(default_factory=utcnow)


class Job(SQLModel, table=True):
    __tablename__ = "jobs"

    id: str = Field(default_factory=lambda: new_id("job"), primary_key=True)
    name: str = Field(index=True)
    job_type: str = Field(default="train", index=True)  # train, pull, eval, quantize, merge, export, cloud_smoke
    recipe_id: Optional[str] = Field(default=None, foreign_key="recipes.id")
    model_id: Optional[str] = Field(default=None)
    parent_version_id: Optional[str] = Field(default=None)
    output_version_id: Optional[str] = Field(default=None)
    dataset_id: Optional[str] = Field(default=None)
    engine: str = Field(default="mlx-tune")
    compute_target: str = Field(default="local-mlx")
    status: str = Field(default="queued", index=True)  # queued, awaiting_confirm, running, completed, failed, cancelled
    rq_job_id: Optional[str] = Field(default=None)
    pid: Optional[int] = Field(default=None)
    progress: float = Field(default=0.0)
    current_step: int = Field(default=0)
    total_steps: int = Field(default=0)
    metrics_history_json: str = Field(default="[]")
    latest_metrics_json: str = Field(default="{}")
    checkpoint_dir: Optional[str] = Field(default=None)
    latest_checkpoint: Optional[str] = Field(default=None)
    log_path: Optional[str] = Field(default=None)
    mlflow_run_id: Optional[str] = Field(default=None)
    estimated_hours: float = Field(default=0.0)
    estimated_cost_usd: float = Field(default=0.0)
    gpu_type: Optional[str] = Field(default=None)
    confirm_token: Optional[str] = Field(default=None)
    confirmed_at: Optional[datetime] = Field(default=None)
    error_message: Optional[str] = Field(default=None)
    started_at: Optional[datetime] = Field(default=None)
    finished_at: Optional[datetime] = Field(default=None)
    created_at: datetime = Field(default_factory=utcnow)


class EvalRun(SQLModel, table=True):
    __tablename__ = "eval_runs"

    id: str = Field(default_factory=lambda: new_id("ev"), primary_key=True)
    model_version_id: str = Field(foreign_key="model_versions.id", index=True)
    parent_version_id: Optional[str] = Field(default=None, foreign_key="model_versions.id")
    job_id: Optional[str] = Field(default=None, foreign_key="jobs.id")
    suite: str = Field(default="quick", index=True)  # quick, full, medical, behavior, speed
    engine: str = Field(default="lm-eval")
    limit_samples: Optional[int] = Field(default=100)
    status: str = Field(default="queued", index=True)
    scores_json: str = Field(default="{}")
    aggregate_score: float = Field(default=0.0)
    parent_deltas_json: str = Field(default="{}")
    regression_flagged: bool = Field(default=False, index=True)
    regression_details_json: str = Field(default="[]")
    speed_metrics_json: str = Field(default="{}")
    log_path: Optional[str] = Field(default=None)
    created_at: datetime = Field(default_factory=utcnow)
    finished_at: Optional[datetime] = Field(default=None)


class ArenaMatch(SQLModel, table=True):
    __tablename__ = "arena_matches"

    id: str = Field(default_factory=lambda: new_id("arn"), primary_key=True)
    prompt: str
    version_a_id: str = Field(foreign_key="model_versions.id")
    version_b_id: str = Field(foreign_key="model_versions.id")
    response_a: str = Field(default="")
    response_b: str = Field(default="")
    latency_a_ms: float = Field(default=0.0)
    latency_b_ms: float = Field(default=0.0)
    winner: str = Field(default="pending")  # pending | a | b | tie
    elo_delta_a: float = Field(default=0.0)
    elo_delta_b: float = Field(default=0.0)
    created_at: datetime = Field(default_factory=utcnow)
    voted_at: Optional[datetime] = Field(default=None)


class ComputeTarget(SQLModel, table=True):
    __tablename__ = "compute_targets"

    id: str = Field(primary_key=True)  # local-mlx, local-cpu, cloud-skypilot
    name: str
    kind: str  # mlx, cpu, skypilot
    enabled: bool = Field(default=True)
    status: str = Field(default="ready")
    vram_gb: float = Field(default=0.0)
    ram_gb: float = Field(default=0.0)
    capabilities_json: str = Field(default="[]")
    config_json: str = Field(default="{}")
    updated_at: datetime = Field(default_factory=utcnow)


class CostLedger(SQLModel, table=True):
    __tablename__ = "cost_ledger"

    id: str = Field(default_factory=lambda: new_id("cost"), primary_key=True)
    job_id: Optional[str] = Field(default=None, foreign_key="jobs.id", index=True)
    compute_target_id: str = Field(default="cloud-skypilot")
    provider: str = Field(default="runpod")
    gpu_type: str = Field(default="RTX4090:1")
    gpu_count: int = Field(default=1)
    spot: bool = Field(default=True)
    hourly_rate_usd: float = Field(default=0.0)
    hours_used: float = Field(default=0.0)
    estimated_usd: float = Field(default=0.0)
    actual_usd: float = Field(default=0.0)
    cluster_name: Optional[str] = Field(default=None)
    status: str = Field(default="dry_run", index=True)  # dry_run, reserved, settled, cancelled
    notes: str = Field(default="")
    created_at: datetime = Field(default_factory=utcnow)


class AppSetting(SQLModel, table=True):
    __tablename__ = "app_settings"

    key: str = Field(primary_key=True)
    value_json: str = Field(default="{}")
    updated_at: datetime = Field(default_factory=utcnow)
