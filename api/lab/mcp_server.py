"""Phase 8 MCP server exposing LAB's full workflow to Claude Code and MCP clients.

Tools:
- list_models
- pull_model
- create_recipe
- estimate
- launch_job (paid cloud jobs require an explicit confirm_token)
- job_status
- run_eval
- compare
- lab_status
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP
from sqlmodel import col, select

from lab.cloud import dry_run_cloud_estimate
from lab.db import init_db, session_scope
from lab.estimator import evaluate_model_targets
from lab.evals import enqueue_eval_run
from lab.models import EvalRun, Job, Model, ModelVersion
from lab.recipes import create_recipe as _create_recipe
from lab.registry import start_pull_job
from lab.status import collect_status
from lab.training import launch_recipe_job, list_job_checkpoints

mcp = FastMCP("LAB Model Training Platform")


@mcp.tool()
def lab_status() -> str:
    """Return live health of all LAB services, hardware resources, and monthly cloud budget."""
    return json.dumps(collect_status(include_self_http=False), indent=2)


@mcp.tool()
def list_models(
    query: Optional[str] = None,
    starter_only: bool = False,
    fits_mac: bool = False,
    commercial_ok: bool = False,
    hide_gated: bool = False,
    engine: Optional[str] = None,
    limit: int = 25,
) -> str:
    """Browse trainable models in the synced registry with memory fit and SkyPilot $/hr badges."""
    init_db()
    with session_scope() as session:
        stmt = select(Model)
        if query:
            pat = f"%{query}%"
            stmt = stmt.where(
                col(Model.id).ilike(pat)
                | col(Model.family).ilike(pat)
                | col(Model.architecture).ilike(pat)
            )
        if starter_only:
            stmt = stmt.where(Model.is_starter == True)  # noqa: E712
        if fits_mac:
            stmt = stmt.where(Model.fits_mac == True)  # noqa: E712
        if commercial_ok:
            stmt = stmt.where(Model.commercial_ok == True)  # noqa: E712
        if hide_gated:
            stmt = stmt.where(Model.gated == False)  # noqa: E712
        if engine:
            stmt = stmt.where(col(Model.supported_engines_json).ilike(f'%"{engine}"%'))
        rows = list(session.exec(stmt.order_by(col(Model.downloads).desc()).limit(limit)).all())

    out = [
        {
            "id": m.id,
            "family": m.family,
            "params_b": m.params_b,
            "architecture": m.architecture,
            "license": m.license,
            "commercial_ok": m.commercial_ok,
            "gated": m.gated,
            "fits_mac": m.fits_mac,
            "pulled_status": m.pulled_status,
            "engines": json.loads(m.supported_engines_json or "[]"),
            "fits_targets": json.loads(m.fits_targets_json or "{}"),
        }
        for m in rows
    ]
    return json.dumps({"count": len(out), "models": out}, indent=2)


@mcp.tool()
def pull_model(model_id: str) -> str:
    """Queue a Hugging Face model pull into local cache (reports required license URL if gated)."""
    init_db()
    job = start_pull_job(model_id)
    return json.dumps(
        {"ok": True, "job_id": job.id, "model_id": model_id, "status": job.status},
        indent=2,
    )


@mcp.tool()
def create_recipe(
    name: str,
    recipe_type: str = "sft",
    sub_method: str = "lora",
    model_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    compute_target: str = "local-mlx",
    engine_override: Optional[str] = None,
    max_steps: int = 30,
    learning_rate: float = 2e-4,
) -> str:
    """Create a versioned YAML training/merging recipe with automatic engine selection."""
    init_db()
    rec = _create_recipe(
        name=name,
        recipe_type=recipe_type,
        sub_method=sub_method,
        model_id=model_id,
        dataset_id=dataset_id,
        compute_target=compute_target,
        engine_override=engine_override,
        hyperparams={"max_steps": max_steps, "learning_rate": learning_rate},
    )
    return json.dumps(
        {
            "recipe_id": rec.id,
            "name": rec.name,
            "version": rec.version,
            "auto_engine": rec.auto_engine,
            "effective_engine": rec.engine_override or rec.auto_engine,
            "compute_target": rec.compute_target,
            "yaml": rec.yaml_content,
        },
        indent=2,
    )


@mcp.tool()
def estimate(
    model_id: str = "meta-llama/Llama-3.1-8B",
    params_b: Optional[float] = None,
    sub_method: str = "qlora",
    max_steps: int = 500,
    dataset_tokens: int = 2_000_000,
    spot: bool = True,
) -> str:
    """Estimate memory per method, Apple Silicon M1 fit, cheapest SkyPilot GPU, runtime hours, and $ cost."""
    init_db()
    cloud = dry_run_cloud_estimate(
        model_id=model_id,
        params_b=params_b,
        sub_method=sub_method,
        max_steps=max_steps,
        dataset_tokens=dataset_tokens,
        spot=spot,
        record_ledger=False,
    )
    mem, targets, fits_mac = evaluate_model_targets(params_b=float(cloud["params_b"]))
    return json.dumps(
        {
            "model_id": model_id,
            "params_b": cloud["params_b"],
            "memory_estimates_gb": mem,
            "fits_mac": fits_mac,
            "targets": targets,
            "cloud_dry_run": {
                "gpu": cloud["gpu"],
                "engine": cloud["engine"],
                "estimated_hours": cloud["estimated_hours"],
                "estimated_usd": cloud["estimated_usd"],
                "budget": cloud["budget"],
                "within_budget": cloud["within_budget"],
            },
        },
        indent=2,
    )


@mcp.tool()
def launch_job(recipe_id: str, confirm_token: Optional[str] = None) -> str:
    """Launch a training/merge recipe job. Paid cloud jobs NEVER launch without an explicit confirm_token."""
    init_db()
    job = launch_recipe_job(recipe_id=recipe_id, confirm_token=confirm_token)
    payload: dict[str, Any] = {
        "job_id": job.id,
        "name": job.name,
        "status": job.status,
        "engine": job.engine,
        "compute_target": job.compute_target,
    }
    if job.status == "awaiting_confirm":
        payload.update(
            {
                "requires_explicit_user_approval": True,
                "gpu_type": job.gpu_type,
                "estimated_hours": job.estimated_hours,
                "estimated_cost_usd": job.estimated_cost_usd,
                "confirm_token": job.confirm_token,
            }
        )
    return json.dumps(payload, indent=2)


@mcp.tool()
def job_status(job_id: str) -> str:
    """Inspect a job's status, step metrics, checkpoints, output ModelVersion, MLflow run, and log tail."""
    init_db()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job:
            return json.dumps({"error": f"Job {job_id} not found"})
        log_tail = ""
        if job.log_path and Path(job.log_path).exists():
            lines = Path(job.log_path).read_text(encoding="utf-8", errors="replace").splitlines()
            log_tail = "\n".join(lines[-40:])
        ckpts = list_job_checkpoints(job_id)
        return json.dumps(
            {
                "job_id": job.id,
                "name": job.name,
                "status": job.status,
                "progress": job.progress,
                "current_step": job.current_step,
                "total_steps": job.total_steps,
                "engine": job.engine,
                "latest_metrics": json.loads(job.latest_metrics_json or "{}"),
                "output_version_id": job.output_version_id,
                "mlflow_run_id": job.mlflow_run_id,
                "checkpoints": ckpts,
                "error_message": job.error_message,
                "log_tail": log_tail,
            },
            indent=2,
        )


@mcp.tool()
def run_eval(
    model_version_id: str,
    suite: str = "quick",
    limit_samples: int = 100,
) -> str:
    """Queue an evaluation suite (`quick`, `full`, `medical`, `behavior`, `speed`) on a ModelVersion."""
    init_db()
    ev, job = enqueue_eval_run(
        model_version_id=model_version_id,
        suite=suite,
        limit_samples=limit_samples,
    )
    return json.dumps(
        {
            "eval_run_id": ev.id,
            "job_id": job.id,
            "model_version_id": model_version_id,
            "suite": suite,
            "status": ev.status,
        },
        indent=2,
    )


def compare_versions_data(version_a_id: str, version_b_id: str) -> dict[str, Any]:
    init_db()
    with session_scope() as session:
        mv_a = session.get(ModelVersion, version_a_id)
        mv_b = session.get(ModelVersion, version_b_id)
        if not mv_a or not mv_b:
            raise ValueError("Both version_a_id and version_b_id must exist")

        evals_a = {
            e.suite: e
            for e in session.exec(
                select(EvalRun)
                .where(EvalRun.model_version_id == version_a_id, EvalRun.status == "completed")
                .order_by(col(EvalRun.created_at).asc())
            ).all()
        }
        evals_b = {
            e.suite: e
            for e in session.exec(
                select(EvalRun)
                .where(EvalRun.model_version_id == version_b_id, EvalRun.status == "completed")
                .order_by(col(EvalRun.created_at).asc())
            ).all()
        }

        suite_diffs: dict[str, Any] = {}
        for suite in sorted(set(evals_a) | set(evals_b)):
            sa = json.loads(evals_a[suite].scores_json) if suite in evals_a else {}
            sb = json.loads(evals_b[suite].scores_json) if suite in evals_b else {}
            deltas = {
                k: round(float(sb[k]) - float(sa[k]), 2)
                for k in sorted(set(sa) & set(sb))
            }
            suite_diffs[suite] = {
                "scores_a": sa,
                "scores_b": sb,
                "deltas_b_minus_a": deltas,
            }

        return {
            "version_a": {
                "id": mv_a.id,
                "name": mv_a.name,
                "stage": mv_a.stage,
                "quant_format": mv_a.quant_format,
                "params_b": mv_a.params_b,
                "size_mb": round(mv_a.size_bytes / (1024**2), 2),
                "elo_rating": mv_a.elo_rating,
            },
            "version_b": {
                "id": mv_b.id,
                "name": mv_b.name,
                "stage": mv_b.stage,
                "quant_format": mv_b.quant_format,
                "parent_id": mv_b.parent_id,
                "params_b": mv_b.params_b,
                "size_mb": round(mv_b.size_bytes / (1024**2), 2),
                "elo_rating": mv_b.elo_rating,
            },
            "elo_delta_b_minus_a": round(mv_b.elo_rating - mv_a.elo_rating, 2),
            "suites": suite_diffs,
        }


@mcp.tool()
def compare(version_a_id: str, version_b_id: str) -> str:
    """Compare any two ModelVersions across benchmark suites, speed metrics, size, lineage, and Arena Elo."""
    return json.dumps(compare_versions_data(version_a_id, version_b_id), indent=2)


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
