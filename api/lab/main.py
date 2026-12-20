"""FastAPI control plane application for LAB."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlmodel import Session, col, select

from lab.config import LOGS_DIR, settings
from lab.db import get_app_setting, get_session, init_db, set_app_setting
from lab.models import (
    ArenaMatch,
    AppSetting,
    ComputeTarget,
    CostLedger,
    Dataset,
    EvalRun,
    Job,
    Model,
    ModelVersion,
    Recipe,
)
from lab.secrets import KNOWN_SECRETS, secret_inventory, set_keychain_secret
from lab.status import collect_status


async def _nightly_sync_loop() -> None:
    """Background nightly registry sync when enabled in Settings."""
    while True:
        await asyncio.sleep(86400)
        try:
            if get_app_setting("nightly_sync_enabled", True):
                from lab.registry import sync_registry

                await asyncio.to_thread(sync_registry)
        except Exception:
            pass


@asynccontextmanager
async def lifespan(_app: FastAPI):
    init_db()
    sync_task = asyncio.create_task(_nightly_sync_loop())
    try:
        yield
    finally:
        sync_task.cancel()


app = FastAPI(
    title="LAB Control Plane",
    version="0.1.0",
    description="Apache-2.0 local orchestration control plane for LLM training, evals, and surgery",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"ok": True, "service": "lab-api", "version": "0.1.0"}


@app.get("/api/status")
def api_status() -> dict[str, Any]:
    return collect_status(include_self_http=False)


@app.get("/api/compute-targets")
def list_compute_targets(session: Session = Depends(get_session)) -> list[ComputeTarget]:
    return list(session.exec(select(ComputeTarget)).all())


@app.get("/api/models")
def list_models(
    q: Optional[str] = None,
    family: Optional[str] = None,
    pulled_only: bool = False,
    starter_only: bool = False,
    commercial_ok: bool = False,
    fits_mac: bool = False,
    hide_gated: bool = False,
    engine: Optional[str] = None,
    min_params_b: Optional[float] = None,
    max_params_b: Optional[float] = None,
    limit: int = Query(default=300, le=1000),
    session: Session = Depends(get_session),
) -> dict[str, Any]:
    import re as _re

    stmt = select(Model)
    if q and q.strip():
        # Split "gemma 4" into ["gemma", "4"] so space-separated queries match "gemma-4" / "gemma_4" / "gemma4"
        for tok in [t for t in _re.split(r"[\s\-_]+", q.strip()) if t]:
            pat = f"%{tok}%"
            stmt = stmt.where(
                col(Model.id).ilike(pat)
                | col(Model.family).ilike(pat)
                | col(Model.architecture).ilike(pat)
            )
    if family:
        stmt = stmt.where(col(Model.family).ilike(f"%{family}%"))
    if pulled_only:
        stmt = stmt.where(Model.pulled_status == "pulled")
    if starter_only:
        stmt = stmt.where(Model.is_starter == True)  # noqa: E712
    if commercial_ok:
        stmt = stmt.where(Model.commercial_ok == True)  # noqa: E712
    if fits_mac:
        stmt = stmt.where(Model.fits_mac == True)  # noqa: E712
    if hide_gated:
        stmt = stmt.where(Model.gated == False)  # noqa: E712
    if min_params_b is not None:
        stmt = stmt.where(Model.params_b >= min_params_b)
    if max_params_b is not None:
        stmt = stmt.where(Model.params_b <= max_params_b)
    if engine:
        stmt = stmt.where(col(Model.supported_engines_json).ilike(f'%"{engine}"%'))

    rows = list(session.exec(stmt.order_by(col(Model.downloads).desc()).limit(limit)).all())
    total = len(session.exec(select(Model.id)).all())

    # Attach live pull telemetry (downloaded_gb, total_gb, speed_mb_s, eta_seconds, mac_compat_warning)
    from lab.registry import _detect_mac_format_warning, _is_pid_alive, _measure_hf_cache_bytes

    pulling_models = list(
        session.exec(
            select(Model).where(Model.pulled_status.in_(["pulling", "paused", "error"]))
        ).all()
    )
    recent_pull_jobs = list(
        session.exec(
            select(Job)
            .where(Job.job_type == "pull")
            .order_by(col(Job.created_at).desc())
            .limit(30)
        ).all()
    )
    latest_job_by_model: dict[str, Job] = {}
    for pj in recent_pull_jobs:
        if pj.model_id and pj.model_id not in latest_job_by_model:
            latest_job_by_model[pj.model_id] = pj

    pull_telemetry: dict[str, dict[str, Any]] = {}
    active_pulls: list[dict[str, Any]] = []
    for pm in pulling_models:
        pj = latest_job_by_model.get(pm.id)
        jmeta = json.loads(pj.latest_metrics_json or "{}") if pj else {}
        cached_b = _measure_hf_cache_bytes(pm.id)
        cached_gb = round(cached_b / (1024**3), 2)
        tot_gb = float(jmeta.get("total_gb") or round(max(pm.params_b * 2.0, cached_gb), 2))
        dl_gb = float(jmeta.get("downloaded_gb") or cached_gb)
        if cached_gb > dl_gb:
            dl_gb = cached_gb
        true_prog = (
            round(min(0.995, dl_gb / tot_gb), 4)
            if tot_gb > 0 and dl_gb > 0
            else float(pm.pull_progress or 0.0)
        )
        worker_alive = bool(pj and (pj.status == "queued" or (pj.status == "running" and _is_pid_alive(pj.pid))))
        telem = {
            "model_id": pm.id,
            "pulled_status": pm.pulled_status,
            "progress": true_prog,
            "downloaded_gb": dl_gb,
            "total_gb": tot_gb,
            "speed_mb_s": jmeta.get("speed_mb_s", 0.0) if worker_alive else 0.0,
            "eta_seconds": jmeta.get("eta_seconds") if worker_alive else None,
            "current_file": jmeta.get("current_file"),
            "file_index": jmeta.get("file_index"),
            "total_files": jmeta.get("total_files"),
            "worker_alive": worker_alive,
            "job_id": pj.id if pj else None,
            "mac_compat_warning": _detect_mac_format_warning(pm.id),
            "pull_error": pm.pull_error,
        }
        pull_telemetry[pm.id] = telem
        active_pulls.append(telem)

    return {
        "total": total,
        "count": len(rows),
        "items": rows,
        "active_pulls": active_pulls,
        "pull_telemetry": pull_telemetry,
    }


@app.get("/api/models/architectures")
def get_architecture_map() -> dict[str, Any]:
    from lab.arch_discovery import META_CACHE_DIR, build_supported_architecture_map

    cached = META_CACHE_DIR / "architecture_map.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    return build_supported_architecture_map()


@app.post("/api/models/sync")
def trigger_models_sync(limit_global: int = 220) -> dict[str, Any]:
    from lab.registry import sync_registry

    return sync_registry(limit_global=limit_global)


@app.get("/api/models/local-mac")
def api_local_mac_models() -> list[dict[str, Any]]:
    from lab.registry import discover_and_register_local_mac_models

    return discover_and_register_local_mac_models(auto_link_safetensors=True)


@app.get("/api/models/search-hf")
def api_search_hf_models_live(q: str, limit: int = 20) -> dict[str, Any]:
    import re as _re
    from lab.registry import search_hf_models_live

    # Normalize space-separated family queries like "gemma 4" -> "gemma-4" for HF Hub search
    norm_q = _re.sub(r"\b(gemma|llama|phi|qwen|smollm)\s+(\d)", r"\1-\2", q.strip(), flags=_re.I)
    items = search_hf_models_live(query=norm_q, limit=limit)
    return {"query": norm_q, "count": len(items), "items": items}


@app.get("/api/models/pull-plan")
def api_model_pull_plan(model_id: str) -> dict[str, Any]:
    from lab.registry import inspect_pull_plan

    return inspect_pull_plan(model_id=model_id)


@app.get("/api/activity")
def api_live_activity(session: Session = Depends(get_session)) -> dict[str, Any]:
    """Plain-English summary of active background jobs and 6-step workflow progress."""
    active_jobs = list(
        session.exec(
            select(Job)
            .where(Job.status.in_(["queued", "running", "awaiting_confirm"]))
            .order_by(col(Job.created_at).desc())
        ).all()
    )
    summaries = []
    for j in active_jobs:
        meta = json.loads(j.latest_metrics_json or "{}")
        pct = round((j.progress or 0.0) * 100)
        if j.job_type == "pull":
            cur_f = meta.get("current_file")
            dl_gb = meta.get("downloaded_gb")
            tot_gb = meta.get("total_gb")
            spd = meta.get("speed_mb_s")
            spd_str = f" · {spd} MB/s" if spd else ""
            if dl_gb is not None and tot_gb:
                detail = f"{cur_f or 'weights'} ({dl_gb}/{tot_gb} GB{spd_str} · {pct}%)"
            elif cur_f:
                detail = f"Downloading {cur_f} ({meta.get('downloaded_mb')}/{meta.get('total_mb')} MiB · {pct}%)"
            else:
                detail = f"Connecting to huggingface.co/{j.model_id} ({pct}%)"
            human = f"Pulling {j.model_id} — {detail}"
        elif j.job_type == "train":
            if j.status == "awaiting_confirm":
                human = f"Awaiting your budget approval: {j.name} on {j.gpu_type} (est ${j.estimated_cost_usd:.2f})"
            else:
                loss = meta.get("loss", "…")
                tps = meta.get("tokens_per_sec", "…")
                human = f"Training {j.name} via {j.engine} — Step {j.current_step}/{j.total_steps} ({pct}%) · Loss {loss} · {tps} tok/s"
        elif j.job_type == "eval":
            human = f"Running benchmark {j.name} ({j.status})"
        elif j.job_type == "quantize":
            human = f"Quantizing {j.name} ({meta.get('quant_format', '')})"
        elif j.job_type == "synthesize_dataset":
            human = meta.get("stage_label") or f"{j.name} ({j.current_step}/{j.total_steps})"
        else:
            human = f"{j.name} ({j.status})"
        summaries.append(
            {
                "id": j.id,
                "job_type": j.job_type,
                "status": j.status,
                "progress": j.progress,
                "model_id": j.model_id,
                "human": human,
            }
        )

    pulled_models = list(session.exec(select(Model).where(Model.pulled_status == "pulled")).all())
    datasets = list(session.exec(select(Dataset)).all())
    recipes = list(session.exec(select(Recipe)).all())
    versions = list(session.exec(select(ModelVersion)).all())
    trained_versions = [v for v in versions if v.stage not in ("base",)]
    evals = list(session.exec(select(EvalRun).where(EvalRun.status == "completed")).all())
    quants_or_exports = [
        v for v in versions if v.stage == "quant" or v.exports_json not in ("{}", "", None)
    ]

    return {
        "active_count": len([s for s in summaries if s["status"] in ("queued", "running")]),
        "awaiting_confirm_count": len([s for s in summaries if s["status"] == "awaiting_confirm"]),
        "active_jobs": summaries,
        "steps": {
            "step1_models_ready": len(pulled_models),
            "step2_datasets_ready": len(datasets),
            "step3_recipes_ready": len(recipes),
            "step4_trained_versions": len(trained_versions),
            "step5_evals_completed": len(evals),
            "step6_exports_ready": len(quants_or_exports),
        },
    }


class ModelPullRequest(BaseModel):
    model_id: str


class ModelPullCancelRequest(BaseModel):
    model_id: str
    delete_partial: bool = False


@app.post("/api/models/pull/cancel")
def cancel_model_pull(payload: ModelPullCancelRequest) -> dict[str, Any]:
    from lab.registry import pause_or_cancel_pull

    try:
        return pause_or_cancel_pull(
            model_id=payload.model_id,
            delete_partial=payload.delete_partial,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/models/pull")
def trigger_model_pull(payload: ModelPullRequest) -> dict[str, Any]:
    from lab.registry import start_pull_job

    try:
        job = start_pull_job(payload.model_id)
        return {"ok": True, "job": job}
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=507, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model-versions")
def list_model_versions(session: Session = Depends(get_session)) -> list[ModelVersion]:
    return list(
        session.exec(select(ModelVersion).order_by(col(ModelVersion.created_at).desc())).all()
    )


@app.get("/api/datasets")
def list_datasets(session: Session = Depends(get_session)) -> list[Dataset]:
    return list(session.exec(select(Dataset).order_by(col(Dataset.created_at).desc())).all())


@app.get("/api/datasets/search-hf")
def api_search_hf_datasets(
    q: str = "",
    category: str = "featured",
    limit: int = 24,
) -> list[dict[str, Any]]:
    from lab.datasets_pipeline import search_hf_datasets

    return search_hf_datasets(query=q, limit=limit, category=category)


@app.get("/api/datasets/inspect-hf")
def api_inspect_hf_dataset(repo_id: str) -> dict[str, Any]:
    from lab.datasets_pipeline import inspect_hf_dataset

    try:
        return inspect_hf_dataset(raw_repo_id=repo_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class DatasetHfImportRequest(BaseModel):
    repo_id: str
    split: str = "train"
    subset: Optional[str] = None
    max_rows: int = 600
    target_format: Optional[str] = None
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M"
    val_ratio: float = 0.1
    filter_keywords: Optional[list[str]] = None


@app.post("/api/datasets/import-hf")
def api_import_hf_dataset(payload: DatasetHfImportRequest) -> Dataset:
    from lab.datasets_pipeline import import_hf_dataset

    try:
        return import_hf_dataset(
            repo_id=payload.repo_id,
            split=payload.split,
            subset=payload.subset,
            max_rows=payload.max_rows,
            target_format=payload.target_format,
            tokenizer_id=payload.tokenizer_id,
            val_ratio=payload.val_ratio,
            filter_keywords=payload.filter_keywords,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class DatasetLocalImportRequest(BaseModel):
    path: str
    name: Optional[str] = None
    target_format: Optional[str] = None
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M"
    val_ratio: float = 0.1


@app.post("/api/datasets/import-local")
def api_import_local_dataset(payload: DatasetLocalImportRequest) -> Dataset:
    from lab.datasets_pipeline import import_local_path

    try:
        return import_local_path(
            path_str=payload.path,
            name=payload.name,
            target_format=payload.target_format,
            tokenizer_id=payload.tokenizer_id,
            val_ratio=payload.val_ratio,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/upload")
async def api_upload_dataset(
    files: list[UploadFile] = File(...),
    name: str = Form("uploaded-dataset"),
    target_format: Optional[str] = Form(None),
    tokenizer_id: str = Form("HuggingFaceTB/SmolLM2-135M"),
) -> Dataset:
    from lab.datasets_pipeline import import_uploaded_files

    try:
        collected: list[tuple[str, bytes]] = []
        for uf in files:
            collected.append((uf.filename or "upload.jsonl", await uf.read()))
        return import_uploaded_files(
            files=collected,
            name=name,
            target_format=target_format or None,
            tokenizer_id=tokenizer_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class DatasetConvertRequest(BaseModel):
    target_format: str
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M"


@app.post("/api/datasets/{dataset_id}/convert")
def api_convert_dataset(dataset_id: str, payload: DatasetConvertRequest) -> Dataset:
    from lab.datasets_pipeline import convert_existing_dataset

    try:
        return convert_existing_dataset(
            dataset_id=dataset_id,
            target_format=payload.target_format,
            tokenizer_id=payload.tokenizer_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class DatasetOverrideRequest(BaseModel):
    override: bool = True


@app.post("/api/datasets/{dataset_id}/override-contamination")
def api_override_contamination(dataset_id: str, payload: DatasetOverrideRequest) -> Dataset:
    from lab.datasets_pipeline import set_contamination_override

    try:
        return set_contamination_override(dataset_id=dataset_id, override=payload.override)
    except Exception as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


class SpecialistSynthesisRequest(BaseModel):
    name: str = "Behavioral Analyst & Strategist"
    teacher_id: Optional[str] = None
    target_format: str = "chatml"
    num_examples: int = 24
    count: int = 2
    persona: str = ""
    lenses: str = ""
    response_structure: str = ""
    anti_patterns: str = ""
    domains: list[str] = []
    source_notes: str = ""
    source_dataset_id: Optional[str] = None


class DatasetBlendRequest(BaseModel):
    specialist_dataset_id: str
    anchor_dataset_id: str
    specialist_ratio: float = 0.8
    max_total_rows: int = 300
    target_format: str = "chatml"
    name: Optional[str] = None


@app.get("/api/datasets/blueprints")
def api_dataset_blueprints() -> dict[str, Any]:
    from lab.synthesizer import SPECIALIST_BLUEPRINTS, discover_teacher_engines

    return {
        "blueprints": SPECIALIST_BLUEPRINTS,
        "teachers": discover_teacher_engines(),
    }


@app.post("/api/datasets/synthesize/preview")
def api_preview_specialist_dataset(payload: SpecialistSynthesisRequest) -> dict[str, Any]:
    from lab.synthesizer import preview_specialist_synthesis

    try:
        return preview_specialist_synthesis(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/synthesize")
def api_synthesize_specialist_dataset(payload: SpecialistSynthesisRequest) -> Job:
    from lab.synthesizer import enqueue_synthesis_job

    try:
        return enqueue_synthesis_job(payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/blend")
def api_blend_datasets(payload: DatasetBlendRequest) -> Dataset:
    from lab.synthesizer import blend_specialist_and_anchor_datasets

    try:
        return blend_specialist_and_anchor_datasets(
            specialist_dataset_id=payload.specialist_dataset_id,
            anchor_dataset_id=payload.anchor_dataset_id,
            specialist_ratio=payload.specialist_ratio,
            max_total_rows=payload.max_total_rows,
            target_format=payload.target_format,
            name=payload.name,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/datasets/{dataset_id}")
def api_get_dataset(dataset_id: str, session: Session = Depends(get_session)) -> dict[str, Any]:
    ds = session.get(Dataset, dataset_id)
    if not ds:
        raise HTTPException(status_code=404, detail="Dataset not found")
    preview: list[Any] = []
    if ds.train_path and Path(ds.train_path).exists():
        for ln in Path(ds.train_path).read_text(encoding="utf-8").splitlines()[:5]:
            if ln.strip():
                preview.append(json.loads(ln))
    return {"dataset": ds, "preview": preview}


@app.get("/api/recipes")
def list_recipes(session: Session = Depends(get_session)) -> list[Recipe]:
    return list(session.exec(select(Recipe).order_by(col(Recipe.updated_at).desc())).all())


@app.get("/api/recipes/auto-engine")
def preview_auto_engine(
    recipe_type: str = "sft",
    sub_method: str = "lora",
    compute_target: str = "local-mlx",
    gpu_count: int = 1,
) -> dict[str, Any]:
    from lab.recipes import select_auto_engine

    return {
        "auto_engine": select_auto_engine(
            recipe_type=recipe_type,
            sub_method=sub_method,
            compute_target=compute_target,
            gpu_count=gpu_count,
        )
    }


class RecipeCreateRequest(BaseModel):
    name: str
    recipe_type: str = "sft"
    sub_method: str = "lora"
    model_id: Optional[str] = None
    parent_version_id: Optional[str] = None
    dataset_id: Optional[str] = None
    compute_target: str = "local-mlx"
    engine_override: Optional[str] = None
    hyperparams: Optional[dict[str, Any]] = None
    raw_yaml: Optional[str] = None


@app.post("/api/recipes")
def api_create_recipe(payload: RecipeCreateRequest) -> Recipe:
    from lab.recipes import create_recipe

    try:
        return create_recipe(**payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class RecipeUpdateYamlRequest(BaseModel):
    yaml_content: str


@app.put("/api/recipes/{recipe_id}")
def api_update_recipe(recipe_id: str, payload: RecipeUpdateYamlRequest) -> Recipe:
    from lab.recipes import update_recipe_yaml

    try:
        return update_recipe_yaml(recipe_id=recipe_id, yaml_content=payload.yaml_content)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class JobLaunchRequest(BaseModel):
    recipe_id: str
    confirm_token: Optional[str] = None


@app.post("/api/jobs/launch")
def api_launch_job(payload: JobLaunchRequest) -> Job:
    from lab.training import launch_recipe_job

    try:
        return launch_recipe_job(
            recipe_id=payload.recipe_id,
            confirm_token=payload.confirm_token,
        )
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/cancel")
def api_cancel_job(job_id: str) -> Job:
    from lab.training import cancel_job

    try:
        return cancel_job(job_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/jobs/{job_id}/resume")
def api_resume_job(job_id: str) -> Job:
    from lab.training import resume_job

    try:
        return resume_job(job_id)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs/{job_id}/checkpoints")
def api_list_checkpoints(job_id: str) -> list[dict[str, Any]]:
    from lab.training import list_job_checkpoints

    return list_job_checkpoints(job_id)


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 96
    temperature: float = 0.7


@app.post("/api/model-versions/{version_id}/generate")
def api_generate_version(version_id: str, payload: GenerateRequest) -> dict[str, Any]:
    from lab.training import generate_from_version

    try:
        return generate_from_version(
            version_id=version_id,
            prompt=payload.prompt,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/jobs")
def list_jobs(session: Session = Depends(get_session)) -> list[Job]:
    return list(session.exec(select(Job).order_by(col(Job.created_at).desc())).all())


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str, session: Session = Depends(get_session)) -> dict[str, Any]:
    job = session.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    log_tail = ""
    if job.log_path and Path(job.log_path).exists():
        lines = Path(job.log_path).read_text(encoding="utf-8", errors="replace").splitlines()
        log_tail = "\n".join(lines[-200:])
    return {"job": job, "log_tail": log_tail}


@app.websocket("/ws/jobs/{job_id}")
async def stream_job_ws(websocket: WebSocket, job_id: str) -> None:
    await websocket.accept()
    offset = 0
    log_file = LOGS_DIR / f"{job_id}.log"
    try:
        while True:
            with Session(init_db() or __import__("lab.db", fromlist=["engine"]).engine) as s:
                job = s.get(Job, job_id)
            if not job:
                await websocket.send_json({"error": "Job not found"})
                break
            chunk = ""
            if log_file.exists():
                data = log_file.read_text(encoding="utf-8", errors="replace")
                if len(data) > offset:
                    chunk = data[offset:]
                    offset = len(data)
            await websocket.send_json(
                {
                    "job_id": job.id,
                    "status": job.status,
                    "progress": job.progress,
                    "current_step": job.current_step,
                    "total_steps": job.total_steps,
                    "metrics": json.loads(job.metrics_history_json or "[]"),
                    "latest_metrics": json.loads(job.latest_metrics_json or "{}"),
                    "log_append": chunk,
                }
            )
            if job.status in ("completed", "failed", "cancelled"):
                break
            await asyncio.sleep(1.0)
    except WebSocketDisconnect:
        return


@app.get("/api/evals")
def list_evals(session: Session = Depends(get_session)) -> list[EvalRun]:
    return list(session.exec(select(EvalRun).order_by(col(EvalRun.created_at).desc())).all())


@app.get("/api/evals/catalog")
def api_evals_catalog() -> dict[str, Any]:
    from lab.evals import get_eval_catalog

    return get_eval_catalog()


@app.get("/api/evals/scorecards")
def api_evals_scorecards() -> list[dict[str, Any]]:
    from lab.evals import build_model_scorecards

    return build_model_scorecards(persist=True)


@app.get("/api/evals/leaderboard")
def api_evals_leaderboard(suite: Optional[str] = None) -> list[dict[str, Any]]:
    from lab.evals import build_leaderboard

    return build_leaderboard(suite=suite)


class EvalRunCreateRequest(BaseModel):
    model_version_id: str
    suite: str = "quick"
    limit_samples: int = 100
    use_harness: bool = True
    benchmarks: Optional[list[str]] = None


@app.post("/api/evals/run")
def api_launch_eval(payload: EvalRunCreateRequest) -> dict[str, Any]:
    from lab.evals import enqueue_eval_run

    try:
        ev, job = enqueue_eval_run(
            model_version_id=payload.model_version_id,
            suite=payload.suite,
            limit_samples=payload.limit_samples,
            use_harness=payload.use_harness,
            custom_benchmarks=payload.benchmarks,
        )
        return {"eval_run": ev, "job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/arena/matches")
def list_arena_matches(session: Session = Depends(get_session)) -> list[ArenaMatch]:
    return list(
        session.exec(select(ArenaMatch).order_by(col(ArenaMatch.created_at).desc()).limit(50)).all()
    )


@app.get("/api/arena/standings")
def api_arena_standings() -> list[dict[str, Any]]:
    from lab.arena import elo_standings

    return elo_standings()


class ArenaBattleRequest(BaseModel):
    prompt: str
    version_a_id: Optional[str] = None
    version_b_id: Optional[str] = None
    max_tokens: int = 96


@app.post("/api/arena/battle")
def api_arena_battle(payload: ArenaBattleRequest) -> dict[str, Any]:
    from lab.arena import create_blind_battle

    try:
        return create_blind_battle(
            prompt=payload.prompt,
            version_a_id=payload.version_a_id,
            version_b_id=payload.version_b_id,
            max_tokens=payload.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class ArenaVoteRequest(BaseModel):
    match_id: str
    winner: str  # "a" | "b" | "tie"


@app.post("/api/arena/vote")
def api_arena_vote(payload: ArenaVoteRequest) -> dict[str, Any]:
    from lab.arena import record_arena_vote

    try:
        return record_arena_vote(match_id=payload.match_id, winner=payload.winner)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/cost-ledger")
def list_cost_ledger(session: Session = Depends(get_session)) -> list[CostLedger]:
    return list(session.exec(select(CostLedger).order_by(col(CostLedger.created_at).desc())).all())


@app.get("/api/cloud/budget")
def api_cloud_budget() -> dict[str, Any]:
    from lab.cloud import get_budget_status

    return get_budget_status()


class CloudDryRunRequest(BaseModel):
    model_id: str = "meta-llama/Llama-3.1-8B"
    params_b: Optional[float] = 8.0
    recipe_type: str = "sft"
    sub_method: str = "qlora"
    dataset_tokens: int = 2_000_000
    max_steps: int = 500
    batch_size: int = 4
    seq_len: int = 2048
    spot: bool = True


@app.post("/api/cloud/dry-run")
def api_cloud_dry_run(payload: CloudDryRunRequest) -> dict[str, Any]:
    from lab.cloud import dry_run_cloud_estimate

    return dry_run_cloud_estimate(**payload.model_dump())


@app.post("/api/cloud/smoke-preview")
def api_cloud_smoke_preview() -> dict[str, Any]:
    from lab.cloud import prepare_smoke_job_preview

    try:
        return prepare_smoke_job_preview()
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


class CloudConfirmRequest(BaseModel):
    confirm_token: str


@app.post("/api/cloud/jobs/{job_id}/confirm")
def api_confirm_cloud_job(job_id: str, payload: CloudConfirmRequest) -> Job:
    from lab.cloud import confirm_and_enqueue_cloud_job

    try:
        return confirm_and_enqueue_cloud_job(job_id=job_id, confirm_token=payload.confirm_token)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SettingsUpdateRequest(BaseModel):
    monthly_budget_usd: Optional[float] = None
    skypilot_autostop_minutes: Optional[int] = None
    min_free_disk_gb: Optional[float] = None
    contamination_threshold: Optional[float] = None
    nightly_sync_enabled: Optional[bool] = None
    agpl_plugins_enabled: Optional[bool] = None


@app.get("/api/settings")
def get_settings_api(session: Session = Depends(get_session)) -> dict[str, Any]:
    rows = session.exec(select(AppSetting)).all()
    cfg = {r.key: json.loads(r.value_json) for r in rows}
    return {"settings": cfg, "secrets": secret_inventory(), "mlflow_url": settings.mlflow_url}


@app.patch("/api/settings")
def patch_settings_api(payload: SettingsUpdateRequest) -> dict[str, Any]:
    updates = payload.model_dump(exclude_none=True)
    for k, v in updates.items():
        set_app_setting(k, v)
    return {"ok": True, "updated": updates, "current": get_app_setting("monthly_budget_usd")}


class SecretSetRequest(BaseModel):
    key: str
    value: str


@app.post("/api/settings/secrets")
def set_secret_api(payload: SecretSetRequest) -> dict[str, Any]:
    if payload.key not in KNOWN_SECRETS:
        raise HTTPException(status_code=400, detail=f"Unknown secret key: {payload.key}")
    if not payload.value.strip():
        raise HTTPException(status_code=400, detail="Secret value cannot be empty")
    stored = set_keychain_secret(payload.key, payload.value.strip())
    if not stored:
        raise HTTPException(status_code=500, detail="Failed storing secret in macOS Keychain")
    return {"ok": True, "key": payload.key, "source": "keychain", "secrets": secret_inventory()}


# --- Phase 7: Quantization, Exports, Local OpenAI-Compatible Endpoint, & AGPL Plugin Boundary ---


class QuantizeRequest(BaseModel):
    version_id: str
    quant_format: str = "gguf-Q4_K_M"
    auto_eval: bool = True


@app.post("/api/surgery/quantize")
def api_quantize_version(payload: QuantizeRequest) -> Job:
    from lab.surgery import enqueue_quantize_job

    try:
        return enqueue_quantize_job(
            version_id=payload.version_id,
            quant_format=payload.quant_format,
            auto_eval=payload.auto_eval,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class LmStudioExportRequest(BaseModel):
    version_id: str
    load_now: bool = False


@app.post("/api/exports/lmstudio")
def api_export_lmstudio(payload: LmStudioExportRequest) -> dict[str, Any]:
    from lab.surgery import export_to_lmstudio

    try:
        return export_to_lmstudio(version_id=payload.version_id, load_now=payload.load_now)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class LmStudioChatRequest(BaseModel):
    identifier: str
    prompt: str
    max_tokens: int = 96


@app.post("/api/exports/lmstudio/chat")
def api_chat_lmstudio(payload: LmStudioChatRequest) -> dict[str, Any]:
    from lab.surgery import chat_via_lmstudio

    try:
        return chat_via_lmstudio(
            identifier=payload.identifier,
            prompt=payload.prompt,
            max_tokens=payload.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class OllamaExportRequest(BaseModel):
    version_id: str
    tag: Optional[str] = None


@app.post("/api/exports/ollama")
def api_export_ollama(payload: OllamaExportRequest) -> dict[str, Any]:
    from lab.surgery import export_to_ollama

    try:
        return export_to_ollama(version_id=payload.version_id, register_tag=payload.tag)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class HfPrepareRequest(BaseModel):
    version_id: str
    repo_id: str
    private: bool = True
    custom_card: Optional[str] = None


@app.post("/api/exports/hf/prepare")
def api_prepare_hf_push(payload: HfPrepareRequest) -> dict[str, Any]:
    from lab.surgery import prepare_hf_push

    try:
        return prepare_hf_push(
            version_id=payload.version_id,
            repo_id=payload.repo_id,
            private=payload.private,
            custom_card=payload.custom_card,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/exports/pipeline")
def api_exports_pipeline() -> dict[str, Any]:
    from lab.surgery import get_distribution_pipeline

    return get_distribution_pipeline()


class BuildMatrixRequest(BaseModel):
    source_version_id: str
    quant_formats: list[str]
    auto_eval: bool = True
    force_rebuild: bool = False


@app.post("/api/exports/build-matrix")
def api_build_matrix(payload: BuildMatrixRequest) -> dict[str, Any]:
    from lab.surgery import enqueue_build_matrix

    try:
        return enqueue_build_matrix(
            source_version_id=payload.source_version_id,
            quant_formats=payload.quant_formats,
            auto_eval=payload.auto_eval,
            force_rebuild=payload.force_rebuild,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class PackageReleaseRequest(BaseModel):
    version_id: str
    release_slug: Optional[str] = None
    hf_namespace: str = "local-lab"


@app.post("/api/exports/package-release")
def api_package_release(payload: PackageReleaseRequest) -> dict[str, Any]:
    from lab.surgery import package_release_bundle

    try:
        return package_release_bundle(
            version_id=payload.version_id,
            release_slug=payload.release_slug,
            hf_namespace=payload.hf_namespace,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/exports/lmstudio/status")
def api_lmstudio_status() -> dict[str, Any]:
    from lab.surgery import get_lmstudio_live_status

    return get_lmstudio_live_status()


@app.post("/api/settings/verify-hf")
def api_verify_hf_token() -> dict[str, Any]:
    from huggingface_hub import HfApi
    from lab.secrets import get_secret

    tok = get_secret("HF_TOKEN")
    if not tok:
        return {"connected": False, "reason": "No HF_TOKEN stored yet"}
    try:
        who = HfApi(token=tok).whoami()
        role = (
            who.get("auth", {})
            .get("accessToken", {})
            .get("role", "authenticated")
        )
        return {
            "connected": True,
            "username": who.get("name"),
            "fullname": who.get("fullname"),
            "role": role,
        }
    except Exception as exc:
        return {"connected": False, "reason": str(exc)}


@app.get("/api/setup-guide")
def api_setup_guide() -> dict[str, Any]:
    """Comprehensive plain-English readiness & connection diagnostic for the Settings hub."""
    import subprocess as _sp
    import httpx as _httpx
    from lab.config import ENGINES_DIR, free_disk_gb
    from lab.secrets import get_secret, secret_inventory
    from lab.surgery import DOCKER_BIN, LLAMA_CPP_IMAGE, get_lmstudio_live_status

    lms = get_lmstudio_live_status()

    ollama_installed = Path("/usr/local/bin/ollama").exists()
    ollama_running = False
    try:
        r = _httpx.get("http://127.0.0.1:11434/api/tags", timeout=1.2)
        ollama_running = r.status_code == 200
    except Exception:
        ollama_running = False

    xcode_ok = False
    try:
        p = _sp.run(
            ["/usr/bin/make", "--version"],
            stdin=_sp.DEVNULL,
            capture_output=True,
            timeout=1.5,
            check=False,
        )
        xcode_ok = p.returncode == 0
    except Exception:
        xcode_ok = False

    gguf_compiler_ready = False
    try:
        p2 = _sp.run(
            [DOCKER_BIN, "image", "inspect", LLAMA_CPP_IMAGE],
            stdin=_sp.DEVNULL,
            capture_output=True,
            timeout=3.0,
            check=False,
        )
        gguf_compiler_ready = p2.returncode == 0
    except Exception:
        gguf_compiler_ready = False

    engines_ready = {
        eng: (ENGINES_DIR / eng / ".venv" / "bin" / "python").exists()
        for eng in ("mlx", "litgpt", "eval", "surgery", "cloud")
    }

    hf_set = bool(get_secret("HF_TOKEN"))
    cloud_providers = [
        name
        for key, name in (
            ("RUNPOD_API_KEY", "RunPod"),
            ("LAMBDA_API_KEY", "Lambda Cloud"),
            ("VAST_API_KEY", "Vast.ai"),
        )
        if get_secret(key)
    ]

    return {
        "local_stack": {
            "ready_now": all(engines_ready.values()) and gguf_compiler_ready,
            "engines": engines_ready,
            "gguf_compiler_ready": gguf_compiler_ready,
            "free_disk_gb": free_disk_gb(),
            "mac_train_limit_note": "Apple M1 (16 GB unified memory) trains models up to ~8B in 4-bit QLoRA locally at $0/hr.",
            "xcode_license_agreed": xcode_ok,
        },
        "huggingface": {
            "configured": hf_set,
            "token_url": "https://huggingface.co/settings/tokens",
            "what_works_without_it": "Pulling 500+ public models (Gemma 4, Muse Glimmer, Qwen 3.5, SmolLM) & public datasets works right now without a token.",
            "what_needs_it": "Required only to download gated models (like Meta Llama / MedGemma) or to publish your trained models to your Hugging Face profile.",
        },
        "cloud_gpus": {
            "configured": len(cloud_providers) > 0,
            "connected_providers": cloud_providers,
            "what_needs_it": "Required only when training large 12B–70B+ models (such as Meta Muse Glimmer 30B at ~$0.39/hr on an A40 48GB) that exceed 16 GB Mac RAM.",
            "runpod_url": "https://www.runpod.io/console/user/settings",
            "lambda_url": "https://cloud.lambdalabs.com/api-keys",
        },
        "companions": {
            "lmstudio": lms,
            "ollama": {
                "installed": ollama_installed,
                "server_running": ollama_running,
                "url": "http://127.0.0.1:11434",
            },
            "mlflow": {
                "url": settings.mlflow_url,
            },
            "openai_local_api": {
                "url": "http://localhost:3333/v1",
            },
        },
        "secrets": secret_inventory(),
    }


class HfConfirmRequest(BaseModel):
    version_id: str
    confirm_token: str


@app.post("/api/exports/hf/confirm")
def api_confirm_hf_push(payload: HfConfirmRequest) -> dict[str, Any]:
    from lab.surgery import confirm_hf_push

    try:
        return confirm_hf_push(version_id=payload.version_id, confirm_token=payload.confirm_token)
    except PermissionError as exc:
        raise HTTPException(status_code=403, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/plugins/agpl")
def api_agpl_plugin_status() -> dict[str, Any]:
    from lab.surgery import get_agpl_plugin_status

    return get_agpl_plugin_status()


@app.get("/v1/models")
def openai_list_models(session: Session = Depends(get_session)) -> dict[str, Any]:
    mvs = list(session.exec(select(ModelVersion).order_by(col(ModelVersion.created_at).desc())).all())
    return {
        "object": "list",
        "data": [
            {
                "id": mv.id,
                "object": "model",
                "owned_by": "model-lab",
                "name": mv.name,
                "stage": mv.stage,
                "quant_format": mv.quant_format,
            }
            for mv in mvs
            if mv.local_path
        ],
    }


class OpenAiMessage(BaseModel):
    role: str
    content: str


class OpenAiChatRequest(BaseModel):
    model: str
    messages: list[OpenAiMessage]
    max_tokens: int = 128
    temperature: float = 0.7


@app.post("/v1/chat/completions")
def openai_chat_completions(payload: OpenAiChatRequest) -> dict[str, Any]:
    import time as _time
    import uuid as _uuid
    from lab.training import generate_from_version

    user_msgs = [m.content for m in payload.messages if m.role == "user"]
    prompt = user_msgs[-1] if user_msgs else (payload.messages[-1].content if payload.messages else "")
    try:
        gen = generate_from_version(
            version_id=payload.model,
            prompt=prompt,
            max_tokens=payload.max_tokens,
            temperature=payload.temperature,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "id": f"chatcmpl-{_uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(_time.time()),
        "model": payload.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": gen["response"]},
                "finish_reason": "stop",
            }
        ],
        "usage": {"latency_ms": gen["latency_ms"]},
    }


# --- Model Specializer Autopilot, Schema Doctor, APO Prompt Baseline & Independent Auditor ---


class SpecializerAnalyzeRequest(BaseModel):
    dataset_id: str
    goal: str = ""
    base_version_id: Optional[str] = None


@app.post("/api/specializer/analyze")
def api_specializer_analyze(payload: SpecializerAnalyzeRequest) -> dict[str, Any]:
    from lab.specializer import inspect_dataset_for_specialization

    try:
        return inspect_dataset_for_specialization(
            dataset_id=payload.dataset_id,
            goal=payload.goal,
            base_version_id=payload.base_version_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SpecializerHealRequest(BaseModel):
    dataset_id: str
    label_mapping: Optional[dict[str, str]] = None
    max_context_tokens: int = 4096
    balance_minority: bool = False


@app.post("/api/specializer/heal-dataset")
def api_specializer_heal(payload: SpecializerHealRequest) -> Dataset:
    from lab.specializer import heal_dataset_schema

    try:
        return heal_dataset_schema(
            dataset_id=payload.dataset_id,
            label_mapping=payload.label_mapping,
            max_context_tokens=payload.max_context_tokens,
            balance_minority=payload.balance_minority,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SpecializerApoRequest(BaseModel):
    version_id: str
    dataset_id: str
    goal: str = ""
    max_eval_samples: int = 10


@app.post("/api/specializer/apo")
def api_specializer_apo(payload: SpecializerApoRequest) -> dict[str, Any]:
    from lab.specializer import run_apo_baseline

    try:
        return run_apo_baseline(
            version_id=payload.version_id,
            dataset_id=payload.dataset_id,
            goal=payload.goal,
            max_eval_samples=payload.max_eval_samples,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


class SpecializerRunRequest(BaseModel):
    dataset_id: str
    base_version_id: str
    goal: str = ""
    run_sft: bool = True
    auto_heal: bool = False
    sft_steps: int = 25
    max_eval_samples: int = 10


@app.post("/api/specializer/run")
def api_specializer_run(payload: SpecializerRunRequest) -> Job:
    from lab.specializer import enqueue_specializer_job

    try:
        return enqueue_specializer_job(**payload.model_dump())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
