"""Hugging Face Hub trainable model registry sync, starter shelf selector, and pull worker."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from typing import Any, Optional

from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import GatedRepoError, HfHubHTTPError
from sqlmodel import select

from lab.arch_discovery import MODEL_TYPE_TO_CAUSAL_LM, build_supported_architecture_map
from lab.config import MODELS_DIR, RUNTIME_DIR, assert_disk_headroom
from lab.db import session_scope
from lab.estimator import evaluate_model_targets
from lab.models import Job, Model, ModelVersion, utcnow
from lab.secrets import get_secret
from lab.worker import append_job_log

COMMERCIAL_OK_LICENSES = {
    "apache-2.0",
    "mit",
    "bsd-3-clause",
    "bsd-2-clause",
    "bsd",
    "cc-by-4.0",
    "cc0-1.0",
    "unlicense",
    "isc",
    "openrail",
    "bigscience-bloom-rail-1.0",
    "qwen",
    "llama3.1",
    "llama3.2",
    "llama3",
    "gemma",
    "tongyi-qianwen",
}

NON_TRAINABLE_REPO_SUFFIXES = (
    "-gguf",
    "_gguf",
    ".gguf",
    "-awq",
    "-gptq",
    "-exl2",
    "-openvino",
    "-onnx",
)

DEFAULT_CONTEXT_BY_FAMILY = {
    "muse": 131072,
    "gemma": 131072,
    "medgemma": 131072,
    "qwen3": 131072,
    "qwen2": 32768,
    "llama": 131072,
    "mistral": 32768,
    "phi": 16384,
    "smollm3": 32768,
    "smollm2": 8192,
    "smollm": 8192,
    "deepseek": 65536,
    "olmo2": 4096,
    "granite": 8192,
    "gpt_neox": 2048,
}


def _infer_params_b(model_id: str, safetensors_meta: Any, tags: list[str]) -> tuple[float, int]:
    if safetensors_meta is not None:
        total = getattr(safetensors_meta, "total", None)
        if total is None and isinstance(safetensors_meta, dict):
            total = safetensors_meta.get("total")
        if isinstance(total, (int, float)) and total > 1_000_000:
            exact = int(total)
            return round(exact / 1e9, 4), exact

    hay = f"{model_id} {' '.join(tags)}"
    moe = re.search(r"(\d+)\s*x\s*(\d+(?:\.\d+)?)\s*([bB])", hay)
    if moe:
        approx_b = float(moe.group(1)) * float(moe.group(2)) * 0.75
        return round(approx_b, 3), int(approx_b * 1e9)

    # Support effective-param naming like E2B, E4B (Gemma 3n / Gemma 4) as well as 135M, 7B, 26B-A4B
    m = re.search(r"(?:^|[-_/ ])[eE]?(\d+(?:\.\d+)?)\s*([bBmM])(?:$|[-_/ ])", hay)
    if m:
        num = float(m.group(1))
        unit = m.group(2).upper()
        params_b = num if unit == "B" else (num / 1000.0)
        if 0.005 <= params_b <= 1000.0:
            return round(params_b, 4), int(params_b * 1e9)
    return 0.0, 0


def _infer_family(model_id: str, model_type: str) -> str:
    low = model_id.lower()
    for fam in (
        "muse-glimmer",
        "muse_glimmer",
        "muse-spark",
        "muse_spark",
        "medgemma",
        "gemma-4",
        "gemma4",
        "gemma-3",
        "gemma-2",
        "gemma",
        "qwen3.5",
        "qwen3_5",
        "qwen3",
        "qwen2.5",
        "qwen2",
        "llama-4",
        "llama-3.3",
        "llama-3.2",
        "llama-3.1",
        "llama",
        "smollm3",
        "smollm2",
        "smollm",
        "deepseek-r1",
        "deepseek",
        "mistral",
        "mixtral",
        "phi-4",
        "phi-3",
        "phi",
        "tinyllama",
        "pythia",
        "olmo",
        "granite",
        "starcoder",
        "falcon",
        "stablelm",
    ):
        if fam in low:
            norm = fam.replace(".", "_").replace("-", "_")
            if norm == "gemma4":
                return "gemma_4"
            return norm
    return model_type or "other"


def _classify_semantic_tags(model_id: str, raw_tags: list[str], base_model: Optional[str]) -> list[str]:
    low = f"{model_id} {' '.join(raw_tags)}".lower()
    semantic: list[str] = []
    if any(k in low for k in ("abliterated", "heretic", "uncensored", "ortho", "dealigned")):
        semantic.append("abliterated")
    if any(k in low for k in ("merge", "mergekit", "slerp", "ties", "dare", "franken")):
        semantic.append("merge")
    if any(
        re.search(rf"(?:^|[-_/]){kw}(?:$|[-_/0-9])", model_id.lower())
        for kw in ("instruct", "chat", "it", "sft", "dpo")
    ) or "conversational" in raw_tags:
        semantic.append("instruct")
    if not semantic or ("instruct" not in semantic and "merge" not in semantic):
        if "base" not in semantic:
            semantic.insert(0, "base")
    if base_model and "instruct" not in semantic and "merge" not in semantic and "abliterated" not in semantic:
        pass
    return semantic


def _extract_license(raw_tags: list[str], card_data: Any) -> tuple[str, bool]:
    lic = None
    if isinstance(card_data, dict):
        lic = card_data.get("license")
    elif card_data is not None:
        lic = getattr(card_data, "license", None)
    if isinstance(lic, list) and lic:
        lic = lic[0]
    if not lic:
        for t in raw_tags:
            if t.startswith("license:"):
                lic = t.split(":", 1)[1]
                break
    norm = str(lic or "unknown").strip().lower()
    comm_ok = norm in COMMERCIAL_OK_LICENSES and "nc" not in norm
    return norm, comm_ok


def _extract_base_model(raw_tags: list[str], card_data: Any) -> Optional[str]:
    bm = None
    if isinstance(card_data, dict):
        bm = card_data.get("base_model")
    elif card_data is not None:
        bm = getattr(card_data, "base_model", None)
    if isinstance(bm, list):
        bm = bm[0] if bm else None
    if not bm:
        for t in raw_tags:
            if t.startswith("base_model:") and not t.startswith("base_model:quantized:") and not t.startswith("base_model:adapter:"):
                parts = t.split(":")
                bm = parts[-1]
                break
    return str(bm) if bm else None


def _check_existing_hf_snapshot(model_id: str) -> Optional[str]:
    local_dir = MODELS_DIR / model_id.replace("/", "--")
    if local_dir.exists() and (local_dir / "config.json").exists():
        return str(local_dir)
    lms_candidate = Path(os.path.expanduser("~/.lmstudio/models")) / model_id
    if lms_candidate.exists() and (lms_candidate / "config.json").exists() and any(lms_candidate.glob("*.safetensors")):
        return str(lms_candidate)
    hf_hub_cache = Path(os.path.expanduser("~/.cache/huggingface/hub"))
    repo_cache = hf_hub_cache / f"models--{model_id.replace('/', '--')}" / "snapshots"
    if repo_cache.exists():
        for snap in sorted(repo_cache.iterdir(), reverse=True):
            if (snap / "config.json").exists() and any(snap.glob("*.safetensors")):
                return str(snap)
    return None


def _starter_tier(params_b: float) -> Optional[str]:
    if 0.05 <= params_b < 0.36:
        return "~100M"
    if 0.36 <= params_b < 0.90:
        return "0.5B"
    if 0.90 <= params_b <= 4.50:
        return "1-4B"
    if 4.50 < params_b <= 9.50:
        return "7-8B"
    return None


def sync_registry(limit_global: int = 220) -> dict[str, Any]:
    """Sync 200+ trainable models dynamically from HF Hub filtered by live engine architectures."""
    arch_map = build_supported_architecture_map()
    arch_to_engines: dict[str, list[str]] = arch_map["arch_to_engines"]
    mt_to_engines: dict[str, list[str]] = arch_map["model_type_to_engines"]

    token = get_secret("HF_TOKEN")
    api = HfApi(token=token or None)
    expand_fields = [
        "safetensors",
        "config",
        "cardData",
        "tags",
        "gated",
        "downloads",
        "likes",
        "lastModified",
    ]

    seen_infos: dict[str, Any] = {}

    # 1. Global top-downloaded generative models (text-generation + multimodal text-capable)
    for pipeline in ("text-generation", "image-text-to-text", "any-to-any"):
        lim = limit_global if pipeline == "text-generation" else 80
        try:
            for info in api.list_models(
                filter=pipeline,
                sort="downloads",
                limit=lim,
                expand=expand_fields,
            ):
                seen_infos.setdefault(info.id, info)
        except Exception:
            continue

    # 2. Per-discovered-model_type passes across all modern engine architectures
    priority_types = [
        mt
        for mt in (
            "muse_glimmer",
            "gemma4",
            "gemma4_unified",
            "gemma3",
            "gemma2",
            "qwen3_5",
            "qwen3",
            "qwen2",
            "llama4",
            "llama",
            "smollm3",
            "mistral3",
            "mistral",
            "phi3",
            "deepseek_v3",
            "gpt_neox",
            "olmo2",
            "granite",
        )
        if mt in mt_to_engines
    ]
    for mt in priority_types:
        try:
            for info in api.list_models(
                filter=mt,
                sort="downloads",
                limit=30,
                expand=expand_fields,
            ):
                seen_infos.setdefault(info.id, info)
        except Exception:
            continue

    # 3. Frontier 2025-2026 model families + small trainable base/instruct/medical/abliterated tiers
    for query in (
        "meta-models/Muse-Glimmer",
        "mlx-community/Muse-Glimmer",
        "unsloth/Muse-Glimmer",
        "google/gemma-4",
        "mlx-community/gemma-4",
        "gemma-4-E4B-it-ultra-uncensored-heretic-MLX",
        "gemma-4-E2B-Heretic-Uncensored-mlx",
        "google/medgemma",
        "Qwen/Qwen3.5",
        "Qwen/Qwen3-",
        "Fable-5",
        "meta-llama/Llama-4",
        "meta-llama/Llama-3.2",
        "HuggingFaceTB/SmolLM3",
        "HuggingFaceTB/SmolLM2",
        "deepseek-ai/DeepSeek-R1-Distill",
        "microsoft/Phi-4",
        "0.5B",
        "135M",
        "abliterated",
    ):
        try:
            for info in api.list_models(
                search=query,
                sort="downloads",
                limit=25,
                expand=expand_fields,
            ):
                seen_infos.setdefault(info.id, info)
        except Exception:
            continue

    synced_models: list[Model] = []
    for model_id, info in seen_infos.items():
        low_id = model_id.lower()
        if any(low_id.endswith(suf) for suf in NON_TRAINABLE_REPO_SUFFIXES):
            continue
        raw_tags = list(getattr(info, "tags", None) or [])
        if any(t in ("gguf", "awq", "gptq", "onnx") for t in raw_tags) and "safetensors" not in raw_tags and "mlx" not in raw_tags:
            continue

        cfg = getattr(info, "config", None) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        archs = cfg.get("architectures") or []
        arch = archs[0] if isinstance(archs, list) and archs else None
        model_type = str(cfg.get("model_type") or "").lower()
        if not model_type:
            for t in raw_tags:
                if t.lower() in mt_to_engines:
                    model_type = t.lower()
                    break
        if not arch and model_type:
            arch = MODEL_TYPE_TO_CAUSAL_LM.get(model_type)

        engines = set()
        if arch and arch in arch_to_engines:
            engines.update(arch_to_engines[arch])
        if model_type and model_type in mt_to_engines:
            engines.update(mt_to_engines[model_type])
        if not engines:
            continue

        params_b, params_exact = _infer_params_b(
            model_id, getattr(info, "safetensors", None), raw_tags
        )
        if params_b <= 0.0:
            continue

        family = _infer_family(model_id, model_type)
        ctx = DEFAULT_CONTEXT_BY_FAMILY.get(family.split("_")[0], 4096)
        lic, comm_ok = _extract_license(raw_tags, getattr(info, "card_data", None))
        gated_raw = getattr(info, "gated", False)
        gated = bool(gated_raw)
        gated_url = f"https://huggingface.co/{model_id}" if gated else None
        base_model = _extract_base_model(raw_tags, getattr(info, "card_data", None))
        sem_tags = _classify_semantic_tags(model_id, raw_tags, base_model)

        mem_est, fit_targets, fits_mac = evaluate_model_targets(
            params_b=params_b, context_length=ctx
        )
        last_mod = getattr(info, "last_modified", None)
        updated_str = last_mod.isoformat() if hasattr(last_mod, "isoformat") else (str(last_mod) if last_mod else None)

        existing_path = _check_existing_hf_snapshot(model_id)

        rec = Model(
            id=model_id,
            family=family,
            params_b=params_b,
            params_exact=params_exact,
            architecture=arch or f"{model_type}:CausalLM",
            context_length=ctx,
            license=lic,
            commercial_ok=comm_ok,
            gated=gated,
            gated_license_url=gated_url,
            downloads=int(getattr(info, "downloads", 0) or 0),
            likes=int(getattr(info, "likes", 0) or 0),
            hf_updated_at=updated_str,
            base_model=base_model,
            tags_json=json.dumps(sem_tags),
            supported_engines_json=json.dumps(sorted(engines)),
            memory_estimates_json=json.dumps(mem_est),
            fits_targets_json=json.dumps(fit_targets),
            fits_mac=fits_mac,
            is_starter=False,
            starter_tier=None,
            pulled_status="pulled" if existing_path else "not_pulled",
            pull_progress=1.0 if existing_path else 0.0,
            local_path=existing_path,
            synced_at=utcnow(),
        )
        synced_models.append(rec)

    # Algorithmic Starter Shelf: best non-gated base model per (family_root, tier)
    best_starters: dict[tuple[str, str], Model] = {}
    for m in synced_models:
        tier = _starter_tier(m.params_b)
        if not tier or m.gated:
            continue
        m_tags = json.loads(m.tags_json)
        if "base" not in m_tags or "abliterated" in m_tags or "merge" in m_tags:
            continue
        if "mlx-community" in m.id.lower() or "unsloth/" in m.id.lower():
            continue
        fam_root = m.family.split("_")[0]
        key = (fam_root, tier)
        prev = best_starters.get(key)
        if prev is None or m.downloads > prev.downloads:
            best_starters[key] = m

    for (_, tier), m in best_starters.items():
        m.is_starter = True
        m.starter_tier = tier

    with session_scope() as session:
        for m in synced_models:
            existing = session.get(Model, m.id)
            if existing is not None:
                if existing.pulled_status == "pulled" and existing.local_path:
                    m.pulled_status = "pulled"
                    m.pull_progress = 1.0
                    m.local_path = existing.local_path
            session.merge(m)
        session.commit()

    # Also auto-discover & index trainable safetensors/MLX models already present in ~/.lmstudio/models
    local_discovered = discover_and_register_local_mac_models(auto_link_safetensors=True)

    return {
        "synced_count": len(synced_models),
        "starters_count": len(best_starters),
        "local_mac_models": len(local_discovered),
        "architecture_map": arch_map["engine_type_counts"],
    }


def preflight_pull_check(model_id: str) -> dict[str, Any]:
    """Verify disk headroom and gated HF license accessibility before pulling."""
    token = get_secret("HF_TOKEN")
    api = HfApi(token=token or None)
    with session_scope() as session:
        db_model = session.get(Model, model_id)
        est_gb = max((db_model.params_b * 2.2) if db_model else 0.5, 0.3)

    assert_disk_headroom(extra_needed_gb=est_gb)

    try:
        info = api.model_info(model_id, files_metadata=True)
    except GatedRepoError as exc:
        lic = db_model.license if db_model else "gated"
        raise PermissionError(
            f"Model '{model_id}' is gated (license: {lic}). "
            f"Accept the license terms on Hugging Face at https://huggingface.co/{model_id} "
            f"and configure HF_TOKEN in Settings (or `lab secrets set HF_TOKEN`)."
        ) from exc
    except HfHubHTTPError as exc:
        status = getattr(exc.response, "status_code", None)
        if status in (401, 403):
            lic = db_model.license if db_model else "gated"
            raise PermissionError(
                f"Access denied for gated model '{model_id}' (HTTP {status}, license: {lic}). "
                f"Please accept the license at https://huggingface.co/{model_id} and set a valid HF_TOKEN."
            ) from exc
        raise

    if getattr(info, "gated", False) and not token:
        lic = db_model.license if db_model else "gated"
        raise PermissionError(
            f"Model '{model_id}' requires accepting the '{lic}' license at https://huggingface.co/{model_id} "
            f"and setting HF_TOKEN (`lab secrets set HF_TOKEN`)."
        )

    siblings = list(getattr(info, "siblings", None) or [])
    has_safetensors = any(s.rfilename.endswith(".safetensors") for s in siblings)
    selected_files: list[tuple[str, int]] = []
    for s in siblings:
        fn = s.rfilename
        low = fn.lower()
        if low.startswith(".") or "/." in low:
            continue
        if has_safetensors and (low.endswith(".bin") or low.endswith(".msgpack") or low.endswith(".h5") or low.endswith(".ot")):
            continue
        if low.endswith((".json", ".txt", ".model", ".tiktoken", ".safetensors", ".jinja", ".py")):
            selected_files.append((fn, int(getattr(s, "size", 0) or 0)))

    total_bytes = sum(sz for _, sz in selected_files)
    return {
        "model_id": model_id,
        "files": selected_files,
        "total_bytes": total_bytes,
    }


def _hf_cache_blobs_dir(model_id: str) -> Path:
    hf_home = Path(os.getenv("HF_HOME", os.path.expanduser("~/.cache/huggingface")))
    hub_dir = Path(os.getenv("HUGGINGFACE_HUB_CACHE", str(hf_home / "hub")))
    return hub_dir / f"models--{model_id.replace('/', '--')}" / "blobs"


def _measure_hf_cache_bytes(model_id: str) -> int:
    """Sum completed + `.incomplete` bytes already downloaded in HF cache for `model_id`."""
    blobs_dir = _hf_cache_blobs_dir(model_id)
    if not blobs_dir.exists():
        return 0
    total = 0
    for f in blobs_dir.iterdir():
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            continue
    return total


def _detect_mac_format_warning(model_id: str) -> Optional[str]:
    low = model_id.lower()
    if "nvfp4" in low:
        return (
            "Heads-up: NVFP4 is an NVIDIA Blackwell GPU-only quantization (ModelOpt TensorRT). "
            "Apple Silicon M1 MLX cannot execute NVFP4 tensors locally—choose an MLX-4bit or BF16 repo for Mac."
        )
    if "-fp8" in low or low.endswith("fp8"):
        return (
            "Heads-up: FP8 weights target NVIDIA Hopper/Ada GPUs. "
            "For Apple Silicon M1, prefer MLX-4bit, MLX-8bit, or standard BF16 safetensors."
        )
    return None


def _is_pid_alive(pid: Optional[int]) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def pause_or_cancel_pull(model_id: str, delete_partial: bool = False) -> dict[str, Any]:
    """Pause (preserving cached `.incomplete` bytes for instant resume) or cancel & purge an active pull."""
    import shutil

    cancelled_jobs: list[str] = []
    with session_scope() as session:
        active_jobs = list(
            session.exec(
                select(Job).where(
                    Job.model_id == model_id,
                    Job.job_type == "pull",
                    Job.status.in_(["queued", "running"]),
                )
            ).all()
        )
        for j in active_jobs:
            j.status = "cancelled"
            j.finished_at = utcnow()
            session.add(j)
            cancelled_jobs.append(j.id)

        m = session.get(Model, model_id)
        cached_b = _measure_hf_cache_bytes(model_id)
        if delete_partial:
            blobs_dir = _hf_cache_blobs_dir(model_id)
            if blobs_dir.exists():
                for item in blobs_dir.glob("*.incomplete"):
                    try:
                        item.unlink()
                    except OSError:
                        pass
            if blobs_dir.parent.exists() and (not m or m.pulled_status != "pulled"):
                shutil.rmtree(blobs_dir.parent, ignore_errors=True)
            cached_b = 0

        if m and m.pulled_status != "pulled":
            if delete_partial or cached_b == 0:
                m.pulled_status = "not_pulled"
                m.pull_progress = 0.0
            else:
                m.pulled_status = "paused"
            m.pull_error = None
            session.add(m)
        session.commit()

    return {
        "ok": True,
        "model_id": model_id,
        "status": "not_pulled" if (delete_partial or cached_b == 0) else "paused",
        "cached_gb": round(cached_b / (1024**3), 2),
        "cancelled_jobs": cancelled_jobs,
    }


def start_pull_job(model_id: str) -> Job:
    """Validate preflight (including gated license check) and enqueue (or resume) RQ pull job."""
    plan = preflight_pull_check(model_id)
    total_bytes = max(int(plan["total_bytes"]), 1)
    cached_bytes = min(_measure_hf_cache_bytes(model_id), total_bytes)
    initial_prog = round(max(0.01, min(0.98, cached_bytes / total_bytes)), 3) if cached_bytes > 0 else 0.01

    with session_scope() as session:
        # If there is already a live pull job with a live PID, return it instead of duplicating
        existing_running = list(
            session.exec(
                select(Job).where(
                    Job.model_id == model_id,
                    Job.job_type == "pull",
                    Job.status.in_(["queued", "running"]),
                )
            ).all()
        )
        for ej in existing_running:
            if ej.status == "running" and _is_pid_alive(ej.pid):
                return ej
            if ej.status == "running" and not _is_pid_alive(ej.pid):
                ej.status = "cancelled"
                ej.error_message = "Superseded by resumed pull job"
                session.add(ej)

        m = session.get(Model, model_id)
        if m:
            m.pulled_status = "pulling"
            m.pull_progress = initial_prog
            m.pull_error = None
            session.add(m)
        job = Job(
            name=f"Pull {model_id}",
            job_type="pull",
            model_id=model_id,
            engine="hf-hub",
            compute_target="local-cpu",
            status="queued",
            progress=initial_prog,
            latest_metrics_json=json.dumps(
                {
                    "source": "Hugging Face Hub",
                    "source_url": f"https://huggingface.co/{model_id}",
                    "downloaded_mb": round(cached_bytes / (1024**2), 1),
                    "total_mb": round(total_bytes / (1024**2), 1),
                    "downloaded_gb": round(cached_bytes / (1024**3), 2),
                    "total_gb": round(total_bytes / (1024**3), 2),
                    "resumed_from_cache": cached_bytes > 1024 * 1024,
                }
            ),
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    from lab.worker import execute_job, get_queue

    q = get_queue()
    rq_job = q.enqueue(execute_job, job.id, job_timeout=7200)
    with session_scope() as session:
        db_job = session.get(Job, job.id)
        if db_job:
            db_job.rq_job_id = rq_job.id
            session.add(db_job)
            session.commit()
            session.refresh(db_job)
            return db_job
    return job


def _download_file_monitored(
    job_id: str,
    model_id: str,
    rfilename: str,
    fsize: int,
    idx: int,
    total_files: int,
    prior_completed_bytes: int,
    total_bytes: int,
    token: Optional[str],
) -> Optional[Path]:
    """Download one HF file in a cancelable child subprocess while updating live byte-accurate progress, MB/s, and ETA."""
    import subprocess
    import sys
    import time

    # Small metadata files (< 15 MB) download directly in <1s
    if fsize < 15 * 1024 * 1024:
        p = Path(hf_hub_download(repo_id=model_id, filename=rfilename, token=token))
        return p

    out_holder = RUNTIME_DIR / f"pull_path_{job_id}.txt"
    if out_holder.exists():
        out_holder.unlink()

    child_code = (
        "import os, sys\n"
        "from huggingface_hub import hf_hub_download\n"
        "repo_id, filename, out_path = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "tok = os.environ.get('LAB_PULL_HF_TOKEN') or None\n"
        "p = hf_hub_download(repo_id=repo_id, filename=filename, token=tok)\n"
        "open(out_path, 'w', encoding='utf-8').write(str(p))\n"
    )
    child_env = os.environ.copy()
    if token:
        child_env["LAB_PULL_HF_TOKEN"] = token

    proc = subprocess.Popen(
        [sys.executable, "-c", child_code, model_id, rfilename, str(out_holder)],
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    last_bytes = max(_measure_hf_cache_bytes(model_id), prior_completed_bytes)
    last_t = time.monotonic()
    ema_speed_bps = 0.0

    while proc.poll() is None:
        time.sleep(1.2)
        now_t = time.monotonic()
        dt = max(now_t - last_t, 0.2)
        cur_bytes = min(max(_measure_hf_cache_bytes(model_id), prior_completed_bytes), total_bytes)
        delta_b = max(cur_bytes - last_bytes, 0)
        inst_bps = delta_b / dt
        if inst_bps > 0:
            ema_speed_bps = inst_bps if ema_speed_bps <= 0 else (0.35 * inst_bps + 0.65 * ema_speed_bps)
        last_bytes = cur_bytes
        last_t = now_t

        prog = round(min(0.992, max(0.01, cur_bytes / total_bytes)), 4)
        speed_mb_s = round(ema_speed_bps / (1024**2), 2) if ema_speed_bps > 0 else 0.0
        rem_bytes = max(total_bytes - cur_bytes, 0)
        eta_sec = int(rem_bytes / ema_speed_bps) if ema_speed_bps > 64 * 1024 else None

        with session_scope() as session:
            j = session.get(Job, job_id)
            m = session.get(Model, model_id)
            if (j and j.status == "cancelled") or (m and m.pulled_status in ("paused", "not_pulled")):
                proc.terminate()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                append_job_log(
                    job_id,
                    f"Pull paused/cancelled at {cur_bytes / (1024**3):.2f} / {total_bytes / (1024**3):.2f} GiB (cached bytes preserved for resume).",
                )
                return None

            if m:
                m.pulled_status = "pulling"
                m.pull_progress = prog
                session.add(m)
            if j:
                j.progress = prog
                j.current_step = idx
                j.total_steps = total_files
                j.latest_metrics_json = json.dumps(
                    {
                        "source": "Hugging Face Hub",
                        "source_url": f"https://huggingface.co/{model_id}",
                        "current_file": rfilename,
                        "file_index": idx,
                        "total_files": total_files,
                        "downloaded_mb": round(cur_bytes / (1024**2), 1),
                        "total_mb": round(total_bytes / (1024**2), 1),
                        "downloaded_gb": round(cur_bytes / (1024**3), 2),
                        "total_gb": round(total_bytes / (1024**3), 2),
                        "speed_mb_s": speed_mb_s,
                        "eta_seconds": eta_sec,
                    }
                )
                session.add(j)
            session.commit()

    _, stderr_txt = proc.communicate()
    if proc.returncode != 0 or not out_holder.exists():
        raise RuntimeError(f"Download failed for {rfilename} (exit {proc.returncode}): {stderr_txt[-400:]}")
    resolved = Path(out_holder.read_text(encoding="utf-8").strip())
    out_holder.unlink(missing_ok=True)
    return resolved


def run_pull_job(job_id: str) -> dict[str, Any]:
    """Download model snapshot into HF cache (resumable, zero duplicate copies) with live byte-accurate progress."""
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job or not job.model_id:
            raise ValueError(f"Invalid pull job {job_id}")
        model_id = job.model_id
        job.pid = os.getpid()
        session.add(job)
        session.commit()

    plan = preflight_pull_check(model_id)
    files: list[tuple[str, int]] = plan["files"]
    total_bytes = max(int(plan["total_bytes"]), 1)
    token = get_secret("HF_TOKEN") or None

    cached_start = min(_measure_hf_cache_bytes(model_id), total_bytes)
    append_job_log(
        job_id,
        f"Pulling {model_id}: {len(files)} files ({total_bytes / (1024**2):.1f} MiB total, {cached_start / (1024**2):.1f} MiB already cached)",
    )

    downloaded_bytes = 0
    snapshot_dir: Optional[Path] = None
    total_files = max(len(files), 1)

    try:
        for idx, (rfilename, fsize) in enumerate(files, start=1):
            with session_scope() as session:
                j_chk = session.get(Job, job_id)
                m_chk = session.get(Model, model_id)
                if (j_chk and j_chk.status == "cancelled") or (
                    m_chk and m_chk.pulled_status in ("paused", "not_pulled")
                ):
                    return {"model_id": model_id, "status": "paused"}

            append_job_log(job_id, f"[{idx}/{total_files}] Downloading {rfilename} ({fsize / (1024**2):.2f} MiB)...")
            local_file = _download_file_monitored(
                job_id=job_id,
                model_id=model_id,
                rfilename=rfilename,
                fsize=fsize,
                idx=idx,
                total_files=total_files,
                prior_completed_bytes=downloaded_bytes,
                total_bytes=total_bytes,
                token=token,
            )
            if local_file is None:
                return {"model_id": model_id, "status": "paused"}

            if rfilename == "config.json":
                snapshot_dir = local_file.parent
            elif snapshot_dir is None:
                snapshot_dir = local_file.parent

            downloaded_bytes += fsize
            actual_bytes = min(max(_measure_hf_cache_bytes(model_id), downloaded_bytes), total_bytes)
            # Byte-weighted progress ONLY (never jump to 57% just because 4 tiny .json files finished!)
            prog = round(min(0.995, max(0.01, actual_bytes / total_bytes)), 4)
            with session_scope() as session:
                m = session.get(Model, model_id)
                if m:
                    m.pulled_status = "pulling"
                    m.pull_progress = prog
                    session.add(m)
                j = session.get(Job, job_id)
                if j:
                    j.progress = prog
                    j.current_step = idx
                    j.total_steps = total_files
                    j.latest_metrics_json = json.dumps(
                        {
                            "source": "Hugging Face Hub",
                            "source_url": f"https://huggingface.co/{model_id}",
                            "current_file": rfilename,
                            "file_index": idx,
                            "total_files": total_files,
                            "downloaded_mb": round(actual_bytes / (1024**2), 1),
                            "total_mb": round(total_bytes / (1024**2), 1),
                            "downloaded_gb": round(actual_bytes / (1024**3), 2),
                            "total_gb": round(total_bytes / (1024**3), 2),
                        }
                    )
                    session.add(j)
                session.commit()

        assert snapshot_dir is not None
        # Symlink inside MODELS_DIR so local path is clean & zero extra disk bytes
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        link_path = MODELS_DIR / model_id.replace("/", "--")
        if link_path.is_symlink() or link_path.exists():
            if link_path.is_symlink():
                link_path.unlink()
        if not link_path.exists():
            link_path.symlink_to(snapshot_dir)

        with session_scope() as session:
            m = session.get(Model, model_id)
            params_b = m.params_b if m else 0.0
            arch = m.architecture if m else "unknown"
            if m:
                m.pulled_status = "pulled"
                m.pull_progress = 1.0
                m.local_path = str(link_path)
                m.pull_error = None
                session.add(m)

            existing_mv = session.exec(
                select(ModelVersion).where(
                    ModelVersion.model_id == model_id,
                    ModelVersion.stage == "base",
                )
            ).first()
            if existing_mv is None:
                mv = ModelVersion(
                    model_id=model_id,
                    name=f"{model_id} (base)",
                    version_tag="base",
                    parent_id=None,
                    stage="base",
                    quant_format="bf16",
                    engine="hf-hub",
                    local_path=str(link_path),
                    size_bytes=downloaded_bytes,
                    params_b=params_b,
                    architecture=arch,
                )
                session.add(mv)
                session.commit()
                session.refresh(mv)
                mv_id = mv.id
            else:
                existing_mv.local_path = str(link_path)
                existing_mv.size_bytes = downloaded_bytes
                session.add(existing_mv)
                session.commit()
                mv_id = existing_mv.id

            j = session.get(Job, job_id)
            if j:
                j.output_version_id = mv_id
                session.add(j)
                session.commit()

        append_job_log(job_id, f"Pulled {model_id} -> {link_path} (ModelVersion={mv_id})")
        return {"model_id": model_id, "local_path": str(link_path), "model_version_id": mv_id}
    except Exception as exc:
        with session_scope() as session:
            m = session.get(Model, model_id)
            if m:
                m.pulled_status = "error"
                m.pull_error = str(exc)
                session.add(m)
                session.commit()
        raise


def inspect_pull_plan(model_id: str) -> dict[str, Any]:
    """Return clear human-readable provenance and download plan before pulling."""
    from lab.config import free_disk_gb

    token = get_secret("HF_TOKEN") or None
    api = HfApi(token=token)
    with session_scope() as session:
        db_m = session.get(Model, model_id)

    publisher = model_id.split("/")[0] if "/" in model_id else "local"
    short_name = model_id.split("/", 1)[-1]
    base_plan: dict[str, Any] = {
        "model_id": model_id,
        "display_name": short_name,
        "publisher": publisher,
        "source": "Local Mac Cache" if model_id.startswith("local-mac/") else "Hugging Face Hub",
        "source_url": None if model_id.startswith("local-mac/") else f"https://huggingface.co/{model_id}",
        "cache_location": "~/.cache/huggingface/hub",
        "local_symlink": str(MODELS_DIR / model_id.replace("/", "--")),
        "free_disk_gb": free_disk_gb(),
        "license": db_m.license if db_m else "unknown",
        "gated": bool(db_m.gated) if db_m else False,
        "pulled_status": db_m.pulled_status if db_m else "not_pulled",
        "existing_local_path": db_m.local_path if db_m else None,
    }
    if model_id.startswith("local-mac/"):
        return {**base_plan, "total_gb": 0.0, "file_count": 0, "files_preview": [], "ready": True}

    try:
        plan = preflight_pull_check(model_id)
        files = plan["files"]
        tot_gb = round(int(plan["total_bytes"]) / (1024**3), 2)
        cached_gb = round(min(_measure_hf_cache_bytes(model_id), int(plan["total_bytes"])) / (1024**3), 2)
        return {
            **base_plan,
            "ready": True,
            "total_gb": tot_gb,
            "cached_gb": cached_gb,
            "mac_compat_warning": _detect_mac_format_warning(model_id),
            "file_count": len(files),
            "files_preview": [
                {"name": fn, "size_mb": round(sz / (1024**2), 1)}
                for fn, sz in files[:12]
            ],
        }
    except PermissionError as exc:
        return {
            **base_plan,
            "ready": False,
            "gated": True,
            "gate_notice": str(exc),
            "total_gb": round((db_m.params_b * 2.0), 2) if db_m else 0.0,
            "file_count": 0,
            "files_preview": [],
        }
    except Exception as exc:
        return {**base_plan, "ready": False, "error": str(exc), "total_gb": 0.0, "file_count": 0, "files_preview": []}


def discover_and_register_local_mac_models(auto_link_safetensors: bool = True) -> list[dict[str, Any]]:
    """Scan `~/.lmstudio/models` so models already on this Mac (including Gemma 4 MLX/GGUF) are clearly visible."""
    lms_dir = Path(os.path.expanduser("~/.lmstudio/models"))
    found: list[dict[str, Any]] = []
    if not lms_dir.exists():
        return found

    for publisher_dir in sorted(lms_dir.iterdir()):
        if not publisher_dir.is_dir() or publisher_dir.name.startswith(".") or publisher_dir.name == "model-lab":
            continue
        for repo_dir in sorted(publisher_dir.iterdir()):
            if not repo_dir.is_dir() or repo_dir.name.startswith("."):
                continue
            safetensors_files = list(repo_dir.glob("*.safetensors"))
            gguf_files = [g for g in repo_dir.glob("*.gguf") if not g.name.startswith("mmproj")]
            if not safetensors_files and not gguf_files:
                continue

            total_bytes = sum(f.stat().st_size for f in repo_dir.iterdir() if f.is_file())
            size_gb = round(total_bytes / (1024**3), 2)
            rel_id = f"{publisher_dir.name}/{repo_dir.name}"
            is_trainable_st = bool(safetensors_files and (repo_dir / "config.json").exists())

            arch = "GGUF"
            model_type = "gguf"
            is_quant_mlx = False
            if (repo_dir / "config.json").exists():
                try:
                    cfg = json.loads((repo_dir / "config.json").read_text(encoding="utf-8"))
                    archs = cfg.get("architectures") or []
                    arch = archs[0] if archs else str(cfg.get("model_type") or "CausalLM")
                    model_type = str(cfg.get("model_type") or "").lower()
                    is_quant_mlx = "quantization" in cfg
                except Exception:
                    pass

            params_b, params_exact = _infer_params_b(rel_id, None, [])
            if params_b <= 0:
                # Approximate from disk footprint (4-bit ~ 0.65 GB/B, bf16 ~ 2.0 GB/B)
                params_b = round(size_gb / (0.65 if (is_quant_mlx or gguf_files) else 2.0), 2)
                params_exact = int(params_b * 1e9)

            entry = {
                "id": rel_id,
                "publisher": publisher_dir.name,
                "name": repo_dir.name,
                "local_path": str(repo_dir),
                "format": "mlx-safetensors" if is_trainable_st else "gguf",
                "trainable": is_trainable_st,
                "architecture": arch,
                "params_b": params_b,
                "size_gb": size_gb,
                "source": "Already on Mac (~/.lmstudio/models)",
            }
            found.append(entry)

            if auto_link_safetensors and is_trainable_st:
                family = _infer_family(rel_id, model_type)
                ctx = DEFAULT_CONTEXT_BY_FAMILY.get(family.split("_")[0], 32768)
                mem_est, fit_targets, fits_mac = evaluate_model_targets(params_b=params_b, context_length=ctx)
                MODELS_DIR.mkdir(parents=True, exist_ok=True)
                link_path = MODELS_DIR / rel_id.replace("/", "--")
                if not link_path.exists():
                    try:
                        link_path.symlink_to(repo_dir)
                    except OSError:
                        link_path = repo_dir

                with session_scope() as session:
                    rec = Model(
                        id=rel_id,
                        family=family,
                        params_b=params_b,
                        params_exact=params_exact,
                        architecture=arch,
                        context_length=ctx,
                        license="local-lmstudio",
                        commercial_ok=True,
                        gated=False,
                        downloads=500000,
                        likes=0,
                        tags_json=json.dumps(["local-mac", "mlx-4bit" if is_quant_mlx else "safetensors"]),
                        supported_engines_json=json.dumps(["mlx"]),
                        memory_estimates_json=json.dumps(mem_est),
                        fits_targets_json=json.dumps(fit_targets),
                        fits_mac=fits_mac,
                        is_starter=True,
                        starter_tier="1-4B" if params_b <= 5.0 else "7-8B",
                        pulled_status="pulled",
                        pull_progress=1.0,
                        local_path=str(link_path),
                        synced_at=utcnow(),
                    )
                    session.merge(rec)
                    existing_mv = session.exec(
                        select(ModelVersion).where(ModelVersion.model_id == rel_id, ModelVersion.stage == "base")
                    ).first()
                    if existing_mv is None:
                        session.add(
                            ModelVersion(
                                model_id=rel_id,
                                name=f"{rel_id} (Local Mac)",
                                version_tag="local-base",
                                stage="base",
                                quant_format="mlx-4bit" if is_quant_mlx else "bf16",
                                engine="local-lmstudio",
                                local_path=str(link_path),
                                size_bytes=total_bytes,
                                params_b=params_b,
                                architecture=arch,
                            )
                        )
                    session.commit()
    return found


def search_hf_models_live(query: str, limit: int = 20) -> list[Model]:
    """Live Hugging Face Hub search for any query (e.g. 'gemma 4', 'medgemma'), indexing trainable hits immediately."""
    if not query.strip():
        return []
    arch_map = build_supported_architecture_map()
    arch_to_engines: dict[str, list[str]] = arch_map["arch_to_engines"]
    mt_to_engines: dict[str, list[str]] = arch_map["model_type_to_engines"]

    api = HfApi(token=get_secret("HF_TOKEN") or None)
    expand_fields = ["safetensors", "config", "cardData", "tags", "gated", "downloads", "likes", "lastModified"]
    indexed: list[Model] = []

    for info in api.list_models(search=query.strip(), sort="downloads", limit=limit, expand=expand_fields):
        model_id = info.id
        low_id = model_id.lower()
        if any(low_id.endswith(suf) for suf in NON_TRAINABLE_REPO_SUFFIXES):
            continue
        raw_tags = list(getattr(info, "tags", None) or [])
        if any(t in ("gguf", "onnx") for t in raw_tags) and "safetensors" not in raw_tags and "mlx" not in raw_tags:
            continue

        cfg = getattr(info, "config", None) or {}
        if not isinstance(cfg, dict):
            cfg = {}
        archs = cfg.get("architectures") or []
        arch = archs[0] if isinstance(archs, list) and archs else None
        model_type = str(cfg.get("model_type") or "").lower()
        if not model_type:
            for t in raw_tags:
                if t.lower() in mt_to_engines:
                    model_type = t.lower()
                    break

        engines = set()
        if arch and arch in arch_to_engines:
            engines.update(arch_to_engines[arch])
        if model_type and model_type in mt_to_engines:
            engines.update(mt_to_engines[model_type])
        # Fallback for brand-new safetensors models whose family root is supported by MLX/Unsloth/LLaMA-Factory
        if not engines and ("safetensors" in raw_tags or getattr(info, "safetensors", None)):
            for root in ("muse", "glimmer", "gemma", "qwen", "llama", "mistral", "phi", "deepseek", "smollm"):
                if root in low_id:
                    engines.update(["mlx", "llama-factory", "unsloth"])
                    break
        if not engines:
            continue

        params_b, params_exact = _infer_params_b(model_id, getattr(info, "safetensors", None), raw_tags)
        if params_b <= 0.0:
            continue

        family = _infer_family(model_id, model_type)
        ctx = DEFAULT_CONTEXT_BY_FAMILY.get(family.split("_")[0], 32768)
        lic, comm_ok = _extract_license(raw_tags, getattr(info, "card_data", None))
        gated = bool(getattr(info, "gated", False))
        base_model = _extract_base_model(raw_tags, getattr(info, "card_data", None))
        sem_tags = _classify_semantic_tags(model_id, raw_tags, base_model)
        mem_est, fit_targets, fits_mac = evaluate_model_targets(params_b=params_b, context_length=ctx)
        existing_path = _check_existing_hf_snapshot(model_id)

        rec = Model(
            id=model_id,
            family=family,
            params_b=params_b,
            params_exact=params_exact,
            architecture=arch or f"{model_type or family}:Model",
            context_length=ctx,
            license=lic,
            commercial_ok=comm_ok,
            gated=gated,
            gated_license_url=f"https://huggingface.co/{model_id}" if gated else None,
            downloads=int(getattr(info, "downloads", 0) or 0),
            likes=int(getattr(info, "likes", 0) or 0),
            base_model=base_model,
            tags_json=json.dumps(sem_tags),
            supported_engines_json=json.dumps(sorted(engines)),
            memory_estimates_json=json.dumps(mem_est),
            fits_targets_json=json.dumps(fit_targets),
            fits_mac=fits_mac,
            pulled_status="pulled" if existing_path else "not_pulled",
            pull_progress=1.0 if existing_path else 0.0,
            local_path=existing_path,
            synced_at=utcnow(),
        )
        indexed.append(rec)

    with session_scope() as session:
        for m in indexed:
            prev = session.get(Model, m.id)
            if prev and prev.pulled_status == "pulled" and prev.local_path:
                m.pulled_status = "pulled"
                m.pull_progress = 1.0
                m.local_path = prev.local_path
            session.merge(m)
        session.commit()
    return indexed
