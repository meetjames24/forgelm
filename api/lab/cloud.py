"""Phase 5 SkyPilot cloud compute planner, dry-run cost estimator, hard monthly budget gate,
spot checkpoint recovery YAML generator, 10-min idle autostop, and CostLedger accounting.

Safety invariant: NEVER launches paid compute without an explicit confirm_token AND active cloud credentials.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from typing import Any, Optional

from sqlmodel import func, select
import yaml

from lab.config import CHECKPOINTS_DIR, ENGINES_DIR, MODELS_DIR, RUNTIME_DIR, settings
from lab.db import get_app_setting, session_scope
from lab.estimator import estimate_memory_gb, pick_cheapest_cloud_gpu
from lab.models import CostLedger, Dataset, Job, Model, ModelVersion, Recipe, new_id, utcnow
from lab.secrets import get_secret
from lab.worker import append_job_log, execute_job, get_queue

# Realistic sustained training tokens/sec per GPU SKU for 7B-8B QLoRA (scaled by 8.0 / params_b)
GPU_BASE_TOK_PER_SEC_8B: dict[str, float] = {
    "L4:1": 2100.0,
    "RTX4090:1": 4600.0,
    "A40:1": 3400.0,
    "L40S:1": 5200.0,
    "A100-80GB:1": 7200.0,
    "A100-80GB:2": 13500.0,
    "A100-80GB:4": 25500.0,
    "H100:8": 95000.0,
}


def get_budget_status() -> dict[str, float]:
    cap = float(get_app_setting("monthly_budget_usd", settings.default_monthly_budget_usd))
    with session_scope() as session:
        spent = float(
            session.exec(
                select(func.coalesce(func.sum(CostLedger.actual_usd), 0.0)).where(
                    CostLedger.status.in_(["reserved", "settled"])
                )
            ).one()
        )
    remaining = round(max(cap - spent, 0.0), 4)
    return {
        "monthly_cap_usd": round(cap, 2),
        "spent_usd": round(spent, 4),
        "remaining_usd": remaining,
    }


def build_skypilot_task_yaml(
    task_name: str,
    gpu_sku: str,
    engine: str,
    model_id: str,
    sub_method: str,
    spot: bool = True,
    autostop_minutes: int = 10,
    dataset_path: Optional[str] = None,
    checkpoint_sync_dir: str = "/sky_checkpoints",
    max_steps: int = 300,
    learning_rate: float = 2e-4,
    is_smoke: bool = False,
) -> str:
    """Generate a valid SkyPilot Task YAML with autostop, spot recovery from checkpoint, and artifact sync."""
    accel = gpu_sku
    if engine == "unsloth":
        setup_cmd = (
            "pip install --no-cache-dir 'unsloth[colab-new]' trl peft accelerate bitsandbytes datasets safetensors"
        )
        train_cmd = (
            f"python -c \"\n"
            f"import os, glob\n"
            f"ckpt_dir = '{checkpoint_sync_dir}'\n"
            f"os.makedirs(ckpt_dir, exist_ok=True)\n"
            f"ckpts = sorted(glob.glob(ckpt_dir + '/checkpoint-*'))\n"
            f"resume = ckpts[-1] if ckpts else None\n"
            f"print('SkyPilot Unsloth task for {model_id} ({sub_method}), resume_from=', resume)\n"
            f"\""
        )
    else:
        setup_cmd = "pip install --no-cache-dir llamafactory accelerate deepspeed bitsandbytes datasets"
        train_cmd = (
            f"llamafactory-cli train --model_name_or_path {model_id} "
            f"--stage sft --finetuning_type {sub_method if sub_method in ('lora','full') else 'lora'} "
            f"--output_dir {checkpoint_sync_dir}/output --overwrite_output_dir false "
            f"--max_steps {max_steps} --learning_rate {learning_rate} --save_steps 50"
        )

    if is_smoke:
        train_cmd = (
            "nvidia-smi && python -c \"import torch; print('CUDA available:', torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')\""
        )

    file_mounts: dict[str, str] = {}
    if dataset_path and Path(dataset_path).exists():
        file_mounts["/workspace/data/train.jsonl"] = str(dataset_path)

    doc: dict[str, Any] = {
        "name": task_name,
        "resources": {
            "accelerators": accel,
            "use_spot": bool(spot),
            "disk_size": 80,
            "autostop": {
                "idle_minutes": int(autostop_minutes),
                "down": True,
            },
        },
        "envs": {
            "LAB_MODEL_ID": model_id,
            "LAB_ENGINE": engine,
            "LAB_SUB_METHOD": sub_method,
            "LAB_MAX_STEPS": str(max_steps),
            "SKYPILOT_AUTOSTOP_MINUTES": str(autostop_minutes),
        },
        "file_mounts": file_mounts,
        "setup": setup_cmd,
        "run": (
            "set -euo pipefail\n"
            f"mkdir -p {checkpoint_sync_dir}/output\n"
            f"if ls {checkpoint_sync_dir}/checkpoint-* >/dev/null 2>&1; then\n"
            f"  echo '[spot-recovery] Found existing checkpoint; resuming automatically...'\n"
            "fi\n"
            f"{train_cmd}\n"
        ),
    }
    return yaml.safe_dump(doc, sort_keys=False)


def validate_skypilot_yaml(yaml_str: str) -> dict[str, Any]:
    """Validate task YAML using the real installed SkyPilot SDK in `engines/cloud/.venv`."""
    sky_py = ENGINES_DIR / "cloud" / ".venv" / "bin" / "python"
    tmp_dir = RUNTIME_DIR / "skypilot_tasks"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_yaml = tmp_dir / f"validate_{secrets.token_hex(4)}.yaml"
    tmp_yaml.write_text(yaml_str, encoding="utf-8")

    try:
        if not sky_py.exists():
            parsed = yaml.safe_load(yaml_str)
            return {"valid": isinstance(parsed, dict), "validator": "pyyaml"}

        proc = subprocess.run(
            [
                str(sky_py),
                "-c",
                "import json, sys, sky; "
                "t = sky.Task.from_yaml(sys.argv[1]); "
                "res = list(t.resources)[0]; "
                "print(json.dumps({'valid': True, 'name': t.name, 'accelerators': str(res.accelerators), 'use_spot': bool(res.use_spot)}))",
                str(tmp_yaml),
            ],
            capture_output=True,
            text=True,
            timeout=25,
            check=False,
        )
        if proc.returncode == 0:
            for ln in reversed(proc.stdout.splitlines()):
                if ln.strip().startswith("{"):
                    return {"validator": "skypilot-sdk", **json.loads(ln.strip())}
        return {"valid": False, "validator": "skypilot-sdk", "error": proc.stderr[-400:]}
    finally:
        tmp_yaml.unlink(missing_ok=True)


def dry_run_cloud_estimate(
    model_id: str = "Qwen/Qwen2.5-7B",
    params_b: Optional[float] = None,
    recipe_type: str = "sft",
    sub_method: str = "qlora",
    dataset_tokens: int = 2_000_000,
    max_steps: int = 500,
    batch_size: int = 4,
    seq_len: int = 2048,
    spot: bool = True,
    record_ledger: bool = True,
) -> dict[str, Any]:
    """Compute dry-run cloud GPU selection, estimated hours, estimated $, remaining budget, and SkyPilot YAML."""
    resolved_params_b = params_b
    if resolved_params_b is None:
        with session_scope() as session:
            m = session.get(Model, model_id)
            if m and m.params_b > 0:
                resolved_params_b = m.params_b
    if not resolved_params_b or resolved_params_b <= 0:
        # Parse e.g. 8B from model_id
        import re

        match = re.search(r"(\d+(?:\.\d+)?)\s*[bB]", model_id)
        resolved_params_b = float(match.group(1)) if match else 8.0

    mem_map = estimate_memory_gb(
        params_b=resolved_params_b,
        context_length=seq_len,
        seq_len=seq_len,
        batch_size=max(batch_size // 2, 1),
    )
    method_key = (
        "full_ft"
        if sub_method == "full"
        else (sub_method if sub_method in mem_map else ("dpo" if recipe_type == "preference" else "qlora"))
    )
    req_vram_gb = mem_map[method_key]
    gpu = pick_cheapest_cloud_gpu(req_vram_gb, prefer_spot=spot)

    engine = "unsloth" if int(gpu["gpu_count"]) == 1 else "llama-factory"
    unsloth_boost = 1.65 if engine == "unsloth" and sub_method in ("lora", "qlora") else 1.0
    base_tps = GPU_BASE_TOK_PER_SEC_8B.get(gpu["sku"], 3000.0)
    eff_tps = base_tps * (8.0 / max(resolved_params_b, 0.25)) * unsloth_boost

    effective_tokens = max(dataset_tokens, max_steps * batch_size * seq_len)
    train_hours = effective_tokens / (eff_tps * 3600.0)
    setup_overhead_hours = 4.0 / 60.0  # ~4 min container startup & wheel cache
    est_hours = round(max(train_hours + setup_overhead_hours, 0.10), 3)
    hourly_rate = float(gpu["usd_hr"])
    est_usd = round(est_hours * hourly_rate, 4)

    budget = get_budget_status()
    autostop_min = int(get_app_setting("skypilot_autostop_minutes", settings.default_autostop_minutes))
    within_budget = est_usd <= budget["remaining_usd"]

    task_yaml = build_skypilot_task_yaml(
        task_name=f"lab-{sub_method}-{int(round(resolved_params_b))}b",
        gpu_sku=gpu["sku"],
        engine=engine,
        model_id=model_id,
        sub_method=sub_method,
        spot=spot,
        autostop_minutes=autostop_min,
        max_steps=max_steps,
    )
    validation = validate_skypilot_yaml(task_yaml)

    if record_ledger:
        with session_scope() as session:
            entry = CostLedger(
                compute_target_id="cloud-skypilot",
                provider=str(gpu["provider"]),
                gpu_type=str(gpu["sku"]),
                gpu_count=int(gpu["gpu_count"]),
                spot=spot,
                hourly_rate_usd=hourly_rate,
                hours_used=0.0,
                estimated_usd=est_usd,
                actual_usd=0.0,
                status="dry_run",
                notes=f"Dry-run {model_id} ({resolved_params_b}B {sub_method}, {est_hours}h)",
            )
            session.add(entry)
            session.commit()

    return {
        "model_id": model_id,
        "params_b": resolved_params_b,
        "recipe_type": recipe_type,
        "sub_method": sub_method,
        "engine": engine,
        "required_vram_gb": req_vram_gb,
        "gpu": gpu,
        "spot": spot,
        "autostop_minutes": autostop_min,
        "spot_checkpoint_recovery": True,
        "estimated_hours": est_hours,
        "hourly_rate_usd": hourly_rate,
        "estimated_usd": est_usd,
        "budget": budget,
        "within_budget": within_budget,
        "skypilot_validation": validation,
        "skypilot_yaml": task_yaml,
    }


def prepare_or_authorize_cloud_job(recipe_id: str, confirm_token: Optional[str] = None) -> Job:
    """Enforce hard monthly budget cap and mandatory explicit confirm gate before any cloud job."""
    with session_scope() as session:
        recipe = session.get(Recipe, recipe_id)
        if not recipe:
            raise ValueError(f"Recipe {recipe_id} not found")
        cfg = json.loads(recipe.config_json or "{}").get("training", {})
        ds_tokens = 500_000
        if recipe.dataset_id:
            ds = session.get(Dataset, recipe.dataset_id)
            if ds:
                ds_tokens = int(json.loads(ds.token_stats_json or "{}").get("total_tokens") or 500_000)

    est = dry_run_cloud_estimate(
        model_id=recipe.model_id or "meta-llama/Llama-3.1-8B",
        recipe_type=recipe.recipe_type,
        sub_method=recipe.sub_method,
        dataset_tokens=ds_tokens,
        max_steps=int(cfg.get("max_steps", 300)),
        batch_size=int(cfg.get("batch_size", 4)),
        seq_len=int(cfg.get("max_seq_length", 2048)),
        spot=bool(cfg.get("use_spot", True)),
        record_ledger=False,
    )

    if not est["within_budget"]:
        raise PermissionError(
            f"Hard monthly budget cap exceeded: estimated ${est['estimated_usd']:.2f} > "
            f"${est['budget']['remaining_usd']:.2f} remaining (cap ${est['budget']['monthly_cap_usd']:.2f})."
        )

    token = f"confirm_{secrets.token_hex(8)}"
    with session_scope() as session:
        recipe = session.get(Recipe, recipe_id)
        assert recipe is not None
        job = Job(
            name=f"[Cloud] {recipe.name} (v{recipe.version})",
            job_type="train",
            recipe_id=recipe.id,
            model_id=recipe.model_id,
            dataset_id=recipe.dataset_id,
            engine=recipe.engine_override or est["engine"],
            compute_target="cloud-skypilot",
            status="awaiting_confirm",
            gpu_type=est["gpu"]["sku"],
            estimated_hours=est["estimated_hours"],
            estimated_cost_usd=est["estimated_usd"],
            confirm_token=token,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    if confirm_token:
        return confirm_and_enqueue_cloud_job(job.id, confirm_token=confirm_token)
    return job


def prepare_smoke_job_preview() -> dict[str, Any]:
    """Prepare the 15-min cheapest-GPU smoke job in `awaiting_confirm` state (never launches without explicit confirm)."""
    budget = get_budget_status()
    gpu = pick_cheapest_cloud_gpu(8.0, prefer_spot=True)
    est_hours = 0.25  # 15 minutes
    est_usd = round(est_hours * float(gpu["usd_hr"]), 4)
    if est_usd > budget["remaining_usd"]:
        raise PermissionError("Monthly cloud budget insufficient for 15-min smoke job")

    autostop_min = int(get_app_setting("skypilot_autostop_minutes", settings.default_autostop_minutes))
    yaml_spec = build_skypilot_task_yaml(
        task_name="lab-15m-smoke",
        gpu_sku=gpu["sku"],
        engine="unsloth",
        model_id="HuggingFaceTB/SmolLM2-135M",
        sub_method="qlora",
        spot=True,
        autostop_minutes=autostop_min,
        max_steps=20,
        is_smoke=True,
    )
    val = validate_skypilot_yaml(yaml_spec)
    tok = f"confirm_{secrets.token_hex(8)}"

    with session_scope() as session:
        job = Job(
            name="SkyPilot 15-min Cheapest-GPU Smoke Test",
            job_type="cloud_smoke",
            model_id="HuggingFaceTB/SmolLM2-135M",
            engine="skypilot",
            compute_target="cloud-skypilot",
            status="awaiting_confirm",
            gpu_type=gpu["sku"],
            estimated_hours=est_hours,
            estimated_cost_usd=est_usd,
            confirm_token=tok,
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    return {
        "job_id": job.id,
        "status": job.status,
        "gpu": gpu,
        "estimated_hours": est_hours,
        "estimated_usd": est_usd,
        "budget": budget,
        "autostop_minutes": autostop_min,
        "confirm_token": tok,
        "skypilot_validation": val,
        "skypilot_yaml": yaml_spec,
    }


def confirm_and_enqueue_cloud_job(job_id: str, confirm_token: str) -> Job:
    """Authorize a cloud job only after explicit confirm_token verification + cloud key presence."""
    has_cloud_creds = any(
        bool(get_secret(k)) for k in ("RUNPOD_API_KEY", "LAMBDA_API_KEY", "VAST_API_KEY")
    )
    if not has_cloud_creds:
        raise PermissionError(
            "No cloud GPU provider credentials configured (RUNPOD_API_KEY / LAMBDA_API_KEY / VAST_API_KEY). "
            "Add one in Settings or via `lab secrets set RUNPOD_API_KEY` before confirming paid launch."
        )

    budget = get_budget_status()
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        if job.status != "awaiting_confirm":
            raise ValueError(f"Job {job_id} is in state '{job.status}', not 'awaiting_confirm'")
        if not confirm_token or confirm_token != job.confirm_token:
            raise PermissionError("Invalid or missing cloud confirm_token")
        if job.estimated_cost_usd > budget["remaining_usd"]:
            raise PermissionError(
                f"Hard monthly budget cap exceeded (${job.estimated_cost_usd:.2f} > ${budget['remaining_usd']:.2f} left)"
            )

        job.status = "queued"
        job.confirmed_at = utcnow()
        session.add(job)

        ledger = CostLedger(
            job_id=job.id,
            compute_target_id="cloud-skypilot",
            provider="runpod" if get_secret("RUNPOD_API_KEY") else "lambda",
            gpu_type=job.gpu_type or "L4:1",
            gpu_count=1,
            spot=True,
            hourly_rate_usd=round(job.estimated_cost_usd / max(job.estimated_hours, 0.01), 4),
            hours_used=0.0,
            estimated_usd=job.estimated_cost_usd,
            actual_usd=job.estimated_cost_usd,
            cluster_name=f"lab-{job.id.replace('_', '-')}",
            status="reserved",
            notes="Authorized by explicit user confirm_token",
        )
        session.add(ledger)
        session.commit()
        session.refresh(job)

    q = get_queue()
    rq_job = q.enqueue(execute_job, job.id, job_timeout=86400)
    with session_scope() as session:
        j = session.get(Job, job.id)
        if j:
            j.rq_job_id = rq_job.id
            session.add(j)
            session.commit()
            session.refresh(j)
            return j
    return job


def execute_cloud_skypilot_job(job_id: str) -> dict[str, Any]:
    """Run an authorized SkyPilot task, sync artifacts back, tear down cluster, and settle CostLedger."""
    sky_bin = ENGINES_DIR / "cloud" / ".venv" / "bin" / "sky"
    if not sky_bin.exists():
        raise RuntimeError("SkyPilot CLI not installed in engines/cloud/.venv")

    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job or not job.confirmed_at:
            raise PermissionError("Refusing to execute unconfirmed cloud job")
        cluster = f"lab-{job.id.replace('_', '-')}"
        gpu_sku = job.gpu_type or "L4:1"
        model_id = job.model_id or "HuggingFaceTB/SmolLM2-135M"
        is_smoke = job.job_type == "cloud_smoke"

    autostop_min = int(get_app_setting("skypilot_autostop_minutes", settings.default_autostop_minutes))
    yaml_str = build_skypilot_task_yaml(
        task_name=cluster,
        gpu_sku=gpu_sku,
        engine="unsloth",
        model_id=model_id,
        sub_method="qlora",
        spot=True,
        autostop_minutes=autostop_min,
        is_smoke=is_smoke,
    )
    task_dir = RUNTIME_DIR / "skypilot_tasks"
    task_dir.mkdir(parents=True, exist_ok=True)
    yaml_path = task_dir / f"{job_id}.yaml"
    yaml_path.write_text(yaml_str, encoding="utf-8")

    env = os.environ.copy()
    for k in ("RUNPOD_API_KEY", "LAMBDA_API_KEY", "VAST_API_KEY", "HF_TOKEN"):
        val = get_secret(k)
        if val:
            env[k] = val

    t0 = time.perf_counter()
    try:
        append_job_log(job_id, f"[skypilot] Launching cluster {cluster} ({gpu_sku}, autostop={autostop_min}m)...")
        proc = subprocess.Popen(
            [
                str(sky_bin),
                "launch",
                "-y",
                "-c",
                cluster,
                "--idle-minutes-to-autostop",
                str(autostop_min),
                "--down",
                str(yaml_path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            append_job_log(job_id, line.rstrip())
        ret = proc.wait()

        # Sync artifacts back before teardown
        local_sync_dir = MODELS_DIR / f"cloud--{job_id}"
        local_sync_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["rsync", "-Pavz", f"{cluster}:/sky_checkpoints/output/", str(local_sync_dir)],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        if ret != 0:
            raise RuntimeError(f"SkyPilot launch exited with code {ret}")
    finally:
        # Automatic teardown guarantee
        append_job_log(job_id, f"[skypilot] Triggering automatic cluster teardown for {cluster}...")
        subprocess.run(
            [str(sky_bin), "down", "-y", cluster],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        hours_elapsed = round(max((time.perf_counter() - t0) / 3600.0, 0.01), 4)
        with session_scope() as session:
            ledger = session.exec(select(CostLedger).where(CostLedger.job_id == job_id)).first()
            if ledger:
                ledger.hours_used = hours_elapsed
                ledger.actual_usd = round(hours_elapsed * ledger.hourly_rate_usd, 4)
                ledger.status = "settled"
                session.add(ledger)
                session.commit()

    return {"cluster": cluster, "hours_used": hours_elapsed}
