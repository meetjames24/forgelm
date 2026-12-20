"""Phase 4 training job dispatcher, MLflow tracker, checkpoint/resume/cancel manager, and inference helper."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import signal
import subprocess
from typing import Any, Optional

import mlflow
from sqlmodel import col, select

from lab.config import (
    CHECKPOINTS_DIR,
    ENGINES_DIR,
    MODELS_DIR,
    RUNTIME_DIR,
    assert_disk_headroom,
    settings,
)
from lab.db import get_app_setting, session_scope
from lab.models import Dataset, Job, Model, ModelVersion, Recipe, new_id, utcnow
from lab.worker import append_job_log, execute_job, get_queue


def _resolve_parent_and_model_path(
    session, recipe: Recipe
) -> tuple[Optional[str], Optional[str], float, str]:
    if recipe.recipe_type == "pretrain":
        preset = json.loads(recipe.config_json or "{}").get("training", {}).get("size_preset", "10M")
        approx_b = {"10M": 0.01, "30M": 0.03, "125M": 0.125, "350M": 0.35, "1B": 1.0}.get(preset, 0.01)
        return None, None, approx_b, "LlamaForCausalLM"

    parent_mv: Optional[ModelVersion] = None
    if recipe.parent_version_id:
        parent_mv = session.get(ModelVersion, recipe.parent_version_id)
    if parent_mv is None and recipe.model_id:
        parent_mv = session.exec(
            select(ModelVersion)
            .where(ModelVersion.model_id == recipe.model_id, ModelVersion.stage == "base")
            .order_by(col(ModelVersion.created_at).asc())
        ).first()
    if parent_mv is None and recipe.model_id:
        parent_mv = session.exec(
            select(ModelVersion)
            .where(ModelVersion.model_id == recipe.model_id)
            .order_by(col(ModelVersion.created_at).asc())
        ).first()

    if parent_mv and parent_mv.local_path and Path(parent_mv.local_path).exists():
        return parent_mv.id, parent_mv.local_path, parent_mv.params_b, parent_mv.architecture

    if recipe.model_id:
        m = session.get(Model, recipe.model_id)
        if m and m.local_path and Path(m.local_path).exists():
            if parent_mv is None:
                parent_mv = ModelVersion(
                    model_id=m.id,
                    name=f"{m.id} (base)",
                    version_tag="base",
                    parent_id=None,
                    stage="base",
                    quant_format="bf16",
                    engine="hf-hub",
                    local_path=m.local_path,
                    params_b=m.params_b,
                    architecture=m.architecture,
                )
                session.add(parent_mv)
                session.commit()
                session.refresh(parent_mv)
            return parent_mv.id, m.local_path, m.params_b, m.architecture

    raise ValueError(
        f"Model '{recipe.model_id or recipe.parent_version_id}' is not pulled locally yet. Pull it first."
    )


def launch_recipe_job(
    recipe_id: str,
    confirm_token: Optional[str] = None,
    resume_checkpoint: Optional[str] = None,
    resume_step: int = 1,
) -> Job:
    assert_disk_headroom(extra_needed_gb=0.5)

    with session_scope() as session:
        recipe = session.get(Recipe, recipe_id)
        if not recipe:
            raise ValueError(f"Recipe {recipe_id} not found")

        if recipe.recipe_type == "merge":
            from lab.surgery import enqueue_merge_recipe_job

            return enqueue_merge_recipe_job(recipe.id)

        if recipe.dataset_id:
            ds = session.get(Dataset, recipe.dataset_id)
            if not ds:
                raise ValueError(f"Dataset {recipe.dataset_id} not found")
            if ds.contamination_blocked and not ds.contamination_override:
                raise PermissionError(
                    f"Training blocked: dataset '{ds.name}' ({ds.id}) exceeds eval contamination threshold "
                    f"({ds.contamination_max_overlap:.1%}). Override explicitly if intentional."
                )
        else:
            raise ValueError("Recipe requires a dataset_id")

        effective_engine = recipe.engine_override or recipe.auto_engine

        # Phase 5 paid cloud guardrail
        if recipe.compute_target == "cloud-skypilot":
            from lab.cloud import prepare_or_authorize_cloud_job

            return prepare_or_authorize_cloud_job(recipe.id, confirm_token=confirm_token)

        parent_mv_id, _, _, _ = _resolve_parent_and_model_path(session, recipe)
        cfg = json.loads(recipe.config_json or "{}")
        max_steps = int(cfg.get("training", {}).get("max_steps", 30))

        job_id = new_id("job")
        ckpt_dir = CHECKPOINTS_DIR / job_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        job = Job(
            id=job_id,
            name=f"{recipe.name} (v{recipe.version})",
            job_type="train",
            recipe_id=recipe.id,
            model_id=recipe.model_id,
            parent_version_id=parent_mv_id or recipe.parent_version_id,
            dataset_id=recipe.dataset_id,
            engine=effective_engine,
            compute_target=recipe.compute_target,
            status="queued",
            total_steps=max_steps,
            checkpoint_dir=str(ckpt_dir),
            latest_checkpoint=resume_checkpoint,
            current_step=max(resume_step - 1, 0),
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    q = get_queue()
    rq_job = q.enqueue(execute_job, job.id, job_timeout=86400)
    with session_scope() as session:
        db_job = session.get(Job, job.id)
        if db_job:
            db_job.rq_job_id = rq_job.id
            session.add(db_job)
            session.commit()
            session.refresh(db_job)
            return db_job
    return job


def _start_mlflow_run(job: Job, recipe: Recipe, training_cfg: dict[str, Any]) -> Optional[str]:
    try:
        mlflow.set_tracking_uri(settings.mlflow_url)
        mlflow.set_experiment("LAB-Training")
        run = mlflow.start_run(run_name=f"{job.name}-{job.id}")
        params_to_log = {
            "job_id": job.id,
            "recipe_id": recipe.id,
            "recipe_version": recipe.version,
            "recipe_type": recipe.recipe_type,
            "sub_method": recipe.sub_method,
            "engine": job.engine,
            "compute_target": job.compute_target,
            "model_id": str(recipe.model_id or "scratch"),
            "dataset_id": str(recipe.dataset_id or ""),
        }
        for k, v in training_cfg.items():
            if isinstance(v, (str, int, float, bool)) and len(str(v)) < 200:
                params_to_log[f"hp.{k}"] = v
        mlflow.log_params(params_to_log)
        return run.info.run_id
    except Exception as exc:
        append_job_log(job.id, f"[mlflow-warn] Could not initialize MLflow run: {exc}")
        return None


def run_training_job(job_id: str) -> dict[str, Any]:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job or not job.recipe_id:
            raise ValueError(f"Training job {job_id} missing recipe")
        recipe = session.get(Recipe, job.recipe_id)
        if not recipe:
            raise ValueError(f"Recipe {job.recipe_id} not found")
        ds = session.get(Dataset, recipe.dataset_id) if recipe.dataset_id else None
        if not ds or not ds.train_path:
            raise ValueError("Dataset train_path missing")
        if ds.contamination_blocked and not ds.contamination_override:
            raise PermissionError("Dataset blocked by benchmark contamination check")

        if job.compute_target == "cloud-skypilot":
            from lab.cloud import execute_cloud_skypilot_job

            return execute_cloud_skypilot_job(job_id)

        parent_mv_id, model_path, params_b, arch = _resolve_parent_and_model_path(session, recipe)
        cfg = json.loads(recipe.config_json or "{}")
        train_hp = dict(cfg.get("training") or {})
        effective_engine = job.engine
        resume_ckpt = job.latest_checkpoint
        resume_step = max(job.current_step + 1, 1) if resume_ckpt else 1
        ckpt_dir = Path(job.checkpoint_dir or (CHECKPOINTS_DIR / job_id))
        train_path = ds.train_path
        val_path = ds.val_path

    out_mv_id = new_id("mv")
    output_dir = MODELS_DIR / f"trained--{out_mv_id}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_id = _start_mlflow_run(job, recipe, train_hp)
    if run_id:
        with session_scope() as session:
            j = session.get(Job, job_id)
            if j:
                j.mlflow_run_id = run_id
                session.add(j)
                session.commit()

    spec_dir = RUNTIME_DIR / "job_specs"
    spec_dir.mkdir(parents=True, exist_ok=True)
    spec_path = spec_dir / f"{job_id}.json"

    spec_payload = {
        **train_hp,
        "job_id": job_id,
        "recipe_type": recipe.recipe_type,
        "sub_method": recipe.sub_method,
        "model_path": model_path,
        "train_path": train_path,
        "val_path": val_path,
        "output_dir": str(output_dir),
        "checkpoint_dir": str(ckpt_dir),
        "resume_checkpoint": resume_ckpt,
        "resume_step": resume_step,
    }
    if recipe.recipe_type == "distill" and train_hp.get("teacher_type", "local") == "local":
        spec_payload["teacher_model"] = model_path

    spec_path.write_text(json.dumps(spec_payload, indent=2), encoding="utf-8")

    if effective_engine == "litgpt" or recipe.recipe_type == "pretrain":
        py_bin = ENGINES_DIR / "litgpt" / ".venv" / "bin" / "python"
        runner_script = ENGINES_DIR / "litgpt" / "runner.py"
    else:
        py_bin = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
        runner_script = ENGINES_DIR / "mlx" / "runner.py"

    append_job_log(job_id, f"Dispatching engine={effective_engine} via {py_bin}")
    proc = subprocess.Popen(
        [str(py_bin), str(runner_script), "--spec", str(spec_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    with session_scope() as session:
        j = session.get(Job, job_id)
        if j:
            j.pid = proc.pid
            session.add(j)
            session.commit()

    metrics_history: list[dict[str, Any]] = []
    runner_result: dict[str, Any] = {}
    sample_output = ""

    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            append_job_log(job_id, line)
            if line.startswith("LAB_METRIC "):
                m_obj = json.loads(line[len("LAB_METRIC ") :])
                metrics_history.append(m_obj)
                step = int(m_obj.get("step", 0))
                tot = max(int(m_obj.get("total_steps", 1)), 1)
                if run_id:
                    try:
                        numeric_metrics = {
                            k: float(v)
                            for k, v in m_obj.items()
                            if k not in ("step", "total_steps") and isinstance(v, (int, float))
                        }
                        mlflow.log_metrics(numeric_metrics, step=step)
                    except Exception:
                        pass
                with session_scope() as session:
                    j = session.get(Job, job_id)
                    if j:
                        j.current_step = step
                        j.total_steps = tot
                        j.progress = round(min(step / tot, 0.99), 3)
                        j.metrics_history_json = json.dumps(metrics_history)
                        j.latest_metrics_json = json.dumps(m_obj)
                        session.add(j)
                        session.commit()
            elif line.startswith("LAB_SAMPLE "):
                s_obj = json.loads(line[len("LAB_SAMPLE ") :])
                sample_output = str(s_obj.get("sample", ""))
            elif line.startswith("LAB_RESULT "):
                runner_result = json.loads(line[len("LAB_RESULT ") :])

        ret = proc.wait()
        with session_scope() as session:
            j = session.get(Job, job_id)
            if j and j.status == "cancelled":
                if run_id:
                    mlflow.end_run(status="KILLED")
                return {"status": "cancelled"}

        if ret != 0:
            raise RuntimeError(f"Engine runner exited with non-zero status {ret}")

        final_params_b = (
            round(int(runner_result["params_exact"]) / 1e9, 4)
            if runner_result.get("params_exact")
            else params_b
        )
        size_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
        stage_label = recipe.sub_method if recipe.recipe_type == "preference" else recipe.recipe_type

        with session_scope() as session:
            base_model_id = recipe.model_id
            if recipe.recipe_type == "pretrain" and not base_model_id:
                scratch_model_id = f"local/{recipe.name.lower().replace(' ', '-')}"
                if not session.get(Model, scratch_model_id):
                    session.add(
                        Model(
                            id=scratch_model_id,
                            family="litgpt_scratch",
                            params_b=final_params_b,
                            params_exact=int(runner_result.get("params_exact") or int(final_params_b * 1e9)),
                            architecture="LlamaForCausalLM",
                            context_length=int(train_hp.get("max_seq_length", 256)),
                            license="apache-2.0",
                            commercial_ok=True,
                            gated=False,
                            fits_mac=True,
                            pulled_status="pulled",
                            pull_progress=1.0,
                            local_path=str(output_dir),
                        )
                    )
                    session.flush()
                base_model_id = scratch_model_id

            mv = ModelVersion(
                id=out_mv_id,
                model_id=base_model_id,
                name=f"{recipe.name} ({stage_label})",
                version_tag=f"v{recipe.version}",
                parent_id=parent_mv_id,
                stage=stage_label,
                quant_format="4bit" if recipe.sub_method == "qlora" else "bf16",
                engine=effective_engine,
                local_path=str(output_dir),
                size_bytes=size_bytes,
                params_b=final_params_b,
                architecture=arch,
                mlflow_run_id=run_id,
                exports_json=json.dumps({"sample_generation": sample_output}),
            )
            session.add(mv)
            j = session.get(Job, job_id)
            if j:
                j.output_version_id = mv.id
                j.latest_checkpoint = runner_result.get("latest_checkpoint")
                j.pid = None
                session.add(j)
            session.commit()

        if run_id:
            try:
                mlflow.end_run(status="FINISHED")
            except Exception:
                pass

        # Phase 6 hook: auto-run quick eval after training when enabled
        if get_app_setting("auto_quick_eval_after_train", True):
            try:
                from lab.evals import enqueue_eval_run

                enqueue_eval_run(model_version_id=out_mv_id, suite="quick", job_id=job_id)
            except Exception:
                pass

        return {
            "model_version_id": out_mv_id,
            "output_dir": str(output_dir),
            "sample": sample_output,
            "mlflow_run_id": run_id,
        }
    except Exception:
        if run_id:
            try:
                mlflow.end_run(status="FAILED")
            except Exception:
                pass
        raise


def cancel_job(job_id: str) -> Job:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        pid = job.pid
        job.status = "cancelled"
        job.finished_at = utcnow()
        job.pid = None
        session.add(job)
        session.commit()
        session.refresh(job)

    if pid:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    append_job_log(job_id, "Job cancelled by user.")
    return job


def list_job_checkpoints(job_id: str) -> list[dict[str, Any]]:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job or not job.checkpoint_dir:
            return []
        cdir = Path(job.checkpoint_dir)
    if not cdir.exists():
        return []
    out: list[dict[str, Any]] = []
    for f in sorted(cdir.glob("checkpoint-step-*")):
        m = re.search(r"checkpoint-step-(\d+)", f.name)
        step = int(m.group(1)) if m else 0
        out.append({"path": str(f), "name": f.name, "step": step, "size_bytes": f.stat().st_size})
    return sorted(out, key=lambda x: x["step"])


def resume_job(job_id: str) -> Job:
    ckpts = list_job_checkpoints(job_id)
    if not ckpts:
        raise ValueError(f"No checkpoints found for job {job_id}")
    latest = ckpts[-1]
    with session_scope() as session:
        orig = session.get(Job, job_id)
        if not orig or not orig.recipe_id:
            raise ValueError(f"Cannot resume job {job_id}: missing recipe_id")
        recipe_id = orig.recipe_id
    return launch_recipe_job(
        recipe_id=recipe_id,
        resume_checkpoint=latest["path"],
        resume_step=int(latest["step"]) + 1,
    )


def generate_from_version(
    version_id: str,
    prompt: str,
    max_tokens: int = 96,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Generate text from any local ModelVersion (MLX, HF safetensors, or scratch LitGPT export)."""
    import time as _time

    with session_scope() as session:
        mv = session.get(ModelVersion, version_id)
        if not mv or not mv.local_path or not Path(mv.local_path).exists():
            raise ValueError(f"ModelVersion {version_id} local weights not found")
        local_path = mv.local_path
        mv_name = mv.name
        quant_fmt = mv.quant_format or "bf16"

    t0 = _time.perf_counter()
    if quant_fmt.startswith("gguf"):
        from lab.surgery import generate_gguf_completion

        text = generate_gguf_completion(local_path, prompt=prompt, max_tokens=max_tokens)
    else:
        mlx_py = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
        code = (
            "import json, sys\n"
            "from mlx_lm import load, generate\n"
            "from mlx_lm.sample_utils import make_sampler\n"
            "m, tok = load(sys.argv[1])\n"
            "p = sys.argv[2]\n"
            "if hasattr(tok, 'apply_chat_template') and getattr(tok, 'chat_template', None):\n"
            "    try:\n"
            "        p = tok.apply_chat_template([{'role':'user','content':p}], tokenize=False, add_generation_prompt=True)\n"
            "    except Exception:\n"
            "        pass\n"
            "sampler = make_sampler(temp=float(sys.argv[4]))\n"
            "out = generate(m, tok, prompt=p, max_tokens=int(sys.argv[3]), sampler=sampler, verbose=False)\n"
            "if not out.strip():\n"
            "    out = generate(m, tok, prompt=sys.argv[2] + ' ', max_tokens=int(sys.argv[3]), verbose=False)\n"
            "print('LAB_GEN ' + json.dumps({'text': out or '(no tokens generated)'}))\n"
        )
        proc = subprocess.run(
            [str(mlx_py), "-c", code, local_path, prompt, str(max_tokens), str(temperature)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        text = ""
        for ln in proc.stdout.splitlines():
            if ln.startswith("LAB_GEN "):
                text = json.loads(ln[len("LAB_GEN ") :])["text"]
        if not text and proc.returncode != 0:
            raise RuntimeError(f"Generation failed: {proc.stderr[-400:]}")

    latency_ms = round((_time.perf_counter() - t0) * 1000, 1)
    return {
        "model_version_id": version_id,
        "model_name": mv_name,
        "prompt": prompt,
        "response": text.strip(),
        "latency_ms": latency_ms,
    }
