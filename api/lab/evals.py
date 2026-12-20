"""Phase 6+ Evaluation & Persistent Model Scorecard Orchestrator:
- Runs standard industry suites (`leaderboard_v2`, `coding`, `quick`, `full`, `medical`, `behavior`, `speed`)
  or custom benchmark lists (`benchmarks=[...]`).
- Streams live per-benchmark progress (`LAB_EVAL_PROGRESS` / `LAB_EVAL_METRIC`) to Job status.
- Merges & persists all saved benchmark scores per `ModelVersion` into a unified Model Scorecard
  with pillar averages, parent deltas, >2.0pt regression alerts, published reference baselines,
  and a clear Readiness Verdict (`Published & Live`, `Ready to Publish`, `Scored — Compile to Ship`,
  `Regression Flagged`, `Needs Benchmark`).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any, Optional

from sqlmodel import col, select

from lab.benchmarks_ref import (
    BENCHMARK_CATALOG,
    BENCHMARK_PILLARS,
    BENCHMARK_SUITES,
    CANONICAL_BENCHMARK_ITEMS,
    PUBLISHED_REFERENCE_BASELINES,
    SUITE_METADATA,
)
from lab.config import ENGINES_DIR, LOGS_DIR, PLUGINS_DIR, RUNTIME_DIR
from lab.db import session_scope
from lab.models import EvalRun, Job, ModelVersion
from lab.worker import append_job_log, execute_job, get_queue

REGRESSION_THRESHOLD_POINTS = 2.0
SPEED_METRIC_KEYS = {"tokens_per_sec", "ttft_ms", "peak_memory_mb"}


def compute_parent_deltas(
    child_scores: dict[str, float], parent_scores: dict[str, float]
) -> tuple[dict[str, float], bool, list[dict[str, Any]]]:
    """Compare child vs parent scores (0-100 scale) and flag any capability drop exceeding 2.0 points."""
    deltas: dict[str, float] = {}
    regressions: list[dict[str, Any]] = []

    for bench, c_val in child_scores.items():
        if bench in SPEED_METRIC_KEYS or bench not in parent_scores:
            continue
        p_val = float(parent_scores[bench])
        diff = round(float(c_val) - p_val, 2)
        deltas[bench] = diff
        higher_better = BENCHMARK_CATALOG.get(bench, {}).get("higher_is_better", True)
        if higher_better and diff < -REGRESSION_THRESHOLD_POINTS:
            regressions.append(
                {
                    "benchmark": bench,
                    "parent_score": p_val,
                    "child_score": float(c_val),
                    "delta": diff,
                }
            )
    return deltas, len(regressions) > 0, regressions


def get_eval_catalog() -> dict[str, Any]:
    suites_out = []
    for sid, benches in BENCHMARK_SUITES.items():
        meta = SUITE_METADATA.get(sid, {})
        suites_out.append(
            {
                "id": sid,
                "label": meta.get("label", sid),
                "badge": meta.get("badge", "Suite"),
                "description": meta.get("description", ""),
                "benchmarks": benches,
            }
        )
    return {
        "suites": suites_out,
        "benchmarks": BENCHMARK_CATALOG,
        "pillars": BENCHMARK_PILLARS,
        "reference_baselines": PUBLISHED_REFERENCE_BASELINES,
    }


def _merged_scores_for_runs(runs_chronological: list[EvalRun]) -> tuple[dict[str, dict[str, Any]], dict[str, float]]:
    """Merge all completed EvalRuns for a ModelVersion in chronological order (latest run per benchmark wins)."""
    merged: dict[str, dict[str, Any]] = {}
    speed: dict[str, float] = {}
    for ev in runs_chronological:
        raw_scores = json.loads(ev.scores_json or "{}")
        raw_speed = json.loads(ev.speed_metrics_json or "{}")
        for sk, sv in raw_speed.items():
            if isinstance(sv, (int, float)):
                speed[sk] = round(float(sv), 2)
        for bk, bv in raw_scores.items():
            if not isinstance(bv, (int, float)):
                continue
            if bk in SPEED_METRIC_KEYS:
                speed[bk] = round(float(bv), 2)
                continue
            merged[bk] = {
                "score": round(float(bv), 2),
                "suite": ev.suite,
                "eval_run_id": ev.id,
                "limit_samples": ev.limit_samples,
                "updated_at": (ev.finished_at or ev.created_at).isoformat(),
            }
    return merged, speed


def enqueue_eval_run(
    model_version_id: str,
    suite: str = "quick",
    limit_samples: int = 100,
    job_id: Optional[str] = None,
    use_harness: bool = True,
    custom_benchmarks: Optional[list[str]] = None,
) -> tuple[EvalRun, Job]:
    resolved_benchmarks: list[str]
    if custom_benchmarks:
        invalid = [b for b in custom_benchmarks if b not in BENCHMARK_CATALOG]
        if invalid:
            raise ValueError(f"Unknown benchmarks {invalid}. Valid: {list(BENCHMARK_CATALOG)}")
        resolved_benchmarks = list(dict.fromkeys(custom_benchmarks))
        if suite not in BENCHMARK_SUITES:
            suite = "custom"
    else:
        if suite not in BENCHMARK_SUITES:
            raise ValueError(f"Unknown eval suite '{suite}'. Valid: {list(BENCHMARK_SUITES)}")
        resolved_benchmarks = list(BENCHMARK_SUITES[suite])

    with session_scope() as session:
        mv = session.get(ModelVersion, model_version_id)
        if not mv:
            raise ValueError(f"ModelVersion {model_version_id} not found")
        parent_id = mv.parent_id
        mv_name = mv.name

        ev = EvalRun(
            model_version_id=model_version_id,
            parent_version_id=parent_id,
            job_id=job_id,
            suite=suite,
            engine="lm-eval" if suite not in ("behavior", "speed") else f"lab-{suite}",
            limit_samples=limit_samples,
            status="queued",
        )
        session.add(ev)
        session.flush()

        eval_job = Job(
            name=f"Eval [{suite}] {mv_name}",
            job_type="eval",
            parent_version_id=parent_id,
            output_version_id=model_version_id,
            engine=ev.engine,
            compute_target="local-mlx",
            status="queued",
            total_steps=max(len(resolved_benchmarks), 1),
            latest_metrics_json=json.dumps(
                {
                    "eval_run_id": ev.id,
                    "use_harness": use_harness,
                    "benchmarks": resolved_benchmarks,
                }
            ),
        )
        session.add(eval_job)
        session.commit()
        session.refresh(ev)
        session.refresh(eval_job)

    q = get_queue()
    rq_job = q.enqueue(execute_job, eval_job.id, job_timeout=7200)
    with session_scope() as session:
        j = session.get(Job, eval_job.id)
        if j:
            j.rq_job_id = rq_job.id
            session.add(j)
            session.commit()
            session.refresh(j)
            eval_job = j
    return ev, eval_job


def run_eval_job(job_id: str) -> dict[str, Any]:
    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job:
            raise ValueError(f"Eval job {job_id} not found")
        meta = json.loads(job.latest_metrics_json or "{}")
        ev_id = meta.get("eval_run_id")
        use_harness = bool(meta.get("use_harness", True))
        custom_benches: Optional[list[str]] = meta.get("benchmarks")
        ev = session.get(EvalRun, ev_id) if ev_id else None
        if not ev:
            raise ValueError(f"EvalRun missing for job {job_id}")
        mv = session.get(ModelVersion, ev.model_version_id)
        if not mv or not mv.local_path:
            raise ValueError(f"ModelVersion {ev.model_version_id} has no local_path")

        ev.status = "running"
        ev.log_path = str(LOGS_DIR / f"{job_id}.log")
        session.add(ev)
        session.commit()

        mv_id = mv.id
        suite = ev.suite
        limit_samples = ev.limit_samples or 100
        model_path = mv.local_path
        parent_id = ev.parent_version_id or mv.parent_id
        quant_fmt = mv.quant_format or "bf16"

    target_benchmarks = custom_benches or BENCHMARK_SUITES.get(suite, BENCHMARK_SUITES["quick"])

    if quant_fmt.startswith("gguf"):
        from lab.surgery import evaluate_gguf_version

        result = evaluate_gguf_version(model_path, suite=suite, benchmarks=target_benchmarks)
    else:
        eval_py = ENGINES_DIR / "eval" / ".venv" / "bin" / "python"
        if not eval_py.exists():
            eval_py = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
        runner = ENGINES_DIR / "eval" / "runner.py"

        spec_dir = RUNTIME_DIR / "eval_specs"
        spec_dir.mkdir(parents=True, exist_ok=True)
        spec_path = spec_dir / f"{ev_id}.json"
        spec_path.write_text(
            json.dumps(
                {
                    "eval_run_id": ev_id,
                    "suite": suite,
                    "model_path": model_path,
                    "limit_samples": limit_samples,
                    "benchmarks": target_benchmarks,
                    "behavior_file": str(PLUGINS_DIR / "evals" / "behavior_suite.json"),
                    "canonical_items": CANONICAL_BENCHMARK_ITEMS,
                    "use_harness": use_harness,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        proc = subprocess.Popen(
            [str(eval_py), str(runner), "--spec", str(spec_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        result = {}
        partial_scores: dict[str, float] = {}
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            line = raw_line.rstrip()
            if not line:
                continue
            append_job_log(job_id, line)
            if line.startswith("LAB_EVAL_PROGRESS "):
                pinfo = json.loads(line[len("LAB_EVAL_PROGRESS ") :])
                with session_scope() as session:
                    j = session.get(Job, job_id)
                    if j:
                        step = int(pinfo.get("step", 1))
                        tot = max(int(pinfo.get("total", len(target_benchmarks))), 1)
                        j.current_step = step - 1
                        j.total_steps = tot
                        j.progress = round(((step - 1) / tot) * 100.0, 1)
                        m = json.loads(j.latest_metrics_json or "{}")
                        m["current_benchmark"] = pinfo.get("benchmark")
                        m["partial_scores"] = partial_scores
                        j.latest_metrics_json = json.dumps(m)
                        session.add(j)
                        session.commit()
            elif line.startswith("LAB_EVAL_METRIC "):
                minfo = json.loads(line[len("LAB_EVAL_METRIC ") :])
                bname = str(minfo.get("benchmark", ""))
                bscore = float(minfo.get("score", 0.0))
                partial_scores[bname] = bscore
                with session_scope() as session:
                    j = session.get(Job, job_id)
                    if j:
                        step = int(minfo.get("step", len(partial_scores)))
                        tot = max(int(minfo.get("total", len(target_benchmarks))), 1)
                        j.current_step = step
                        j.total_steps = tot
                        j.progress = round((step / tot) * 100.0, 1)
                        m = json.loads(j.latest_metrics_json or "{}")
                        m["current_benchmark"] = bname
                        m["partial_scores"] = partial_scores
                        j.latest_metrics_json = json.dumps(m)
                        session.add(j)
                        session.commit()
            elif line.startswith("LAB_EVAL_RESULT "):
                result = json.loads(line[len("LAB_EVAL_RESULT ") :])
        ret = proc.wait()
        if ret != 0 or not result:
            raise RuntimeError(f"Evaluation runner exited with code {ret}")

    scores: dict[str, float] = result.get("scores", {})
    agg_score = float(result.get("aggregate_score", 0.0))
    speed_metrics = result.get("speed_metrics", {})

    deltas: dict[str, float] = {}
    reg_flagged = False
    reg_details: list[dict[str, Any]] = []

    with session_scope() as session:
        if parent_id:
            parent_runs = list(
                session.exec(
                    select(EvalRun)
                    .where(
                        EvalRun.model_version_id == parent_id,
                        EvalRun.status == "completed",
                    )
                    .order_by(col(EvalRun.created_at).asc())
                ).all()
            )
            if parent_runs:
                merged_parent, _ = _merged_scores_for_runs(parent_runs)
                p_scores = {k: v["score"] for k, v in merged_parent.items()}
                deltas, reg_flagged, reg_details = compute_parent_deltas(scores, p_scores)

        ev = session.get(EvalRun, ev_id)
        if ev:
            ev.status = "completed"
            ev.scores_json = json.dumps(scores)
            ev.aggregate_score = agg_score
            ev.parent_deltas_json = json.dumps(deltas)
            ev.regression_flagged = reg_flagged
            ev.regression_details_json = json.dumps(reg_details)
            ev.speed_metrics_json = json.dumps(speed_metrics)
            ev.finished_at = datetime.now(timezone.utc)
            session.add(ev)
            session.commit()

    # Persist unified scorecard snapshot onto ModelVersion.exports_json["scorecard"]
    build_model_scorecards(persist=True, only_version_id=mv_id)

    return {
        "eval_run_id": ev_id,
        "suite": suite,
        "scores": scores,
        "aggregate_score": agg_score,
        "parent_deltas": deltas,
        "regression_flagged": reg_flagged,
        "regressions": reg_details,
    }


def build_model_scorecards(
    persist: bool = True,
    only_version_id: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build (and persist onto ModelVersion) a unified saved Scorecard & Readiness Profile for every local model."""
    with session_scope() as session:
        all_versions = list(
            session.exec(select(ModelVersion).order_by(col(ModelVersion.created_at).desc())).all()
        )
        version_map = {mv.id: mv for mv in all_versions}
        completed_runs = list(
            session.exec(
                select(EvalRun)
                .where(EvalRun.status == "completed")
                .order_by(col(EvalRun.created_at).asc())
            ).all()
        )

    runs_by_mv: dict[str, list[EvalRun]] = {}
    for ev in completed_runs:
        runs_by_mv.setdefault(ev.model_version_id, []).append(ev)

    merged_by_mv: dict[str, dict[str, dict[str, Any]]] = {}
    speed_by_mv: dict[str, dict[str, float]] = {}
    for mv in all_versions:
        m_scores, m_speed = _merged_scores_for_runs(runs_by_mv.get(mv.id, []))
        merged_by_mv[mv.id] = m_scores
        speed_by_mv[mv.id] = m_speed

    # Map parent -> compiled child quant versions
    compiled_children: dict[str, list[dict[str, Any]]] = {}
    for mv in all_versions:
        if mv.stage == "quant" and mv.parent_id:
            compiled_children.setdefault(mv.parent_id, []).append(
                {
                    "id": mv.id,
                    "name": mv.name,
                    "quant_format": mv.quant_format,
                    "size_bytes": mv.size_bytes,
                    "local_path": mv.local_path,
                }
            )

    scorecards: list[dict[str, Any]] = []
    persisted_updates: dict[str, dict[str, Any]] = {}

    for mv in all_versions:
        if only_version_id and mv.id != only_version_id:
            continue

        files_exist = bool(mv.local_path and Path(mv.local_path).exists())
        saved_bench = merged_by_mv.get(mv.id, {})
        speed = speed_by_mv.get(mv.id, {})
        exp = json.loads(mv.exports_json or "{}")

        # Resolve comparison parent (direct parent; and if quant's direct parent has no score for a benchmark, check base ancestor)
        parent_mv = version_map.get(mv.parent_id) if mv.parent_id else None
        parent_scores_flat: dict[str, float] = {}
        if parent_mv:
            if parent_mv.parent_id and parent_mv.parent_id in merged_by_mv:
                for bk, bobj in merged_by_mv[parent_mv.parent_id].items():
                    parent_scores_flat[bk] = bobj["score"]
            for bk, bobj in merged_by_mv.get(parent_mv.id, {}).items():
                parent_scores_flat[bk] = bobj["score"]

        child_flat = {bk: bobj["score"] for bk, bobj in saved_bench.items()}
        deltas, reg_flagged, regressions = compute_parent_deltas(child_flat, parent_scores_flat)

        # Attach per-benchmark deltas & human metadata
        enriched_benchmarks: dict[str, dict[str, Any]] = {}
        pillar_buckets: dict[str, list[float]] = {}
        for bk, bobj in saved_bench.items():
            cmeta = BENCHMARK_CATALOG.get(bk, {})
            pillar = cmeta.get("pillar", "knowledge")
            pillar_buckets.setdefault(pillar, []).append(bobj["score"])
            enriched_benchmarks[bk] = {
                **bobj,
                "label": cmeta.get("label", bk),
                "pillar": pillar,
                "unit": cmeta.get("unit", "%"),
                "delta": deltas.get(bk),
                "parent_score": parent_scores_flat.get(bk),
            }

        pillar_scores = {
            pid: round(sum(vals) / len(vals), 1)
            for pid, vals in pillar_buckets.items()
            if vals
        }
        overall_score = (
            round(sum(child_flat.values()) / len(child_flat), 1)
            if child_flat
            else None
        )
        overall_delta = (
            round(sum(deltas.values()) / len(deltas), 1)
            if deltas
            else None
        )

        # Quantization quality retention % vs parent 16-bit model
        quant_retention_pct: Optional[float] = None
        if mv.stage == "quant" and parent_mv and overall_score is not None:
            p_vals = [parent_scores_flat[k] for k in child_flat if k in parent_scores_flat and parent_scores_flat[k] > 0]
            c_vals = [child_flat[k] for k in child_flat if k in parent_scores_flat and parent_scores_flat[k] > 0]
            if p_vals and sum(p_vals) > 0:
                quant_retention_pct = round(min((sum(c_vals) / sum(p_vals)) * 100.0, 105.0), 1)

        # Active distribution channels (on this version OR any of its compiled children)
        channels: list[str] = []
        if exp.get("lmstudio"):
            channels.append("lmstudio")
        if exp.get("ollama"):
            channels.append("ollama")
        if exp.get("hf_pushed"):
            channels.append("huggingface")
        if exp.get("release_bundle"):
            channels.append("release_bundle")
        for child_info in compiled_children.get(mv.id, []):
            cmv = version_map.get(child_info["id"])
            if cmv:
                cexp = json.loads(cmv.exports_json or "{}")
                if cexp.get("lmstudio") and "lmstudio" not in channels:
                    channels.append("lmstudio")
                if cexp.get("ollama") and "ollama" not in channels:
                    channels.append("ollama")
                if cexp.get("hf_pushed") and "huggingface" not in channels:
                    channels.append("huggingface")
                if cexp.get("release_bundle") and "release_bundle" not in channels:
                    channels.append("release_bundle")

        arena_total = mv.arena_wins + mv.arena_losses + mv.arena_ties
        working_verified = files_exist and (
            len(child_flat) > 0
            or bool(speed)
            or bool(exp.get("sample_generation"))
            or arena_total > 0
        )
        child_quants = compiled_children.get(mv.id, [])
        is_compiled = mv.stage == "quant" or (mv.quant_format or "") in (
            "gguf-Q4_K_M",
            "gguf-Q5_K_M",
            "gguf-Q8_0",
            "mlx-4bit",
            "mlx-8bit",
        ) or len(child_quants) > 0

        # Readiness verdict
        if not files_exist:
            readiness = {
                "status": "missing_files",
                "label": "Weights Missing",
                "tone": "destructive",
                "summary": "Local checkpoint directory is not present on disk.",
            }
        elif len(child_flat) == 0:
            readiness = {
                "status": "unscored",
                "label": "Needs Benchmark",
                "tone": "secondary",
                "summary": "Weights are on disk, but no capability benchmark scores are saved yet.",
            }
        elif reg_flagged:
            dropped_names = ", ".join(
                BENCHMARK_CATALOG.get(r["benchmark"], {}).get("label", r["benchmark"])
                for r in regressions
            )
            readiness = {
                "status": "regression",
                "label": "Regression Warning",
                "tone": "destructive",
                "summary": f"Dropped >2 pts vs base parent on: {dropped_names}.",
            }
        elif channels:
            readiness = {
                "status": "published",
                "label": "Published & Live",
                "tone": "success",
                "summary": f"Scored ({len(child_flat)} benchmarks) & distributed to {', '.join(channels)}.",
            }
        elif mv.stage != "base" and not is_compiled:
            readiness = {
                "status": "needs_compile",
                "label": "Scored — Compile to Ship",
                "tone": "warning",
                "summary": f"Scored across {len(child_flat)} benchmarks with no regressions. Compile GGUF/MLX next to distribute.",
            }
        else:
            readiness = {
                "status": "ready",
                "label": "Ready to Publish",
                "tone": "success",
                "summary": f"Working, scored across {len(child_flat)} benchmarks, and ready for distribution.",
            }

        latest_eval_at = max(
            (b["updated_at"] for b in saved_bench.values()),
            default=None,
        )

        card = {
            "model_version_id": mv.id,
            "model_id": mv.model_id,
            "name": mv.name,
            "stage": mv.stage,
            "quant_format": mv.quant_format or "bf16",
            "params_b": mv.params_b,
            "size_bytes": mv.size_bytes,
            "local_path": mv.local_path,
            "files_exist": files_exist,
            "working_verified": working_verified,
            "parent_id": mv.parent_id,
            "parent_name": parent_mv.name if parent_mv else None,
            "overall_score": overall_score,
            "overall_delta": overall_delta,
            "benchmarks_count": len(child_flat),
            "pillar_scores": pillar_scores,
            "saved_benchmarks": enriched_benchmarks,
            "regression_flagged": reg_flagged,
            "regressions": regressions,
            "speed_metrics": speed,
            "quant_retention_pct": quant_retention_pct,
            "elo_rating": round(mv.elo_rating, 1),
            "arena_record": {
                "wins": mv.arena_wins,
                "losses": mv.arena_losses,
                "ties": mv.arena_ties,
                "total": arena_total,
            },
            "compiled_builds": child_quants,
            "distribution_channels": channels,
            "specializer_audit": exp.get("specializer_audit"),
            "exports": {
                "lmstudio": exp.get("lmstudio"),
                "ollama": exp.get("ollama"),
                "hf_pushed": exp.get("hf_pushed"),
                "hf_pending": exp.get("hf_pending"),
                "release_bundle": exp.get("release_bundle"),
            },
            "readiness": readiness,
            "last_scored_at": latest_eval_at,
            "created_at": mv.created_at.isoformat(),
        }
        scorecards.append(card)
        persisted_updates[mv.id] = {
            "overall_score": overall_score,
            "overall_delta": overall_delta,
            "benchmarks_count": len(child_flat),
            "pillar_scores": pillar_scores,
            "scores": child_flat,
            "deltas": deltas,
            "speed_metrics": speed,
            "readiness_status": readiness["status"],
            "readiness_label": readiness["label"],
            "last_scored_at": latest_eval_at,
        }

    if persist and persisted_updates:
        with session_scope() as session:
            for mvid, snap in persisted_updates.items():
                row = session.get(ModelVersion, mvid)
                if not row:
                    continue
                exp = json.loads(row.exports_json or "{}")
                if exp.get("scorecard") != snap:
                    exp["scorecard"] = snap
                    row.exports_json = json.dumps(exp)
                    session.add(row)
            session.commit()

    return scorecards


def build_leaderboard(suite: Optional[str] = None) -> list[dict[str, Any]]:
    """Return local run-level leaderboard comparing base vs fine-tunes/quants with parent deltas & Elo."""
    with session_scope() as session:
        versions = {mv.id: mv for mv in session.exec(select(ModelVersion)).all()}
        stmt = select(EvalRun).where(EvalRun.status == "completed")
        if suite:
            stmt = stmt.where(EvalRun.suite == suite)
        runs = list(session.exec(stmt.order_by(col(EvalRun.aggregate_score).desc())).all())

    rows: list[dict[str, Any]] = []
    for ev in runs:
        mv = versions.get(ev.model_version_id)
        parent_mv = versions.get(ev.parent_version_id) if ev.parent_version_id else None
        rows.append(
            {
                "eval_run_id": ev.id,
                "suite": ev.suite,
                "model_version_id": ev.model_version_id,
                "model_name": mv.name if mv else ev.model_version_id,
                "stage": mv.stage if mv else "unknown",
                "quant_format": mv.quant_format if mv else "bf16",
                "parent_version_id": ev.parent_version_id,
                "parent_name": parent_mv.name if parent_mv else None,
                "aggregate_score": ev.aggregate_score,
                "scores": json.loads(ev.scores_json or "{}"),
                "parent_deltas": json.loads(ev.parent_deltas_json or "{}"),
                "regression_flagged": ev.regression_flagged,
                "regressions": json.loads(ev.regression_details_json or "[]"),
                "speed_metrics": json.loads(ev.speed_metrics_json or "{}"),
                "elo_rating": round(mv.elo_rating, 1) if mv else 1200.0,
                "created_at": ev.created_at.isoformat(),
            }
        )
    return rows
