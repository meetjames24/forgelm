"""Phase 8 acceptance tests: MCP server tools (list_models, pull_model, create_recipe, estimate,
launch_job confirm-token gating, job_status, run_eval, compare), CLI parity, and documentation.
"""

from __future__ import annotations

import json
import subprocess

from sqlmodel import select

from lab.config import ROOT_DIR
from lab.db import session_scope
from lab import mcp_server
from lab.models import Dataset, Job, ModelVersion


def test_mcp_tools_end_to_end() -> None:
    # 1. Registered MCP tools check
    registered = set(mcp_server.mcp._tool_manager._tools.keys())
    required_tools = {
        "list_models",
        "pull_model",
        "create_recipe",
        "estimate",
        "launch_job",
        "job_status",
        "run_eval",
        "compare",
    }
    assert required_tools.issubset(registered), f"Missing MCP tools: {required_tools - registered}"

    # 2. list_models
    models_res = json.loads(mcp_server.list_models(query="SmolLM2", fits_mac=True, limit=10))
    assert models_res["count"] >= 1

    # 3. estimate (8B QLoRA)
    est_res = json.loads(mcp_server.estimate(model_id="meta-llama/Llama-3.1-8B", params_b=8.0, sub_method="qlora"))
    assert est_res["cloud_dry_run"]["estimated_usd"] > 0
    assert est_res["memory_estimates_gb"]["qlora"] > 0

    # 4. create_recipe + launch_job paid cloud confirm-token gate
    with session_scope() as session:
        ds = session.exec(select(Dataset)).first()
        assert ds is not None
        ds_id = ds.id

    cloud_rcp = json.loads(
        mcp_server.create_recipe(
            name="MCP Cloud Gate Recipe",
            recipe_type="sft",
            sub_method="qlora",
            model_id="meta-llama/Llama-3.1-8B",
            dataset_id=ds_id,
            compute_target="cloud-skypilot",
        )
    )
    launched = None
    try:
        launched = json.loads(mcp_server.launch_job(recipe_id=cloud_rcp["recipe_id"]))
        assert launched["status"] == "awaiting_confirm"
        assert launched["requires_explicit_user_approval"] is True
        assert launched["confirm_token"].startswith("confirm_")
    finally:
        from lab.models import Recipe

        with session_scope() as s:
            if launched and launched.get("job_id"):
                j_row = s.get(Job, launched["job_id"])
                if j_row:
                    s.delete(j_row)
                    s.flush()
            r_row = s.get(Recipe, cloud_rcp["recipe_id"])
            if r_row:
                s.delete(r_row)
            s.commit()

    # 5. job_status on completed SFT job
    with session_scope() as session:
        done_job = session.exec(
            select(Job).where(Job.job_type == "train", Job.status == "completed")
        ).first()
        assert done_job is not None
        done_job_id = done_job.id

        base_mv = session.exec(
            select(ModelVersion).where(
                ModelVersion.model_id == "HuggingFaceTB/SmolLM2-135M",
                ModelVersion.stage == "base",
            )
        ).first()
        sft_mv = session.exec(
            select(ModelVersion).where(
                ModelVersion.model_id == "HuggingFaceTB/SmolLM2-135M",
                ModelVersion.stage == "sft",
            )
        ).first()
        assert base_mv is not None and sft_mv is not None
        base_id, sft_id = base_mv.id, sft_mv.id

    st = json.loads(mcp_server.job_status(done_job_id))
    assert st["status"] == "completed"
    assert st["output_version_id"] is not None

    # 6. compare base vs fine-tune
    cmp_res = json.loads(mcp_server.compare(base_id, sft_id))
    assert cmp_res["version_a"]["id"] == base_id
    assert cmp_res["version_b"]["id"] == sft_id
    assert "quick" in cmp_res["suites"]


def test_cli_parity_and_docs_exist() -> None:
    readme = ROOT_DIR / "README.md"
    recipes_doc = ROOT_DIR / "docs" / "RECIPES.md"
    hardware_doc = ROOT_DIR / "docs" / "HARDWARE.md"
    assert readme.exists() and "10-Minute Quickstart" in readme.read_text(encoding="utf-8")
    assert hardware_doc.exists()

    rcp_text = recipes_doc.read_text(encoding="utf-8")
    for required_section in (
        "Pretrain from Scratch",
        "Continued Pretraining",
        "Supervised Fine-Tuning",
        "Preference Optimization",
        "Reinforcement Learning",
        "Knowledge Distillation",
        "Model Merging",
    ):
        assert required_section in rcp_text, f"Missing recipe example: {required_section}"

    lab_bin = ROOT_DIR / "lab"
    proc = subprocess.run([str(lab_bin), "--help"], capture_output=True, text=True, check=False)
    assert proc.returncode == 0
    for sub in ("models", "datasets", "recipes", "jobs", "cloud", "evals", "arena", "export", "settings", "secrets", "mcp"):
        assert sub in proc.stdout
