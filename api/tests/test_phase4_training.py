"""Phase 4 acceptance tests: recipe versioning, auto-engine routing, contamination block,
E2E ~135M SFT with parent_id lineage + MLflow + checkpoints, and E2E ~10M TinyStories scratch pretrain + text generation.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlmodel import select

from lab.datasets_pipeline import import_local_path
from lab.db import session_scope
from lab.models import Job, ModelVersion
from lab.recipes import create_recipe, select_auto_engine, update_recipe_yaml
from lab.training import generate_from_version, launch_recipe_job, list_job_checkpoints


def test_auto_engine_routing_and_recipe_versioning() -> None:
    assert select_auto_engine("pretrain", "full", "local-mlx", 1) == "litgpt"
    assert select_auto_engine("sft", "lora", "local-mlx", 1) == "mlx-tune"
    assert select_auto_engine("sft", "qlora", "cloud-skypilot", 1) == "unsloth"
    assert select_auto_engine("sft", "lora", "cloud-skypilot", 4) == "llama-factory"

    r = create_recipe(name="Unit Test Recipe", recipe_type="sft", sub_method="lora", model_id="HuggingFaceTB/SmolLM2-135M")
    try:
        assert r.version == 1
        assert r.auto_engine == "mlx-tune"

        r2 = update_recipe_yaml(r.id, r.yaml_content.replace("max_steps: 30", "max_steps: 45"))
        assert r2.version == 2
        assert "max_steps: 45" in r2.yaml_content
    finally:
        from lab.models import Recipe

        with session_scope() as s:
            r_row = s.get(Recipe, r.id)
            if r_row:
                s.delete(r_row)
                s.commit()


def test_contaminated_dataset_blocks_training(tmp_path: Path) -> None:
    bad = tmp_path / "contaminated.jsonl"
    bad.write_text(
        json.dumps(
            {
                "instruction": "Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?",
                "input": "",
                "output": "72",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    ds = import_local_path(str(bad), name="Blocked Train Test")
    rec = None
    try:
        assert ds.contamination_blocked is True
        rec = create_recipe(
            name="Blocked SFT",
            recipe_type="sft",
            sub_method="lora",
            model_id="HuggingFaceTB/SmolLM2-135M",
            dataset_id=ds.id,
        )
        with pytest.raises(PermissionError, match="contamination"):
            launch_recipe_job(rec.id)
    finally:
        import shutil as _shutil
        from lab.config import DATASETS_DIR
        from lab.models import Dataset, Recipe

        with session_scope() as s:
            if rec:
                r_row = s.get(Recipe, rec.id)
                if r_row:
                    s.delete(r_row)
                    s.flush()
            d_row = s.get(Dataset, ds.id)
            if d_row:
                s.delete(d_row)
            s.commit()
        _shutil.rmtree(DATASETS_DIR / ds.id, ignore_errors=True)


def test_sft_135m_and_pretrain_10m_acceptance_outputs() -> None:
    with session_scope() as session:
        sft_versions = list(
            session.exec(
                select(ModelVersion).where(
                    ModelVersion.model_id == "HuggingFaceTB/SmolLM2-135M",
                    ModelVersion.stage == "sft",
                )
            ).all()
        )
        assert len(sft_versions) >= 1, "Expected completed SFT ModelVersion for SmolLM2-135M"
        sft_mv = sft_versions[-1]
        assert sft_mv.parent_id is not None, "SFT ModelVersion must link to base parent_id"
        assert sft_mv.mlflow_run_id is not None, "SFT ModelVersion must link to MLflow run"
        assert sft_mv.local_path and (Path(sft_mv.local_path) / "config.json").exists()

        pretrain_versions = list(
            session.exec(select(ModelVersion).where(ModelVersion.stage == "pretrain")).all()
        )
        assert len(pretrain_versions) >= 1, "Expected completed ~10M scratch pretrain ModelVersion"
        pt_mv = pretrain_versions[-1]
        assert 0.004 <= pt_mv.params_b <= 0.03, f"Expected ~10M scratch model, got {pt_mv.params_b}B"
        assert pt_mv.local_path and (Path(pt_mv.local_path) / "model.safetensors").exists()

        # Verify checkpoints exist on completed training jobs
        train_jobs = list(
            session.exec(
                select(Job).where(Job.job_type == "train", Job.status == "completed")
            ).all()
        )
        assert len(train_jobs) >= 2
        assert any(len(list_job_checkpoints(j.id)) >= 1 for j in train_jobs)

    # Verify live text generation from the scratch-pretrained ~10M TinyStories model
    gen = generate_from_version(pt_mv.id, prompt="Once upon a time", max_tokens=32)
    assert len(gen["response"]) > 0
