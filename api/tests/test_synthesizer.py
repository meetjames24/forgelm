"""Tests for Specialist Dataset Synthesizer, Source-Notes Grounding, and Anti-Forgetting Dataset Blender."""

from __future__ import annotations

import json
import shutil

from fastapi.testclient import TestClient
from sqlmodel import select

from lab.config import DATASETS_DIR
from lab.db import session_scope
from lab.main import app
from lab.models import Dataset, Job, new_id
from lab.synthesizer import (
    SPECIALIST_BLUEPRINTS,
    blend_specialist_and_anchor_datasets,
    preview_specialist_synthesis,
    run_synthesis_job,
)


def test_blueprints_and_preview_sft_and_dpo() -> None:
    client = TestClient(app)
    res = client.get("/api/datasets/blueprints")
    assert res.status_code == 200
    body = res.json()
    bp_ids = [b["id"] for b in body["blueprints"]]
    assert "behavioral_strategist" in bp_ids
    assert len(body["teachers"]) >= 1

    prev_dpo = preview_specialist_synthesis(
        {
            "teacher_id": "builtin:blueprint-seed",
            "target_format": "preference",
            "count": 2,
            "source_notes": "When a counterpart stalls with sudden third-party bureaucracy, surface loss aversion.",
        }
    )
    assert prev_dpo["target_format"] == "preference"
    assert len(prev_dpo["examples"]) == 2
    assert "Subtext" in prev_dpo["examples"][0]["chosen"]
    assert len(prev_dpo["examples"][0]["rejected"]) > 20


def test_end_to_end_synthesis_and_replay_blend() -> None:
    created_ds_ids: list[str] = []
    job_id = new_id("job")
    bp = SPECIALIST_BLUEPRINTS[0]
    try:
        with session_scope() as s:
            job = Job(
                id=job_id,
                name="UnitTest Behavioral Strategist SFT",
                job_type="synthesize_dataset",
                engine="builtin",
                compute_target="local-mlx",
                status="running",
                total_steps=8,
                latest_metrics_json=json.dumps(
                    {
                        "name": "UnitTest Behavioral Strategist SFT",
                        "teacher_id": "builtin:blueprint-seed",
                        "target_format": "chatml",
                        "num_examples": 8,
                        "persona": bp["persona"],
                        "lenses": bp["lenses"],
                        "response_structure": bp["response_structure"],
                        "anti_patterns": bp["anti_patterns"],
                        "domains": bp["domains"],
                    }
                ),
            )
            s.add(job)
            s.commit()

        out = run_synthesis_job(job_id)
        synth_id = out["dataset_id"]
        created_ds_ids.append(synth_id)

        with session_scope() as s:
            ds = s.get(Dataset, synth_id)
            assert ds is not None
            assert ds.source_type == "synthetic"
            assert ds.format == "chatml"
            assert ds.train_rows >= 3 and ds.val_rows >= 1

            anchor = s.exec(select(Dataset).where(Dataset.id != synth_id)).first()
            assert anchor is not None
            anchor_id = anchor.id

        blended = blend_specialist_and_anchor_datasets(
            specialist_dataset_id=synth_id,
            anchor_dataset_id=anchor_id,
            specialist_ratio=0.8,
            max_total_rows=20,
            target_format="chatml",
            name="UnitTest Blended Strategist",
        )
        created_ds_ids.append(blended.id)
        assert blended.format == "chatml"
        assert blended.row_count >= 4
    finally:
        with session_scope() as s:
            j = s.get(Job, job_id)
            if j:
                s.delete(j)
            s.flush()
            for did in created_ds_ids:
                d = s.get(Dataset, did)
                if d:
                    s.delete(d)
                shutil.rmtree(DATASETS_DIR / did, ignore_errors=True)
            s.commit()
