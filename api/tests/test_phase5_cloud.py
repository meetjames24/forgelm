"""Phase 5 acceptance tests: 8B QLoRA SkyPilot dry-run cost, SkyPilot SDK YAML validation,
hard monthly budget cap enforcement, mandatory explicit confirm_token gate, and CostLedger tracking.
"""

from __future__ import annotations

import pytest
from sqlmodel import select

from lab.cloud import (
    confirm_and_enqueue_cloud_job,
    dry_run_cloud_estimate,
    prepare_or_authorize_cloud_job,
    prepare_smoke_job_preview,
)
from lab.db import get_app_setting, session_scope, set_app_setting
from lab.models import CostLedger, Dataset
from lab.recipes import create_recipe


def test_8b_qlora_dry_run_and_skypilot_sdk_validation() -> None:
    est = dry_run_cloud_estimate(
        model_id="meta-llama/Llama-3.1-8B",
        params_b=8.0,
        recipe_type="sft",
        sub_method="qlora",
        dataset_tokens=2_000_000,
        max_steps=500,
        spot=True,
    )
    assert est["params_b"] == 8.0
    assert est["gpu"]["vram_gb"] >= 16.0
    assert est["estimated_hours"] > 0.0
    assert est["estimated_usd"] > 0.0
    assert est["autostop_minutes"] == 10
    assert est["spot_checkpoint_recovery"] is True
    assert est["skypilot_validation"]["valid"] is True
    assert est["skypilot_validation"]["validator"] == "skypilot-sdk"
    assert "autostop:" in est["skypilot_yaml"]

    with session_scope() as session:
        rows = list(session.exec(select(CostLedger).where(CostLedger.status == "dry_run")).all())
        assert len(rows) >= 1


def test_hard_monthly_budget_cap_and_explicit_confirm_gate() -> None:
    orig_budget = float(get_app_setting("monthly_budget_usd", 25.0))
    cloud_rcp = None
    staged = None
    smoke = None
    try:
        with session_scope() as session:
            ds = session.exec(select(Dataset)).first()
            assert ds is not None
            ds_id = ds.id

        cloud_rcp = create_recipe(
            name="Llama-3.1-8B Cloud QLoRA Gate Test",
            recipe_type="sft",
            sub_method="qlora",
            model_id="meta-llama/Llama-3.1-8B",
            dataset_id=ds_id,
            compute_target="cloud-skypilot",
            hyperparams={"max_steps": 500},
        )

        # 1. Tiny budget cap ($0.001) must hard-block launch
        set_app_setting("monthly_budget_usd", 0.001)
        with pytest.raises(PermissionError, match="budget cap exceeded"):
            prepare_or_authorize_cloud_job(cloud_rcp.id)

        # 2. Restore $25 budget: launch without confirm_token must stop in `awaiting_confirm`
        set_app_setting("monthly_budget_usd", 25.0)
        staged = prepare_or_authorize_cloud_job(cloud_rcp.id, confirm_token=None)
        assert staged.status == "awaiting_confirm"
        assert staged.confirm_token and staged.confirm_token.startswith("confirm_")
        assert staged.estimated_cost_usd > 0

        # 3. 15-min cheapest-GPU smoke preview also stages in `awaiting_confirm` and never spends $0
        smoke = prepare_smoke_job_preview()
        assert smoke["status"] == "awaiting_confirm"
        assert smoke["estimated_hours"] == 0.25
        assert smoke["skypilot_validation"]["valid"] is True

        # 4. Without cloud credentials configured, confirm gate refuses paid execution cleanly
        with pytest.raises(PermissionError):
            confirm_and_enqueue_cloud_job(smoke["job_id"], confirm_token="wrong_token")
    finally:
        from lab.models import Job, Recipe

        with session_scope() as s:
            for jid in (staged.id if staged else None, smoke["job_id"] if smoke else None):
                if jid:
                    j_row = s.get(Job, jid)
                    if j_row:
                        s.delete(j_row)
            s.flush()
            if cloud_rcp:
                r_row = s.get(Recipe, cloud_rcp.id)
                if r_row:
                    s.delete(r_row)
            s.commit()
        set_app_setting("monthly_budget_usd", orig_budget)
