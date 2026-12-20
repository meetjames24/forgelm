"""Phase 2 acceptance tests: dynamic architecture discovery, memory/SkyPilot badges, 200+ models, 135M pull."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from lab.arch_discovery import build_supported_architecture_map
from lab.estimator import evaluate_model_targets
from lab.main import app


def test_dynamic_architecture_discovery() -> None:
    arch_map = build_supported_architecture_map()
    counts = arch_map["engine_type_counts"]
    assert counts["mlx"] >= 10
    assert counts["litgpt"] >= 5
    assert "LlamaForCausalLM" in arch_map["arch_to_engines"]
    assert "Qwen2ForCausalLM" in arch_map["arch_to_engines"]


def test_memory_and_skypilot_estimator() -> None:
    mem_small, targets_small, fits_small = evaluate_model_targets(params_b=0.135)
    assert fits_small is True
    assert "full_ft" in targets_small["local_mlx"]["methods"]
    assert targets_small["cloud_skypilot"]["usd_hr"] > 0

    mem_big, targets_big, fits_big = evaluate_model_targets(params_b=70.0)
    assert fits_big is False
    assert mem_big["qlora"] > 50.0
    assert targets_big["cloud_skypilot"]["vram_gb"] >= 80.0


def test_registry_has_200_plus_models_and_pulled_135m() -> None:
    client = TestClient(app)
    res = client.get("/api/models?limit=350")
    assert res.status_code == 200
    payload = res.json()
    assert payload["total"] >= 200, f"Expected >=200 trainable models, got {payload['total']}"

    starters = client.get("/api/models?starter_only=true")
    assert starters.status_code == 200
    assert starters.json()["count"] >= 4

    smol = client.get("/api/models?q=HuggingFaceTB/SmolLM2-135M").json()["items"]
    assert any(m["id"] == "HuggingFaceTB/SmolLM2-135M" for m in smol)
    target = next(m for m in smol if m["id"] == "HuggingFaceTB/SmolLM2-135M")
    assert target["pulled_status"] == "pulled"
    assert target["local_path"] and (Path(target["local_path"]) / "config.json").exists()
    fits = json.loads(target["fits_targets_json"])
    assert fits["local_mlx"]["fits_train"] is True

    # Verify Gemma 4 & Meta Muse Glimmer search + setup-guide diagnostic
    g4 = client.get("/api/models?q=gemma%204").json()
    assert g4["count"] >= 3, f"Expected Gemma 4 models in registry, got {g4['count']}"
    assert any("gemma-4" in m["id"].lower() for m in g4["items"])

    glimmer = client.get("/api/models?q=muse%20glimmer").json()
    assert glimmer["count"] >= 2, f"Expected Meta Muse Glimmer models in registry, got {glimmer['count']}"

    guide = client.get("/api/setup-guide")
    assert guide.status_code == 200
    assert guide.json()["local_stack"]["ready_now"] is True

    plan = client.get("/api/models/pull-plan?model_id=HuggingFaceTB/SmolLM2-135M").json()
    assert plan["source"] == "Hugging Face Hub"
    assert plan["source_url"] == "https://huggingface.co/HuggingFaceTB/SmolLM2-135M"

    act = client.get("/api/activity").json()
    assert act["steps"]["step1_models_ready"] >= 1
