"""Phase 7 acceptance tests: merging (SLERP/TIES/DARE/linear), GGUF & MLX quantization with auto speed+quick re-eval,
LM Studio folder export + live load + chat, Ollama Modelfile, local /v1/chat/completions, gated HF Model Card, and AGPL firewall.
"""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest
from sqlmodel import col, select

from lab.db import session_scope
from lab.main import app
from lab.models import EvalRun, ModelVersion
from lab.surgery import (
    confirm_hf_push,
    export_to_ollama,
    get_agpl_plugin_status,
    prepare_hf_push,
)


def test_agpl_plugin_off_by_default() -> None:
    st = get_agpl_plugin_status()
    assert st["enabled"] is False
    assert "AGPL" in st["license"]


def test_quantized_versions_and_auto_reevals_exist() -> None:
    with session_scope() as session:
        quants = list(
            session.exec(select(ModelVersion).where(ModelVersion.stage == "quant")).all()
        )
        q_formats = {q.quant_format for q in quants}
        assert "gguf-Q4_K_M" in q_formats, "Expected GGUF Q4_K_M quantized version"
        assert "mlx-4bit" in q_formats, "Expected MLX 4-bit quantized version"

        # Verify automatic speed + quick re-evaluations ran on quantized versions
        mlx_q = next(q for q in quants if q.quant_format == "mlx-4bit")
        ev_suites = {
            ev.suite
            for ev in session.exec(
                select(EvalRun).where(
                    EvalRun.model_version_id == mlx_q.id,
                    EvalRun.status == "completed",
                )
            ).all()
        }
        assert {"speed", "quick"}.issubset(ev_suites), f"Expected speed+quick evals on quant, got {ev_suites}"


def test_merge_version_and_exports_and_openai_chat() -> None:
    with session_scope() as session:
        merges = list(
            session.exec(select(ModelVersion).where(ModelVersion.stage == "merge")).all()
        )
        assert len(merges) >= 1, "Expected at least one merged ModelVersion"

        gguf_mv = session.exec(
            select(ModelVersion)
            .where(ModelVersion.quant_format == "gguf-Q4_K_M")
            .order_by(col(ModelVersion.created_at).desc())
        ).first()
        assert gguf_mv is not None
        gguf_id = gguf_mv.id

        mlx_mv = session.exec(
            select(ModelVersion)
            .where(ModelVersion.stage == "quant", ModelVersion.quant_format == "mlx-4bit")
            .order_by(col(ModelVersion.created_at).desc())
        ).first()
        assert mlx_mv is not None
        mlx_id = mlx_mv.id

    # Ollama Modelfile export
    ol = export_to_ollama(gguf_id)
    assert Path(ol["modelfile"]).exists()
    assert "FROM " in Path(ol["modelfile"]).read_text(encoding="utf-8")

    # Gated private HF push Model Card preview + block without valid confirm_token
    staged = prepare_hf_push(mlx_id, repo_id="james/lab-smollm2-sft-private")
    assert staged["private"] is True
    assert staged["status"] == "awaiting_confirm"
    assert "## Lineage" in staged["model_card"]
    assert "## Evaluation Benchmarks" in staged["model_card"]
    with pytest.raises(PermissionError):
        confirm_hf_push(mlx_id, confirm_token="invalid_token")

    # Local OpenAI-compatible /v1/models and /v1/chat/completions
    client = TestClient(app)
    m_res = client.get("/v1/models")
    assert m_res.status_code == 200
    assert any(item["id"] == mlx_id for item in m_res.json()["data"])

    c_res = client.post(
        "/v1/chat/completions",
        json={
            "model": mlx_id,
            "messages": [{"role": "user", "content": "Say hello in five words."}],
            "max_tokens": 24,
        },
    )
    assert c_res.status_code == 200
    assert len(c_res.json()["choices"][0]["message"]["content"]) > 0

    # Distribution Pipeline + Certified Release Bundle (README + SHA256SUMS + Modelfile + vLLM Compose)
    pipe_res = client.get("/api/exports/pipeline")
    assert pipe_res.status_code == 200
    pipe = pipe_res.json()
    assert len(pipe["candidates"]) >= 2

    pkg_res = client.post(
        "/api/exports/package-release",
        json={"version_id": gguf_id, "hf_namespace": "james"},
    )
    assert pkg_res.status_code == 200
    pkg = pkg_res.json()
    assert Path(pkg["readme_path"]).exists()
    assert Path(pkg["sha256sums_path"]).exists()
    assert Path(pkg["modelfile_path"]).exists()
    assert Path(pkg["vllm_compose_path"]).exists()
    assert "ollama run hf.co/james/" in pkg["readme_preview"]
