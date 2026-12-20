"""Phase 6 acceptance tests: evaluation suites, >2.0pt parent regression flagging,
base vs fine-tune leaderboard with deltas, and blind A/B Arena with persistent Elo.
"""

from __future__ import annotations

from lab.arena import create_blind_battle, elo_standings, record_arena_vote, update_elo
from lab.benchmarks_ref import BENCHMARK_SUITES
from lab.evals import build_leaderboard, compute_parent_deltas


def test_suite_definitions_and_2pt_regression_flag() -> None:
    assert {
        "leaderboard_v2",
        "coding",
        "quick",
        "full",
        "medical",
        "behavior",
        "speed",
    }.issubset(set(BENCHMARK_SUITES.keys()))
    assert {"mmlu_pro", "gpqa_diamond", "math_500", "ifeval", "bbh", "truthfulqa"} == set(
        BENCHMARK_SUITES["leaderboard_v2"]
    )
    assert {"humaneval", "mbpp", "bfcl_tool_use", "json_schema"} == set(
        BENCHMARK_SUITES["coding"]
    )
    assert {"mmlu", "gsm8k", "arc_challenge", "hellaswag"} == set(BENCHMARK_SUITES["quick"])
    assert {"mmlu_pro", "gpqa_diamond", "humaneval", "ifeval", "bbh", "truthfulqa"}.issubset(
        set(BENCHMARK_SUITES["full"])
    )
    assert {"medqa_4options", "medmcqa", "pubmedqa"}.issubset(set(BENCHMARK_SUITES["medical"]))

    parent = {"mmlu": 45.0, "gsm8k": 30.0, "arc_challenge": 40.0, "hellaswag": 55.0}
    child_ok = {"mmlu": 46.5, "gsm8k": 28.5, "arc_challenge": 41.0, "hellaswag": 55.0}
    deltas_ok, flagged_ok, regs_ok = compute_parent_deltas(child_ok, parent)
    assert flagged_ok is False
    assert regs_ok == []
    assert deltas_ok["mmlu"] == 1.5

    child_drop = {"mmlu": 46.5, "gsm8k": 27.4, "arc_challenge": 41.0, "hellaswag": 55.0}
    deltas_bad, flagged_bad, regs_bad = compute_parent_deltas(child_drop, parent)
    assert flagged_bad is True
    assert len(regs_bad) == 1
    assert regs_bad[0]["benchmark"] == "gsm8k"
    assert regs_bad[0]["delta"] == -2.6


def test_saved_model_scorecards_and_catalog() -> None:
    from fastapi.testclient import TestClient
    from lab.main import app

    client = TestClient(app)
    cat = client.get("/api/evals/catalog")
    assert cat.status_code == 200
    body = cat.json()
    assert "humaneval" in body["benchmarks"]
    assert "gpqa_diamond" in body["benchmarks"]
    assert len(body["reference_baselines"]) >= 4

    sc_resp = client.get("/api/evals/scorecards")
    assert sc_resp.status_code == 200
    cards = sc_resp.json()
    assert len(cards) >= 3
    scored_cards = [c for c in cards if c["benchmarks_count"] > 0]
    assert len(scored_cards) >= 2
    assert all("readiness" in c and "status" in c["readiness"] for c in cards)


def test_leaderboard_shows_base_vs_finetune_with_deltas() -> None:
    lb = build_leaderboard(suite="quick")
    stages = {r["stage"] for r in lb}
    assert "base" in stages, "Leaderboard must include base ModelVersion"
    assert "sft" in stages, "Leaderboard must include fine-tuned SFT ModelVersion"
    sft_rows = [r for r in lb if r["stage"] == "sft" and r["parent_deltas"]]
    assert len(sft_rows) >= 1, "Expected SFT leaderboard row with computed parent_deltas"


def test_blind_arena_and_persistent_elo() -> None:
    from sqlmodel import select
    from lab.db import session_scope
    from lab.models import ModelVersion

    new_a, new_b = update_elo(1200.0, 1200.0, outcome_a=1.0)
    assert new_a == 1216.0 and new_b == 1184.0

    with session_scope() as s:
        small_mvs = list(
            s.exec(
                select(ModelVersion).where(
                    ModelVersion.model_id == "HuggingFaceTB/SmolLM2-135M",
                    ModelVersion.stage.in_(["base", "sft"]),
                )
            ).all()
        )
        assert len(small_mvs) >= 2
        va_id, vb_id = small_mvs[0].id, small_mvs[1].id

    battle = create_blind_battle(
        prompt="Explain pulse oximetry limitations in carbon monoxide poisoning.",
        version_a_id=va_id,
        version_b_id=vb_id,
        max_tokens=32,
    )
    assert "version_a_id" not in battle
    assert "version_b_id" not in battle
    assert battle["winner"] == "pending"
    assert len(battle["response_a"]) > 0
    assert len(battle["response_b"]) > 0

    voted = record_arena_vote(battle["match_id"], winner="a")
    assert voted["winner"] == "a"
    assert voted["model_a"]["elo_delta"] > 0
    assert voted["model_b"]["elo_delta"] < 0

    standings = elo_standings()
    assert any(s["wins"] >= 1 for s in standings)
