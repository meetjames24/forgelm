"""Phase 1 acceptance tests: schema tables, parent_id lineage, and status probe."""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from lab.db import engine, init_db, session_scope
from lab.main import app
from lab.models import Model, ModelVersion


def test_schema_tables_exist() -> None:
    init_db()
    inspector = inspect(engine)
    tables = set(inspector.get_table_names())
    required = {
        "models",
        "model_versions",
        "datasets",
        "recipes",
        "jobs",
        "eval_runs",
        "compute_targets",
        "cost_ledger",
        "arena_matches",
        "app_settings",
    }
    assert required.issubset(tables), f"Missing tables: {required - tables}"


def test_model_version_parent_lineage() -> None:
    init_db()
    with session_scope() as session:
        if not session.get(Model, "test/tiny-base"):
            session.add(Model(id="test/tiny-base", family="tiny", params_b=0.01, architecture="LlamaForCausalLM"))
            session.commit()
        parent = ModelVersion(model_id="test/tiny-base", name="tiny-base", stage="base")
        session.add(parent)
        session.commit()
        session.refresh(parent)

        child = ModelVersion(
            model_id="test/tiny-base",
            name="tiny-sft",
            parent_id=parent.id,
            stage="sft",
        )
        session.add(child)
        session.commit()
        session.refresh(child)
        assert child.parent_id == parent.id

        # clean up test records (flush children before parent for SQLite self-FK)
        from sqlmodel import select
        for mv in session.exec(
            select(ModelVersion).where(
                ModelVersion.model_id == "test/tiny-base",
                ModelVersion.parent_id.is_not(None),
            )
        ).all():
            session.delete(mv)
        session.flush()
        for mv in session.exec(
            select(ModelVersion).where(ModelVersion.model_id == "test/tiny-base")
        ).all():
            session.delete(mv)
        session.flush()
        m = session.get(Model, "test/tiny-base")
        if m:
            session.delete(m)
        session.commit()


def test_health_and_compute_targets_api() -> None:
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True

    targets = client.get("/api/compute-targets")
    assert targets.status_code == 200
    ids = {t["id"] for t in targets.json()}
    assert {"local-mlx", "local-cpu", "cloud-skypilot"}.issubset(ids)
