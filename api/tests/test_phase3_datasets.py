"""Phase 3 acceptance tests: HF dataset import, local multi-format folder import (jsonl/csv/txt/md/pdf),
format auto-conversion, PII/dup/malformed/token stats report, and n-gram contamination blocking.
"""

from __future__ import annotations

import json
from pathlib import Path

from pypdf import PdfWriter

from lab.datasets_pipeline import (
    convert_existing_dataset,
    import_local_path,
    set_contamination_override,
)
from lab.db import session_scope
from lab.models import Dataset


def _make_tiny_pdf_with_text(path: Path, text: str) -> None:
    """Write a minimal valid 1-page PDF containing extractable text."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=400, height=200)
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font)
    resources = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})})
    page[NameObject("/Resources")] = resources
    safe_txt = text.replace("(", "").replace(")", "")
    stream = DecodedStreamObject()
    stream.set_data(f"BT /F1 12 Tf 20 100 Td ({safe_txt}) Tj ET".encode("latin-1"))
    page[NameObject("/Contents")] = writer._add_object(stream)
    with open(path, "wb") as fh:
        writer.write(fh)


def test_local_folder_multiformat_import_and_conversions(tmp_path: Path) -> None:
    folder = tmp_path / "clinical_notes_bundle"
    folder.mkdir()

    # 1. JSONL with duplicate + malformed + PII email
    (folder / "sft.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"instruction": "Explain sepsis triage.", "input": "", "output": "Measure lactate and administer early broad-spectrum antibiotics."}),
                json.dumps({"instruction": "Explain sepsis triage.", "input": "", "output": "Measure lactate and administer early broad-spectrum antibiotics."}),
                "{not-valid-json",
                json.dumps({"instruction": "Contact study coordinator", "input": "", "output": "Reach Dr. Smith at coordinator@hospital.org or 555-234-5678."}),
            ]
        ),
        encoding="utf-8",
    )
    # 2. CSV
    (folder / "qa.csv").write_text(
        "instruction,input,output\nWhat is preload?,Cardiology,End-diastolic ventricular wall stretch.\n",
        encoding="utf-8",
    )
    # 3. Markdown + TXT
    (folder / "notes.md").write_text(
        "# Antibiotic Stewardship\n\nNarrow empiric coverage once blood culture susceptibilities return.\n",
        encoding="utf-8",
    )
    (folder / " vignette.txt").write_text(
        "Renal dosing adjustments prevent beta-lactam neurotoxicity in acute kidney injury.\n",
        encoding="utf-8",
    )
    # 4. PDF -> text
    _make_tiny_pdf_with_text(
        folder / "protocol.pdf",
        "Early norepinephrine maintains mean arterial pressure above 65 mmHg in distributive shock.",
    )

    ds = import_local_path(str(folder), name="Local Folder UnitFixture")
    created_ids = [ds.id]
    try:
        assert ds.row_count >= 5
        assert ds.duplicate_count >= 1
        assert ds.malformed_count >= 1
        assert ds.pii_flagged_count >= 1
        tok_stats = json.loads(ds.token_stats_json)
        assert tok_stats["total_tokens"] > 20
        assert ds.train_rows >= 4 and ds.val_rows >= 1
        assert ds.contamination_blocked is False

        # Test conversions across all 5 target schemas
        for fmt in ("chatml", "sharegpt", "preference", "grpo", "raw_text", "alpaca"):
            conv = convert_existing_dataset(ds.id, target_format=fmt)
            created_ids.append(conv.id)
            assert conv.format == fmt
            assert conv.row_count >= 5
    finally:
        import shutil as _shutil
        from lab.config import DATASETS_DIR

        with session_scope() as s:
            for cid in created_ids:
                row = s.get(Dataset, cid)
                if row:
                    s.delete(row)
                _shutil.rmtree(DATASETS_DIR / cid, ignore_errors=True)
            s.commit()


def test_contamination_detection_and_override(tmp_path: Path) -> None:
    leaked = tmp_path / "leaked.jsonl"
    # Intentionally leak verbatim GSM8K benchmark item from BENCHMARK_SUITES
    leaked.write_text(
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
    ds = import_local_path(str(leaked), name="Leaked GSM8K Test")
    try:
        assert ds.contamination_max_overlap > 0.05
        assert ds.contamination_blocked is True
        assert ds.contamination_override is False

        updated = set_contamination_override(ds.id, override=True)
        assert updated.contamination_override is True
    finally:
        import shutil as _shutil
        from lab.config import DATASETS_DIR

        with session_scope() as s:
            row = s.get(Dataset, ds.id)
            if row:
                s.delete(row)
            s.commit()
        _shutil.rmtree(DATASETS_DIR / ds.id, ignore_errors=True)


def test_hf_and_local_acceptance_datasets_exist() -> None:
    from fastapi.testclient import TestClient
    from sqlmodel import select
    from lab.datasets_pipeline import normalize_hf_dataset_ref
    from lab.main import app

    assert (
        normalize_hf_dataset_ref("https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/viewer/default/train_sft")
        == "HuggingFaceH4/ultrachat_200k"
    )

    client = TestClient(app)
    coding = client.get("/api/datasets/search-hf?category=coding&limit=8")
    assert coding.status_code == 200
    assert len(coding.json()) >= 2

    inspected = client.get(
        "/api/datasets/inspect-hf?repo_id=https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k"
    )
    assert inspected.status_code == 200
    info = inspected.json()
    assert info["repo_id"] == "HuggingFaceH4/ultrachat_200k"
    assert info["recommended_split"] == "train_sft"
    assert len(info["sample_rows"]) >= 1

    with session_scope() as session:
        all_ds = list(session.exec(select(Dataset)).all())
        sources = {d.source_type for d in all_ds}
        assert "hf" in sources, "Expected at least one imported HF dataset"
        assert "local" in sources, "Expected at least one imported local folder dataset"
