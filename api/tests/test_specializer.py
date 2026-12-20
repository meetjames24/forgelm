"""Verification tests for Model Specializer safeguards:
- Group-disjoint entity splitting (patient_id / document stem zero-leakage)
- Class-imbalance Macro-F1 metric lock & raw-accuracy rejection
- Schema Doctor verbal label normalization
- Automated Prompt Optimization (APO) + Independent Auditor receipt verification & Hard Veto
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil

from sqlmodel import select

from lab.config import DATASETS_DIR
from lab.datasets_pipeline import import_local_path
from lab.db import session_scope
from lab.models import Dataset, ModelVersion
from lab.specializer import (
    RECEIPTS_DIR,
    audit_specialization_run,
    heal_dataset_schema,
    inspect_dataset_for_specialization,
    run_apo_baseline,
)


def test_group_disjoint_split_skew_lock_and_schema_doctor(tmp_path: Path) -> None:
    src_file = tmp_path / "patient_claims_skewed.jsonl"
    rows = []
    # 8 majority ("0") records across 4 patients + 2 minority ("1") records on 1 patient -> 4:1 skew
    for p_idx in range(4):
        for visit in (1, 2):
            rows.append(
                {
                    "patient_id": f"PT-{p_idx}",
                    "instruction": f"Assess sepsis risk for patient PT-{p_idx} visit {visit} with normal vitals.",
                    "output": "0",
                }
            )
    for visit in (1, 2):
        rows.append(
            {
                "patient_id": "PT-HIGH",
                "instruction": f"Assess sepsis risk for patient PT-HIGH visit {visit} with lactate 5.4 and hypotension.",
                "output": "1",
            }
        )

    src_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    ds = import_local_path(str(src_file), name="Skewed Patient Fixture")
    created_ids = [ds.id]
    created_receipts: list[str] = []

    try:
        vrep = json.loads(ds.validation_report_json)
        spec = vrep["specializer"]
        assert spec["task_kind"] == "classification"
        assert spec["recommended_metric"] == "macro_f1"
        assert spec["raw_accuracy_rejected"] is True
        assert spec["imbalance_ratio"] >= 4.0
        assert spec["group_split"]["leak_free"] is True
        assert any(h["code"] == "opaque_numeric_labels" for h in spec["schema_hazards"])

        # Verify zero patient_id leakage across train.jsonl and valid.jsonl
        train_txt = Path(ds.train_path).read_text(encoding="utf-8")
        val_txt = Path(ds.val_path).read_text(encoding="utf-8")
        for pid in ("PT-0", "PT-1", "PT-2", "PT-3", "PT-HIGH"):
            assert not (pid in train_txt and pid in val_txt), f"Patient {pid} leaked across train and val!"

        # Run Schema Doctor to rewrite bare "0"/"1" -> verbal "Negative"/"Positive"
        healed = heal_dataset_schema(ds.id, balance_minority=True)
        created_ids.append(healed.id)
        healed_val = Path(healed.val_path).read_text(encoding="utf-8")
        assert ("Negative" in healed_val) or ("Positive" in healed_val)

        # Run APO baseline + Independent Auditor on SmolLM2-135M base
        with session_scope() as s:
            smol_base = s.exec(
                select(ModelVersion).where(
                    ModelVersion.model_id == "HuggingFaceTB/SmolLM2-135M",
                    ModelVersion.stage == "base",
                )
            ).first()
            assert smol_base is not None
            base_vid = smol_base.id
            orig_base_exports = smol_base.exports_json

        eda = inspect_dataset_for_specialization(healed.id, goal="Triage sepsis risk", base_version_id=base_vid)
        assert eda["split_audit"]["leak_free"] is True

        apo = run_apo_baseline(version_id=base_vid, dataset_id=healed.id, goal="Triage sepsis risk", max_eval_samples=3)
        zs_rid = apo["zero_shot"]["receipt_id"]
        apo_rid = apo["apo_candidate"]["receipt_id"]
        created_receipts.extend([zs_rid, apo_rid])

        audit_ok = audit_specialization_run(
            dataset_id=healed.id,
            base_version_id=base_vid,
            zero_shot_receipt_id=zs_rid,
            apo_receipt_id=apo_rid,
        )
        assert audit_ok["approved"] is True
        assert audit_ok["verdict"] in ("RETAIN_APO_PROMPT", "RETAIN_UNTUNED_BASELINE")

        # Verify Independent Auditor HARD VETO on ungrounded / hallucinated receipt ID
        audit_veto = audit_specialization_run(
            dataset_id=healed.id,
            base_version_id=base_vid,
            zero_shot_receipt_id="rcpt_hallucinated_fake",
        )
        assert audit_veto["verdict"] == "HARD_VETO"
        assert audit_veto["approved"] is False
    finally:
        with session_scope() as s:
            for cid in created_ids:
                row = s.get(Dataset, cid)
                if row:
                    s.delete(row)
                shutil.rmtree(DATASETS_DIR / cid, ignore_errors=True)
            if "base_vid" in locals() and "orig_base_exports" in locals():
                bmv = s.get(ModelVersion, base_vid)
                if bmv:
                    bmv.exports_json = orig_base_exports
                    s.add(bmv)
            s.commit()
        for rid in created_receipts:
            (RECEIPTS_DIR / f"{rid}.json").unlink(missing_ok=True)
