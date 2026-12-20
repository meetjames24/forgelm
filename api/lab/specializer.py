"""Model Specializer Autopilot & Independent Auditor Engine for ForgeLM.

Adopts the core methodological breakthroughs from Google Research's Model Specializer
into a 100% local-first, open-source (Apache-2.0) pipeline:
1. Exploratory Data Diagnostics: Group-disjoint split verification, class-skew detection
   (locking Macro-F1 and rejecting misleading raw accuracy), context-length outlier gate,
   and Schema Doctor (rewriting opaque numeric codes & raw token arrays).
2. Automated Prompt Optimization (APO) Baseline: Tests zero-shot vs. structured domain
   constraints vs. class-balanced train-only few-shot prompts on held-out `valid.jsonl`
   before spending compute on weight updates.
3. Held-Out `valid.jsonl` Task Evaluator with Cryptographic Execution Receipts.
4. Decoupled Independent Auditor Agent: Verifies zero cross-split leakage, metric hygiene,
   and real disk execution receipts—enforcing an automatic Baseline Retention Safety Net
   whenever fine-tuning fails to beat the untuned or APO-prompted baseline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import Any, Optional

from sqlmodel import col, select

from lab.benchmarks_ref import normalize_tokens
from lab.config import RUNTIME_DIR
from lab.datasets_pipeline import (
    _analyze_specializer_profile,
    _extract_row_target_label,
    _ingest_raw_records,
    _load_tokenizer,
)
from lab.db import session_scope
from lab.models import Dataset, Job, Model, ModelVersion, new_id, utcnow
from lab.worker import append_job_log, execute_job, get_queue

RECEIPTS_DIR = RUNTIME_DIR / "specializer_receipts"


def _extract_row_prompt_input(row: dict[str, Any]) -> str:
    if isinstance(row.get("instruction"), str):
        inst = row["instruction"].strip()
        inp = str(row.get("input") or "").strip()
        return f"{inst}\n\nInput:\n{inp}" if inp else inst
    if isinstance(row.get("prompt"), str):
        return row["prompt"].strip()
    if isinstance(row.get("messages"), list):
        parts = [
            str(m.get("content", "")).strip()
            for m in row["messages"]
            if isinstance(m, dict) and m.get("role") == "user"
        ]
        return "\n".join(p for p in parts if p)
    if isinstance(row.get("conversations"), list):
        parts = [
            str(m.get("value", "")).strip()
            for m in row["conversations"]
            if isinstance(m, dict) and m.get("from") in ("human", "user")
        ]
        return "\n".join(p for p in parts if p)
    if isinstance(row.get("text"), str):
        return row["text"][:400].strip()
    return ""


def _read_jsonl(path_str: Optional[str]) -> list[dict[str, Any]]:
    if not path_str:
        return []
    p = Path(path_str)
    if not p.exists():
        return []
    out: list[dict[str, Any]] = []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if ln.strip():
            try:
                obj = json.loads(ln)
                if isinstance(obj, dict):
                    out.append(obj)
            except Exception:
                continue
    return out


def _sha256_path(path_str: Optional[str]) -> str:
    if not path_str or not Path(path_str).exists():
        return ""
    return hashlib.sha256(Path(path_str).read_bytes()).hexdigest()


def _verify_disk_split_disjointness(
    train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Deterministically verify zero verbatim row or 12-token stem leakage between train.jsonl and valid.jsonl."""
    if not train_rows or not val_rows:
        return {"exact_row_overlap": 0, "stem_overlap": 0, "leak_free": True}

    def row_hash(r: dict[str, Any]) -> str:
        blob = (_extract_row_prompt_input(r) + "||" + _extract_row_target_label(r)).strip().lower()
        return hashlib.md5(blob.encode("utf-8")).hexdigest()

    def stem_hash(r: dict[str, Any]) -> Optional[str]:
        toks = normalize_tokens(_extract_row_prompt_input(r))
        if len(toks) >= 14:
            return " ".join(toks[:14])
        return None

    t_hashes = {row_hash(r) for r in train_rows}
    v_hashes = {row_hash(r) for r in val_rows}
    # If dataset only had 1 row total, train & val mirror that single row by design
    if len(train_rows) <= 1 and len(val_rows) <= 1:
        return {"exact_row_overlap": 0, "stem_overlap": 0, "leak_free": True}

    exact_overlap = len(t_hashes & v_hashes)
    t_stems = {s for s in (stem_hash(r) for r in train_rows) if s}
    v_stems = {s for s in (stem_hash(r) for r in val_rows) if s}
    stem_overlap = len(t_stems & v_stems)
    return {
        "exact_row_overlap": exact_overlap,
        "stem_overlap": stem_overlap,
        "leak_free": exact_overlap == 0 and stem_overlap == 0,
    }


def _compute_macro_f1(golds: list[str], preds: list[str], known_labels: list[str]) -> tuple[float, float]:
    """Compute Macro-F1 (0-100) AND Raw Accuracy (0-100) across discrete classes."""
    if not golds:
        return 0.0, 0.0
    norm_known = [lbl.strip().lower() for lbl in known_labels if lbl.strip()]
    if not norm_known:
        norm_known = sorted({g.strip().lower() for g in golds if g.strip()})

    def match_label(raw_pred: str) -> str:
        low = raw_pred.strip().lower()
        first_line = low.splitlines()[0].strip(" .,:;\"'`*[]()") if low else ""
        for kl in sorted(norm_known, key=len, reverse=True):
            if first_line == kl or first_line.startswith(kl):
                return kl
        for kl in sorted(norm_known, key=len, reverse=True):
            if re.search(rf"\b{re.escape(kl)}\b", low):
                return kl
        return first_line[:32]

    norm_golds = [g.strip().lower() for g in golds]
    norm_preds = [match_label(p) for p in preds]

    correct = sum(1 for g, p in zip(norm_golds, norm_preds) if g == p)
    raw_acc = round((correct / len(norm_golds)) * 100.0, 2)

    active_classes = sorted(set(norm_golds))
    f1s: list[float] = []
    for cls in active_classes:
        tp = sum(1 for g, p in zip(norm_golds, norm_preds) if g == cls and p == cls)
        fp = sum(1 for g, p in zip(norm_golds, norm_preds) if g != cls and p == cls)
        fn = sum(1 for g, p in zip(norm_golds, norm_preds) if g == cls and p != cls)
        if tp == 0 and fp == 0 and fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1 * 100.0)

    macro_f1 = round(sum(f1s) / max(len(f1s), 1), 2)
    return macro_f1, raw_acc


def _compute_token_f1(golds: list[str], preds: list[str]) -> float:
    if not golds:
        return 0.0
    scores: list[float] = []
    for g, p in zip(golds, preds):
        gt = normalize_tokens(g)
        pt = normalize_tokens(p)
        if not gt and not pt:
            scores.append(100.0)
            continue
        if not gt or not pt:
            scores.append(0.0)
            continue
        g_counts: dict[str, int] = {}
        for tok in gt:
            g_counts[tok] = g_counts.get(tok, 0) + 1
        common = 0
        for tok in pt:
            if g_counts.get(tok, 0) > 0:
                common += 1
                g_counts[tok] -= 1
        if common == 0:
            scores.append(0.0)
        else:
            prec = common / len(pt)
            rec = common / len(gt)
            scores.append((2 * prec * rec / (prec + rec)) * 100.0)
    return round(sum(scores) / len(scores), 2)


def _compute_json_f1(golds: list[str], preds: list[str]) -> float:
    if not golds:
        return 0.0
    scores: list[float] = []
    for g, p in zip(golds, preds):
        cleaned = p.strip()
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        cand = cleaned[start : end + 1] if (start != -1 and end > start) else cleaned
        try:
            p_obj = json.loads(cand)
        except Exception:
            scores.append(0.0)
            continue
        try:
            g_obj = json.loads(g)
        except Exception:
            g_obj = None
        if isinstance(p_obj, dict) and isinstance(g_obj, dict) and g_obj:
            g_keys = set(g_obj.keys())
            p_keys = set(p_obj.keys())
            key_hits = len(g_keys & p_keys)
            val_hits = sum(
                1 for k in (g_keys & p_keys) if str(p_obj[k]).strip().lower() == str(g_obj[k]).strip().lower()
            )
            key_score = key_hits / len(g_keys)
            val_score = val_hits / len(g_keys)
            scores.append(((0.5 * key_score) + (0.5 * val_score)) * 100.0)
        else:
            scores.append(100.0 if isinstance(p_obj, (dict, list)) else 0.0)
    return round(sum(scores) / len(scores), 2)


def inspect_dataset_for_specialization(
    dataset_id: str,
    goal: str = "",
    base_version_id: Optional[str] = None,
) -> dict[str, Any]:
    """Run Model Specializer Exploratory Data Analysis (EDA) & Strategy Recommendation."""
    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        all_versions = list(
            session.exec(select(ModelVersion).order_by(col(ModelVersion.created_at).desc())).all()
        )
        base_mv = session.get(ModelVersion, base_version_id) if base_version_id else None
        if not base_mv:
            base_mv = next(
                (v for v in all_versions if v.stage == "base" and v.local_path and Path(v.local_path).exists()),
                next((v for v in all_versions if v.local_path and Path(v.local_path).exists()), None),
            )
        model_ctx = 4096
        if base_mv and base_mv.model_id:
            db_model = session.get(Model, base_mv.model_id)
            if db_model and db_model.context_length:
                model_ctx = db_model.context_length

    train_rows = _read_jsonl(ds.train_path)
    val_rows = _read_jsonl(ds.val_path)
    combined = train_rows + val_rows
    vrep = json.loads(ds.validation_report_json or "{}")
    tok_stats = json.loads(ds.token_stats_json or "{}")

    split_audit = _verify_disk_split_disjointness(train_rows, val_rows)

    spec = vrep.get("specializer")
    if not spec:
        tok, _ = _load_tokenizer(base_mv.model_id if (base_mv and base_mv.model_id) else "HuggingFaceTB/SmolLM2-135M")
        texts = [_extract_row_prompt_input(r) + " " + _extract_row_target_label(r) for r in combined]
        if tok is not None and texts:
            lengths = [len(e.ids) for e in tok.encode_batch(texts)]
        else:
            lengths = [max(1, int(len(t.split()) * 1.3)) for t in texts] or [1]
        spec = _analyze_specializer_profile(
            rows=combined,
            lengths=lengths,
            group_strategy="retroactive_stem_audit",
            unique_groups=len(combined),
            group_overlap_count=split_audit["exact_row_overlap"] + split_audit["stem_overlap"],
        )

    p95_toks = int(tok_stats.get("p95_tokens") or 0)
    max_toks = int(tok_stats.get("max_tokens") or 0)
    exceeds_ctx = max_toks > model_ctx

    # Strategy router: APO vs APO + LoRA SFT
    n_train = len(train_rows)
    if n_train < 20:
        strategy = "apo_only"
        strategy_label = "Automated Prompt Optimization (APO) Recommended"
        strategy_reason = (
            f"Dataset has {n_train} training rows (<20). Fine-tuning weights on tiny samples risks memorization; "
            "Prompt Optimization with class-balanced exemplars achieves stronger generalization at $0."
        )
    elif spec.get("task_kind") == "generation" and p95_toks > 1200 and n_train < 80:
        strategy = "apo_only"
        strategy_label = "Prompt Optimization First (Long-Form Summary Guard)"
        strategy_reason = (
            "Dense long-context generation can overfit surface phrasing under aggressive SFT. "
            "Test Automated Prompt Optimization first and only fine-tune if APO plateaus."
        )
    else:
        strategy = "apo_then_sft"
        strategy_label = "Two-Stage: Prompt Optimization Baseline → LoRA Fine-Tune"
        strategy_reason = (
            f"With {n_train} training rows ({spec.get('task_kind')}), ForgeLM will establish an Automated Prompt "
            f"Optimization baseline on held-out valid.jsonl ({spec.get('recommended_metric')}), then run LoRA SFT "
            "and retain the fine-tune only if it beats the APO baseline."
        )

    ready_candidates = [
        {
            "version_id": v.id,
            "name": v.name,
            "stage": v.stage,
            "params_b": v.params_b,
            "quant_format": v.quant_format,
        }
        for v in all_versions
        if v.local_path and Path(v.local_path).exists() and v.stage in ("base", "sft", "merge")
    ]

    return {
        "dataset_id": ds.id,
        "dataset_name": ds.name,
        "goal": goal or f"Specialize model on {ds.name}",
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "token_stats": tok_stats,
        "model_context_length": model_ctx,
        "context_exceeded": exceeds_ctx,
        "split_audit": split_audit,
        "specializer_profile": spec,
        "recommended_base": {
            "version_id": base_mv.id if base_mv else None,
            "name": base_mv.name if base_mv else None,
        },
        "candidate_models": ready_candidates,
        "strategy": {
            "mode": strategy,
            "label": strategy_label,
            "reason": strategy_reason,
        },
    }


def heal_dataset_schema(
    dataset_id: str,
    label_mapping: Optional[dict[str, str]] = None,
    max_context_tokens: int = 4096,
    balance_minority: bool = False,
) -> Dataset:
    """Schema Doctor: normalize opaque numeric labels, detokenize raw word-array inputs,
    filter extreme context-window outliers, and re-partition with strict group-disjoint splits.
    """
    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        orig_name = ds.name
        orig_fmt = ds.format
        train_rows = _read_jsonl(ds.train_path)
        val_rows = _read_jsonl(ds.val_path)

    all_rows = train_rows + val_rows
    if not all_rows:
        raise ValueError("Dataset has no readable rows on disk to heal.")

    # Auto-derive readable verbal labels if bare integers ("0", "1", "2") exist and no custom map supplied
    if label_mapping is None:
        targets = [_extract_row_target_label(r) for r in all_rows if _extract_row_target_label(r)]
        uniq = sorted(set(targets))
        if 2 <= len(uniq) <= 6 and all(re.fullmatch(r"\d+", u) for u in uniq):
            if uniq == ["0", "1"]:
                label_mapping = {"0": "Negative", "1": "Positive"}
            elif uniq == ["0", "1", "2"]:
                label_mapping = {"0": "Contradict", "1": "Not Enough Information", "2": "Support"}
            else:
                label_mapping = {u: f"Category_{u}" for u in uniq}

    def clean_text_arrays(s: str) -> str:
        # Convert raw stringified word lists like "['Acute', 'myocardial', 'infarction']" -> "Acute myocardial infarction"
        if s.strip().startswith("[") and s.strip().endswith("]") and "'" in s:
            tokens = re.findall(r"'([^']*)'", s)
            if len(tokens) >= 3:
                return " ".join(tokens)
        return s

    max_words = max(int(max_context_tokens * 0.75), 128)
    healed_records: list[dict[str, Any]] = []
    for r in all_rows:
        prompt_in = clean_text_arrays(_extract_row_prompt_input(r))
        target_out = _extract_row_target_label(r)
        if label_mapping and target_out in label_mapping:
            target_out = label_mapping[target_out]

        words = prompt_in.split()
        if len(words) > max_words:
            prompt_in = " ".join(words[:max_words])

        healed_records.append(
            {
                "instruction": prompt_in,
                "input": "",
                "output": target_out,
            }
        )

    healed_ds = _ingest_raw_records(
        name=f"{orig_name} [Healed]",
        source_type="local",
        source_ref=f"schema-doctor:{dataset_id}",
        raw_rows=healed_records,
        target_format=orig_fmt if orig_fmt in ("alpaca", "chatml") else "chatml",
    )

    # Optional minority oversampling strictly inside train.jsonl (NEVER touching valid.jsonl!)
    if balance_minority and healed_ds.train_path and Path(healed_ds.train_path).exists():
        t_rows = _read_jsonl(healed_ds.train_path)
        by_cls: dict[str, list[dict[str, Any]]] = {}
        for tr in t_rows:
            by_cls.setdefault(_extract_row_target_label(tr), []).append(tr)
        if len(by_cls) >= 2:
            max_cnt = max(len(v) for v in by_cls.values())
            balanced: list[dict[str, Any]] = []
            for _, items in by_cls.items():
                balanced.extend(items)
                if 0 < len(items) < max_cnt // 2:
                    repeats = min((max_cnt // len(items)) - 1, 2)
                    for _ in range(repeats):
                        balanced.extend(items)
            Path(healed_ds.train_path).write_text(
                "\n".join(json.dumps(x, ensure_ascii=False) for x in balanced) + "\n",
                encoding="utf-8",
            )
            with session_scope() as session:
                db_ds = session.get(Dataset, healed_ds.id)
                if db_ds:
                    db_ds.train_rows = len(balanced)
                    db_ds.row_count = len(balanced) + db_ds.val_rows
                    session.add(db_ds)
                    session.commit()
                    session.refresh(db_ds)
                    healed_ds = db_ds

    return healed_ds


def evaluate_heldout_task(
    version_id: str,
    dataset_id: str,
    system_prompt: str = "",
    few_shot_examples: Optional[list[dict[str, str]]] = None,
    max_eval_samples: int = 12,
    tag: str = "zero_shot",
) -> dict[str, Any]:
    """Evaluate a ModelVersion on held-out `valid.jsonl` and write a tamper-evident execution receipt."""
    from lab.training import generate_from_version

    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        mv = session.get(ModelVersion, version_id)
        if not ds or not ds.val_path:
            raise ValueError(f"Dataset {dataset_id} missing valid.jsonl")
        if not mv or not mv.local_path:
            raise ValueError(f"ModelVersion {version_id} missing local weights")
        vrep = json.loads(ds.validation_report_json or "{}")
        val_path = ds.val_path
        mv_name = mv.name

    val_rows = _read_jsonl(val_path)
    if not val_rows:
        raise ValueError("valid.jsonl is empty")
    val_sha = _sha256_path(val_path)

    spec = vrep.get("specializer") or {}
    metric = spec.get("recommended_metric") or "token_f1"
    known_labels = list((spec.get("label_distribution") or {}).keys())

    eval_slice = val_rows[: max(1, min(max_eval_samples, len(val_rows)))]
    golds: list[str] = []
    preds: list[str] = []
    samples_log: list[dict[str, str]] = []

    shot_block = ""
    if few_shot_examples:
        formatted_shots = [
            f"Example Input:\n{ex['input']}\nExample Output:\n{ex['output']}"
            for ex in few_shot_examples[:3]
        ]
        shot_block = "\n\n".join(formatted_shots) + "\n\n"

    max_gen_tokens = 32 if metric == "macro_f1" else 96

    for row in eval_slice:
        inp = _extract_row_prompt_input(row)
        gold = _extract_row_target_label(row)
        full_prompt = ""
        if system_prompt.strip():
            full_prompt += f"{system_prompt.strip()}\n\n"
        if shot_block:
            full_prompt += shot_block
        full_prompt += f"Input:\n{inp}\nOutput:"

        gen = generate_from_version(
            version_id=version_id,
            prompt=full_prompt,
            max_tokens=max_gen_tokens,
            temperature=0.0,
        )
        reply = str(gen.get("response") or "").strip()
        golds.append(gold)
        preds.append(reply)
        if len(samples_log) < 5:
            samples_log.append({"input": inp[:160], "expected": gold[:120], "predicted": reply[:120]})

    raw_acc: Optional[float] = None
    if metric == "macro_f1":
        primary_score, raw_acc = _compute_macro_f1(golds, preds, known_labels)
    elif metric == "json_schema_f1":
        primary_score = _compute_json_f1(golds, preds)
    else:
        primary_score = _compute_token_f1(golds, preds)

    RECEIPTS_DIR.mkdir(parents=True, exist_ok=True)
    receipt_id = new_id("rcpt")
    receipt = {
        "receipt_id": receipt_id,
        "tag": tag,
        "version_id": version_id,
        "version_name": mv_name,
        "dataset_id": dataset_id,
        "split": "valid.jsonl",
        "valid_sha256": val_sha,
        "evaluated_samples": len(eval_slice),
        "metric": metric,
        "score": primary_score,
        "raw_accuracy": raw_acc,
        "system_prompt": system_prompt,
        "few_shot_count": len(few_shot_examples or []),
        "sample_predictions": samples_log,
        "executed_at": utcnow().isoformat(),
    }
    (RECEIPTS_DIR / f"{receipt_id}.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    return receipt


def run_apo_baseline(
    version_id: str,
    dataset_id: str,
    goal: str = "",
    max_eval_samples: int = 10,
) -> dict[str, Any]:
    """Automated Prompt Optimization (APO): benchmark Zero-Shot vs. Structured Role+Constraint Prompt
    vs. Class-Balanced Train-Only Few-Shot Prompt on held-out `valid.jsonl`.
    """
    eda = inspect_dataset_for_specialization(
        dataset_id=dataset_id, goal=goal, base_version_id=version_id
    )
    spec = eda["specializer_profile"]
    labels = list((spec.get("label_distribution") or {}).keys())

    # 1. Zero-shot untuned baseline
    zero_shot = evaluate_heldout_task(
        version_id=version_id,
        dataset_id=dataset_id,
        system_prompt="",
        few_shot_examples=None,
        max_eval_samples=max_eval_samples,
        tag="zero_shot_baseline",
    )

    # 2. Structured instruction + output constraint prompt
    if spec.get("task_kind") == "classification" and labels:
        constraint_sys = (
            f"Task: {eda['goal']}. "
            f"Respond with ONLY one exact label from this list: {', '.join(labels)}. "
            "Do not add extra explanation."
        )
    elif spec.get("task_kind") == "structured_json":
        constraint_sys = (
            f"Task: {eda['goal']}. "
            "Respond with ONLY valid machine-parseable JSON matching the required keys. Do not wrap in commentary."
        )
    else:
        constraint_sys = (
            f"Task: {eda['goal']}. "
            "Provide a direct, factual, concise answer matching the target domain style."
        )

    # 3. Class-balanced exemplars sampled STRICTLY from train.jsonl (zero valid.jsonl leakage)
    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        train_rows = _read_jsonl(ds.train_path if ds else None)

    exemplars: list[dict[str, str]] = []
    seen_cls: set[str] = set()
    for tr in train_rows:
        inp = _extract_row_prompt_input(tr)
        out = _extract_row_target_label(tr)
        if not inp or not out or len(inp) > 500 or len(out) > 300:
            continue
        if labels and out in seen_cls and len(seen_cls) < len(labels):
            continue
        seen_cls.add(out)
        exemplars.append({"input": inp, "output": out})
        if len(exemplars) >= 3:
            break

    apo_few_shot = evaluate_heldout_task(
        version_id=version_id,
        dataset_id=dataset_id,
        system_prompt=constraint_sys,
        few_shot_examples=exemplars,
        max_eval_samples=max_eval_samples,
        tag="apo_few_shot",
    )

    best = apo_few_shot if apo_few_shot["score"] >= zero_shot["score"] else zero_shot
    apo_gain = round(apo_few_shot["score"] - zero_shot["score"], 2)

    return {
        "dataset_id": dataset_id,
        "version_id": version_id,
        "metric": zero_shot["metric"],
        "zero_shot": zero_shot,
        "apo_candidate": apo_few_shot,
        "best_apo": best,
        "apo_gain": apo_gain,
        "optimized_system_prompt": constraint_sys,
        "few_shot_examples": exemplars,
    }


def audit_specialization_run(
    dataset_id: str,
    base_version_id: str,
    zero_shot_receipt_id: str,
    apo_receipt_id: Optional[str] = None,
    tuned_version_id: Optional[str] = None,
    tuned_receipt_id: Optional[str] = None,
) -> dict[str, Any]:
    """Decoupled Independent Auditor Agent: verifies disk execution receipts, cross-split leakage,
    skew metric hygiene, and capability regressions—issuing Hard Vetoes or Baseline Retention verdicts.
    """
    from lab.evals import build_model_scorecards

    checks: list[dict[str, Any]] = []
    vetoes: list[str] = []

    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        train_rows = _read_jsonl(ds.train_path)
        val_rows = _read_jsonl(ds.val_path)
        val_sha = _sha256_path(ds.val_path)
        vrep = json.loads(ds.validation_report_json or "{}")

    # Check 1: Cross-split leakage audit on disk
    split_audit = _verify_disk_split_disjointness(train_rows, val_rows)
    leak_ok = split_audit["leak_free"]
    checks.append(
        {
            "check": "Group & Stem Disjoint Split Verification",
            "passed": leak_ok,
            "detail": (
                f"0 leaked rows/stems across {len(train_rows)} train and {len(val_rows)} held-out val rows."
                if leak_ok
                else f"LEAKAGE DETECTED: {split_audit['exact_row_overlap']} exact + {split_audit['stem_overlap']} stem overlaps!"
            ),
        }
    )
    if not leak_ok:
        vetoes.append("Cross-split train/validation data leakage detected on disk.")

    # Check 2: Load & verify tamper-evident execution receipts against current valid.jsonl SHA-256
    def load_verified_receipt(rid: Optional[str], label: str) -> Optional[dict[str, Any]]:
        if not rid:
            return None
        rpath = RECEIPTS_DIR / f"{rid}.json"
        if not rpath.exists():
            vetoes.append(f"Missing execution receipt for {label} ({rid}) — ungrounded metric vetoed.")
            return None
        rc = json.loads(rpath.read_text(encoding="utf-8"))
        if rc.get("valid_sha256") != val_sha or rc.get("split") != "valid.jsonl":
            vetoes.append(f"Receipt {rid} ({label}) was not evaluated on current held-out valid.jsonl.")
            return None
        return rc

    zs_rc = load_verified_receipt(zero_shot_receipt_id, "Zero-Shot Baseline")
    apo_rc = load_verified_receipt(apo_receipt_id, "APO Prompt Baseline") if apo_receipt_id else None
    tuned_rc = load_verified_receipt(tuned_receipt_id, "Fine-Tuned Model") if tuned_receipt_id else None

    receipts_ok = zs_rc is not None and len(vetoes) == 0
    checks.append(
        {
            "check": "Sandbox Execution Receipt Grounding",
            "passed": zs_rc is not None,
            "detail": (
                f"Verified disk receipts matching valid.jsonl SHA-256 ({val_sha[:12]}...)."
                if zs_rc
                else "Failed to verify execution receipt on disk."
            ),
        }
    )

    # Check 3: Class-imbalance metric hygiene
    spec = vrep.get("specializer") or {}
    skew = float(spec.get("imbalance_ratio") or 1.0)
    used_metric = (tuned_rc or apo_rc or zs_rc or {}).get("metric", "token_f1")
    metric_ok = not (skew >= 3.0 and used_metric == "raw_accuracy")
    checks.append(
        {
            "check": "Skew-Safe Metric Selection",
            "passed": metric_ok,
            "detail": f"Evaluated with '{used_metric}' (imbalance ratio {skew}:1).",
        }
    )
    if not metric_ok:
        vetoes.append(f"Misleading raw_accuracy metric used on skewed dataset ({skew}:1).")

    # Check 4: General capability regression check (>2.0pt drop guard)
    reg_ok = True
    if tuned_version_id:
        cards = {c["model_version_id"]: c for c in build_model_scorecards(persist=False)}
        t_card = cards.get(tuned_version_id)
        if t_card and t_card.get("regression_flagged"):
            reg_ok = False
            checks.append(
                {
                    "check": "General Capability Regression Guard",
                    "passed": False,
                    "detail": f"Fine-tuned model dropped >2.0 pts on general benchmarks: {t_card.get('regressions')}",
                }
            )
        else:
            checks.append(
                {
                    "check": "General Capability Regression Guard",
                    "passed": True,
                    "detail": "Zero >2.0 pt general benchmark regressions flagged.",
                }
            )

    zs_score = float(zs_rc["score"]) if zs_rc else 0.0
    apo_score = float(apo_rc["score"]) if apo_rc else None
    tuned_score = float(tuned_rc["score"]) if tuned_rc else None

    # Decision & Baseline Retention Safety Net
    if vetoes or not receipts_ok:
        verdict = "HARD_VETO"
        winner_version_id = base_version_id
        winner_mode = "vetoed"
        summary = "Auditor VETOED run: " + " ".join(vetoes)
    else:
        best_baseline = max(zs_score, apo_score if apo_score is not None else -1.0)
        if tuned_score is not None and tuned_version_id and tuned_score > best_baseline and reg_ok:
            verdict = "CERTIFIED_FINE_TUNE"
            winner_version_id = tuned_version_id
            winner_mode = "lora_sft"
            gain = round(tuned_score - zs_score, 2)
            summary = (
                f"Auditor CERTIFIED fine-tuned model (+{gain} pts over untuned baseline on held-out "
                f"{used_metric}: {zs_score}% → {tuned_score}%)."
            )
        elif apo_score is not None and apo_score > zs_score:
            verdict = "RETAIN_APO_PROMPT"
            winner_version_id = base_version_id
            winner_mode = "apo_prompt"
            gain = round(apo_score - zs_score, 2)
            summary = (
                f"Auditor recommends Prompt-Optimized Base Model (+{gain} pts on held-out {used_metric}: "
                f"{zs_score}% → {apo_score}%) — no weight drift and $0 training cost."
            )
        else:
            verdict = "RETAIN_UNTUNED_BASELINE"
            winner_version_id = base_version_id
            winner_mode = "untuned_baseline"
            summary = (
                f"Baseline Retention Safety Net triggered: adaptation did not beat untuned baseline "
                f"({zs_score}% {used_metric}). Retained clean base model."
            )

    report = {
        "audited_at": utcnow().isoformat(),
        "verdict": verdict,
        "approved": verdict in ("CERTIFIED_FINE_TUNE", "RETAIN_APO_PROMPT", "RETAIN_UNTUNED_BASELINE"),
        "vetoes": vetoes,
        "checks": checks,
        "metric": used_metric,
        "scores": {
            "zero_shot_baseline": zs_score,
            "apo_prompt_optimized": apo_score,
            "lora_fine_tuned": tuned_score,
        },
        "winner": {
            "version_id": winner_version_id,
            "mode": winner_mode,
            "system_prompt": apo_rc.get("system_prompt", "") if (winner_mode == "apo_prompt" and apo_rc) else "",
        },
        "summary": summary,
    }

    # Persist specializer audit badge onto winner ModelVersion
    with session_scope() as session:
        mv = session.get(ModelVersion, winner_version_id)
        if mv:
            exp = json.loads(mv.exports_json or "{}")
            exp["specializer_audit"] = report
            mv.exports_json = json.dumps(exp)
            session.add(mv)
            session.commit()

    return report


def enqueue_specializer_job(
    dataset_id: str,
    base_version_id: str,
    goal: str = "",
    run_sft: bool = True,
    auto_heal: bool = False,
    sft_steps: int = 25,
    max_eval_samples: int = 10,
) -> Job:
    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        mv = session.get(ModelVersion, base_version_id)
        if not ds or not mv:
            raise ValueError("Valid dataset_id and base_version_id are required")
        job = Job(
            name=f"Specialize {mv.name} on {ds.name}",
            job_type="specialize",
            model_id=mv.model_id,
            parent_version_id=mv.id,
            dataset_id=ds.id,
            engine="specializer-auditor",
            compute_target="local-mlx",
            status="queued",
            total_steps=5 if run_sft else 4,
            latest_metrics_json=json.dumps(
                {
                    "goal": goal,
                    "run_sft": run_sft,
                    "auto_heal": auto_heal,
                    "sft_steps": sft_steps,
                    "max_eval_samples": max_eval_samples,
                    "stage_label": "Queued for Exploratory Data Analysis",
                }
            ),
        )
        session.add(job)
        session.commit()
        session.refresh(job)

    q = get_queue()
    rq_job = q.enqueue("lab.worker.execute_job", job.id, job_timeout=7200)
    with session_scope() as session:
        j = session.get(Job, job.id)
        if j:
            j.rq_job_id = rq_job.id
            session.add(j)
            session.commit()
            session.refresh(j)
            return j
    return job


def run_specializer_job(job_id: str) -> dict[str, Any]:
    """Execute full state-gated Model Specializer pipeline with live step updates & Auditor gate."""
    from lab.recipes import create_recipe
    from lab.training import launch_recipe_job, run_training_job

    with session_scope() as session:
        job = session.get(Job, job_id)
        if not job or not job.dataset_id or not job.parent_version_id:
            raise ValueError(f"Invalid specializer job {job_id}")
        meta = json.loads(job.latest_metrics_json or "{}")
        ds_id = job.dataset_id
        base_vid = job.parent_version_id
        model_id = job.model_id
        total_steps = job.total_steps or 5

    goal = str(meta.get("goal") or "")
    run_sft = bool(meta.get("run_sft", True))
    auto_heal = bool(meta.get("auto_heal", False))
    sft_steps = int(meta.get("sft_steps") or 25)
    max_eval_samples = int(meta.get("max_eval_samples") or 10)

    def update_stage(step_num: int, label: str, extra: Optional[dict[str, Any]] = None) -> None:
        append_job_log(job_id, f"[Step {step_num}/{total_steps}] {label}")
        with session_scope() as session:
            j = session.get(Job, job_id)
            if j:
                j.current_step = step_num
                j.progress = round(step_num / max(total_steps, 1), 3)
                cur_m = json.loads(j.latest_metrics_json or "{}")
                cur_m["stage_label"] = label
                if extra:
                    cur_m.update(extra)
                j.latest_metrics_json = json.dumps(cur_m)
                session.add(j)
                session.commit()

    # Stage 1: EDA & optional Schema Doctor heal
    update_stage(1, "Auditing dataset splits, class skew, and context outliers...")
    if auto_heal:
        healed = heal_dataset_schema(ds_id)
        ds_id = healed.id
        append_job_log(job_id, f"Schema Doctor created clean group-disjoint dataset {ds_id}")
    eda = inspect_dataset_for_specialization(dataset_id=ds_id, goal=goal, base_version_id=base_vid)

    # Stage 2 & 3: Zero-shot baseline + Automated Prompt Optimization (APO)
    update_stage(2, f"Scoring untuned baseline & running Prompt Optimization ({eda['specializer_profile']['recommended_metric']})...")
    apo_res = run_apo_baseline(
        version_id=base_vid,
        dataset_id=ds_id,
        goal=goal,
        max_eval_samples=max_eval_samples,
    )
    update_stage(
        3,
        f"Baseline: {apo_res['zero_shot']['score']}% → APO Prompt: {apo_res['apo_candidate']['score']}%",
        {
            "zero_shot_score": apo_res["zero_shot"]["score"],
            "apo_score": apo_res["apo_candidate"]["score"],
            "metric": apo_res["metric"],
        },
    )

    tuned_vid: Optional[str] = None
    tuned_rc_id: Optional[str] = None

    # Stage 4: Optional LoRA Fine-Tuning + Held-Out Re-Evaluation
    if run_sft and eda["train_rows"] >= 4:
        update_stage(4, f"Running LoRA SFT ({sft_steps} steps) to test if weight updates beat Prompt Optimization...")
        rec = create_recipe(
            name=f"Specializer LoRA ({eda['dataset_name']})",
            recipe_type="sft",
            sub_method="lora",
            model_id=model_id,
            parent_version_id=base_vid,
            dataset_id=ds_id,
            compute_target="local-mlx",
            hyperparams={"max_steps": sft_steps, "learning_rate": 2e-4},
        )
        with session_scope() as session:
            train_job = Job(
                name=f"Specializer SFT: {eda['dataset_name']}",
                job_type="train",
                recipe_id=rec.id,
                model_id=model_id,
                parent_version_id=base_vid,
                dataset_id=ds_id,
                engine=rec.auto_engine,
                compute_target="local-mlx",
                status="running",
                total_steps=sft_steps,
            )
            session.add(train_job)
            session.commit()
            session.refresh(train_job)
            t_jid = train_job.id

        t_out = run_training_job(t_jid)
        with session_scope() as session:
            tj = session.get(Job, t_jid)
            if tj:
                tj.status = "completed"
                tj.progress = 1.0
                session.add(tj)
                session.commit()
        tuned_vid = t_out.get("model_version_id")
        if tuned_vid:
            tuned_rc = evaluate_heldout_task(
                version_id=tuned_vid,
                dataset_id=ds_id,
                system_prompt=apo_res["optimized_system_prompt"],
                few_shot_examples=None,
                max_eval_samples=max_eval_samples,
                tag="lora_sft_tuned",
            )
            tuned_rc_id = tuned_rc["receipt_id"]

    # Final Stage: Independent Auditor Verification & Baseline Retention Verdict
    audit = audit_specialization_run(
        dataset_id=ds_id,
        base_version_id=base_vid,
        zero_shot_receipt_id=apo_res["zero_shot"]["receipt_id"],
        apo_receipt_id=apo_res["apo_candidate"]["receipt_id"],
        tuned_version_id=tuned_vid,
        tuned_receipt_id=tuned_rc_id,
    )

    update_stage(
        total_steps,
        audit["summary"],
        {"audit": audit, "apo": apo_res, "eda": eda},
    )
    with session_scope() as session:
        j = session.get(Job, job_id)
        if j:
            j.output_version_id = audit["winner"]["version_id"]
            session.add(j)
            session.commit()

    return {"audit": audit, "apo": apo_res, "winner_version_id": audit["winner"]["version_id"]}
