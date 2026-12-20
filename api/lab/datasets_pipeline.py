"""Phase 3 dataset pipeline: HF search/import, local upload/folder ingest, format auto-conversion,
tokenizer stats, duplicate/malformed/PII validation report, train/val split, and n-gram contamination guard.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path
import random
import re
import subprocess
from typing import Any, Optional

from huggingface_hub import HfApi, hf_hub_download
import httpx
from pypdf import PdfReader
from tokenizers import Tokenizer

from lab.benchmarks_ref import build_benchmark_ngram_index, extract_ngrams, normalize_tokens
from lab.config import DATASETS_DIR, ENGINES_DIR, MODELS_DIR, assert_disk_headroom
from lab.db import get_app_setting, session_scope
from lab.models import Dataset, new_id
from lab.secrets import get_secret

SUPPORTED_FORMATS = ("raw_text", "alpaca", "sharegpt", "chatml", "preference", "grpo")

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
API_KEY_RE = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})\b")
IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")


DATASET_CATEGORY_QUERIES: dict[str, list[str]] = {
    "featured": [
        "OpenHermes-2.5",
        "ultrachat_200k",
        "alpaca-cleaned",
        "ultrafeedback_binarized",
        "OpenMathInstruct",
        "TinyStories",
        "dolphin",
        "CodeFeedback",
    ],
    "chat": ["ultrachat", "OpenHermes", "alpaca", "SlimOrca", "Capybara"],
    "coding": ["CodeFeedback", "Magicoder", "function-calling", "code-instruct"],
    "math_reasoning": ["OpenMathInstruct", "NuminaMath", "gsm8k", "reasoning-sft"],
    "preference_dpo": ["ultrafeedback", "dpo-pairs", "HelpSteer", "orca_dpo"],
    "uncensored_creative": ["dolphin", "uncensored", "roleplay", "creative-writing"],
    "pretrain_text": ["fineweb-edu", "TinyStories", "cosmopedia", "wikitext"],
    "science_medical": ["medical-o1", "PubMedQA", "sciq", "medmcqa"],
    "psychology_strategy": [
        "psychology",
        "persuasion",
        "negotiation",
        "counseling",
        "persona",
        "social-intelligence",
    ],
}

FORMAT_PLAIN_ENGLISH: dict[str, str] = {
    "chatml": "Multi-turn Chat Messages (user/assistant) — ideal for SFT, Chat, & Distillation",
    "sharegpt": "Multi-turn Conversations (human/gpt) — ideal for SFT & Chat fine-tuning",
    "alpaca": "Instruction / Input / Output pairs — ideal for SFT task & Q&A fine-tuning",
    "preference": "Prompt + Chosen vs Rejected answers — ideal for DPO, ORPO, KTO & SimPO",
    "grpo": "Prompt + Ground-Truth / Reward target — ideal for GRPO reinforcement learning",
    "raw_text": "Plain Unstructured Text passages — ideal for Scratch Pretraining & Continued Pretraining (CPT)",
}


def normalize_hf_dataset_ref(raw_ref: str) -> str:
    s = raw_ref.strip()
    s = re.sub(r"^https?://huggingface\.co/datasets/", "", s, flags=re.I)
    s = re.sub(r"^hf://datasets/", "", s, flags=re.I)
    s = s.split("?")[0].split("#")[0].strip("/")
    parts = [p for p in s.split("/") if p]
    if "viewer" in parts:
        idx = parts.index("viewer")
        parts = parts[:idx]
    if "tree" in parts:
        idx = parts.index("tree")
        parts = parts[:idx]
    if len(parts) >= 2:
        return f"{parts[0]}/{parts[1]}"
    return parts[0] if parts else s


def _infer_dataset_use_case(repo_id: str, tags: list[str]) -> str:
    hay = f"{repo_id} {' '.join(tags)}".lower()
    if any(k in hay for k in ("dpo", "preference", "ultrafeedback", "rlhf", "orpo", "chosen")):
        return "Preference (DPO / ORPO / SimPO)"
    if any(k in hay for k in ("fineweb", "tinystories", "pretrain", "cosmopedia", "wikitext", "corpus")):
        return "Pretrain / Continued Pretraining"
    if any(k in hay for k in ("grpo", "math", "gsm8k", "reasoning", "cot")):
        return "Reasoning SFT / GRPO"
    if any(k in hay for k in ("code", "python", "function-calling", "magicoder")):
        return "Coding & Tool-Use SFT"
    return "General Chat / Instruction SFT"


def search_hf_datasets(query: str = "", limit: int = 24, category: str = "") -> list[dict[str, Any]]:
    api = HfApi(token=get_secret("HF_TOKEN") or None)
    seen: dict[str, dict[str, Any]] = {}

    queries: list[Optional[str]] = []
    if query and query.strip():
        norm = normalize_hf_dataset_ref(query)
        queries.append(norm)
        if norm != query.strip():
            queries.append(query.strip())
    elif category and category in DATASET_CATEGORY_QUERIES:
        queries.extend(DATASET_CATEGORY_QUERIES[category])
    else:
        queries.extend(DATASET_CATEGORY_QUERIES["featured"])

    per_q_limit = max(limit // max(len(queries), 1), 6) if len(queries) > 1 else limit

    for q in queries:
        try:
            for ds in api.list_datasets(search=q, sort="downloads", limit=per_q_limit):
                if ds.id in seen:
                    continue
                tags = list(getattr(ds, "tags", None) or [])
                desc = str(getattr(ds, "description", "") or "").strip()
                desc = re.sub(r"\s+", " ", desc)[:180]
                publisher, name = ds.id.split("/", 1) if "/" in ds.id else ("hf", ds.id)
                seen[ds.id] = {
                    "id": ds.id,
                    "publisher": publisher,
                    "name": name,
                    "source_url": f"https://huggingface.co/datasets/{ds.id}",
                    "downloads": int(getattr(ds, "downloads", 0) or 0),
                    "likes": int(getattr(ds, "likes", 0) or 0),
                    "gated": bool(getattr(ds, "gated", False)),
                    "description": desc,
                    "recommended_for": _infer_dataset_use_case(ds.id, tags),
                    "tags": [t for t in tags if not t.startswith(("arxiv:", "region:"))][:6],
                }
        except Exception:
            continue

    ranked = sorted(seen.values(), key=lambda x: x["downloads"], reverse=True)
    return ranked[:limit]


def inspect_hf_dataset(raw_repo_id: str) -> dict[str, Any]:
    """Query Hugging Face Datasets Viewer API for available configs, splits, schema, and live sample rows."""
    repo_id = normalize_hf_dataset_ref(raw_repo_id)
    token = get_secret("HF_TOKEN")
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    splits_list: list[dict[str, str]] = []
    configs: list[str] = []
    try:
        r = httpx.get(
            "https://datasets-server.huggingface.co/splits",
            params={"dataset": repo_id},
            headers=headers,
            timeout=10.0,
        )
        if r.status_code == 200:
            for item in r.json().get("splits", []):
                cfg = str(item.get("config") or "default")
                sp = str(item.get("split") or "train")
                splits_list.append({"config": cfg, "split": sp})
                if cfg not in configs:
                    configs.append(cfg)
    except Exception:
        pass

    # Choose best default (prefer train / train_sft / train_prefs over test/validation)
    rec_config = configs[0] if configs else "default"
    rec_split = "train"
    if splits_list:
        train_candidates = [
            s for s in splits_list if "train" in s["split"].lower()
        ]
        chosen = train_candidates[0] if train_candidates else splits_list[0]
        rec_config = chosen["config"]
        rec_split = chosen["split"]

    sample_rows: list[dict[str, Any]] = []
    columns: list[str] = []
    detected_fmt = "raw_text"
    total_rows_in_split: Optional[int] = None

    try:
        fr = httpx.get(
            "https://datasets-server.huggingface.co/first-rows",
            params={"dataset": repo_id, "config": rec_config, "split": rec_split},
            headers=headers,
            timeout=12.0,
        )
        if fr.status_code == 200:
            payload = fr.json()
            features = payload.get("features") or []
            columns = [str(f.get("name")) for f in features if isinstance(f, dict) and f.get("name")]
            raw_items = [
                item.get("row", {})
                for item in (payload.get("rows") or [])[:3]
                if isinstance(item, dict) and isinstance(item.get("row"), dict)
            ]
            if raw_items:
                detected_fmt = detect_row_format(raw_items[0])
                if detected_fmt == "unknown":
                    detected_fmt = "raw_text"
            for r_obj in raw_items:
                # Truncate very long fields for clean UI preview
                preview_row: dict[str, Any] = {}
                for k, v in list(r_obj.items())[:6]:
                    s_val = json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else str(v)
                    preview_row[k] = s_val[:260] + ("…" if len(s_val) > 260 else "")
                sample_rows.append(preview_row)
    except Exception:
        pass

    try:
        sz = httpx.get(
            "https://datasets-server.huggingface.co/size",
            params={"dataset": repo_id},
            headers=headers,
            timeout=6.0,
        )
        if sz.status_code == 200:
            for sp_info in (sz.json().get("size", {}).get("splits") or []):
                if sp_info.get("config") == rec_config and sp_info.get("split") == rec_split:
                    total_rows_in_split = int(sp_info.get("num_rows", 0))
                    break
    except Exception:
        pass

    return {
        "repo_id": repo_id,
        "source_url": f"https://huggingface.co/datasets/{repo_id}",
        "configs": configs or ["default"],
        "splits": splits_list or [{"config": "default", "split": "train"}],
        "recommended_config": rec_config,
        "recommended_split": rec_split,
        "total_rows_in_split": total_rows_in_split,
        "columns": columns,
        "detected_format": detected_fmt,
        "format_explanation": FORMAT_PLAIN_ENGLISH.get(detected_fmt, FORMAT_PLAIN_ENGLISH["raw_text"]),
        "sample_rows": sample_rows,
    }


def detect_row_format(row: dict[str, Any]) -> str:
    keys = set(row.keys())
    if {"prompt", "chosen", "rejected"}.issubset(keys) or {"chosen", "rejected"}.issubset(keys):
        return "preference"
    if "messages" in keys and isinstance(row.get("messages"), list):
        return "chatml"
    if "conversations" in keys and isinstance(row.get("conversations"), list):
        return "sharegpt"
    if ("reward" in keys or "ground_truth" in keys or "reward_hint" in keys) and (
        "prompt" in keys or "question" in keys
    ):
        return "grpo"
    if {"instruction", "output"}.issubset(keys) or {"question", "answer"}.issubset(keys):
        return "alpaca"
    if any(k in keys for k in ("text", "content", "story", "body", "document")):
        return "raw_text"
    return "unknown"


def _row_to_canonical_intermediate(row: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Normalize arbitrary row schema into a rich intermediate dict for lossless conversion."""
    if not isinstance(row, dict):
        return None
    fmt = detect_row_format(row)
    if fmt == "preference":
        prompt = str(row.get("prompt") or row.get("question") or "").strip()
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if isinstance(chosen, list):
            chosen = "\n".join(str(m.get("content", "")) for m in chosen if isinstance(m, dict))
        if isinstance(rejected, list):
            rejected = "\n".join(str(m.get("content", "")) for m in rejected if isinstance(m, dict))
        chosen_s = str(chosen or "").strip()
        rejected_s = str(rejected or "").strip()
        if not chosen_s or not rejected_s:
            return None
        return {"prompt": prompt, "response": chosen_s, "rejected": rejected_s, "source_fmt": "preference"}

    if fmt in ("chatml", "sharegpt"):
        raw_msgs = row.get("messages") if fmt == "chatml" else row.get("conversations")
        if not isinstance(raw_msgs, list) or not raw_msgs:
            return None
        msgs = []
        for m in raw_msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or m.get("from") or "user").lower()
            if role in ("human", "user"):
                norm_role = "user"
            elif role in ("gpt", "assistant", "bot", "model"):
                norm_role = "assistant"
            elif role == "system":
                norm_role = "system"
            else:
                norm_role = "user"
            content = str(m.get("content") or m.get("value") or "").strip()
            if content:
                msgs.append({"role": norm_role, "content": content})
        if not msgs:
            return None
        user_parts = [m["content"] for m in msgs if m["role"] == "user"]
        asst_parts = [m["content"] for m in msgs if m["role"] == "assistant"]
        return {
            "messages": msgs,
            "prompt": user_parts[0] if user_parts else msgs[0]["content"],
            "response": asst_parts[-1] if asst_parts else msgs[-1]["content"],
            "source_fmt": fmt,
        }

    if fmt == "grpo":
        prompt = str(row.get("prompt") or row.get("question") or "").strip()
        gt = str(row.get("ground_truth") or row.get("answer") or row.get("reward_hint") or "").strip()
        if not prompt:
            return None
        return {"prompt": prompt, "response": gt, "ground_truth": gt, "source_fmt": "grpo"}

    if fmt == "alpaca":
        instr = str(row.get("instruction") or row.get("question") or "").strip()
        inp = str(row.get("input") or row.get("context") or "").strip()
        out = str(row.get("output") or row.get("answer") or row.get("response") or "").strip()
        if not instr and not out:
            return None
        full_prompt = f"{instr}\n\n{inp}".strip() if inp else instr
        return {
            "instruction": instr,
            "input": inp,
            "prompt": full_prompt,
            "response": out,
            "source_fmt": "alpaca",
        }

    if fmt == "raw_text":
        txt = ""
        for k in ("text", "content", "story", "body", "document"):
            if row.get(k):
                txt = str(row[k]).strip()
                break
        if not txt:
            return None
        return {"text": txt, "prompt": txt[:200], "response": txt, "source_fmt": "raw_text"}

    # Generic fallback if non-empty string values exist
    str_vals = [str(v).strip() for v in row.values() if isinstance(v, (str, int, float)) and str(v).strip()]
    if not str_vals:
        return None
    joined = "\n".join(str_vals)
    return {"text": joined, "prompt": str_vals[0], "response": str_vals[-1], "source_fmt": "raw_text"}


def format_intermediate_row(inter: dict[str, Any], target_format: str) -> dict[str, Any]:
    if target_format == "raw_text":
        if "text" in inter:
            txt = inter["text"]
        elif "messages" in inter:
            txt = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in inter["messages"])
        else:
            p = inter.get("prompt", "")
            r = inter.get("response", "")
            txt = f"{p}\n\n{r}".strip()
        return {"text": txt}

    if target_format == "alpaca":
        instr = inter.get("instruction") or inter.get("prompt") or "Continue the following text."
        inp = inter.get("input", "")
        out = inter.get("response") or inter.get("text") or ""
        return {"instruction": instr, "input": inp, "output": out}

    if target_format in ("chatml", "sharegpt"):
        msgs = inter.get("messages")
        if not msgs:
            p = inter.get("prompt") or "Provide a helpful response."
            r = inter.get("response") or inter.get("text") or ""
            msgs = [{"role": "user", "content": p}, {"role": "assistant", "content": r}]
        if target_format == "sharegpt":
            return {
                "conversations": [
                    {
                        "from": "human" if m["role"] == "user" else ("gpt" if m["role"] == "assistant" else "system"),
                        "value": m["content"],
                    }
                    for m in msgs
                ],
                "messages": msgs,
            }
        return {"messages": msgs}

    if target_format == "preference":
        p = inter.get("prompt") or "Answer accurately."
        chosen = inter.get("response") or inter.get("text") or ""
        rejected = inter.get("rejected") or "I am not sure."
        return {"prompt": p, "chosen": chosen, "rejected": rejected}

    if target_format == "grpo":
        p = inter.get("prompt") or inter.get("text") or ""
        gt = inter.get("ground_truth") or inter.get("response") or ""
        return {"prompt": p, "ground_truth": gt}

    raise ValueError(f"Unsupported format: {target_format}")


def _row_plain_text(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def _load_tokenizer(tokenizer_id: str) -> tuple[Optional[Tokenizer], str]:
    local_candidate = MODELS_DIR / tokenizer_id.replace("/", "--") / "tokenizer.json"
    if local_candidate.exists():
        try:
            return Tokenizer.from_file(str(local_candidate)), tokenizer_id
        except Exception:
            pass
    # Fallback to any pulled model tokenizer before making network call
    for tok_file in MODELS_DIR.glob("*/tokenizer.json"):
        if tok_file.exists():
            try:
                return Tokenizer.from_file(str(tok_file)), tok_file.parent.name.replace("--", "/")
            except Exception:
                continue
    try:
        dl = hf_hub_download(
            repo_id=tokenizer_id,
            filename="tokenizer.json",
            token=get_secret("HF_TOKEN") or None,
        )
        return Tokenizer.from_file(dl), tokenizer_id
    except Exception:
        return None, f"{tokenizer_id} (whitespace-approx)"


def _scan_pii(texts: list[str]) -> tuple[int, dict[str, int]]:
    counts = {"email": 0, "phone": 0, "ssn": 0, "api_key": 0, "ipv4": 0}
    flagged_rows = 0
    for txt in texts:
        hit = False
        if EMAIL_RE.search(txt):
            counts["email"] += 1
            hit = True
        if PHONE_RE.search(txt):
            counts["phone"] += 1
            hit = True
        if SSN_RE.search(txt):
            counts["ssn"] += 1
            hit = True
        if API_KEY_RE.search(txt):
            counts["api_key"] += 1
            hit = True
        if IPV4_RE.search(txt):
            counts["ipv4"] += 1
            hit = True
        if hit:
            flagged_rows += 1
    return flagged_rows, counts


def _check_contamination(texts: list[str], threshold: float) -> tuple[float, bool, dict[str, Any]]:
    bench_index = build_benchmark_ngram_index(n=8)
    dataset_ngrams: set[tuple[str, ...]] = set()
    for txt in texts:
        dataset_ngrams.update(extract_ngrams(normalize_tokens(txt), n=8))

    per_benchmark: dict[str, dict[str, Any]] = {}
    max_overlap = 0.0
    for bench, ref_shingles in bench_index.items():
        if not ref_shingles:
            per_benchmark[bench] = {"overlap_ratio": 0.0, "matched_ngrams": 0, "ref_ngrams": 0}
            continue
        hits = len(dataset_ngrams & ref_shingles)
        ratio = round(hits / len(ref_shingles), 4)
        if ratio > max_overlap:
            max_overlap = ratio
        per_benchmark[bench] = {
            "overlap_ratio": ratio,
            "matched_ngrams": hits,
            "ref_ngrams": len(ref_shingles),
        }

    blocked = max_overlap > threshold
    report = {
        "ngram_size": 8,
        "threshold": threshold,
        "max_overlap": max_overlap,
        "blocked": blocked,
        "benchmarks": per_benchmark,
    }
    return max_overlap, blocked, report


GROUP_ID_KEYS = (
    "patient_id",
    "subject_id",
    "doc_id",
    "document_id",
    "abstract_id",
    "pmid",
    "claim_id",
    "article_id",
    "user_id",
    "author_id",
    "thread_id",
    "conversation_id",
    "case_id",
    "trial_id",
    "group_id",
    "source_id",
)


def _extract_entity_group_key(raw_row: dict[str, Any], formatted_row: dict[str, Any], idx: int) -> tuple[str, str]:
    """Detect entity/patient/document group key so related rows never straddle train & val splits."""
    low_map = {str(k).lower().strip(): v for k, v in raw_row.items()}
    for gk in GROUP_ID_KEYS:
        val = low_map.get(gk)
        if val is not None and str(val).strip() != "":
            return f"col:{gk}:{str(val).strip()}", f"column:{gk}"

    # Fallback: 12-token passage stem fingerprint (groups multiple questions/claims sharing the same passage)
    candidate_txt = ""
    if isinstance(formatted_row.get("input"), str) and len(formatted_row["input"].strip()) >= 40:
        candidate_txt = formatted_row["input"]
    elif isinstance(formatted_row.get("instruction"), str) and len(formatted_row["instruction"].strip()) >= 60:
        candidate_txt = formatted_row["instruction"]
    elif isinstance(formatted_row.get("messages"), list):
        for m in formatted_row["messages"]:
            if isinstance(m, dict) and m.get("role") == "user" and len(str(m.get("content", ""))) >= 60:
                candidate_txt = str(m["content"])
                break
    toks = normalize_tokens(candidate_txt)
    if len(toks) >= 12:
        stem = " ".join(toks[:12])
        return f"stem:{hashlib.md5(stem.encode('utf-8')).hexdigest()[:12]}", "document_stem"
    return f"row:{idx}", "row_unique"


def _extract_row_target_label(formatted_row: dict[str, Any]) -> str:
    if isinstance(formatted_row.get("output"), str):
        return formatted_row["output"].strip()
    if isinstance(formatted_row.get("ground_truth"), str):
        return formatted_row["ground_truth"].strip()
    if isinstance(formatted_row.get("chosen"), str):
        return formatted_row["chosen"].strip()
    if isinstance(formatted_row.get("messages"), list):
        for m in reversed(formatted_row["messages"]):
            if isinstance(m, dict) and m.get("role") == "assistant":
                return str(m.get("content", "")).strip()
    if isinstance(formatted_row.get("conversations"), list):
        for m in reversed(formatted_row["conversations"]):
            if isinstance(m, dict) and m.get("from") in ("gpt", "assistant"):
                return str(m.get("value", "")).strip()
    return ""


def _analyze_specializer_profile(
    rows: list[dict[str, Any]],
    lengths: list[int],
    group_strategy: str,
    unique_groups: int,
    group_overlap_count: int,
) -> dict[str, Any]:
    """Model Specializer EDA: detect task type, class skew, metric lock (Macro-F1 vs Token-F1),
    context-window outliers, and Schema Doctor warnings (opaque numeric codes / raw token arrays).
    """
    targets = [_extract_row_target_label(r) for r in rows]
    non_empty = [t for t in targets if t]
    short_targets = [t for t in non_empty if len(t) <= 42 and "\n" not in t]

    label_counts: dict[str, int] = {}
    for t in short_targets:
        norm = t.strip()
        label_counts[norm] = label_counts.get(norm, 0) + 1

    is_classification = (
        len(non_empty) >= 4
        and len(short_targets) >= int(0.75 * len(non_empty))
        and 2 <= len(label_counts) <= 15
    )
    is_json_output = (
        not is_classification
        and len(non_empty) >= 2
        and sum(1 for t in non_empty if t.startswith(("{", "["))) >= int(0.6 * len(non_empty))
    )

    imbalance_ratio = 1.0
    raw_accuracy_rejected = False
    metric_reason = "Balanced token-level F1 selected for open-ended generation."
    recommended_metric = "token_f1"

    if is_classification and label_counts:
        mx_c = max(label_counts.values())
        mn_c = max(min(label_counts.values()), 1)
        imbalance_ratio = round(mx_c / mn_c, 2)
        recommended_metric = "macro_f1"
        if imbalance_ratio >= 3.0:
            raw_accuracy_rejected = True
            metric_reason = (
                f"Class skew {imbalance_ratio}:1 detected — raw accuracy would reward majority-class guessing; "
                "locked primary metric to Macro-F1."
            )
        else:
            metric_reason = "Discrete label set detected — locked primary metric to Macro-F1."
    elif is_json_output:
        recommended_metric = "json_schema_f1"
        metric_reason = "Structured JSON targets detected — locked primary metric to JSON Schema & Key F1."

    # Schema Doctor hazard detection
    hazards: list[dict[str, str]] = []
    if is_classification and label_counts and all(re.fullmatch(r"\d+", k) for k in label_counts):
        hazards.append(
            {
                "code": "opaque_numeric_labels",
                "severity": "warn",
                "message": (
                    f"Targets use bare numeric codes ({sorted(label_counts.keys())[:6]}). "
                    "Rewriting numeric codes to verbal labels via Schema Doctor improves LLM fine-tuning."
                ),
            }
        )

    array_like_inputs = 0
    for r in rows[:50]:
        blob = str(r.get("instruction", "")) + " " + str(r.get("input", ""))
        if re.search(r"\[\s*'[^']+'\s*,\s*'[^']+'", blob):
            array_like_inputs += 1
    if array_like_inputs >= max(2, len(rows[:50]) // 4):
        hazards.append(
            {
                "code": "raw_token_array_input",
                "severity": "warn",
                "message": "Inputs contain raw Python word-list arrays instead of natural prose; Schema Doctor can detokenize them.",
            }
        )

    outliers_4k = sum(1 for ln in lengths if ln > 4096)
    outliers_8k = sum(1 for ln in lengths if ln > 8192)
    outliers_32k = sum(1 for ln in lengths if ln > 32768)
    if outliers_8k > 0:
        hazards.append(
            {
                "code": "context_length_outliers",
                "severity": "warn",
                "message": f"{outliers_8k} row(s) exceed 8,192 tokens ({outliers_32k} > 32k) and risk silent truncation.",
            }
        )

    return {
        "task_kind": "classification" if is_classification else ("structured_json" if is_json_output else "generation"),
        "recommended_metric": recommended_metric,
        "raw_accuracy_rejected": raw_accuracy_rejected,
        "metric_reason": metric_reason,
        "imbalance_ratio": imbalance_ratio,
        "label_distribution": dict(sorted(label_counts.items(), key=lambda kv: -kv[1])[:12]) if is_classification else {},
        "group_split": {
            "strategy": group_strategy,
            "unique_groups": unique_groups,
            "cross_split_overlap": group_overlap_count,
            "leak_free": group_overlap_count == 0,
        },
        "context_outliers": {
            "over_4k": outliers_4k,
            "over_8k": outliers_8k,
            "over_32k": outliers_32k,
        },
        "schema_hazards": hazards,
    }


def _ingest_raw_records(
    name: str,
    source_type: str,
    source_ref: str,
    raw_rows: list[Any],
    target_format: Optional[str] = None,
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
    val_ratio: float = 0.1,
) -> Dataset:
    assert_disk_headroom(extra_needed_gb=0.2)
    malformed = 0
    intermediates: list[tuple[dict[str, Any], dict[str, Any]]] = []
    detected_counts: dict[str, int] = {}

    for r in raw_rows:
        if not isinstance(r, dict):
            malformed += 1
            continue
        inter = _row_to_canonical_intermediate(r)
        if inter is None:
            malformed += 1
            continue
        sfmt = inter.get("source_fmt", "raw_text")
        detected_counts[sfmt] = detected_counts.get(sfmt, 0) + 1
        intermediates.append((r, inter))

    if not intermediates:
        raise ValueError(
            f"No valid rows could be parsed from {source_ref} ({malformed} malformed rows)."
        )

    chosen_format = target_format
    if not chosen_format or chosen_format not in SUPPORTED_FORMATS:
        top_detected = max(detected_counts.items(), key=lambda kv: kv[1])[0]
        chosen_format = top_detected if top_detected in SUPPORTED_FORMATS else "raw_text"

    deduped_rows: list[dict[str, Any]] = []
    row_group_keys: list[str] = []
    group_sources: dict[str, int] = {}
    seen_hashes: set[str] = set()
    duplicates = 0
    plain_texts: list[str] = []

    for idx, (orig_r, inter) in enumerate(intermediates):
        formatted = format_intermediate_row(inter, chosen_format)
        txt = _row_plain_text(formatted)
        digest = hashlib.sha256(txt.strip().lower().encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            duplicates += 1
            continue
        seen_hashes.add(digest)
        gkey, gsrc = _extract_entity_group_key(orig_r, formatted, idx)
        group_sources[gsrc] = group_sources.get(gsrc, 0) + 1
        deduped_rows.append(formatted)
        row_group_keys.append(gkey)
        plain_texts.append(" ".join(str(v) for v in formatted.values()))

    # Token stats on target tokenizer
    tok, used_tok_id = _load_tokenizer(tokenizer_id)
    lengths: list[int] = []
    if tok is not None:
        encoded = tok.encode_batch(plain_texts)
        lengths = [len(e.ids) for e in encoded]
    else:
        lengths = [max(1, int(len(t.split()) * 1.3)) for t in plain_texts]

    lengths_sorted = sorted(lengths)
    n_rows = len(lengths_sorted)
    total_tokens = sum(lengths_sorted)
    token_stats = {
        "tokenizer_id": used_tok_id,
        "total_tokens": total_tokens,
        "min_tokens": lengths_sorted[0],
        "mean_tokens": round(total_tokens / max(n_rows, 1), 1),
        "p50_tokens": lengths_sorted[n_rows // 2],
        "p95_tokens": lengths_sorted[min(n_rows - 1, int(n_rows * 0.95))],
        "max_tokens": lengths_sorted[-1],
    }

    pii_flagged, pii_summary = _scan_pii(plain_texts)
    threshold = float(get_app_setting("contamination_threshold", 0.05))
    max_overlap, blocked, contam_report = _check_contamination(plain_texts, threshold=threshold)

    # Group-disjoint deterministic train/val split (prevents entity/patient/document leakage)
    ds_id = new_id("ds")
    ds_dir = DATASETS_DIR / ds_id
    ds_dir.mkdir(parents=True, exist_ok=True)

    groups_map: dict[str, list[dict[str, Any]]] = {}
    for row_obj, gkey in zip(deduped_rows, row_group_keys):
        groups_map.setdefault(gkey, []).append(row_obj)

    rng = random.Random(42)
    group_ids = list(groups_map.keys())
    rng.shuffle(group_ids)

    total_clean = len(deduped_rows)
    if total_clean >= 4:
        target_val = max(1, int(round(total_clean * min(max(val_ratio, 0.05), 0.4))))
    elif total_clean >= 2:
        target_val = 1
    else:
        target_val = 0

    if len(group_ids) >= 2 and target_val > 0:
        val_groups: set[str] = set()
        val_items: list[dict[str, Any]] = []
        train_items: list[dict[str, Any]] = []
        for gid in group_ids:
            grp_rows = groups_map[gid]
            # Never put all groups into val; leave at least 1 group for train
            if len(val_items) < target_val and (len(val_groups) < len(group_ids) - 1):
                val_groups.add(gid)
                val_items.extend(grp_rows)
            else:
                train_items.extend(grp_rows)
        if not train_items and val_items:
            train_items = val_items[:]
        group_overlap = 0
        dominant_group_src = max(group_sources.items(), key=lambda kv: kv[1])[0]
        if dominant_group_src == "document_stem" and len(group_ids) == total_clean:
            dominant_group_src = "row_unique"
    else:
        # Single-row or single-group fallback
        val_items = deduped_rows[:]
        train_items = deduped_rows[:]
        group_overlap = 0 if total_clean <= 1 else 1
        dominant_group_src = "single_group_fallback"

    specializer_profile = _analyze_specializer_profile(
        rows=deduped_rows,
        lengths=lengths,
        group_strategy=dominant_group_src,
        unique_groups=len(group_ids),
        group_overlap_count=group_overlap,
    )

    train_path = ds_dir / "train.jsonl"
    val_path = ds_dir / "valid.jsonl"
    train_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_items) + "\n",
        encoding="utf-8",
    )
    val_path.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_items) + "\n",
        encoding="utf-8",
    )

    validation_report = {
        "rows_raw": len(raw_rows),
        "rows_clean": len(deduped_rows),
        "train_rows": len(train_items),
        "val_rows": len(val_items),
        "duplicate_count": duplicates,
        "malformed_count": malformed,
        "pii_flagged_count": pii_flagged,
        "pii_summary": pii_summary,
        "token_stats": token_stats,
        "detected_formats": detected_counts,
        "final_format": chosen_format,
        "specializer": specializer_profile,
    }

    ds = Dataset(
        id=ds_id,
        name=name,
        source_type=source_type,
        source_ref=source_ref,
        format=chosen_format,
        train_path=str(train_path),
        val_path=str(val_path),
        row_count=len(deduped_rows),
        train_rows=len(train_items),
        val_rows=len(val_items),
        token_stats_json=json.dumps(token_stats),
        duplicate_count=duplicates,
        malformed_count=malformed,
        pii_flagged_count=pii_flagged,
        pii_summary_json=json.dumps(pii_summary),
        contamination_max_overlap=max_overlap,
        contamination_blocked=blocked,
        contamination_override=False,
        contamination_report_json=json.dumps(contam_report),
        validation_report_json=json.dumps(validation_report),
    )

    with session_scope() as session:
        session.add(ds)
        session.commit()
        session.refresh(ds)
    return ds


def _parse_file_bytes(filename: str, raw_bytes: bytes) -> list[Any]:
    low = filename.lower()
    if low.endswith(".jsonl"):
        rows: list[Any] = []
        for line in raw_bytes.decode("utf-8", errors="replace").splitlines():
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                rows.append("MALFORMED_JSONL_ROW")
        return rows

    if low.endswith(".json"):
        obj = json.loads(raw_bytes.decode("utf-8", errors="replace"))
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict) and isinstance(obj.get("data"), list):
            return obj["data"]
        return [obj]

    if low.endswith(".csv"):
        text = raw_bytes.decode("utf-8", errors="replace")
        reader = csv.DictReader(io.StringIO(text))
        return [dict(r) for r in reader]

    if low.endswith((".txt", ".md")):
        text = raw_bytes.decode("utf-8", errors="replace")
        chunks = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        return [{"text": c} for c in chunks]

    if low.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[dict[str, str]] = []
        for page in reader.pages:
            extracted = (page.extract_text() or "").strip()
            if extracted:
                for para in re.split(r"\n\s*\n", extracted):
                    clean = para.strip()
                    if len(clean) >= 20:
                        pages.append({"text": clean})
                if not pages:
                    pages.append({"text": extracted})
        return pages

    return []


def import_local_path(
    path_str: str,
    name: Optional[str] = None,
    target_format: Optional[str] = None,
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
    val_ratio: float = 0.1,
) -> Dataset:
    target = Path(path_str).expanduser().resolve()
    if not target.exists():
        raise FileNotFoundError(f"Local path not found: {target}")

    files: list[Path] = []
    if target.is_file():
        files = [target]
    else:
        for ext in ("*.jsonl", "*.json", "*.csv", "*.txt", "*.md", "*.pdf"):
            files.extend(sorted(target.rglob(ext)))

    if not files:
        raise ValueError(f"No supported dataset files (jsonl, csv, txt, md, pdf) found in {target}")

    raw_rows: list[Any] = []
    for f in files:
        raw_rows.extend(_parse_file_bytes(f.name, f.read_bytes()))

    return _ingest_raw_records(
        name=name or target.name,
        source_type="local",
        source_ref=str(target),
        raw_rows=raw_rows,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
        val_ratio=val_ratio,
    )


def import_uploaded_files(
    files: list[tuple[str, bytes]],
    name: str,
    target_format: Optional[str] = None,
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
    val_ratio: float = 0.1,
) -> Dataset:
    raw_rows: list[Any] = []
    filenames: list[str] = []
    for fname, content in files:
        filenames.append(fname)
        raw_rows.extend(_parse_file_bytes(fname, content))
    return _ingest_raw_records(
        name=name or (filenames[0] if filenames else "uploaded-dataset"),
        source_type="local",
        source_ref=f"upload:{','.join(filenames)}",
        raw_rows=raw_rows,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
        val_ratio=val_ratio,
    )


def import_hf_dataset(
    repo_id: str,
    split: str = "train",
    subset: Optional[str] = None,
    max_rows: int = 1000,
    target_format: Optional[str] = None,
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
    val_ratio: float = 0.1,
    filter_keywords: Optional[list[str]] = None,
) -> Dataset:
    """Import up to `max_rows` from ANY Hugging Face dataset (accepts URL or org/repo).

    1. Auto-resolves config/subset and train split name (e.g. `train_sft`, `train_prefs`, `main`).
    2. Streams rapidly over HF Datasets Server `/rows` API first (2-4s, zero multi-GB cache bloat),
       falling back seamlessly to `datasets.load_dataset(..., streaming=True)` in `engines/mlx/.venv`.
    """
    clean_repo = normalize_hf_dataset_ref(repo_id)
    token = get_secret("HF_TOKEN") or ""
    headers = {"Authorization": f"Bearer {token}"} if token else {}

    meta = inspect_hf_dataset(clean_repo)
    avail_splits = meta.get("splits") or []
    resolved_subset = subset or meta.get("recommended_config") or None
    resolved_split = split or meta.get("recommended_split") or "train"

    if avail_splits:
        exact_match = any(
            (not subset or s["config"] == resolved_subset) and s["split"] == resolved_split
            for s in avail_splits
        )
        if not exact_match:
            if subset:
                cfg_splits = [s for s in avail_splits if s["config"] == subset]
                if cfg_splits:
                    resolved_split = cfg_splits[0]["split"]
            else:
                resolved_subset = meta["recommended_config"]
                resolved_split = meta["recommended_split"]

    kw_terms = [k.strip().lower() for k in (filter_keywords or []) if str(k).strip()]
    scan_cap = max_rows * 6 if kw_terms else max_rows

    # Fast Path 1: Hugging Face Datasets Server paginated `/rows` endpoint
    raw_rows: list[Any] = []
    try:
        offset = 0
        cfg_param = resolved_subset or "default"
        while len(raw_rows) < max_rows and offset < scan_cap:
            batch_len = min(100, scan_cap - offset)
            resp = httpx.get(
                "https://datasets-server.huggingface.co/rows",
                params={
                    "dataset": clean_repo,
                    "config": cfg_param,
                    "split": resolved_split,
                    "offset": offset,
                    "length": batch_len,
                },
                headers=headers,
                timeout=15.0,
            )
            if resp.status_code != 200:
                raw_rows = []
                break
            chunk = [
                item["row"]
                for item in (resp.json().get("rows") or [])
                if isinstance(item, dict) and isinstance(item.get("row"), dict)
            ]
            if not chunk:
                break
            if kw_terms:
                for row_cand in chunk:
                    blob = json.dumps(row_cand, ensure_ascii=False).lower()
                    if any(kw in blob for kw in kw_terms):
                        raw_rows.append(row_cand)
                        if len(raw_rows) >= max_rows:
                            break
            else:
                raw_rows.extend(chunk[: max_rows - len(raw_rows)])
            if len(chunk) < batch_len:
                break
            offset += len(chunk)
    except Exception:
        raw_rows = []

    # Fallback Path 2: `datasets.load_dataset(..., streaming=True)` inside isolated `engines/mlx/.venv`
    if not raw_rows:
        mlx_py = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
        if not mlx_py.exists():
            raise RuntimeError("engines/mlx/.venv not initialized yet")

        script = """
import itertools, json, os, sys
from datasets import load_dataset

repo_id = sys.argv[1]
split = sys.argv[2]
subset = sys.argv[3] or None
max_rows = int(sys.argv[4])
token = os.environ.get("HF_TOKEN") or None

kwargs = {"path": repo_id, "split": split, "streaming": True, "token": token}
if subset and subset != "default":
    kwargs["name"] = subset
try:
    ds = load_dataset(**kwargs)
except Exception:
    if subset:
        kwargs["name"] = subset
        ds = load_dataset(**kwargs)
    else:
        raise
rows = list(itertools.islice(ds, max_rows))
print(json.dumps(rows, default=str))
"""
        env = dict(**os.environ)
        if token:
            env["HF_TOKEN"] = token

        proc = subprocess.run(
            [str(mlx_py), "-c", script, clean_repo, resolved_split, resolved_subset or "", str(max_rows)],
            capture_output=True,
            text=True,
            env=env,
            timeout=180,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"HF dataset load failed for {clean_repo}: {proc.stderr.strip()[-500:]}")

        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("[")]
        if not lines:
            raise RuntimeError(f"No rows returned from HF dataset {clean_repo}")
        raw_rows = json.loads(lines[-1])

    kw_tag = f" [filtered: {', '.join(kw_terms[:3])}]" if kw_terms else ""
    label_suffix = f"{resolved_subset}/{resolved_split}" if resolved_subset and resolved_subset != "default" else resolved_split
    return _ingest_raw_records(
        name=f"{clean_repo} ({label_suffix}){kw_tag}",
        source_type="hf",
        source_ref=clean_repo,
        raw_rows=raw_rows,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
        val_ratio=val_ratio,
    )


def convert_existing_dataset(
    dataset_id: str,
    target_format: str,
    tokenizer_id: str = "HuggingFaceTB/SmolLM2-135M",
) -> Dataset:
    if target_format not in SUPPORTED_FORMATS:
        raise ValueError(f"target_format must be one of {SUPPORTED_FORMATS}")
    with session_scope() as session:
        orig = session.get(Dataset, dataset_id)
        if not orig:
            raise ValueError(f"Dataset {dataset_id} not found")
        raw_rows: list[Any] = []
        for p in (orig.train_path, orig.val_path):
            if p and Path(p).exists():
                for line in Path(p).read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        raw_rows.append(json.loads(line))
        orig_name = orig.name
        orig_ref = orig.source_ref
        orig_type = orig.source_type

    return _ingest_raw_records(
        name=f"{orig_name} → {target_format}",
        source_type=orig_type,
        source_ref=orig_ref,
        raw_rows=raw_rows,
        target_format=target_format,
        tokenizer_id=tokenizer_id,
    )


def set_contamination_override(dataset_id: str, override: bool = True) -> Dataset:
    with session_scope() as session:
        ds = session.get(Dataset, dataset_id)
        if not ds:
            raise ValueError(f"Dataset {dataset_id} not found")
        ds.contamination_override = override
        session.add(ds)
        session.commit()
        session.refresh(ds)
        return ds
