"""Versioned YAML recipe generator, parser, and automatic engine router."""

from __future__ import annotations

import json
from typing import Any, Optional

import yaml

from lab.db import session_scope
from lab.models import Recipe, utcnow

VALID_RECIPE_TYPES = ("pretrain", "cpt", "sft", "preference", "grpo", "distill", "merge")


def select_auto_engine(
    recipe_type: str,
    sub_method: str = "lora",
    compute_target: str = "local-mlx",
    gpu_count: int = 1,
) -> str:
    """Pick the proven engine automatically per spec:
    Mac -> mlx-tune, 1 GPU -> Unsloth, multi-GPU -> LLaMA-Factory/Axolotl, scratch -> LitGPT, merge -> mergekit.
    """
    if recipe_type == "pretrain":
        return "litgpt"
    if recipe_type == "merge":
        return "mergekit"
    if compute_target == "local-mlx":
        return "mlx-tune"
    if gpu_count <= 1:
        return "unsloth"
    return "llama-factory"


def build_recipe_dict(
    name: str,
    recipe_type: str,
    sub_method: str = "lora",
    model_id: Optional[str] = None,
    parent_version_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    compute_target: str = "local-mlx",
    engine_override: Optional[str] = None,
    hyperparams: Optional[dict[str, Any]] = None,
    version: int = 1,
) -> dict[str, Any]:
    if recipe_type not in VALID_RECIPE_TYPES:
        raise ValueError(f"recipe_type must be one of {VALID_RECIPE_TYPES}")

    hp = dict(hyperparams or {})
    gpu_count = int(hp.get("gpu_count", 1))
    auto_eng = select_auto_engine(recipe_type, sub_method, compute_target, gpu_count=gpu_count)

    defaults: dict[str, Any] = {
        "max_steps": 150 if recipe_type == "pretrain" else 30,
        "batch_size": 8 if recipe_type == "pretrain" else 2,
        "learning_rate": 6e-4 if recipe_type == "pretrain" else (2e-4 if sub_method != "full" else 3e-5),
        "max_seq_length": 256 if recipe_type == "pretrain" else 512,
        "save_steps": 50 if recipe_type == "pretrain" else 15,
        "eval_steps": 25 if recipe_type == "pretrain" else 10,
    }
    if recipe_type == "pretrain":
        defaults.update({"size_preset": "10M", "custom_tokenizer": True, "vocab_size": 8192})
    elif sub_method in ("lora", "qlora", "dpo", "orpo", "kto", "simpo", "grpo"):
        defaults.update({"lora_rank": 8, "lora_alpha": 16, "lora_layers": 8, "lora_dropout": 0.0})
    if recipe_type == "preference":
        defaults.update({"beta": 0.1})
    if recipe_type == "grpo":
        defaults.update({"reward_name": "exact_match", "num_generations": 2, "reward_code": ""})
    if recipe_type == "distill":
        defaults.update({"teacher_type": "local", "teacher_model": model_id, "distill_samples": 16})

    defaults.update(hp)

    doc = {
        "apiVersion": "lab/v1",
        "version": version,
        "name": name,
        "recipe_type": recipe_type,
        "sub_method": sub_method,
        "model_id": model_id,
        "parent_version_id": parent_version_id,
        "dataset_id": dataset_id,
        "compute_target": compute_target,
        "engine": {
            "auto": auto_eng,
            "override": engine_override,
            "effective": engine_override or auto_eng,
        },
        "training": defaults,
    }
    return doc


def create_recipe(
    name: str,
    recipe_type: str = "sft",
    sub_method: str = "lora",
    model_id: Optional[str] = None,
    parent_version_id: Optional[str] = None,
    dataset_id: Optional[str] = None,
    compute_target: str = "local-mlx",
    engine_override: Optional[str] = None,
    hyperparams: Optional[dict[str, Any]] = None,
    raw_yaml: Optional[str] = None,
) -> Recipe:
    if raw_yaml and raw_yaml.strip():
        parsed = yaml.safe_load(raw_yaml)
        if not isinstance(parsed, dict):
            raise ValueError("Recipe YAML must deserialize to a mapping")
        name = str(parsed.get("name") or name)
        recipe_type = str(parsed.get("recipe_type") or recipe_type)
        sub_method = str(parsed.get("sub_method") or sub_method)
        model_id = parsed.get("model_id", model_id)
        parent_version_id = parsed.get("parent_version_id", parent_version_id)
        dataset_id = parsed.get("dataset_id", dataset_id)
        compute_target = str(parsed.get("compute_target") or compute_target)
        eng_section = parsed.get("engine") or {}
        if isinstance(eng_section, dict):
            engine_override = eng_section.get("override", engine_override)
        hyperparams = parsed.get("training") or hyperparams

    doc = build_recipe_dict(
        name=name,
        recipe_type=recipe_type,
        sub_method=sub_method,
        model_id=model_id,
        parent_version_id=parent_version_id,
        dataset_id=dataset_id,
        compute_target=compute_target,
        engine_override=engine_override,
        hyperparams=hyperparams,
        version=1,
    )
    yaml_str = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)

    rec = Recipe(
        name=name,
        version=1,
        recipe_type=recipe_type,
        sub_method=sub_method,
        model_id=model_id,
        parent_version_id=parent_version_id,
        dataset_id=dataset_id,
        auto_engine=doc["engine"]["auto"],
        engine_override=engine_override,
        compute_target=compute_target,
        yaml_content=yaml_str,
        config_json=json.dumps(doc),
    )
    with session_scope() as session:
        session.add(rec)
        session.commit()
        session.refresh(rec)
    return rec


def update_recipe_yaml(recipe_id: str, yaml_content: str) -> Recipe:
    parsed = yaml.safe_load(yaml_content)
    if not isinstance(parsed, dict):
        raise ValueError("Invalid YAML recipe object")

    with session_scope() as session:
        rec = session.get(Recipe, recipe_id)
        if not rec:
            raise ValueError(f"Recipe {recipe_id} not found")
        next_ver = rec.version + 1
        parsed["version"] = next_ver
        rec.version = next_ver
        rec.name = str(parsed.get("name") or rec.name)
        rec.recipe_type = str(parsed.get("recipe_type") or rec.recipe_type)
        rec.sub_method = str(parsed.get("sub_method") or rec.sub_method)
        rec.model_id = parsed.get("model_id", rec.model_id)
        rec.parent_version_id = parsed.get("parent_version_id", rec.parent_version_id)
        rec.dataset_id = parsed.get("dataset_id", rec.dataset_id)
        rec.compute_target = str(parsed.get("compute_target") or rec.compute_target)
        eng_cfg = parsed.get("engine") or {}
        if isinstance(eng_cfg, dict):
            rec.engine_override = eng_cfg.get("override")
        rec.auto_engine = select_auto_engine(
            rec.recipe_type,
            rec.sub_method,
            rec.compute_target,
            gpu_count=int((parsed.get("training") or {}).get("gpu_count", 1)),
        )
        parsed["engine"] = {
            "auto": rec.auto_engine,
            "override": rec.engine_override,
            "effective": rec.engine_override or rec.auto_engine,
        }
        rec.yaml_content = yaml.safe_dump(parsed, sort_keys=False, allow_unicode=True)
        rec.config_json = json.dumps(parsed)
        rec.updated_at = utcnow()
        session.add(rec)
        session.commit()
        session.refresh(rec)
        return rec
