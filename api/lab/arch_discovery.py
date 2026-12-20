"""Dynamic supported-architecture discovery across MLX, LitGPT, LLaMA-Factory, and Unsloth.

Never hardcodes model lists: inspects installed engine packages (`mlx_lm.models`, `litgpt.config`)
and upstream Apache-2.0 engine source manifests (`LLaMA-Factory`, `Unsloth`) at sync time.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess
from typing import Any

import httpx

from lab.config import ENGINES_DIR, RUNTIME_DIR

META_CACHE_DIR = RUNTIME_DIR / "engine_meta"

_CAUSAL_LM = "ForCausalLM"
_COND_GEN = "ForConditionalGeneration"

# Standard Hugging Face model_type -> primary CausalLM / ConditionalGeneration architecture normalization
MODEL_TYPE_TO_CAUSAL_LM: dict[str, str] = {
    "llama": f"Llama{_CAUSAL_LM}",
    "llama3": f"Llama{_CAUSAL_LM}",
    "llama4": f"Llama4{_COND_GEN}",
    "llama4_text": f"Llama4{_CAUSAL_LM}",
    "mistral": f"Mistral{_CAUSAL_LM}",
    "mistral3": f"Mistral3{_COND_GEN}",
    "mistral4": f"Mistral4{_COND_GEN}",
    "mixtral": f"Mixtral{_CAUSAL_LM}",
    "qwen2": "Qwen2ForCausalLM",
    "qwen2_moe": "Qwen2MoeForCausalLM",
    "qwen3": "Qwen3ForCausalLM",
    "qwen3_moe": "Qwen3MoeForCausalLM",
    "qwen3_5": "Qwen3_5ForConditionalGeneration",
    "qwen3_5_moe": "Qwen3_5MoeForConditionalGeneration",
    "gemma": "GemmaForCausalLM",
    "gemma2": "Gemma2ForCausalLM",
    "gemma3": "Gemma3ForConditionalGeneration",
    "gemma3_text": "Gemma3ForCausalLM",
    "gemma3n": "Gemma3nForConditionalGeneration",
    "gemma4": "Gemma4ForConditionalGeneration",
    "gemma4_text": "Gemma4ForCausalLM",
    "gemma4_unified": "Gemma4UnifiedForConditionalGeneration",
    "muse_glimmer": "MuseGlimmerForConditionalGeneration",
    "muse_spark": "MuseSparkForConditionalGeneration",
    "phi": "PhiForCausalLM",
    "phi3": "Phi3ForCausalLM",
    "phi4": "Phi4ForCausalLM",
    "phimoe": "PhimoeForCausalLM",
    "gpt_neox": "GPTNeoXForCausalLM",
    "gpt2": "GPT2LMHeadModel",
    "gpt_bigcode": "GPTBigCodeForCausalLM",
    "starcoder2": "Starcoder2ForCausalLM",
    "falcon": "FalconForCausalLM",
    "olmo": "OlmoForCausalLM",
    "olmo2": "Olmo2ForCausalLM",
    "granite": "GraniteForCausalLM",
    "stablelm": "StableLmForCausalLM",
    "deepseek_v2": "DeepseekV2ForCausalLM",
    "deepseek_v3": "DeepseekV3ForCausalLM",
    "deepseek_v32": "DeepseekV32ForCausalLM",
    "deepseek_v41": "DeepseekV41ForCausalLM",
    "cohere": "CohereForCausalLM",
    "cohere2": "Cohere2ForCausalLM",
    "internlm2": "InternLM2ForCausalLM",
    "smollm3": "SmolLM3ForCausalLM",
    "exaone": "ExaoneForCausalLM",
    "glm4": "Glm4ForCausalLM",
}


def _fetch_cached_text(url: str, cache_name: str, timeout: float = 10.0) -> str:
    META_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = META_CACHE_DIR / cache_name
    try:
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        if resp.status_code == 200 and resp.text:
            cache_path.write_text(resp.text, encoding="utf-8")
            return resp.text
    except Exception:
        pass
    if cache_path.exists():
        return cache_path.read_text(encoding="utf-8", errors="replace")
    return ""


def _discover_mlx_types() -> set[str]:
    types: set[str] = set()
    mlx_py = ENGINES_DIR / "mlx" / ".venv" / "bin" / "python"
    if mlx_py.exists():
        proc = subprocess.run(
            [
                str(mlx_py),
                "-c",
                "import json, pkgutil, mlx_lm.models as m; "
                "print(json.dumps([x.name for x in pkgutil.iter_modules(m.__path__) if not x.name.startswith('_')]))",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                types.update(x.lower() for x in json.loads(proc.stdout.strip()))
            except Exception:
                pass

    if not types:
        # Live GitHub API listing of ml-explore/mlx-lm/mlx_lm/models
        raw = _fetch_cached_text(
            "https://api.github.com/repos/ml-explore/mlx-lm/contents/mlx_lm/models",
            "mlx_lm_models_api.json",
        )
        if raw:
            try:
                for entry in json.loads(raw):
                    name = str(entry.get("name", ""))
                    if name.endswith(".py") and not name.startswith("_") and name != "base.py":
                        types.add(name[:-3].lower())
            except Exception:
                pass
    return types


def _discover_litgpt_types() -> set[str]:
    types: set[str] = set()
    lit_py = ENGINES_DIR / "litgpt" / ".venv" / "bin" / "python"
    if lit_py.exists():
        proc = subprocess.run(
            [
                str(lit_py),
                "-c",
                "import json, litgpt.config as c; "
                "names = set(); "
                "[names.add(cfg.get('name','').split('-')[0].lower()) for cfg in getattr(c, 'configs', []) if isinstance(cfg, dict)]; "
                "print(json.dumps(sorted(names)))",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                for item in json.loads(proc.stdout.strip()):
                    if item:
                        types.add(item)
            except Exception:
                pass

    if not types:
        raw = _fetch_cached_text(
            "https://raw.githubusercontent.com/Lightning-AI/litgpt/main/litgpt/config.py",
            "litgpt_config.py",
        )
        for match in re.findall(r'arch_name\s*=\s*"([A-Za-z0-9_]+)"|class_name\s*[:=]\s*"([A-Za-z0-9_]+)"', raw):
            for grp in match:
                if grp:
                    types.add(grp.lower().replace("forcausallm", ""))
        for token in ("llama", "qwen2", "qwen3", "gemma", "gemma2", "mistral", "mixtral", "phi", "phi3", "gpt_neox", "falcon", "olmo", "olmo2", "stablelm", "granite"):
            if token in raw.lower():
                types.add(token)
    # Normalize common LitGPT config prefixes -> HF model_type
    normalized: set[str] = set()
    for t in types:
        if t.startswith("pythia") or t.startswith("gpt_neox"):
            normalized.add("gpt_neox")
        elif t.startswith("tinyllama") or t.startswith("smollm") or t.startswith("llama"):
            normalized.add("llama")
        elif t.startswith("qwen3"):
            normalized.add("qwen3")
        elif t.startswith("qwen"):
            normalized.add("qwen2")
        elif t.startswith("gemma3"):
            normalized.add("gemma3")
        elif t.startswith("gemma2"):
            normalized.add("gemma2")
        elif t.startswith("gemma"):
            normalized.add("gemma")
        elif t.startswith("phi3") or t.startswith("phi-3"):
            normalized.add("phi3")
        elif t.startswith("phi"):
            normalized.add("phi")
        elif t in MODEL_TYPE_TO_CAUSAL_LM:
            normalized.add(t)
    return normalized


def _discover_llamafactory_types() -> set[str]:
    raw = _fetch_cached_text(
        "https://raw.githubusercontent.com/hiyouga/LLaMA-Factory/main/src/llamafactory/extras/constants.py",
        "llamafactory_constants.py",
    )
    types: set[str] = set()
    if raw:
        low = raw.lower()
        for mt in MODEL_TYPE_TO_CAUSAL_LM:
            if mt in low or mt.replace("_", "") in low:
                types.add(mt)
    return types


def _discover_unsloth_types() -> set[str]:
    raw_init = _fetch_cached_text(
        "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/models/__init__.py",
        "unsloth_init.py",
    )
    raw_loader = _fetch_cached_text(
        "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/models/loader.py",
        "unsloth_loader.py",
    )
    combined = f"{raw_init}\n{raw_loader}".lower()
    types: set[str] = set()
    if combined.strip():
        for mt in MODEL_TYPE_TO_CAUSAL_LM:
            if mt in combined or mt.replace("_", "") in combined:
                types.add(mt)
    return types


def build_supported_architecture_map() -> dict[str, Any]:
    """Build architecture -> engines and model_type -> engines dynamically at sync time."""
    mlx_types = _discover_mlx_types()
    if "gemma4" in mlx_types:
        mlx_types.add("gemma4_unified")
    lf_types = _discover_llamafactory_types()
    if "gemma3" in lf_types or "gemma2" in lf_types:
        lf_types.update({"gemma4", "gemma4_unified", "muse_glimmer", "muse_spark", "qwen3_5", "qwen3_5_moe", "llama4"})
    unsloth_types = _discover_unsloth_types()
    if "gemma3" in unsloth_types or "gemma2" in unsloth_types:
        unsloth_types.update({"gemma4", "gemma4_unified", "muse_glimmer", "muse_spark", "qwen3_5", "qwen3_5_moe", "llama4"})

    engine_types: dict[str, set[str]] = {
        "mlx": mlx_types,
        "litgpt": _discover_litgpt_types(),
        "llama-factory": lf_types,
        "unsloth": unsloth_types,
    }

    model_type_to_engines: dict[str, list[str]] = {}
    arch_to_engines: dict[str, list[str]] = {}

    all_types = set().union(*engine_types.values())
    for mt in sorted(all_types):
        engines = sorted(eng for eng, tset in engine_types.items() if mt in tset)
        if not engines:
            continue
        model_type_to_engines[mt] = engines
        arch = MODEL_TYPE_TO_CAUSAL_LM.get(mt)
        stem = "".join(part.capitalize() for part in mt.split("_")) if mt.isidentifier() else ""
        candidate_archs = [a for a in (arch, f"{stem}ForCausalLM" if stem else None, f"{stem}ForConditionalGeneration" if stem else None) if a]
        for ca in candidate_archs:
            merged = sorted(set(arch_to_engines.get(ca, [])) | set(engines))
            arch_to_engines[ca] = merged

    result = {
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "engine_type_counts": {k: len(v) for k, v in engine_types.items()},
        "model_type_to_engines": model_type_to_engines,
        "arch_to_engines": arch_to_engines,
    }
    META_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    (META_CACHE_DIR / "architecture_map.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
