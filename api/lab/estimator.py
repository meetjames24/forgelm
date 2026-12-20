"""Memory estimator per training/inference method and SkyPilot cloud GPU cost matcher."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CloudGpuSpec:
    sku: str
    label: str
    vram_gb: float
    gpu_count: int
    provider: str
    spot_usd_hr: float
    ondemand_usd_hr: float


# SkyPilot-aligned cloud GPU pricing catalog (RunPod / Lambda / Vast.ai)
SKYPILOT_GPU_CATALOG: tuple[CloudGpuSpec, ...] = (
    CloudGpuSpec("L4:1", "1x NVIDIA L4 (24 GB)", 24.0, 1, "runpod", 0.29, 0.59),
    CloudGpuSpec("RTX4090:1", "1x RTX 4090 (24 GB)", 24.0, 1, "runpod", 0.34, 0.69),
    CloudGpuSpec("A40:1", "1x NVIDIA A40 (48 GB)", 48.0, 1, "runpod", 0.39, 0.79),
    CloudGpuSpec("L40S:1", "1x NVIDIA L40S (48 GB)", 48.0, 1, "runpod", 0.79, 1.39),
    CloudGpuSpec("A100-80GB:1", "1x A100 (80 GB)", 80.0, 1, "runpod", 1.19, 1.89),
    CloudGpuSpec("A100-80GB:2", "2x A100 (160 GB)", 160.0, 2, "runpod", 2.38, 3.78),
    CloudGpuSpec("A100-80GB:4", "4x A100 (320 GB)", 320.0, 4, "lambda", 4.76, 7.56),
    CloudGpuSpec("H100:8", "8x H100 (640 GB)", 640.0, 8, "lambda", 15.92, 23.92),
)


def estimate_memory_gb(
    params_b: float,
    context_length: int = 2048,
    seq_len: int = 2048,
    batch_size: int = 1,
) -> dict[str, float]:
    """Estimate peak VRAM / unified memory (GiB) per method."""
    p = max(params_b, 0.01)
    eff_seq = min(max(seq_len, 512), max(context_length, 512), 4096)
    act_overhead = round((eff_seq / 2048.0) * batch_size * (0.45 + 0.12 * (p**0.5)), 2)

    inference_4bit = round(p * 0.62 + 0.45 + act_overhead * 0.35, 2)
    qlora = round(p * 0.82 + 0.95 + act_overhead, 2)
    lora = round(p * 2.35 + 1.15 + act_overhead * 1.15, 2)
    full_ft = round(p * 14.2 + 1.35 + act_overhead * 1.5, 2)
    dpo = round(p * 1.08 + 1.25 + act_overhead * 1.25, 2)
    grpo = round(p * 1.38 + 1.65 + act_overhead * 1.6, 2)

    return {
        "inference": inference_4bit,
        "qlora": qlora,
        "lora": lora,
        "full_ft": full_ft,
        "dpo": dpo,
        "grpo": grpo,
    }


def pick_cheapest_cloud_gpu(required_vram_gb: float, prefer_spot: bool = True) -> dict[str, Any]:
    candidates = [g for g in SKYPILOT_GPU_CATALOG if g.vram_gb >= required_vram_gb * 1.08]
    if not candidates:
        top = SKYPILOT_GPU_CATALOG[-1]
        return {
            "sku": top.sku,
            "label": top.label,
            "vram_gb": top.vram_gb,
            "gpu_count": top.gpu_count,
            "provider": top.provider,
            "spot_usd_hr": top.spot_usd_hr,
            "ondemand_usd_hr": top.ondemand_usd_hr,
            "usd_hr": top.spot_usd_hr if prefer_spot else top.ondemand_usd_hr,
            "fits": False,
        }
    best = min(candidates, key=lambda g: g.spot_usd_hr if prefer_spot else g.ondemand_usd_hr)
    return {
        "sku": best.sku,
        "label": best.label,
        "vram_gb": best.vram_gb,
        "gpu_count": best.gpu_count,
        "provider": best.provider,
        "spot_usd_hr": best.spot_usd_hr,
        "ondemand_usd_hr": best.ondemand_usd_hr,
        "usd_hr": best.spot_usd_hr if prefer_spot else best.ondemand_usd_hr,
        "fits": True,
    }


def evaluate_model_targets(
    params_b: float,
    context_length: int = 2048,
    mac_safe_gb: float = 9.6,
    mac_infer_gb: float = 11.5,
) -> tuple[dict[str, float], dict[str, Any], bool]:
    mem = estimate_memory_gb(params_b=params_b, context_length=context_length)
    mac_methods = [
        m for m in ("full_ft", "lora", "qlora", "dpo", "grpo") if mem[m] <= mac_safe_gb
    ]
    if mem["inference"] <= mac_infer_gb:
        mac_methods.append("inference")

    fits_mac_train = any(m in mac_methods for m in ("full_ft", "lora", "qlora", "dpo"))
    # Default cloud recommendation uses QLoRA for >= 1B models and LoRA/Full for tiny models
    rec_method = "qlora" if params_b >= 1.0 else ("lora" if params_b >= 0.35 else "full_ft")
    cloud_gpu = pick_cheapest_cloud_gpu(mem[rec_method], prefer_spot=True)

    targets = {
        "local_mlx": {
            "fits_train": fits_mac_train,
            "fits_inference": "inference" in mac_methods,
            "methods": mac_methods,
            "budget_gb": mac_safe_gb,
        },
        "local_cpu": {
            "fits_train": False,
            "fits_inference": mem["inference"] <= 10.0,
            "methods": ["inference"] if mem["inference"] <= 10.0 else [],
        },
        "cloud_skypilot": {
            "recommended_method": rec_method,
            **cloud_gpu,
        },
    }
    return mem, targets, fits_mac_train
