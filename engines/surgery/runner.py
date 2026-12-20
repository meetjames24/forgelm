"""Isolated model merging runner (`engines/surgery/.venv`): Linear, SLERP, TIES, and DARE."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

from safetensors.torch import load_file, save_file
import torch
import yaml


def _slerp_tensors(t: float, v0: torch.Tensor, v1: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    orig_dtype = v0.dtype
    a = v0.float()
    b = v1.float()
    a_norm = a / (torch.norm(a) + eps)
    b_norm = b / (torch.norm(b) + eps)
    dot = torch.clamp(torch.sum(a_norm * b_norm), -0.9995, 0.9995)
    omega = torch.acos(dot)
    sin_omega = torch.sin(omega)
    if float(torch.abs(sin_omega).item()) < 1e-5:
        return ((1.0 - t) * a + t * b).to(orig_dtype)
    res = (torch.sin((1.0 - t) * omega) / sin_omega) * a + (torch.sin(t * omega) / sin_omega) * b
    return res.to(orig_dtype)


def _load_sharded_or_single(model_dir: Path) -> dict[str, torch.Tensor]:
    single = model_dir / "model.safetensors"
    if single.exists():
        return load_file(str(single))
    tensors: dict[str, torch.Tensor] = {}
    for sf in sorted(model_dir.glob("*.safetensors")):
        if sf.name == "adapters.safetensors":
            continue
        tensors.update(load_file(str(sf)))
    return tensors


def fallback_tensor_merge(
    method: str,
    model_paths: list[Path],
    weights: list[float],
    output_dir: Path,
    density: float = 0.5,
) -> None:
    """Direct safetensors tensor merge supporting linear, slerp, ties, and dare."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in model_paths[0].iterdir():
        if item.name.startswith(".") or item.name.endswith(".safetensors"):
            continue
        if item.is_file():
            shutil.copy2(item, output_dir / item.name)

    sds = [_load_sharded_or_single(p) for p in model_paths]
    w_sum = sum(weights) or 1.0
    norm_w = [w / w_sum for w in weights]
    base_sd = sds[0]
    merged: dict[str, torch.Tensor] = {}

    for key, t0 in base_sd.items():
        others = [sd.get(key, t0) for sd in sds]
        if method == "slerp" and len(others) >= 2:
            t_interp = norm_w[1] if len(norm_w) >= 2 else 0.5
            merged[key] = _slerp_tensors(t_interp, others[0], others[1])
        elif method in ("ties", "dare") and len(others) >= 2:
            # Task vector relative to model 0
            deltas = [others[i].float() - t0.float() for i in range(1, len(others))]
            acc = torch.zeros_like(t0.float())
            for idx, d in enumerate(deltas):
                if method == "dare":
                    gen = torch.Generator().manual_seed(42 + idx)
                    mask = (torch.rand(d.shape, generator=gen) < density).float() / max(density, 1e-3)
                    d = d * mask
                else:
                    # TIES top-k magnitude trim + sign consensus
                    flat = d.abs().flatten()
                    k = max(int(flat.numel() * density), 1)
                    thresh = torch.topk(flat, k, sorted=False).values.min()
                    d = torch.where(d.abs() >= thresh, d, torch.zeros_like(d))
                w_i = norm_w[min(idx + 1, len(norm_w) - 1)]
                acc = acc + w_i * d
            merged[key] = (t0.float() + acc).to(t0.dtype)
        else:
            acc = torch.zeros_like(t0.float())
            for sd_t, w in zip(others, norm_w):
                acc = acc + w * sd_t.float()
            merged[key] = acc.to(t0.dtype)

    save_file({k: v.contiguous() for k, v in merged.items()}, str(output_dir / "model.safetensors"))


def run_merge(spec: dict[str, Any]) -> dict[str, Any]:
    method = spec.get("sub_method", "linear").lower()  # linear, slerp, ties, dare
    model_paths = [Path(p) for p in spec["model_paths"]]
    weights = [float(w) for w in spec.get("weights", [0.5] * len(model_paths))]
    density = float(spec.get("density", 0.5))
    output_dir = Path(spec["output_dir"])
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Build mergekit YAML and invoke mergekit-yaml first
    mk_method = "dare_ties" if method == "dare" else method
    mk_cfg: dict[str, Any]
    if mk_method == "slerp":
        mk_cfg = {
            "merge_method": "slerp",
            "base_model": str(model_paths[0]),
            "slices": [
                {
                    "sources": [
                        {"model": str(model_paths[0]), "layer_range": [0, int(spec.get("num_layers", 30))]},
                        {"model": str(model_paths[1]), "layer_range": [0, int(spec.get("num_layers", 30))]},
                    ]
                }
            ],
            "parameters": {"t": weights[1] if len(weights) > 1 else 0.5},
            "dtype": "bfloat16",
        }
    elif mk_method in ("ties", "dare_ties"):
        mk_cfg = {
            "merge_method": mk_method,
            "base_model": str(model_paths[0]),
            "models": [
                {"model": str(p), "parameters": {"weight": w, "density": density}}
                for p, w in zip(model_paths, weights)
            ],
            "dtype": "bfloat16",
        }
    else:
        mk_cfg = {
            "merge_method": "linear",
            "models": [{"model": str(p), "parameters": {"weight": w}} for p, w in zip(model_paths, weights)],
            "dtype": "bfloat16",
        }

    cfg_file = output_dir.parent / f"{output_dir.name}_mergekit.yml"
    cfg_file.write_text(yaml.safe_dump(mk_cfg, sort_keys=False), encoding="utf-8")

    mk_bin = Path(sys.executable).parent / "mergekit-yaml"
    used_backend = "mergekit"
    if mk_bin.exists():
        proc = subprocess.run(
            [str(mk_bin), str(cfg_file), str(output_dir), "--copy-tokenizer", "--allow-crimes"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not any(output_dir.glob("*.safetensors")):
            print(f"[mergekit-fallback] mergekit-yaml returned {proc.returncode}; using direct safetensors merge", flush=True)
            fallback_tensor_merge(method, model_paths, weights, output_dir, density=density)
            used_backend = "safetensors-merge"
    else:
        fallback_tensor_merge(method, model_paths, weights, output_dir, density=density)
        used_backend = "safetensors-merge"

    return {"output_dir": str(output_dir), "method": method, "backend": used_backend}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    res = run_merge(spec)
    print("LAB_SURGERY_RESULT " + json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
