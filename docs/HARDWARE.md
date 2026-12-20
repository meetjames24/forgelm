# Hardware & Environment Audit (Phase 0)

Audited on `2026-12-19` with zero package installs.

## 1. Host Specs

| Component | Detected | Operational Impact |
|---|---|---|
| **Machine / OS** | iMac (Retina 4.5K) · macOS `27.3` (`26C62`, `arm64`) | Native Apple Silicon Metal 4 acceleration |
| **Chip / CPU** | **Apple M1** · 8 cores (4P + 4E) | Good local tokenization, data prep, GGUF quantize |
| **GPU** | **Apple M1 8-core GPU** (integrated) | Supports MLX (`mlx-lm`, `mlx-tune`) & PyTorch MPS |
| **Unified RAM** | **16 GB** (~12 GB Metal wired limit) | **~9.5 GB safe training budget** alongside OS + Docker |
| **Free Disk** | **113 GiB free** / 926 GiB (88% full) | Tight: enforce **20 GiB floor**; link caches instead of copying |

Existing local caches detected: `~/.lmstudio/models` (**24 GB**, reusable in place) and `~/.cache/huggingface` (**448 KB**).

## 2. Toolchain Audit & Pre-Phase-1 Fixes

- **Ready now:** Python `3.12.6` (`/opt/homebrew/bin/python3.12`), Node `v20.2.0` (`arm64`), npm `9.6.6`, Docker `29.5.0` + Compose `5.1.3` (daemon running), LM Studio CLI (`lms`), Ollama CLI, Homebrew `7.0.21`, macOS Keychain (`security`).
- **Python version pin:** Default `python3` is `3.14.7`, which lacks wheels for several ML packages. Every LAB venv will pin **Python 3.12.6**.
- **Docker RAM cap:** Docker Desktop currently sees 12.5 GB. Compose will cap `redis` + `mlflow` to `<768 MB` combined so containers never starve Metal training.
- **Workspace path spaces:** Directory paths containing spaces must always be quoted in Makefiles, shell scripts, virtualenv wrappers, and volume mounts.
- **Action required once in Terminal:** `/usr/bin/git`, `/usr/bin/make`, and `/usr/bin/clang` are currently blocked by the Xcode license prompt. Run:
  ```bash
  sudo xcodebuild -license accept
  ```

## 3. Compute Targets

| Target ID | Enabled | Role & Realistic Capacity on This M1 (16 GB) |
|---|---|---|
| `local-mlx` | **Yes** | **Scratch / Full FT:** ≤ 350M–500M (`LitGPT` / MLX) · **16-bit LoRA:** ≤ 3B · **4-bit QLoRA / DPO:** ≤ 7B–8B (`seq≤2048`, `batch=1`) · **4-bit Inference/Eval:** ≤ 8B–14B |
| `local-cpu` | **Yes** | **Eval / inference / tooling only:** tokenizer stats, n-gram contamination checks, `llama.cpp` GGUF conversion, lightweight evals. Never runs training. |
| `cloud-skypilot` | **Yes** (gated) | **CUDA jobs (RunPod / Lambda / Vast):** >3B 16-bit LoRA, >8B QLoRA, `Unsloth` LoRA/DPO/GRPO, multi-GPU `LLaMA-Factory`/`Axolotl`, `vLLM`, AWQ, full benchmark suites. Hard monthly budget cap + 10-min autostop + explicit confirm. |

## 4. Keys Needed (`.env` + macOS Keychain, Never Committed)

None of these were found configured locally (`~/.cache/huggingface/token` and `~/.sky` absent):

1. **`HF_TOKEN`** *(Required for Phase 2–3)* — Hugging Face Read token for Hub sync rate limits and gated model pulls.
2. **`RUNPOD_API_KEY` and/or `LAMBDA_API_KEY`** *(Optional until Phase 5; `VAST_API_KEY` also supported)* — Cloud GPU provisioning via SkyPilot.
3. **`WANDB_API_KEY`** *(Optional)* — Remote tracking mirror (local MLflow runs by default with no key).
4. **`OPENAI_API_KEY` / `ANTHROPIC_API_KEY`** *(Optional, Phase 4)* — Only if running API-teacher distillation instead of a local teacher.

Secrets resolve from **macOS Keychain first** (`security find-generic-password -s "model-lab:<KEY>" -w`), falling back to gitignored `.env`.
