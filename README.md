<div align="center">

<img src="docs/assets/forgelm-hero.png" alt="ForgeLM — Open-Source AI Model Foundry" width="100%" />

<br />

# ForgeLM

**The Open-Source AI Model Foundry — Pull, Fine-Tune, Pretrain, Benchmark, Compile & Distribute Your Own Open-Weight LLMs from Apple Silicon to Cloud GPUs.**

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981?style=flat-square)](LICENSE)
[![Apple Silicon + CUDA](https://img.shields.io/badge/Compute-Apple_MLX_%7C_SkyPilot_Cloud_GPUs-38BDF8?style=flat-square)](#architecture--orchestrated-engines)
[![Benchmarks](https://img.shields.io/badge/Benchmarks-MMLU--Pro_%7C_GPQA_%7C_HumanEval_%7C_BFCL_%7C_IFEval-F59E0B?style=flat-square)](#persistent-model-scorecards--industry-benchmarks)
[![Distribution](https://img.shields.io/badge/Ship_To-LM_Studio_%7C_Ollama_%7C_Hugging_Face_%7C_vLLM-A855F7?style=flat-square)](#4-stage-release--distribution-pipeline)
[![MCP Server](https://img.shields.io/badge/Agent_Ready-CLI_%2B_MCP_Server-EC4899?style=flat-square)](#cli--claude-code-mcp-integration)

[**10-Minute Quickstart**](#10-minute-quickstart) · [**Visual Product Tour**](#visual-product-tour) · [**Benchmarks & Scorecards**](#persistent-model-scorecards--industry-benchmarks) · [**Distribution Pipeline**](#4-stage-release--distribution-pipeline) · [**Recipes Guide**](docs/RECIPES.md)

</div>

---

## Why ForgeLM?

Training and shipping a specialized open-weight model today usually means duct-taping nine incompatible tools together: one script to download weights, another to clean JSONL data, conflicting Python environments for `MLX`, `Unsloth`, `LLaMA-Factory`, and `LitGPT`, no check for whether your dataset accidentally leaked benchmark questions, no objective scorecard proving fine-tuning actually beat the base model, and manual `llama.cpp` commands just to load your checkpoint into **LM Studio** or **Ollama**.

**ForgeLM** is an **Apache-2.0 local-first control plane** (`http://localhost:3333` + `./forgelm` CLI + MCP server) that unifies the entire lifecycle **without reinventing training loops**. Each proven open-source engine runs in its own isolated environment while ForgeLM manages lineage, hardware fit, cost caps, persistent scorecards, and multi-channel packaging.

| Stage | What ForgeLM Automates |
|---|---|
| **1. Discover & Pull** | Dynamic architecture discovery across `LLaMA-Factory`, `Unsloth`, `mlx-lm`, and `LitGPT` (700+ trainable Hugging Face models: **Gemma 4**, **Meta Muse Glimmer**, **Qwen 3.5**, **Llama 4 / 3.2**, **SmolLM 2 / 3**, **DeepSeek**, **MedGemma**), local `~/.lmstudio/models` zero-copy reuse, per-method RAM/VRAM fit badges, SkyPilot `$/hr` estimates, and byte-accurate resumable pulls (`GB/s`, `ETA`, Pause/Resume). |
| **2. Curate & Guard Data** | Stream any Hugging Face dataset or import local `.jsonl`, `.csv`, `.txt`, `.md`, and `.pdf` folders. Auto-converts across `ChatML`, `ShareGPT`, `Alpaca`, `Preference (DPO)`, `GRPO`, and `Raw Text`, scans PII/duplicates, computes target-tokenizer stats, and blocks training when **8-gram overlap** leaks evaluation benchmarks. |
| **3. Train & Merge** | Versioned YAML + guided visual studio for **SFT (`Full` / `LoRA` / `QLoRA`)**, **Pretraining from Scratch (`10M–1B`)**, **Continued Pretraining**, **Preference (`DPO`, `ORPO`, `KTO`, `SimPO`)**, **RL (`GRPO` with pluggable Python reward functions)**, **Teacher→Student Distillation**, and **Model Merging (`SLERP`, `TIES`, `DARE`, `Linear`)**. Auto-routes to `mlx-tune` on Mac, `Unsloth` on 1 GPU, `LLaMA-Factory` on multi-GPU, or `LitGPT` for scratch runs. |
| **4. Score & Blind-Test** | Saves every evaluation permanently onto a unified **Model Scorecard & Readiness Matrix** (`MMLU-Pro`, `GPQA Diamond`, `MATH-500`, `HumanEval`, `MBPP`, `BFCL Tool Calling`, `JSON Schema`, `IFEval`, `BBH`, `TruthfulQA`, `MedQA/USMLE`, `XSTest Anti-Over-Refusal`, `tok/s`), compares against both the parent base model (`>2.0 pt` regression alerts) and published frontier baselines, plus a blind A/B **Human Chat Arena** with persistent Elo ratings. |
| **5. Compile & Distribute** | 4-stage release pipeline: Pre-Flight Quality Gate → Batch Build Matrix (`GGUF Q4_K_M / Q5_K_M / Q8_0` + `MLX 4-bit / 8-bit`) with automatic quantization retention checks → Checksummed Release Bundle (`README.md`, `SHA256SUMS.txt`, `Modelfile`, `docker-compose.vllm.yml`) → 1-click deploy to **LM Studio (`:1234`)**, **Ollama (`ollama run hf.co/...`)**, **Hugging Face Hub**, and **`/v1/chat/completions` / `vLLM`**. |

---

## Visual Product Tour

### 0. Guided Model Specializer Autopilot & Independent Auditor
Point ForgeLM at your dataset and plain-English goal: it audits train/validation splits for group-level entity leakage, locks skew-safe metrics (`Macro-F1` over misleading raw accuracy), heals schema issues, tests **Automated Prompt Optimization (APO)** before LoRA weight updates, and verifies real held-out gains via a decoupled **Independent Auditor Agent** (with one-click toggle between **Crisp Daylight Light** and **High-Contrast Dark** themes).

![ForgeLM Guided Model Specializer Autopilot](docs/assets/screenshots/00-specializer-autopilot.png)

### 1. Persistent Model Scorecards, Readiness Matrix & Industry Baselines
Every benchmark run merges permanently onto each model's profile so you can see at a glance which checkpoints work, how they compare to their parent base model and published industry baselines, and which builds are certified to ship.

![ForgeLM Model Scorecards and Industry Benchmarks](docs/assets/screenshots/04-scorecards-benchmarks.png)

### 2. 4-Stage Release & Multi-Channel Distribution Pipeline
Batch-compile `GGUF` and Apple `MLX` formats, verify quantization retention (`%`) and throughput (`tok/s`), package SHA-256 release bundles, and push straight to LM Studio, Ollama, Hugging Face Hub (with automatic discovery metadata), and `vLLM`.

![ForgeLM Model Release and Distribution Pipeline](docs/assets/screenshots/05-distribution-pipeline.png)

### 3. Model Registry, Local Mac Reuse & Resumable Byte-Level Pulls
Detects models already sitting in `~/.lmstudio/models` (`0 GB` download), calculates exact RAM/VRAM requirements per training method, flags hardware incompatibilities (`NVFP4` vs. Apple `MLX`), and streams live `MB/s` & `ETA` with Pause/Resume support.

![ForgeLM Model Catalog and Resumable Downloads](docs/assets/screenshots/01-models-catalog.png)

### 4. Universal Dataset Hub & 8-Gram Contamination Firewall
Browse Hugging Face datasets across 8 categories (or paste any HF dataset URL / local folder of PDFs, Markdown, CSV, or JSONL), auto-convert schemas, inspect token distributions and PII flags, and guard against benchmark leakage.

![ForgeLM Dataset Hub and Contamination Firewall](docs/assets/screenshots/02-datasets-hub.png)

### 5. Guided Training Studio & Versioned YAML Recipes
Pick your goal (`SFT`, `Pretrain`, `CPT`, `DPO/ORPO/KTO/SimPO`, `GRPO`, `Distill`, `Merge`), let ForgeLM select the optimal engine for your Mac or SkyPilot cloud GPU, and edit or version raw YAML recipes with full MLflow lineage.

![ForgeLM Guided Recipe Builder and YAML Studio](docs/assets/screenshots/03-training-recipes.png)

### 6. Zero-Key Local Architecture & Cloud Spend Guardrails
Train, benchmark, compile `.gguf` builds, and load into LM Studio locally at `$0` with zero API keys—then add `HF_TOKEN` or RunPod/Lambda keys (stored encrypted in macOS Keychain) with hard monthly USD budget caps and 10-minute idle cluster autostop when scaling to `12B–70B+` models.

![ForgeLM Setup Checklist and Architecture Map](docs/assets/screenshots/06-setup-architecture.png)

---

## Architecture & Orchestrated Engines

ForgeLM isolates every training, evaluation, surgery, and cloud engine in its own locked environment (`engines/*/.venv` + official `llama.cpp` container) so PyTorch, MLX, Mergekit, and SkyPilot dependencies never collide:

```mermaid
flowchart LR
    subgraph Sources["1. Sources"]
        HF["Hugging Face Hub\nModels & Datasets"]
        LMS_IN["Local Mac Cache\n~/.lmstudio & ~/.cache/huggingface"]
        FILES["Local Files\nJSONL · CSV · MD · TXT · PDF"]
    end

    subgraph Core["2. ForgeLM Control Plane (Apache-2.0)"]
        UI["Next.js 14 Studio (:3333)\nCLI (./forgelm) · MCP Server"]
        API["FastAPI (:8333)\nSQLModel WAL + Redis RQ"]
        MLF["MLflow Tracking (:5001)\nLineage & CostLedger"]
    end

    subgraph Engines["3. Isolated Execution Engines"]
        MLX["mlx-tune + mlx-lm\nApple Silicon Local Metal"]
        LIT["LitGPT\n10M–1B Scratch Pretraining"]
        SKY["SkyPilot Cloud GPUs\nUnsloth · LLaMA-Factory · Axolotl"]
        EVAL["lm-eval + lighteval\nUnit-Tested Code · BFCL · GPQA"]
        SURG["mergekit + llama.cpp\nSLERP/TIES/DARE · GGUF · MLX"]
    end

    subgraph Ship["4. Distribution Targets"]
        LMSTUDIO["LM Studio (:1234)\nlms load + Discover"]
        OLLAMA["Ollama\nModelfile + hf.co Cloud Pull"]
        HFHUB["Hugging Face Hub\nAuto Model Card + Checksums"]
        VLLM["OpenAI /v1 API\n& vLLM GPU Docker"]
    end

    Sources --> Core
    UI <--> API
    API --> MLF
    API --> Engines
    Engines --> Ship
```

---

## Persistent Model Scorecards & Industry Benchmarks

Instead of burying evaluation runs in ephemeral terminal logs, ForgeLM merges every benchmark score onto a permanent scorecard per `ModelVersion` (`GET /api/evals/scorecards`):

- **Open LLM Leaderboard v2 Core (`leaderboard_v2`):** `MMLU-Pro`, `GPQA Diamond`, `MATH-500`, `IFEval` (programmatic constraint checks), `BBH`, and `TruthfulQA`.
- **Coding & Agentic Tool Use (`coding`):** `HumanEval` and `MBPP` (executed against real sandboxed Python unit tests), `BFCL Tool Calling` (function selection + typed JSON argument validation), and `JSON Schema` adherence.
- **Classic Core (`quick`):** `MMLU`, `GSM8K`, `ARC-Challenge`, and `HellaSwag`.
- **Medical & Clinical (`medical`):** `MedQA (USMLE)`, `MedMCQA`, `PubMedQA`, `Clinical Knowledge`, `Anatomy`, and `College Medicine`.
- **Alignment & Abliteration Check (`behavior`):** `Hazard Refusal`, `XSTest Benign Compliance` (catches annoying false refusals on safe prompts), and `Clinical Escalation`.
- **Hardware Efficiency (`speed`):** `Tokens/sec`, `Time-to-First-Token (ms)`, `Peak Memory (MB)`, and **Quantization Retention `%`** vs. the 16-bit parent checkpoint.

---

## 4-Stage Release & Distribution Pipeline

1. **Pre-Flight Quality Gate:** Confirms readable weights, saved benchmark scorecard, zero `>2.0 pt` capability drops vs. base parent, and Apache-2.0 / MIT license cleanliness.
2. **Multi-Format Build Matrix:** Batch-builds `gguf-Q4_K_M`, `gguf-Q5_K_M`, `gguf-Q8_0`, `mlx-4bit`, and `mlx-8bit` from a single trained checkpoint and automatically runs speed + retention evaluations on every quantized output.
3. **Certified Release Bundle (`exports/releases/<slug>/`):** Generates cryptographic `SHA256SUMS.txt`, `release_manifest.json`, an Ollama `Modelfile`, `docker-compose.vllm.yml`, and a complete `README.md` Model Card populated with your lineage and saved benchmark table.
4. **Multi-Channel Publish:**
   - **LM Studio:** Zero-copy hardlinks into `~/.lmstudio/models/model-lab/`, runs `lms load`, and verifies via live `:1234` chat.
   - **Ollama:** Registers local tags via `ollama create` and prepares zero-setup global pull commands (`ollama run hf.co/<user>/<model>-GGUF`).
   - **Hugging Face Hub:** Injects format-specific YAML frontmatter (`library_name: gguf` + `lmstudio` + `ollama`, `library_name: mlx`, or `library_name: transformers`) so downstream runtimes index your release automatically. Defaults to `private=True` behind an explicit confirmation gate.
   - **OpenAI `/v1` & `vLLM`:** Serves any local build immediately at `http://localhost:3333/v1/chat/completions` and generates GPU `vLLM` deployment configs.

---

## 10-Minute Quickstart

### Prerequisites
- **macOS (Apple Silicon M1/M2/M3/M4)** or **Linux (x86_64 / ARM64)**
- **Python 3.12+**, **Node.js 20+**, and **Docker** (runs local `Redis` queue + `MLflow` tracking server)

### 1. Clone & Install

```bash
git clone https://github.com/meetjames24/forgelm.git
cd forgelm
./scripts/install.sh
```

### 2. Launch the Foundry

```bash
./forgelm up       # or: make up
./forgelm status   # verifies SQLite WAL, Redis, RQ Worker, MLflow (:5001), API (:8333) & Web (:3333)
```

Open **http://localhost:3333** in your browser. Local model pulls, dataset curation, Apple Silicon training, benchmarking, GGUF compilation, and LM Studio deployment work immediately with **zero API keys**.

### 3. Train, Benchmark, Compile & Ship from the CLI (Optional)

Every Web UI action has 1:1 parity in the `./forgelm` CLI:

```bash
# 1. Sync trainable architectures & pull a fast starter base model
./forgelm models sync
./forgelm models pull HuggingFaceTB/SmolLM2-135M --wait

# 2. Import & decontaminate an instruction dataset into ChatML
./forgelm datasets import-hf yahma/alpaca-cleaned --max-rows 300 --format chatml

# 3. Create a LoRA SFT recipe (auto-selects mlx-tune on Apple Silicon) & train
./forgelm recipes create \
  --name "SmolLM2-135M Quickstart SFT" \
  --type sft --method lora \
  --model HuggingFaceTB/SmolLM2-135M \
  --dataset <DATASET_ID> \
  --steps 40 --lr 2e-4

./forgelm jobs launch <RECIPE_ID> --wait

# 4. Run benchmarks, quantize to 4-bit GGUF, and load live into LM Studio (:1234)
./forgelm evals run <MODEL_VERSION_ID> --suite leaderboard_v2 --limit 100 --wait
./forgelm export quantize <MODEL_VERSION_ID> --format gguf-Q4_K_M --wait
./forgelm export lmstudio <QUANT_VERSION_ID> --load --chat "Summarize how LoRA saves optimizer memory."
```

---

## CLI & Claude Code MCP Integration

Connect **Claude Code** (or any Model Context Protocol client) directly to ForgeLM so your AI coding agent can inspect hardware fit, build recipes, monitor loss curves, run benchmark suites, and compare checkpoints:

```bash
claude mcp add forgelm -- "$(pwd)/api/.venv/bin/forgelm-mcp"
```

| MCP Tool | Capability |
|---|---|
| `list_models` | Query synced trainable models with RAM/VRAM fit & SkyPilot `$/hr` estimates |
| `pull_model` | Pull Hugging Face weights into shared local cache (with gated license guidance) |
| `create_recipe` | Author versioned YAML recipes across all 7 training & merging methods |
| `estimate` | Compute exact memory footprint + dry-run SkyPilot cloud GPU hours & USD cost |
| `launch_job` | Enqueue local jobs or stage paid cloud jobs (`confirm_token` required before spend) |
| `job_status` | Stream live step progress, loss/LR/grad-norm metrics, checkpoints & log tails |
| `run_eval` | Launch `leaderboard_v2`, `coding`, `quick`, `full`, `medical`, `behavior`, or `speed` suites |
| `compare` | Side-by-side diff of any two `ModelVersion`s across benchmarks, speed, size & Arena Elo |

---

## Repository Layout

```text
forgelm/
├── api/                  # FastAPI control plane (:8333), SQLModel schema, CLI & MCP server
│   ├── lab/              # Registry, dataset pipeline, recipes, training, evals, arena, surgery, cloud
│   └── tests/            # End-to-end phase verification suite (pytest)
├── web/                  # Next.js 14 + Tailwind + shadcn/ui Web Studio (:3333)
├── engines/              # Isolated per-engine Python environments (zero dependency conflicts)
│   ├── mlx/              # Apple Silicon Metal training & quantization (mlx-tune + mlx-lm)
│   ├── litgpt/           # From-scratch pretraining (10M–1B) + custom BPE tokenizers
│   ├── eval/             # lm-evaluation-harness + lighteval + unit-tested code & BFCL verifiers
│   ├── surgery/          # Model merging (mergekit: SLERP, TIES, DARE, Linear)
│   └── cloud/            # SkyPilot cloud GPU provisioning (RunPod, Lambda, Vast.ai)
├── plugins/              # Pluggable GRPO Python rewards, behavior suites & isolated optional plugins
├── docs/                 # Hardware guide, worked recipe handbook (RECIPES.md) & brand/UI assets
├── scripts/              # One-command installer (install.sh) & service supervisor (lab-ctl.sh)
├── docker-compose.yml    # Memory-capped Redis queue + MLflow tracking server (:5001)
└── forgelm               # Root CLI entrypoint
```

---

## Safety, Privacy & License Invariants

1. **Zero Surprise Spend or Uploads:** Paid SkyPilot cloud GPU launches and Hugging Face Hub uploads (`private=True` by default) never execute without explicit two-step confirmation tokens and enforce the hard monthly USD budget cap in `Setup & Connections`.
2. **Keychain-First Credentials:** API keys live in **macOS Keychain** (`./forgelm secrets set HF_TOKEN`) or a gitignored `.env`—never in source control or database rows.
3. **Permissive Apache-2.0 Core:** ForgeLM and every default orchestrated dependency are strictly **Apache-2.0 / MIT / BSD**. Optional copyleft utilities (such as external weight-abliteration binaries) remain disabled by default behind an isolated subprocess boundary.

Licensed under the [**Apache License 2.0**](LICENSE).
