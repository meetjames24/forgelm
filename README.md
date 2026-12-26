<div align="center">

<img src="docs/assets/forgelm-hero.png" alt="ForgeLM — Open-Source AI Model Foundry" width="100%" />

<br />
<br />

<img src="docs/assets/logo.svg" alt="ForgeLM Logo" width="84" height="84" />

# ForgeLM

**The Open-Source AI Model Foundry — Synthesize Specialist Data, Fine-Tune, Pretrain, Audit, Benchmark, Compile & Distribute Open-Weight LLMs from Apple Silicon to Cloud GPUs.**

[![Release: v0.2.0](https://img.shields.io/badge/Release-v0.2.0-111827?style=flat-square)](https://github.com/meetjames24/forgelm/releases)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-10B981?style=flat-square)](LICENSE)
[![Compute: Apple MLX + SkyPilot](https://img.shields.io/badge/Compute-Apple_MLX_%7C_SkyPilot_Cloud_GPUs-38BDF8?style=flat-square)](#how-training--specialization-works)
[![Benchmarks: Leaderboard v2 + Auditor](https://img.shields.io/badge/Benchmarks-MMLU--Pro_%7C_GPQA_%7C_HumanEval_%7C_BFCL_%7C_Auditor-F59E0B?style=flat-square)](#persistent-model-scorecards--independent-auditor)
[![Distribute: LM Studio + Ollama + HF](https://img.shields.io/badge/Ship_To-LM_Studio_%7C_Ollama_%7C_Hugging_Face_%7C_vLLM-A855F7?style=flat-square)](#how-compilation--multi-channel-distribution-works)
[![Agent Ready: CLI + MCP](https://img.shields.io/badge/Agent_Ready-CLI_%2B_MCP_Server-EC4899?style=flat-square)](#cli--claude-code-mcp-integration)

[**10-Minute Quickstart**](#10-minute-quickstart) · [**How Training Works**](#how-training--specialization-works) · [**How Distribution Works**](#how-compilation--multi-channel-distribution-works) · [**Visual Product Tour**](#visual-product-tour) · [**Recipes Handbook**](docs/RECIPES.md)

</div>

---

## Why ForgeLM?

Training and shipping a genuinely differentiated open-weight model today hits **five walls**:

1. **No Off-the-Shelf Dataset Exists for Your Unique Edge.** Pulling generic public chat datasets teaches polite assistant clichés—not a specialized *Behavioral Analyst & Strategist*, *Pre-Mortem Red-Teamer*, *Clinical Differential Reasoner*, or proprietary domain workflow.
2. **Nine Incompatible Training & Compiler Environments.** `mlx-tune` (Apple Silicon), `Unsloth` (single GPU), `LLaMA-Factory` (multi-GPU), `LitGPT` (scratch pretraining), `mergekit` (weight merging), `lm-evaluation-harness`, and `llama.cpp` collide immediately if installed into one Python environment.
3. **Silent Split Leakage & Misleading Metrics.** Random row splits leak multi-turn threads or shared documents across `train` and `val`, while raw accuracy rewards majority-class guessing on skewed tasks.
4. **"Loss Went Down" Guesswork.** Most local trainers never prove whether LoRA actually beat zero-cost prompt optimization—or whether fine-tuning caused a `>2.0 pt` regression on general reasoning, code, or tool use.
5. **The Last-Mile Distribution Cliff.** Turning raw 16-bit `.safetensors` into quantized `GGUF` and `MLX` artifacts, verifying accuracy retention, loading live into **LM Studio** or **Ollama**, and publishing an auto-discoverable **Hugging Face** release still takes hours of brittle shell scripts.

**ForgeLM** is an **Apache-2.0 local-first control plane** (`http://localhost:3333` + `./forgelm` CLI + Claude Code MCP server) that orchestrates proven open-source engines in isolated environments while automating custom skill synthesis, data hygiene, held-out auditing, persistent scorecards, and 1-click multi-channel distribution.

---

## How Training & Specialization Works

<p align="center">
  <img src="docs/assets/diagrams/how-training-works.svg" alt="How ForgeLM Training & Specialization Works" width="100%" />
</p>

| Stage | What Happens Under the Hood |
|---|---|
| **1. Dataset & Custom Skill Studio** | **Teacher Skill Synthesizer** uses a live local **LM Studio (`:1234`)** model, local **Apple MLX** model, or optional cloud API to turn a structured Specialist Blueprint (or your own PDFs, books, and notes) into both **SFT (`ChatML`)** and contrastive **Preference DPO (`Chosen` vs. `Rejected Generic AI`)** pairs. Includes an **80/20 Anti-Forgetting Replay Blender**, **Keyword Slice Miner**, **Group-Disjoint Entity Split**, **Schema Doctor**, PII scrubber, and **8-gram Benchmark Leak Blocker**. |
| **2. Autopilot & Recipe Router** | Inspired by Google Research's *Model Specializer*, ForgeLM locks skew-safe metrics (`Macro-F1` when class imbalance `≥ 3:1`) and runs `$0` **Automated Prompt Optimization (APO)** on train-only few-shot exemplars first—establishing the baseline that weight updates must beat. Supports **7 recipe types**: `SFT (LoRA / QLoRA / Full)`, `DPO / ORPO / KTO / SimPO`, `GRPO (Python rewards)`, `Scratch Pretraining (10M–1B)`, `Continued Pretraining`, `Distillation`, and `SLERP / TIES / DARE Merging`. |
| **3. Isolated Execution Engines** | Automatically routes Apple Silicon runs to `mlx-tune` (`$0`), scratch runs to `LitGPT`, merges to `mergekit`, and `12B–70B+` runs to **SkyPilot** spot cloud GPUs (`Unsloth` / `LLaMA-Factory` on RunPod, Lambda, Vast.ai) with a hard monthly USD cap, mandatory confirm-token gate, spot checkpoint recovery, and 10-minute idle cluster auto-teardown. Streams live loss, learning rate, and grad-norm to **MLflow (`:5001`)**. |
| **4. Independent Auditor & Scorecards** | A decoupled **Independent Auditor Agent** verifies cryptographic SHA-256 execution receipts against `valid.jsonl`, hard-vetoes leaked or ungrounded runs, and retains the winning baseline if fine-tuning fails to improve held-out performance. Every evaluation saves permanently onto each checkpoint's **Readiness Matrix**. |

---

## How Compilation & Multi-Channel Distribution Works

<p align="center">
  <img src="docs/assets/diagrams/how-distribution-works.svg" alt="How ForgeLM Compilation & Multi-Channel Distribution Works" width="100%" />
</p>

```mermaid
flowchart LR
    CKPT["Certified Checkpoint\nmodel.safetensors (BF16)"] --> GATE{"1. Quality Gate\nScorecard + ≤2pt Drop\n+ License Check"}
    GATE --> GGUF["2a. llama.cpp Compiler\ngguf-Q4_K_M · Q5_K_M · Q8_0"]
    GATE --> MLX["2b. mlx-lm Compiler\nmlx-4bit · mlx-8bit"]
    GGUF --> RET["Auto Retention Audit\nSpeed (tok/s) + Accuracy %"]
    MLX --> RET
    RET --> BUNDLE["3. Certified Release Bundle\nREADME.md · SHA256SUMS.txt\nModelfile · docker-compose.vllm.yml"]
    BUNDLE --> LMS["LM Studio (:1234)\nZero-Copy Hardlink + lms load"]
    BUNDLE --> OLL["Ollama\nollama create & hf.co Pull"]
    BUNDLE --> HF["Hugging Face Hub\nAuto Discovery YAML Tags"]
    BUNDLE --> VLLM["OpenAI /v1 API\n& vLLM GPU Server"]
```

1. **Pre-Flight Quality Gate:** Verifies fused weights, tokenizer/chat-template integrity, saved benchmark scorecard (`≤ 2.0 pt` drop guard vs. base parent), and permissive license cleanliness.
2. **Multi-Format Build Matrix:** Compiles universal `GGUF` (`Q4_K_M`, `Q5_K_M`, `Q8_0`) and native Apple Silicon `MLX` (`4-bit`, `8-bit`) artifacts in batch—and automatically re-benchmarks every quantized build for `tokens/sec` and **Accuracy Retention `%`**.
3. **Checksummed Release Bundle (`exports/releases/<slug>/`):** Generates an auto-written `README.md` Model Card (lineage + saved benchmark table + format discovery frontmatter), `SHA256SUMS.txt`, `release_manifest.json`, Ollama `Modelfile`, and `docker-compose.vllm.yml`.
4. **One-Click Local & Global Deployment:**
   - **LM Studio (`:1234`):** Zero-copy APFS hardlink into `~/.lmstudio/models/model-lab/` + live `lms load` and inline chat verification.
   - **Ollama:** Local `ollama create` registration + global zero-setup cloud pull once published to Hugging Face:
     ```bash
     ollama run hf.co/<your-username>/<your-model>-GGUF
     ```
   - **Hugging Face Hub:** Two-step confirmation gate (`private=True` by default) with `library_name: gguf` / `mlx` / `transformers` discovery tags so LM Studio Discover and Ollama index your model automatically.
   - **Local OpenAI `/v1` & `vLLM`:** Query any checkpoint immediately via `POST http://localhost:3333/v1/chat/completions`.

---

## Visual Product Tour

### 1. Guided Model Specializer Autopilot & Independent Auditor
Select a local base model and dataset with a plain-English objective: ForgeLM audits group-disjoint split integrity, locks skew-safe evaluation metrics, runs Schema Doctor fixes, tests zero-cost Prompt Optimization before LoRA training, and certifies held-out gains with SHA-256 execution receipts.

![Guided Model Specializer Autopilot](docs/assets/screenshots/00-specializer-autopilot.png)

### 2. Dataset Studio — Synthesize Bespoke Specialist Skills with a Teacher LLM
Instead of hunting for generic datasets, define a **Specialist Blueprint** (such as an *Advanced Behavioral Analyst & Strategist* with subtext reads, psychological hooks, and verbatim scripts) or paste your own notes/PDFs. Connect any live **LM Studio (`:1234`)** or local **MLX** teacher to synthesize structured **SFT** examples or contrastive **DPO (`Chosen` vs. `Generic AI Rejected`)** pairs—then blend an **80/20 Anti-Forgetting Replay Mix**.

![Dataset Studio — Build Custom Skill](docs/assets/screenshots/02-datasets-hub.png)

![Validated Datasets & Anti-Forgetting Replay Blender](docs/assets/screenshots/02b-datasets-replay-blender.png)

### 3. Local Mac Models & 760+ Hugging Face Trainable Registry
Reuses checkpoints already on your Mac (`0 GB` re-download), flags hardware tensor mismatches (such as NVIDIA Blackwell `NVFP4` vs. Apple Silicon `MLX`), computes exact RAM/VRAM fit (`Local Mac · Free` vs. `Cloud L4 · $0.29/hr`), and streams byte-accurate resumable downloads with `MB/s`, `ETA`, and `Pause / Resume`.

![Local Models Ready on Mac](docs/assets/screenshots/01a-models-local-mac.png)

![Hugging Face Trainable Catalog & Hardware Fit](docs/assets/screenshots/01-models-catalog.png)

### 4. Visual Training Studio & Versioned YAML Recipes
Click a base model, dataset, and adaptation method (`LoRA SFT`, `Preference DPO`, `GRPO Reinforcement Learning`, `Weight Merge`, `Scratch Pretrain`, `Distillation`). ForgeLM auto-selects the optimal engine while giving power users progressive disclosure into hyperparameters, SkyPilot cloud targets, and raw versioned YAML.

![Training Studio & Recipe Configuration](docs/assets/screenshots/03-training-recipes.png)

### 5. Persistent Model Scorecards, Readiness Matrix & Blind Arena
Every benchmark evaluation merges permanently onto the checkpoint's scorecard (`Ready to Publish` vs. `Check Deltas`), tracking `MMLU-Pro`, `GPQA Diamond`, `MATH-500`, unit-tested `HumanEval` & `MBPP`, `BFCL Tool Calling`, `IFEval`, `MedQA`, `XSTest`, throughput (`tok/s`), published frontier baselines, and blind A/B **Human Chat Arena** Elo ratings.

![Persistent Model Scorecards & Readiness Matrix](docs/assets/screenshots/04-scorecards-benchmarks.png)

### 6. Multi-Format Distribution Pipeline (Daylight & High-Contrast Dark Studio)
Compile `GGUF` and `MLX` formats side-by-side, deploy straight into **LM Studio (`:1234`)** or **Ollama** (with 1-click toggle between crisp **Studio Light** and **Obsidian Dark** themes), and package checksummed Hugging Face releases.

![Distribution Pipeline — Multi-Format Build Matrix](docs/assets/screenshots/05-distribution-pipeline.png)

![Distribution Pipeline — High-Contrast Dark Mode Local Deployment](docs/assets/screenshots/05b-distribution-local-dark.png)

### 7. Zero-Key Local Apple Silicon Stack & Cloud Spend Guardrails
Run training, synthesis, benchmarking, GGUF compilation, and LM Studio deployment 100% locally with **zero API keys**—and store optional Hugging Face or RunPod/Lambda credentials encrypted in **macOS Keychain** behind hard monthly USD caps.

![Zero-Key Local Stack & Cloud Guardrails](docs/assets/screenshots/06-setup-architecture.png)

---

## Persistent Model Scorecards & Independent Auditor

ForgeLM aggregates every evaluation onto `ModelVersion` (`GET /api/evals/scorecards`):

- **Open LLM Leaderboard v2 (`leaderboard_v2`):** `MMLU-Pro`, `GPQA Diamond`, `MATH-500`, `IFEval` (programmatic constraint verification), `BBH`, and `TruthfulQA`.
- **Coding & Agentic Tool Use (`coding`):** `HumanEval` and `MBPP` (executed in isolated Python unit-test subprocesses), `BFCL Tool Calling` (function routing + typed JSON schema validation), and `JSON Schema` adherence.
- **Classic Core (`quick`):** `MMLU`, `GSM8K`, `ARC-Challenge`, and `HellaSwag`.
- **Medical & Scientific (`medical`):** `MedQA (USMLE)`, `MedMCQA`, `PubMedQA`, `Clinical Knowledge`, `Anatomy`, and `College Medicine`.
- **Behavior & Safety (`behavior`):** `Hazard Refusal`, `XSTest Benign Compliance` (detects false refusals on safe prompts), and `Clinical Escalation`.
- **Hardware Efficiency (`speed`):** `Tokens/sec`, `Time-to-First-Token (ms)`, `Peak Memory (MB)`, and **Quantization Accuracy Retention `%`**.

---

## 10-Minute Quickstart

### Prerequisites
- **macOS (Apple Silicon M1 / M2 / M3 / M4)** or **Linux (`x86_64` / `ARM64`)**
- **Python 3.12+**, **Node.js 20+**, and **Docker** (runs local memory-capped `Redis` queue + `MLflow` tracking server)

### 1. Clone & Install

```bash
git clone https://github.com/meetjames24/forgelm.git
cd forgelm
./scripts/install.sh
```

### 2. Start ForgeLM

```bash
./forgelm up       # starts Redis, MLflow (:5001), RQ Worker, FastAPI (:8333) & Studio UI (:3333)
./forgelm status   # verifies all 6/6 local services & hardware headroom
```

Open **http://localhost:3333**. Everything local works immediately at `$0` with **zero API keys**.

### 3. CLI Quickstart (1:1 Parity with the Web Studio)

```bash
# 1. Sync trainable architectures & pull a fast starter base model
./forgelm models sync
./forgelm models pull HuggingFaceTB/SmolLM2-135M --wait

# 2. Import or synthesize a clean ChatML dataset
./forgelm datasets import-hf yahma/alpaca-cleaned --max-rows 300 --format chatml

# 3. Create a LoRA fine-tuning recipe (auto-routes to mlx-tune on Apple Silicon) & launch
./forgelm recipes create \
  --name "SmolLM2-135M Domain LoRA" \
  --type sft --method lora \
  --model HuggingFaceTB/SmolLM2-135M \
  --dataset <DATASET_ID> \
  --steps 40 --lr 2e-4

./forgelm jobs launch <RECIPE_ID> --wait

# 4. Score benchmarks, compile 4-bit GGUF, and load live into LM Studio (:1234)
./forgelm evals run <MODEL_VERSION_ID> --suite leaderboard_v2 --limit 100 --wait
./forgelm export quantize <MODEL_VERSION_ID> --format gguf-Q4_K_M --wait
./forgelm export lmstudio <QUANT_VERSION_ID> --load --chat "Give a 3-bullet summary of how LoRA saves memory."
```

---

## CLI & Claude Code MCP Integration

Register ForgeLM's built-in **Model Context Protocol (MCP)** server so **Claude Code** (or any MCP agent) can inspect hardware fit, synthesize datasets, run training recipes, audit checkpoints, and compare scorecards autonomously:

```bash
claude mcp add forgelm -- "$(pwd)/api/.venv/bin/forgelm-mcp"
```

| MCP Tool | Description |
|---|---|
| `list_models` | Search synced trainable models with RAM/VRAM fit & SkyPilot `$/hr` estimates |
| `pull_model` | Download Hugging Face weights with disk headroom & gated-license checks |
| `create_recipe` | Generate versioned YAML recipes across all 7 training & merging methods |
| `estimate` | Calculate exact training memory + dry-run SkyPilot spot GPU hours & USD cost |
| `launch_job` | Start local training or stage paid cloud runs (`confirm_token` required before spend) |
| `job_status` | Poll live step progress, loss/LR/grad-norm curves, checkpoints & logs |
| `run_eval` | Execute `leaderboard_v2`, `coding`, `quick`, `full`, `medical`, `behavior`, or `speed` suites |
| `compare` | Diff any two `ModelVersion`s across saved benchmarks, speed, size & Arena Elo |

---

## Repository Layout

```text
forgelm/
├── api/                  # FastAPI control plane (:8333), SQLModel schema, CLI & MCP server
│   ├── lab/              # Registry, specializer, synthesizer, recipes, training, evals, surgery, cloud
│   └── tests/            # Full end-to-end pytest verification suite (26 tests)
├── web/                  # Next.js 14 + Tailwind Studio UI (:3333, Daylight & Dark themes)
├── engines/              # Isolated per-engine Python virtualenvs (zero dependency conflicts)
│   ├── mlx/              # Apple Silicon Metal training & quantization (mlx-tune + mlx-lm)
│   ├── litgpt/           # Scratch pretraining (10M–1B) & custom BPE tokenizers
│   ├── eval/             # lm-evaluation-harness + lighteval + unit-tested code & BFCL verifiers
│   ├── surgery/          # Weight merging (mergekit: SLERP, TIES, DARE, Linear)
│   └── cloud/            # SkyPilot spot cloud GPU provisioning (RunPod, Lambda, Vast.ai)
├── plugins/              # Pluggable GRPO Python rewards, behavior sets & optional isolated plugins
├── docs/                 # Hardware report, worked recipe handbook (RECIPES.md), diagrams & brand art
├── scripts/              # One-command installer (install.sh) & service supervisor (lab-ctl.sh)
├── docker-compose.yml    # Memory-capped Redis queue + MLflow tracking server (:5001)
└── forgelm               # Root CLI entrypoint
```

---

## Safety, Privacy & License Invariants

- **Zero Surprise Spend or Uploads:** Paid SkyPilot cloud GPU launches and Hugging Face Hub uploads (`private=True` by default) require explicit two-step confirmation tokens and enforce your hard monthly USD budget cap.
- **Keychain-First Secrets:** Credentials live encrypted in **macOS Keychain** (`./forgelm secrets set HF_TOKEN`) or a gitignored `.env`—never in source control or SQLite rows.
- **100% Permissive Apache-2.0 Core:** ForgeLM and every default orchestrated dependency are strictly **Apache-2.0 / MIT / BSD**.

Licensed under the [**Apache License 2.0**](LICENSE).
