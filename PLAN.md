# LAB Build Plan

**LAB** is an Apache-2.0/MIT local control plane (`http://localhost:3333` + `lab` CLI + MCP) that orchestrates best-in-class training, eval, merge, quantization, and cloud GPU engines without rewriting training loops.

## Architecture & Engine Isolation

- **Control Plane (`api/`, Python 3.12):** FastAPI, SQLModel + SQLite, Redis + RQ worker, WebSocket log/metric streams, Keychain + `.env` secrets, disk & budget guards.
- **Web UI (`web/`, Next.js + Tailwind + shadcn/ui):** Sidebar for *Models, Datasets, Recipes, Jobs, Evals, Arena, Exports, Settings*.
- **CLI & Agent (`api/lab/`):** Typer `lab` CLI + MCP server mirroring every UI action (paid/destructive calls require confirm tokens).
- **Infra (`docker-compose.yml`):** `redis` + `mlflow` (`<768 MB` cap to preserve M1 RAM). `make up` launches everything on `http://localhost:3333`.
- **Isolated Engine Venvs (`engines/<name>/.venv`, Python 3.12 lockfiles):**
  - *Local Mac:* `mlx` (`mlx-lm`, `mlx-tune`), `litgpt`, `eval` (`lm-evaluation-harness`, `lighteval`), `surgery` (`mergekit`, `llama.cpp`), `cloud` (`skypilot`).
  - *Cloud CUDA (SkyPilot task specs; arch maps synced locally):* `llama-factory` (default), `unsloth` (1-GPU LoRA/QLoRA/DPO/GRPO), `axolotl` (multi-GPU), `vllm`.
- **License Firewall:** Core is Apache-2.0 / MIT only. Optional AGPL tools (e.g., abliteration/Heretic) stay isolated and off by default (`plugins/agpl/`).

## Repo Layout

```text
Makefile                 # make up / down / status / sync / test
docker-compose.yml       # redis + mlflow (RAM-capped)
api/                     # FastAPI app, SQLModel schema, RQ workers, Typer CLI, MCP
web/                     # Next.js + Tailwind + shadcn/ui (:3333)
engines/                 # Lockfile-pinned isolated venv runners & SkyPilot task specs
plugins/                 # Optional plugin specs (AGPL off by default)
docs/                    # HARDWARE.md, RECIPES.md
```

## Phase Gates & Acceptance Tests

No phase begins until the prior acceptance test passes and is committed locally.

| Phase | Deliverable | Acceptance Gate |
|---|---|---|
| **0. Audit** | Hardware/tool audit, compute targets, secret inventory, `.gitignore` | `docs/HARDWARE.md` & `PLAN.md` readable in 2 min |
| **1. Skeleton** | Full DB schema, 8-route Next.js shell, FastAPI, Redis/RQ, MLflow, `lab` CLI | `make up` serves `:3333`; `lab status` reports all services green |
| **2. Registry** | Dynamic engine arch sync + HF Hub sync, memory/cost badges, starter shelf, pull UI | 200+ trainable models with fit/cost badges; 135M model pulls |
| **3. Datasets** | HF import + local upload (`jsonl/csv/txt/md/pdf`), format converters, PII/token/n-gram report | 1 HF dataset + 1 local folder imported with contamination report |
| **4. Recipes & Train** | Versioned YAML + form (Pretrain, CPT, SFT, Pref, GRPO, Distill), auto-engine, WS charts, MLflow | ~135M SFT E2E `<15 min` on M1; ~10M TinyStories pretrain generates text |
| **5. Cloud (SkyPilot)** | Pre-launch `$` + budget gate, monthly cap, 10m autostop, spot resume, artifact sync, CostLedger | 8B QLoRA dry-run cost; post-approval 15-min cheapest-GPU smoke + teardown |
| **6. Evals & Arena** | `quick`, `full`, `medical`, `behavior`, `speed` suites; auto post-job diff (>2pt alert); Elo Arena | Leaderboard compares base vs fine-tune with parent deltas |
| **7. Surgery & Export** | `mergekit` recipes, GGUF/MLX/AWQ quants + auto re-eval, LM Studio/Ollama/OpenAI/gated HF export | Train → quantize → load in LM Studio → chat |
| **8. Agent & Docs** | Full `lab` CLI parity, gated MCP server tools, 10-min `README.md`, worked `docs/RECIPES.md` | MCP drives full flow end to end; docs verified |

## Hard Safety Rules

1. Never launch paid compute, push to Hugging Face, or delete models/datasets without explicit user OK in chat.
2. Secrets live only in macOS Keychain / gitignored `.env`; lockfiles pin all dependencies.
