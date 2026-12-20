# Contributing to ForgeLM

Thanks for helping make open-weight model training, benchmarking, and distribution accessible to everyone!

## Core Principles

1. **Orchestrate Proven Engines — Don't Reinvent Training Loops:** ForgeLM is a local-first control plane. New training methods or architectures should wire cleanly into isolated engine adapters under `engines/<engine>/` (`mlx-tune`, `LitGPT`, `Unsloth`, `LLaMA-Factory`, `mergekit`, `llama.cpp`, `lm-evaluation-harness`, `SkyPilot`).
2. **Apache-2.0 / MIT License Firewall:** Every package in `api/` and default `engines/*/` must remain on permissive **Apache-2.0, MIT, or BSD** licenses. Any copyleft/AGPL tool (such as weight-abliteration plugins) must remain off by default behind an isolated external subprocess boundary (`plugins/agpl/`).
3. **Explicit User Consent for Spend & Publishing:** Any feature that provisions paid cloud GPUs or uploads weights to external registries must go through a two-step preview + `confirm_token` gate.

## Local Development

```bash
# Install control plane, engines, and web UI
./scripts/install.sh

# Boot Redis, MLflow (:5001), FastAPI (:8333), RQ Worker, and Next.js (:3333)
./forgelm up

# Run backend test suite & frontend TypeScript check
./forgelm status
(cd api && .venv/bin/pytest -q)
(cd web && npx tsc --noEmit)
```
