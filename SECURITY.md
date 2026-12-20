# Security Policy

## Credential & Secret Handling

ForgeLM is designed so credentials never touch source control:

- **macOS Keychain First:** Secrets (`HF_TOKEN`, `RUNPOD_API_KEY`, `LAMBDA_API_KEY`, `VAST_API_KEY`, `WANDB_API_KEY`) are stored in the OS Keychain via `./forgelm secrets set <KEY>` (`api/lab/secrets.py`), with a gitignored `.env` fallback for Linux/headless hosts.
- **Hard Spend & Upload Gates:** Cloud GPU launches (`SkyPilot`) and Hugging Face Hub uploads require single-use cryptographic `confirm_token` approval and enforce the monthly USD budget cap configured in `Setup & Connections`.
- **Sandboxed Subprocesses:** Unit-tested code benchmarks (`HumanEval`, `MBPP`) run in isolated Python `-I` child processes with strict timeouts.

## Reporting a Vulnerability

Please report security issues privately via GitHub Security Advisories on this repository rather than opening a public issue with exploit details.
