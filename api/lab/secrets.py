"""macOS Keychain + gitignored .env secret resolver (Keychain takes precedence)."""

from __future__ import annotations

import getpass
import os
import platform
import subprocess
from typing import Optional

from dotenv import dotenv_values

from lab.config import ROOT_DIR

KNOWN_SECRETS = (
    "HF_TOKEN",
    "RUNPOD_API_KEY",
    "LAMBDA_API_KEY",
    "VAST_API_KEY",
    "WANDB_API_KEY",
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
)

KEYCHAIN_PREFIX = "model-lab:"


def _keychain_service(key: str) -> str:
    return f"{KEYCHAIN_PREFIX}{key}"


def get_keychain_secret(key: str) -> Optional[str]:
    if platform.system() != "Darwin":
        return None
    try:
        proc = subprocess.run(
            [
                "/usr/bin/security",
                "find-generic-password",
                "-s",
                _keychain_service(key),
                "-w",
            ],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if proc.returncode == 0:
            val = proc.stdout.strip()
            return val or None
    except Exception:
        return None
    return None


def set_keychain_secret(key: str, value: str) -> bool:
    if platform.system() != "Darwin":
        return False
    user = getpass.getuser()
    proc = subprocess.run(
        [
            "/usr/bin/security",
            "add-generic-password",
            "-U",
            "-a",
            user,
            "-s",
            _keychain_service(key),
            "-w",
            value,
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return proc.returncode == 0


def delete_keychain_secret(key: str) -> bool:
    if platform.system() != "Darwin":
        return False
    proc = subprocess.run(
        [
            "/usr/bin/security",
            "delete-generic-password",
            "-s",
            _keychain_service(key),
        ],
        capture_output=True,
        text=True,
        timeout=5,
        check=False,
    )
    return proc.returncode == 0


def get_secret(key: str) -> Optional[str]:
    kc = get_keychain_secret(key)
    if kc:
        return kc
    env_val = os.getenv(key, "").strip()
    if env_val:
        return env_val
    env_file = ROOT_DIR / ".env"
    if env_file.exists():
        vals = dotenv_values(env_file)
        v = (vals.get(key) or "").strip()
        if v:
            return v
    if key == "HF_TOKEN":
        hf_cache_token = os.path.expanduser("~/.cache/huggingface/token")
        if os.path.exists(hf_cache_token):
            try:
                with open(hf_cache_token, "r", encoding="utf-8") as fh:
                    val = fh.read().strip()
                    if val:
                        return val
            except OSError:
                pass
    return None


def secret_inventory() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    env_file = ROOT_DIR / ".env"
    dotenv_map = dotenv_values(env_file) if env_file.exists() else {}
    for key in KNOWN_SECRETS:
        in_kc = bool(get_keychain_secret(key))
        in_env = bool(os.getenv(key, "").strip() or (dotenv_map.get(key) or "").strip())
        val = get_secret(key)
        masked = f"{val[:4]}...{val[-3:]}" if val and len(val) > 8 else ("***" if val else None)
        rows.append(
            {
                "key": key,
                "configured": bool(val),
                "source": "keychain" if in_kc else ("dotenv" if in_env else ("hf_cache" if val else "none")),
                "masked": masked,
            }
        )
    return rows
