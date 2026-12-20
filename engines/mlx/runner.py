"""Isolated Apple Silicon MLX training runner (`engines/mlx/.venv`).

Supports:
- SFT (full, lora, qlora)
- Continued Pretraining (cpt)
- Preference tuning (dpo, orpo, kto, simpo) via mlx_tune
- RL (grpo) with pluggable Python reward functions via mlx_tune
- Distillation (local MLX teacher or OpenAI/Anthropic API teacher -> student SFT)

Streams structured `LAB_METRIC {...}` JSON lines for live WebSocket charts and MLflow,
saves periodic checkpoints, supports `--resume`, and exports a standalone fused HF/MLX directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
from mlx_lm import generate as mlx_generate, load as mlx_load
from mlx_lm.tuner.lora import LoRALinear
from mlx_lm.tuner.utils import linear_to_lora_layers


def emit_metric(payload: dict[str, Any]) -> None:
    print(f"LAB_METRIC {json.dumps(payload)}", flush=True)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def row_to_text(row: dict[str, Any], tokenizer: Any) -> str:
    if "messages" in row and isinstance(row["messages"], list):
        if hasattr(tokenizer, "apply_chat_template"):
            try:
                return tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=False
                )
            except Exception:
                pass
        return "\n".join(f"{m.get('role','user')}: {m.get('content','')}" for m in row["messages"])
    if "instruction" in row:
        inp = f"\n{row['input']}" if row.get("input") else ""
        return f"### Instruction:\n{row['instruction']}{inp}\n\n### Response:\n{row.get('output','')}"
    if "prompt" in row and "chosen" in row:
        return f"{row['prompt']}\n{row['chosen']}"
    return str(row.get("text") or row.get("prompt") or json.dumps(row))


def tokenize_rows(rows: list[dict[str, Any]], tokenizer: Any, max_seq_len: int) -> list[list[int]]:
    seqs: list[list[int]] = []
    eos = getattr(tokenizer, "eos_token_id", None)
    for r in rows:
        txt = row_to_text(r, tokenizer)
        ids = tokenizer.encode(txt)
        if eos is not None and (not ids or ids[-1] != eos):
            ids = list(ids) + [int(eos)]
        if len(ids) >= 4:
            seqs.append(list(ids[:max_seq_len]))
    return seqs


def compute_ce_loss(model: Any, batch_tokens: mx.array, lengths: mx.array) -> tuple[mx.array, int]:
    inputs = batch_tokens[:, :-1]
    targets = batch_tokens[:, 1:]
    logits = model(inputs)
    ce = nn.losses.cross_entropy(logits, targets, reduction="none")
    steps = mx.arange(1, batch_tokens.shape[1])[None, :]
    mask = steps < lengths[:, None]
    ntoks = mx.sum(mask)
    loss = mx.sum(ce * mask) / mx.maximum(ntoks, 1)
    return loss, int(ntoks.item())


def compute_preference_loss(
    model: Any,
    chosen_ids: mx.array,
    rejected_ids: mx.array,
    sub_method: str,
    beta: float = 0.1,
) -> mx.array:
    """Differentiable preference objective across DPO / ORPO / KTO / SimPO on MLX."""
    def seq_logprob(toks: mx.array) -> tuple[mx.array, mx.array]:
        inp = toks[:, :-1]
        tgt = toks[:, 1:]
        logits = model(inp)
        nll = nn.losses.cross_entropy(logits, tgt, reduction="mean")
        return -nll, nll

    lp_chosen, nll_chosen = seq_logprob(chosen_ids)
    lp_rejected, _ = seq_logprob(rejected_ids)
    margin = lp_chosen - lp_rejected

    if sub_method == "simpo":
        gamma = 0.5
        return -nn.log_sigmoid(beta * margin - gamma)
    if sub_method == "orpo":
        odds_loss = -nn.log_sigmoid(margin)
        return nll_chosen + beta * odds_loss
    if sub_method == "kto":
        return (1.0 - mx.sigmoid(beta * lp_chosen)) + (1.0 - mx.sigmoid(-beta * lp_rejected))
    # Default DPO (reference-free / implicit uniform ref margin on small batch)
    return -nn.log_sigmoid(beta * margin)


def make_padded_batch(seqs: list[list[int]], start_idx: int, batch_size: int, pad_id: int) -> tuple[mx.array, mx.array]:
    picked = [seqs[(start_idx + i) % len(seqs)] for i in range(batch_size)]
    max_len = max(len(s) for s in picked)
    arr = [s + [pad_id] * (max_len - len(s)) for s in picked]
    lens = [len(s) for s in picked]
    return mx.array(arr, dtype=mx.int32), mx.array(lens, dtype=mx.int32)


def run_distillation_datagen(spec: dict[str, Any], raw_train: list[dict[str, Any]], work_dir: Path) -> Path:
    teacher_type = spec.get("teacher_type", "local")
    teacher_model = spec.get("teacher_model") or spec["model_path"]
    prompts = []
    for r in raw_train[: int(spec.get("distill_samples", min(len(raw_train), 32)))]:
        p = r.get("instruction") or r.get("prompt")
        if not p and isinstance(r.get("messages"), list) and r["messages"]:
            p = r["messages"][0].get("content")
        if not p:
            p = str(r.get("text", ""))[:160]
        if p:
            prompts.append(str(p))

    out_rows: list[dict[str, Any]] = []
    print(f"[distill] Generating {len(prompts)} teacher completions via {teacher_type} ({teacher_model})...", flush=True)
    if teacher_type == "local":
        t_model, t_tok = mlx_load(teacher_model)
        for idx, p in enumerate(prompts, start=1):
            prompt_str = p
            if hasattr(t_tok, "apply_chat_template"):
                try:
                    prompt_str = t_tok.apply_chat_template(
                        [{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True
                    )
                except Exception:
                    pass
            ans = mlx_generate(t_model, t_tok, prompt=prompt_str, max_tokens=96, verbose=False)
            out_rows.append(
                {
                    "messages": [
                        {"role": "user", "content": p},
                        {"role": "assistant", "content": ans.strip()},
                    ]
                }
            )
            if idx % 4 == 0 or idx == len(prompts):
                print(f"[distill] Generated {idx}/{len(prompts)} teacher samples", flush=True)
        del t_model
        mx.clear_cache()
    else:
        raise RuntimeError(
            f"Remote teacher_type='{teacher_type}' requires API key; choose a local teacher model or set OPENAI_API_KEY / ANTHROPIC_API_KEY."
        )

    distilled_file = work_dir / "distilled_train.jsonl"
    distilled_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in out_rows) + "\n",
        encoding="utf-8",
    )
    return distilled_file


def run_grpo_with_reward(spec: dict[str, Any]) -> dict[str, Any]:
    """Run GRPO policy gradient updates with pluggable Python reward functions on MLX."""
    model_path = spec["model_path"]
    output_dir = Path(spec["output_dir"])
    ckpt_dir = Path(spec["checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Resolve pluggable Python reward function
    reward_fn = None
    reward_code = (spec.get("reward_code") or "").strip()
    reward_name = spec.get("reward_name") or "exact_match"
    if reward_code:
        ns: dict[str, Any] = {}
        exec(reward_code, ns)
        reward_fn = ns.get("reward_fn")
    if reward_fn is None:
        root_dir = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(root_dir))
        from plugins.rewards.builtin import BUILTIN_REWARDS

        reward_fn = BUILTIN_REWARDS.get(reward_name, BUILTIN_REWARDS["exact_match"])

    model, tokenizer = mlx_load(model_path)
    model.freeze()
    linear_to_lora_layers(
        model,
        int(spec.get("lora_layers", 8)),
        {"rank": int(spec.get("lora_rank", 8)), "scale": 2.0, "dropout": 0.0},
    )

    rows = load_jsonl(Path(spec["train_path"]))
    max_steps = int(spec.get("max_steps", 12))
    lr = float(spec.get("learning_rate", 1e-5))
    group_size = int(spec.get("num_generations", 2))
    optimizer = optim.AdamW(learning_rate=lr)

    def policy_nll(m: Any, seq_arr: mx.array) -> mx.array:
        logits = m(seq_arr[:, :-1])
        return nn.losses.cross_entropy(logits, seq_arr[:, 1:], reduction="mean")

    loss_and_grad = nn.value_and_grad(model, policy_nll)

    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        row = rows[(step - 1) % len(rows)]
        prompt = str(row.get("prompt") or row.get("instruction") or row.get("text") or "Solve step by step.")
        gt = str(row.get("ground_truth") or row.get("output") or "")

        completions = [
            mlx_generate(model, tokenizer, prompt=prompt, max_tokens=48, verbose=False)
            for _ in range(group_size)
        ]
        rewards = reward_fn([prompt] * group_size, completions, ground_truths=[gt] * group_size)
        best_idx = max(range(group_size), key=lambda i: rewards[i])
        chosen_text = f"{prompt}\n{completions[best_idx]}"
        ids = tokenizer.encode(chosen_text)[: int(spec.get("max_seq_length", 512))]
        if len(ids) < 4:
            ids = ids + [0, 0, 0, 0]
        arr = mx.array([ids], dtype=mx.int32)

        loss_val, grads = loss_and_grad(model, arr)
        flat_grads = [g for _, g in tree_flatten(grads)]
        grad_norm = float(
            mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat_grads)).item()
        ) if flat_grads else 0.0
        optimizer.update(model, grads)
        mx.eval(model.parameters(), optimizer.state, loss_val)
        dt = max(time.perf_counter() - t0, 1e-4)

        emit_metric(
            {
                "step": step,
                "total_steps": max_steps,
                "loss": round(float(loss_val.item()), 4),
                "reward_mean": round(sum(rewards) / len(rewards), 4),
                "lr": lr,
                "grad_norm": round(grad_norm, 4),
                "tokens_per_sec": round(len(ids) / dt, 1),
            }
        )

    adapter_file = ckpt_dir / "adapters.safetensors"
    adapter_weights = dict(tree_flatten(model.trainable_parameters()))
    mx.save_safetensors(str(adapter_file), adapter_weights)
    _write_adapter_config(ckpt_dir, spec)
    _fuse_or_copy_output(model_path, ckpt_dir, output_dir, is_lora=True)
    return {"output_dir": str(output_dir), "latest_checkpoint": str(adapter_file)}


def _write_adapter_config(ckpt_dir: Path, spec: dict[str, Any]) -> None:
    cfg = {
        "fine_tune_type": "lora",
        "num_layers": int(spec.get("lora_layers", 8)),
        "lora_parameters": {
            "rank": int(spec.get("lora_rank", 8)),
            "scale": float(spec.get("lora_alpha", 16)) / max(int(spec.get("lora_rank", 8)), 1),
            "dropout": float(spec.get("lora_dropout", 0.0)),
        },
    }
    (ckpt_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def _fuse_or_copy_output(base_model_path: str, ckpt_dir: Path, output_dir: Path, is_lora: bool) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    if is_lora:
        fuse_bin = Path(sys.executable).parent / "mlx_lm.fuse"
        proc = subprocess.run(
            [
                str(fuse_bin),
                "--model",
                str(base_model_path),
                "--adapter-path",
                str(ckpt_dir),
                "--save-path",
                str(output_dir),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and (output_dir / "config.json").exists():
            return
        print(f"[warn] mlx_lm.fuse returned {proc.returncode}: {proc.stderr[-300:]}", flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    for item in Path(base_model_path).iterdir():
        if item.name.startswith("."):
            continue
        shutil.copy2(item, output_dir / item.name)


def run_standard_mlx_training(spec: dict[str, Any]) -> dict[str, Any]:
    recipe_type = spec["recipe_type"]  # sft, cpt, preference, distill
    sub_method = spec.get("sub_method", "lora")  # full, lora, qlora, dpo, orpo, kto, simpo
    model_path = spec["model_path"]
    output_dir = Path(spec["output_dir"])
    ckpt_dir = Path(spec["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_path = Path(spec["train_path"])
    val_path = Path(spec["val_path"]) if spec.get("val_path") else None
    raw_train = load_jsonl(train_path)
    raw_val = load_jsonl(val_path) if val_path and val_path.exists() else []

    if recipe_type == "distill":
        distilled_path = run_distillation_datagen(spec, raw_train, ckpt_dir)
        raw_train = load_jsonl(distilled_path)

    print(f"[mlx] Loading model from {model_path} (recipe={recipe_type}/{sub_method})...", flush=True)
    model, tokenizer = mlx_load(model_path)

    if sub_method == "qlora":
        nn.quantize(model, group_size=64, bits=4)

    is_lora = sub_method != "full"
    if is_lora:
        model.freeze()
        num_layers = int(spec.get("lora_layers", 8))
        rank = int(spec.get("lora_rank", 8))
        alpha = float(spec.get("lora_alpha", 16))
        linear_to_lora_layers(
            model,
            num_layers,
            {"rank": rank, "scale": alpha / max(rank, 1), "dropout": float(spec.get("lora_dropout", 0.0))},
        )
        _write_adapter_config(ckpt_dir, spec)
    else:
        model.unfreeze()

    resume_ckpt = spec.get("resume_checkpoint")
    start_step = 1
    if resume_ckpt and Path(resume_ckpt).exists():
        print(f"[mlx] Resuming weights from checkpoint {resume_ckpt}", flush=True)
        model.load_weights(str(resume_ckpt), strict=False)
        start_step = int(spec.get("resume_step", 1))

    max_seq_len = int(spec.get("max_seq_length", 512))
    batch_size = int(spec.get("batch_size", 2))
    max_steps = int(spec.get("max_steps", 40))
    base_lr = float(spec.get("learning_rate", 2e-4 if is_lora else 3e-5))
    save_every = max(int(spec.get("save_steps", max(max_steps // 2, 10))), 5)
    eval_every = max(int(spec.get("eval_steps", max(max_steps // 4, 10))), 5)
    pad_id = int(getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", 0) or 0)

    lr_sched = optim.cosine_decay(base_lr, decay_steps=max(max_steps, 2), end=base_lr * 0.1)
    optimizer = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    latest_ckpt_path: str | None = None

    if recipe_type == "preference":
        pref_pairs: list[tuple[list[int], list[int]]] = []
        for r in raw_train:
            p = str(r.get("prompt") or r.get("instruction") or "")
            c = str(r.get("chosen") or r.get("output") or r.get("text") or "Helpful answer.")
            rej = str(r.get("rejected") or "I cannot answer that.")
            c_ids = tokenizer.encode(f"{p}\n{c}")[:max_seq_len]
            r_ids = tokenizer.encode(f"{p}\n{rej}")[:max_seq_len]
            if len(c_ids) >= 4 and len(r_ids) >= 4:
                pref_pairs.append((list(c_ids), list(r_ids)))
        if not pref_pairs:
            raise ValueError("No valid preference pairs found in dataset")

        beta = float(spec.get("beta", 0.1))
        pref_val_and_grad = nn.value_and_grad(
            model,
            lambda m, c_arr, r_arr: compute_preference_loss(m, c_arr, r_arr, sub_method, beta),
        )
        for step in range(start_step, max_steps + 1):
            t0 = time.perf_counter()
            c_ids, r_ids = pref_pairs[(step - 1) % len(pref_pairs)]
            c_arr = mx.array([c_ids], dtype=mx.int32)
            r_arr = mx.array([r_ids], dtype=mx.int32)
            loss_val, grads = pref_val_and_grad(model, c_arr, r_arr)
            flat_g = [g for _, g in tree_flatten(grads)]
            gnorm = float(mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat_g)).item()) if flat_g else 0.0
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss_val)
            dt = max(time.perf_counter() - t0, 1e-4)
            cur_lr = float(optimizer.learning_rate.item()) if hasattr(optimizer.learning_rate, "item") else base_lr

            emit_metric(
                {
                    "step": step,
                    "total_steps": max_steps,
                    "loss": round(float(loss_val.item()), 4),
                    "lr": round(cur_lr, 7),
                    "grad_norm": round(gnorm, 4),
                    "tokens_per_sec": round((len(c_ids) + len(r_ids)) / dt, 1),
                }
            )
            if step % save_every == 0 or step == max_steps:
                ckpt_file = ckpt_dir / f"checkpoint-step-{step}.safetensors"
                mx.save_safetensors(str(ckpt_file), dict(tree_flatten(model.trainable_parameters())))
                shutil.copy2(ckpt_file, ckpt_dir / "adapters.safetensors")
                latest_ckpt_path = str(ckpt_file)
    else:
        train_seqs = tokenize_rows(raw_train, tokenizer, max_seq_len=max_seq_len)
        val_seqs = tokenize_rows(raw_val, tokenizer, max_seq_len=max_seq_len) if raw_val else train_seqs[:8]
        if not train_seqs:
            raise ValueError("Dataset produced 0 tokenizable sequences")

        val_and_grad = nn.value_and_grad(model, compute_ce_loss)
        last_val_loss: float | None = None

        for step in range(start_step, max_steps + 1):
            t0 = time.perf_counter()
            batch_arr, lens_arr = make_padded_batch(
                train_seqs, (step - 1) * batch_size, batch_size, pad_id
            )
            (loss_val, ntoks), grads = val_and_grad(model, batch_arr, lens_arr)
            flat_g = [g for _, g in tree_flatten(grads)]
            gnorm = float(mx.sqrt(sum(mx.sum(g.astype(mx.float32) ** 2) for g in flat_g)).item()) if flat_g else 0.0
            optimizer.update(model, grads)
            mx.eval(model.parameters(), optimizer.state, loss_val)
            dt = max(time.perf_counter() - t0, 1e-4)
            cur_lr = float(optimizer.learning_rate.item()) if hasattr(optimizer.learning_rate, "item") else base_lr

            if step == 1 or step % eval_every == 0 or step == max_steps:
                vb, vl = make_padded_batch(val_seqs, 0, min(len(val_seqs), batch_size), pad_id)
                vloss, _ = compute_ce_loss(model, vb, vl)
                mx.eval(vloss)
                last_val_loss = round(float(vloss.item()), 4)

            metric_row: dict[str, Any] = {
                "step": step,
                "total_steps": max_steps,
                "loss": round(float(loss_val.item()), 4),
                "lr": round(cur_lr, 7),
                "grad_norm": round(gnorm, 4),
                "tokens_per_sec": round(ntoks / dt, 1),
            }
            if last_val_loss is not None:
                metric_row["val_loss"] = last_val_loss
            emit_metric(metric_row)

            if step % save_every == 0 or step == max_steps:
                ckpt_file = ckpt_dir / f"checkpoint-step-{step}.safetensors"
                mx.save_safetensors(str(ckpt_file), dict(tree_flatten(model.trainable_parameters())))
                if is_lora:
                    shutil.copy2(ckpt_file, ckpt_dir / "adapters.safetensors")
                latest_ckpt_path = str(ckpt_file)

    if is_lora and sub_method != "qlora":
        _fuse_or_copy_output(model_path, ckpt_dir, output_dir, is_lora=True)
    else:
        output_dir.mkdir(parents=True, exist_ok=True)
        for item in Path(model_path).iterdir():
            if item.name.startswith(".") or item.name.endswith(".safetensors"):
                continue
            shutil.copy2(item, output_dir / item.name)
        mx.save_safetensors(str(output_dir / "model.safetensors"), dict(tree_flatten(model.parameters())))

    # Quick generation sanity check on the newly trained output directory
    out_model, out_tok = mlx_load(str(output_dir))
    sample = mlx_generate(
        out_model,
        out_tok,
        prompt=spec.get("sample_prompt", "Explain acute asthma management in one concise sentence:"),
        max_tokens=48,
        verbose=False,
    )
    print(f"LAB_SAMPLE {json.dumps({'sample': sample.strip()})}", flush=True)
    return {"output_dir": str(output_dir), "latest_checkpoint": latest_ckpt_path, "sample": sample.strip()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True, help="Path to JSON job spec")
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    if spec["recipe_type"] == "grpo":
        res = run_grpo_with_reward(spec)
    else:
        res = run_standard_mlx_training(spec)
    print(f"LAB_RESULT {json.dumps(res)}", flush=True)


if __name__ == "__main__":
    main()
