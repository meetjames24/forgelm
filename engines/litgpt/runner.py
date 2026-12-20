"""Isolated LitGPT scratch pretraining runner (`engines/litgpt/.venv`, 10M-1B params).

- Trains a genuine `litgpt.model.GPT` architecture from scratch on Apple Silicon MPS (or CUDA/CPU).
- Supports optional custom BPE tokenizer trained directly on the dataset via `tokenizers`
  (or reuses a pulled HF tokenizer).
- Streams `LAB_METRIC {...}` lines (`loss`, `val_loss`, `lr`, `grad_norm`, `tokens_per_sec`),
  saves periodic checkpoints (`checkpoint-step-N.pt`), supports `--resume`, exports a standard
  Hugging Face `LlamaForCausalLM` directory (`config.json`, `model.safetensors`, `tokenizer.json`)
  for downstream Evals/Arena/GGUF/MLX, and generates sample text upon completion.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any

from litgpt.config import Config as LitConfig
from litgpt.model import GPT
from safetensors.torch import save_file
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

SIZE_PRESETS: dict[str, dict[str, int]] = {
    "10M": {"n_layer": 6, "n_head": 5, "n_embd": 320, "intermediate_size": 896, "vocab_size": 8192, "block_size": 256},
    "30M": {"n_layer": 8, "n_head": 8, "n_embd": 512, "intermediate_size": 1408, "vocab_size": 8192, "block_size": 512},
    "125M": {"n_layer": 12, "n_head": 12, "n_embd": 768, "intermediate_size": 2048, "vocab_size": 16384, "block_size": 512},
    "350M": {"n_layer": 24, "n_head": 16, "n_embd": 1024, "intermediate_size": 2816, "vocab_size": 32000, "block_size": 1024},
    "1B": {"n_layer": 22, "n_head": 32, "n_embd": 2048, "intermediate_size": 5632, "vocab_size": 32000, "block_size": 2048},
}


def emit_metric(payload: dict[str, Any]) -> None:
    print(f"LAB_METRIC {json.dumps(payload)}", flush=True)


def load_texts(path: Path) -> list[str]:
    texts: list[str] = []
    if not path.exists():
        return texts
    for ln in path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        obj = json.loads(ln)
        t = obj.get("text") or obj.get("output") or obj.get("prompt") or ""
        if not t and isinstance(obj.get("messages"), list):
            t = "\n".join(m.get("content", "") for m in obj["messages"])
        if t:
            texts.append(str(t))
    return texts


def build_or_load_tokenizer(spec: dict[str, Any], texts: list[str], output_dir: Path, target_vocab: int) -> PreTrainedTokenizerFast:
    output_dir.mkdir(parents=True, exist_ok=True)
    if spec.get("custom_tokenizer", True) or not spec.get("tokenizer_path"):
        print(f"[litgpt] Training custom ByteLevel BPE tokenizer (vocab_size={target_vocab})...", flush=True)
        tok = Tokenizer(models.BPE(unk_token="<unk>"))
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=2,
            special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        )
        tok.train_from_iterator(texts, trainer=trainer)
        fast_tok = PreTrainedTokenizerFast(
            tokenizer_object=tok,
            bos_token="<bos>",
            eos_token="<eos>",
            unk_token="<unk>",
            pad_token="<pad>",
        )
        fast_tok.save_pretrained(str(output_dir))
        return fast_tok

    hf_tok = AutoTokenizer.from_pretrained(spec["tokenizer_path"])
    if hf_tok.pad_token is None:
        hf_tok.pad_token = hf_tok.eos_token
    hf_tok.save_pretrained(str(output_dir))
    return hf_tok


def pack_token_stream(texts: list[str], tok: PreTrainedTokenizerFast, block_size: int) -> torch.Tensor:
    eos_id = int(tok.eos_token_id or 2)
    stream: list[int] = []
    for t in texts:
        ids = tok.encode(t, add_special_tokens=False)
        stream.extend(ids)
        stream.append(eos_id)
    chunk = block_size + 1
    n_blocks = max(len(stream) // chunk, 1)
    if len(stream) < chunk:
        stream = (stream * ((chunk // max(len(stream), 1)) + 2))[:chunk]
        n_blocks = 1
    trimmed = stream[: n_blocks * chunk]
    return torch.tensor(trimmed, dtype=torch.long).view(n_blocks, chunk)


@torch.no_grad()
def generate_litgpt_text(
    model: GPT,
    tok: PreTrainedTokenizerFast,
    prompt: str,
    device: torch.device,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
) -> str:
    model.eval()
    ids = tok.encode(prompt, add_special_tokens=False)
    if not ids:
        ids = [int(tok.bos_token_id or 1)]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    eos_id = tok.eos_token_id
    block_size = model.config.block_size

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -block_size:]
        logits = model(idx_cond)[:, -1, :] / max(temperature, 1e-4)
        probs = F.softmax(logits, dim=-1)
        top_probs, top_ix = torch.topk(probs, k=min(20, probs.shape[-1]), dim=-1)
        sampled = torch.multinomial(top_probs, num_samples=1)
        next_id = top_ix.gather(-1, sampled)
        idx = torch.cat([idx, next_id], dim=1)
        if eos_id is not None and int(next_id.item()) == int(eos_id):
            break
    return tok.decode(idx[0].tolist(), skip_special_tokens=True)


def export_litgpt_to_hf_llama(lit_model: GPT, lit_cfg: LitConfig, output_dir: Path) -> None:
    """Convert trained LitGPT Llama-style weights into standard HF LlamaForCausalLM safetensors."""
    hf_cfg = LlamaConfig(
        vocab_size=lit_cfg.padded_vocab_size,
        hidden_size=lit_cfg.n_embd,
        intermediate_size=lit_cfg.intermediate_size,
        num_hidden_layers=lit_cfg.n_layer,
        num_attention_heads=lit_cfg.n_head,
        num_key_value_heads=lit_cfg.n_query_groups,
        max_position_embeddings=lit_cfg.block_size,
        rms_norm_eps=lit_cfg.norm_eps,
        tie_word_embeddings=False,
    )
    hf_model = LlamaForCausalLM(hf_cfg)
    lit_sd = {k: v.detach().cpu() for k, v in lit_model.state_dict().items()}
    hf_sd = hf_model.state_dict()

    hf_sd["model.embed_tokens.weight"].copy_(lit_sd["transformer.wte.weight"])
    hf_sd["model.norm.weight"].copy_(lit_sd["transformer.ln_f.weight"])
    hf_sd["lm_head.weight"].copy_(lit_sd["lm_head.weight"])

    head_dim = lit_cfg.head_size
    n_head = lit_cfg.n_head
    n_kv = lit_cfg.n_query_groups
    q_per_kv = n_head // n_kv

    for i in range(lit_cfg.n_layer):
        p_lit = f"transformer.h.{i}"
        p_hf = f"model.layers.{i}"
        hf_sd[f"{p_hf}.input_layernorm.weight"].copy_(lit_sd[f"{p_lit}.norm_1.weight"])
        hf_sd[f"{p_hf}.post_attention_layernorm.weight"].copy_(lit_sd[f"{p_lit}.norm_2.weight"])

        # LitGPT packs QKV per query-group: [n_kv, (q_per_kv + 2) * head_dim, n_embd]
        qkv = lit_sd[f"{p_lit}.attn.qkv.weight"].view(n_kv, q_per_kv + 2, head_dim, lit_cfg.n_embd)
        q_w = qkv[:, :q_per_kv, :, :].reshape(n_head * head_dim, lit_cfg.n_embd)
        k_w = qkv[:, q_per_kv : q_per_kv + 1, :, :].reshape(n_kv * head_dim, lit_cfg.n_embd)
        v_w = qkv[:, q_per_kv + 1 :, :, :].reshape(n_kv * head_dim, lit_cfg.n_embd)

        # LitGPT rotary uses interleaved pairs vs HF Llama half-split; permute rows cleanly
        def permute_rotary(w: torch.Tensor, heads: int) -> torch.Tensor:
            return (
                w.view(heads, head_dim // 2, 2, lit_cfg.n_embd)
                .transpose(1, 2)
                .reshape(heads * head_dim, lit_cfg.n_embd)
            )

        hf_sd[f"{p_hf}.self_attn.q_proj.weight"].copy_(permute_rotary(q_w, n_head))
        hf_sd[f"{p_hf}.self_attn.k_proj.weight"].copy_(permute_rotary(k_w, n_kv))
        hf_sd[f"{p_hf}.self_attn.v_proj.weight"].copy_(v_w)
        hf_sd[f"{p_hf}.self_attn.o_proj.weight"].copy_(lit_sd[f"{p_lit}.attn.proj.weight"])

        hf_sd[f"{p_hf}.mlp.gate_proj.weight"].copy_(lit_sd[f"{p_lit}.mlp.fc_1.weight"])
        hf_sd[f"{p_hf}.mlp.up_proj.weight"].copy_(lit_sd[f"{p_lit}.mlp.fc_2.weight"])
        hf_sd[f"{p_hf}.mlp.down_proj.weight"].copy_(lit_sd[f"{p_lit}.mlp.proj.weight"])

    hf_cfg.save_pretrained(str(output_dir))
    save_file({k: v.contiguous() for k, v in hf_sd.items()}, str(output_dir / "model.safetensors"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", required=True)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))

    preset_name = spec.get("size_preset", "10M")
    preset = dict(SIZE_PRESETS.get(preset_name, SIZE_PRESETS["10M"]))
    output_dir = Path(spec["output_dir"])
    ckpt_dir = Path(spec["checkpoint_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_texts = load_texts(Path(spec["train_path"]))
    val_texts = load_texts(Path(spec["val_path"])) if spec.get("val_path") else train_texts[:32]
    if not train_texts:
        raise ValueError("Pretrain dataset has 0 text rows")

    tok = build_or_load_tokenizer(spec, train_texts, output_dir, target_vocab=int(spec.get("vocab_size", preset["vocab_size"])))
    actual_vocab = len(tok)
    block_size = int(spec.get("max_seq_length", preset["block_size"]))

    lit_cfg = LitConfig(
        name=f"lab-litgpt-{preset_name.lower()}",
        block_size=block_size,
        vocab_size=actual_vocab,
        padding_multiple=64,
        n_layer=int(spec.get("n_layer", preset["n_layer"])),
        n_head=int(spec.get("n_head", preset["n_head"])),
        n_embd=int(spec.get("n_embd", preset["n_embd"])),
        intermediate_size=int(spec.get("intermediate_size", preset["intermediate_size"])),
        rotary_percentage=1.0,
        parallel_residual=False,
        bias=False,
        norm_class_name="RMSNorm",
        mlp_class_name="LLaMAMLP",
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = GPT(lit_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[litgpt] Initialized scratch GPT ({preset_name}): {n_params:,} params ({n_params/1e6:.2f}M) on device={device}",
        flush=True,
    )

    train_blocks = pack_token_stream(train_texts, tok, block_size)
    val_blocks = pack_token_stream(val_texts, tok, block_size)

    batch_size = int(spec.get("batch_size", 8))
    max_steps = int(spec.get("max_steps", 200))
    base_lr = float(spec.get("learning_rate", 6e-4))
    save_every = max(int(spec.get("save_steps", max(max_steps // 2, 25))), 10)
    eval_every = max(int(spec.get("eval_steps", max(max_steps // 5, 20))), 10)

    optimizer = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)

    start_step = 1
    resume_ckpt = spec.get("resume_checkpoint")
    if resume_ckpt and Path(resume_ckpt).exists():
        state = torch.load(resume_ckpt, map_location=device)
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state.get("step", 0)) + 1
        print(f"[litgpt] Resumed from {resume_ckpt} at step {start_step}", flush=True)

    latest_ckpt: str | None = None
    last_val_loss: float | None = None

    for step in range(start_step, max_steps + 1):
        t0 = time.perf_counter()
        model.train()
        # Cosine LR with 10% warmup
        warmup = max(int(max_steps * 0.1), 1)
        if step <= warmup:
            cur_lr = base_lr * (step / warmup)
        else:
            prog = (step - warmup) / max(max_steps - warmup, 1)
            cur_lr = base_lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        ix = torch.randint(0, train_blocks.size(0), (min(batch_size, train_blocks.size(0)),))
        batch = train_blocks[ix].to(device)
        inp, tgt = batch[:, :-1], batch[:, 1:]

        optimizer.zero_grad(set_to_none=True)
        logits = model(inp)
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1))
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        optimizer.step()
        if device.type == "mps":
            torch.mps.synchronize()
        dt = max(time.perf_counter() - t0, 1e-4)

        if step == 1 or step % eval_every == 0 or step == max_steps:
            model.eval()
            with torch.no_grad():
                vix = torch.arange(0, min(batch_size, val_blocks.size(0)))
                vb = val_blocks[vix].to(device)
                vlogits = model(vb[:, :-1])
                vloss = F.cross_entropy(vlogits.reshape(-1, vlogits.size(-1)), vb[:, 1:].reshape(-1))
                last_val_loss = round(float(vloss.item()), 4)

        if step == 1 or step % 5 == 0 or step == max_steps:
            m_row: dict[str, Any] = {
                "step": step,
                "total_steps": max_steps,
                "loss": round(float(loss.item()), 4),
                "lr": round(cur_lr, 7),
                "grad_norm": round(gnorm, 4),
                "tokens_per_sec": round(int(inp.numel()) / dt, 1),
            }
            if last_val_loss is not None:
                m_row["val_loss"] = last_val_loss
            emit_metric(m_row)

        if step % save_every == 0 or step == max_steps:
            ckpt_file = ckpt_dir / f"checkpoint-step-{step}.pt"
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step}, ckpt_file)
            latest_ckpt = str(ckpt_file)

    sample_prompt = spec.get("sample_prompt", "Once upon a time")
    sample_text = generate_litgpt_text(model, tok, sample_prompt, device=device, max_new_tokens=64)
    print(f"LAB_SAMPLE {json.dumps({'prompt': sample_prompt, 'sample': sample_text})}", flush=True)

    # Export standard HF LlamaForCausalLM weights for seamless MLX / lm-eval / GGUF compatibility
    export_litgpt_to_hf_llama(model, lit_cfg, output_dir)
    (output_dir / "litgpt_meta.json").write_text(
        json.dumps({"params_exact": n_params, "params_b": round(n_params / 1e9, 5), "sample": sample_text}, indent=2),
        encoding="utf-8",
    )

    print(
        f"LAB_RESULT {json.dumps({'output_dir': str(output_dir), 'latest_checkpoint': latest_ckpt, 'params_exact': n_params, 'sample': sample_text})}",
        flush=True,
    )


if __name__ == "__main__":
    main()
