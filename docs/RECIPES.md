# LAB Worked Recipes Guide

Every LAB recipe is a versioned `lab/v1` YAML document generated from the UI form, CLI (`./lab recipes create`), or MCP (`create_recipe`), and editable directly in raw YAML.

Automatic engine routing rules (overridable via `engine.override`):
- **Scratch pretraining (`pretrain`)** → `litgpt`
- **Apple Silicon local (`local-mlx`)** → `mlx-tune`
- **Single cloud GPU (`cloud-skypilot`, 1 GPU)** → `unsloth`
- **Multi-GPU cloud (`cloud-skypilot`, 2+ GPUs)** → `llama-factory` (or `axolotl` override)
- **Weight merging (`merge`)** → `mergekit`

---

## 1. Pretrain from Scratch (`pretrain` · `LitGPT` 10M–1B)

Trains a ~10M parameter Llama-style `LitGPT` model from scratch on `roneneldan/TinyStories` with a custom ByteLevel BPE tokenizer trained directly on the corpus, then exports standard `LlamaForCausalLM` safetensors.

```yaml
apiVersion: lab/v1
version: 1
name: TinyStories-10M Scratch
recipe_type: pretrain
sub_method: full
model_id: null
dataset_id: ds_tinystories
compute_target: local-mlx
engine:
  auto: litgpt
  override: null
  effective: litgpt
training:
  size_preset: 10M          # 10M | 30M | 125M | 350M | 1B
  custom_tokenizer: true
  vocab_size: 4096
  max_steps: 200
  batch_size: 8
  learning_rate: 0.0008
  max_seq_length: 128
  save_steps: 100
  eval_steps: 40
```

CLI workflow:
```bash
./lab datasets import-hf roneneldan/TinyStories --max-rows 1000 --format raw_text
./lab recipes create --name "TinyStories-10M Scratch" --type pretrain --dataset <DS_ID> --size-preset 10M --custom-tokenizer --steps 200 --lr 8e-4
./lab jobs launch <RECIPE_ID> --wait
./lab generate <OUTPUT_MV_ID> "Once upon a time, there was a little"
```

---

## 2. Continued Pretraining (`cpt` · Domain Corpus Adaptation)

Adapts a pretrained base model (`HuggingFaceTB/SmolLM2-135M`) on raw domain Markdown/PDF/text documents before instruction tuning.

```yaml
apiVersion: lab/v1
version: 1
name: SmolLM2-135M Pharmacology CPT
recipe_type: cpt
sub_method: lora
model_id: HuggingFaceTB/SmolLM2-135M
dataset_id: ds_pharmacology_raw
compute_target: local-mlx
engine:
  auto: mlx-tune
  override: null
  effective: mlx-tune
training:
  max_steps: 60
  batch_size: 2
  learning_rate: 0.0001
  max_seq_length: 512
  lora_rank: 16
  lora_alpha: 32
  lora_layers: 12
  save_steps: 30
  eval_steps: 15
```

CLI workflow:
```bash
./lab datasets import-local ./my_clinical_papers_folder --format raw_text
./lab recipes create --name "SmolLM2-135M Pharmacology CPT" --type cpt --method lora --model HuggingFaceTB/SmolLM2-135M --dataset <DS_ID> --steps 60 --lr 1e-4
./lab jobs launch <RECIPE_ID> --wait
```

---

## 3. Supervised Fine-Tuning (`sft` · Full / LoRA / QLoRA)

Instruction-tunes a base model on `chatml` / `alpaca` / `sharegpt` data locally via `mlx-tune` (or on a rented SkyPilot L4/4090 GPU via `unsloth` when `compute_target: cloud-skypilot`).

```yaml
apiVersion: lab/v1
version: 1
name: SmolLM2-135M Clinical SFT
recipe_type: sft
sub_method: qlora           # full | lora | qlora
model_id: HuggingFaceTB/SmolLM2-135M
dataset_id: ds_alpaca_chatml
compute_target: local-mlx
engine:
  auto: mlx-tune
  override: null
  effective: mlx-tune
training:
  max_steps: 50
  batch_size: 2
  learning_rate: 0.0002
  max_seq_length: 512
  lora_rank: 8
  lora_alpha: 16
  lora_layers: 8
  save_steps: 25
  eval_steps: 10
```

---

## 4. Preference Optimization (`preference` · DPO / ORPO / KTO / SimPO)

Aligns an SFT `ModelVersion` on `{prompt, chosen, rejected}` preference pairs using `dpo`, `orpo`, `kto`, or `simpo`.

```yaml
apiVersion: lab/v1
version: 1
name: SmolLM2-135M Clinical Abstention DPO
recipe_type: preference
sub_method: dpo             # dpo | orpo | kto | simpo
model_id: HuggingFaceTB/SmolLM2-135M
parent_version_id: mv_sft_parent
dataset_id: ds_clinical_prefs
compute_target: local-mlx
engine:
  auto: mlx-tune
  override: null
  effective: mlx-tune
training:
  beta: 0.1
  max_steps: 40
  batch_size: 1
  learning_rate: 0.00005
  max_seq_length: 512
  lora_rank: 8
  lora_alpha: 16
  lora_layers: 8
```

---

## 5. Reinforcement Learning (`grpo` · Pluggable Python Reward Functions)

Runs Group Relative Policy Optimization (`GRPO`) using either a built-in reward plugin (`exact_match`, `xml_reasoning_tags`, `clinical_abstention`) in `plugins/rewards/builtin.py` or inline Python `reward_code`.

```yaml
apiVersion: lab/v1
version: 1
name: SmolLM2-135M Clinical Reasoning GRPO
recipe_type: grpo
sub_method: grpo
model_id: HuggingFaceTB/SmolLM2-135M
dataset_id: ds_grpo_prompts
compute_target: local-mlx
engine:
  auto: mlx-tune
  override: null
  effective: mlx-tune
training:
  num_generations: 4
  max_steps: 25
  learning_rate: 0.00001
  max_seq_length: 512
  reward_name: xml_reasoning_tags
  reward_code: |
    def reward_fn(prompts, completions, ground_truths=None, **kwargs):
        scores = []
        for comp, gt in zip(completions, ground_truths or [""] * len(completions)):
            s = 0.4 if ("<think>" in comp and "</think>" in comp) else 0.0
            if gt and gt.lower() in comp.lower():
                s += 0.6
            scores.append(s)
        return scores
```

---

## 6. Knowledge Distillation (`distill` · Teacher → Student SFT)

Generates synthetic reasoning/instruction completions from a larger local pulled teacher (or OpenAI/Anthropic API teacher) and fine-tunes a compact student model on the resulting dataset.

```yaml
apiVersion: lab/v1
version: 1
name: Distill 1.7B Teacher into SmolLM2-135M
recipe_type: distill
sub_method: lora
model_id: HuggingFaceTB/SmolLM2-135M
dataset_id: ds_seed_prompts
compute_target: local-mlx
engine:
  auto: mlx-tune
  override: null
  effective: mlx-tune
training:
  teacher_type: local       # local | openai | anthropic
  teacher_model: HuggingFaceTB/SmolLM2-135M
  distill_samples: 32
  max_steps: 40
  batch_size: 2
  learning_rate: 0.0002
  lora_rank: 8
  lora_alpha: 16
```

---

## 7. Model Merging (`merge` · Linear / SLERP / TIES / DARE)

Combines two or more compatible `ModelVersion` checkpoints in weight space via `mergekit` (`engines/surgery/.venv`) without additional gradient updates.

```yaml
apiVersion: lab/v1
version: 1
name: SmolLM2-135M Base + Clinical SLERP
recipe_type: merge
sub_method: slerp           # linear | slerp | ties | dare
model_id: HuggingFaceTB/SmolLM2-135M
parent_version_id: mv_base
compute_target: local-mlx
engine:
  auto: mergekit
  override: null
  effective: mergekit
training:
  parent_version_ids:
    - mv_base
    - mv_clinical_sft
  weights: [0.35, 0.65]
  density: 0.5              # used by TIES / DARE
  num_layers: 30
```
