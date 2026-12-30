# Distillation, ProD & QAT for Deployment

This recipe covers four common compression and refinement stages: off-policy logit distillation from a larger teacher, on-policy distillation on agent traces, stagnation-aware preference distillation (**ProD**), and quantization-aware training (**NVFP4 / FP8 / Ternary**) for vLLM deployment.

## 1. Off-Policy Distillation (Cached Teacher Targets)

When the teacher is much larger than the student, precompute its top-k log-probs once with `pgs distill-cache`, then train the student without holding the teacher in VRAM:

```bash
# Step 1: cache teacher top-k targets from the training config
pgs distill-cache --config kd_cached.yaml
```

```yaml
# kd_cached.yaml
model:
  name_or_path: Qwen/Qwen3-0.6B
  torch_dtype: bfloat16
  compile: true

data:
  dataset: path/to/train.jsonl
  max_seq_length: 4096
  packing: true

distill:
  enabled: true
  ce_weight: 0.1
  teachers:
    big_teacher:
      model: Qwen/Qwen3-8B              # used by pgs distill-cache
      cache: outputs/teacher_cache      # read by pgs train

train:
  output_dir: outputs/kd_student
  epochs: 2
  per_device_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-5
  optimizer: adamw_bf16
  gradient_checkpointing: selective
  save_final: true
```

```bash
# Step 2: train the student using the cached targets
pgs train --config kd_cached.yaml
```

Watch `train/kd_loss` falling, `train/kd_coverage == 1.0`, and `train/topk_mass/big_teacher` (> ~0.9).

## 2. On-Policy Distillation (OPD) on Agent Traces

Off-policy SFT suffers from exposure bias: the student never sees its own failure states. **On-policy distillation** samples rollouts from the student and has a stronger teacher score those exact tokens with reverse KL:

```yaml
# opd_agent.yaml
model:
  student: outputs/sft_agent/final
  gradient_checkpointing: true
  use_liger_kernel: true

teachers:
  strong:
    model: Qwen/Qwen3-8B
    backend: vllm                       # or hf for in-process scoring

sources:
  traces:
    format: agent_traces
    path: data/agent_traces.jsonl
    onset_branches: 2                   # up to 2 extra turns regenerated mid-turn where repetition starts
    teacher: strong

train:
  output_dir: outputs/opd_agent
  steps: 200
  learning_rate: 2.0e-6
  packing: tree
  save_steps: 50
```

```bash
pgs distill --config opd_agent.yaml
```

## 3. Stagnation-Aware Preference Distillation (ProD)

When you have pairs of `(teacher_trajectory, student_trajectory)` on multi-turn agent tasks, **ProD** (`dpo.loss_type: prod`) is a reference-free preference loss that amplifies the margin whenever the student repeats failing tool calls or stagnates. Pairing it with `dpo.packing: tree` forwards every shared prompt prefix once:

```yaml
# prod_agent.yaml
model:
  name_or_path: outputs/sft_agent/final
  torch_dtype: float32                  # recommended for ProD stability
  attn_implementation: sdpa
  compile: false                        # required with dpo.packing: tree

data:
  dataset: data/agent_pairs.jsonl       # chosen (teacher) vs rejected (student)
  max_seq_length: 8192
  last_turn_only: false                 # score all assistant turns in multi-turn trajectories

dpo:
  enabled: true
  loss_type: prod
  prod_c0: 0.0
  prod_alpha: 1.0
  sft_weight: 0.3
  packing: tree                         # forwards shared prefixes once
  micro_tokens: 16384

train:
  output_dir: outputs/prod_agent
  epochs: 2
  per_device_batch_size: 2
  gradient_accumulation_steps: 8
  learning_rate: 5.0e-6
  gradient_checkpointing: selective
  save_final: true
```

## 4. Quantization-Aware Training (FP4 / FP8 / Ternary) for vLLM

First measure the post-training quantization (PTQ) gap with `pgs quantize`, then run QAT while distilling from the original bf16 checkpoint as an online teacher:

```yaml
# qat_nvfp4.yaml
model:
  name_or_path: outputs/final_bf16
  torch_dtype: float32                  # fp32 latent weights, bf16 compute so small QAT updates survive
  attn_implementation: sdpa
  compile: false
  use_liger_kernel: false

data:
  dataset: path/to/calibration_and_train.jsonl
  max_seq_length: 4096
  packing: false

distill:
  enabled: true
  ce_weight: 0.0
  teachers:
    bf16_self:
      model: outputs/final_bf16
      dtype: bfloat16

plugins:
  custom:
    - class: palingenesis.qat:FloatQAT
      args:
        format: nvfp4                   # nvfp4 | mxfp4 | fp8 | fp8_block
        scales: mse
        freeze_scales_at: 0.9

train:
  output_dir: outputs/qat_nvfp4
  max_steps: 500
  per_device_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 3.0e-6
  bf16: true
  gradient_checkpointing: selective
  save_final: true
```

Watch `plugins/float_qat/qerr_mean` and `plugins/float_qat/saturated_blocks`. On export, palingenesis writes a vLLM-ready quantized checkpoint (`outputs/qat_nvfp4/final-nvfp4/`). For 1.58-bit ternary weights, swap the plugin class to `palingenesis.qat:TernaryQAT` (see the [Ternary QAT guide](../guides/ternary-qat.md)).
