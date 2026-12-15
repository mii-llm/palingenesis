# Fast SFT & LoRA (Single & Multi-GPU)

This recipe covers high-throughput bf16 full fine-tuning and LoRA/DoRA on anything from a 12 GB consumer GPU to a multi-GPU node.

## 1. Single-GPU Full Fine-Tuning (bf16)

For small-to-medium models (0.6B–4B on 24–80 GB VRAM), `model.compile: true` with `gradient_checkpointing: selective` and the default in-place Triton Linear CE (`memory.chunked_loss: true`) gives high throughput with low VRAM. On CUDA, `train.optimizer: adamw_bf16` automatically runs the multi-tensor Triton kernel without needing fp32 master weights.

```yaml
# sft_fast.yaml
model:
  name_or_path: Qwen/Qwen3-0.6B
  torch_dtype: bfloat16
  attn_implementation: sdpa
  compile: true

data:
  dataset: HuggingFaceTB/smoltalk       # HF dataset or local .jsonl
  max_seq_length: 4096
  packing: true
  num_workers: 4

train:
  output_dir: outputs/sft_fast
  epochs: 2
  per_device_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-5
  lr_scheduler: cosine
  warmup_ratio: 0.05
  optimizer: adamw_bf16                 # multi-tensor Triton on CUDA, no fp32 master copy
  gradient_checkpointing: selective     # use "none" if you have spare VRAM, or "full" to minimize VRAM
  gradient_checkpointing_keep_layers: 0 # leave last N layers uncheckpointed for fine-grained tradeoffs
  max_grad_norm: 1.0
  save_steps: 500
  keep_checkpoints: 2
  save_final: true

memory:
  chunked_loss: true                    # in-place Triton Linear CE (~320 MiB buffer)
```

### Let `pgs fit` pick the fastest settings for your GPU

Instead of guessing checkpointing modes, batch sizes, or offloading on a 12 GB (RTX 3060), 24 GB (RTX 3090/4090), 32 GB (RTX 5090), or 80 GB (A100/H100) card, let `pgs fit` benchmark real steps and print the fastest configuration that fits:

```bash
pgs diagnose --config sft_fast.yaml --mode pre
pgs fit --config sft_fast.yaml --gpu 24
```

## 2. Fast LoRA / DoRA

When the full optimizer state does not fit in VRAM (e.g. a 3B–14B model on a single GPU) or you need multiple task adapters, attach the `palingenesis.lora:LoRA` plugin. Use roughly 10× the full fine-tuning learning rate.

```yaml
# sft_lora.yaml
model:
  name_or_path: HuggingFaceTB/SmolLM3-3B
  torch_dtype: bfloat16
  attn_implementation: sdpa
  compile: true

data:
  dataset: path/to/train.jsonl
  max_seq_length: 4096
  packing: true
  num_workers: 4

train:
  output_dir: outputs/smollm3_lora
  epochs: 2
  per_device_batch_size: 4
  gradient_accumulation_steps: 4
  learning_rate: 2.0e-4
  lr_scheduler: cosine
  warmup_ratio: 0.05
  optimizer: adamw
  gradient_checkpointing: selective
  save_final: true

memory:
  chunked_loss: true

plugins:
  custom:
    - class: palingenesis.lora:LoRA
      args:
        rank: 16
        alpha: 32
        dora: false                     # set true for exact O(out * r) DoRA
        merge_on_export: true           # writes both merged weights and adapter/
```

## 3. Scaling to Multi-GPU & Multi-Node

Add the `parallel:` section and launch with `torchrun`. With `parallel.strategy: auto`, palingenesis automatically picks:

- **`ddp`** for LoRA runs that fit on one GPU (avoids frozen-weight AllGathers on PCIe rigs such as 2× RTX 5090),
- **`fsdp`** (FSDP2) for single-node sharded full fine-tuning, and
- **`hsdp`** (2D FSDP2: shard within each node, replicate across nodes) when running across multiple nodes.

```yaml
parallel:
  strategy: auto                        # auto | ddp | fsdp | hsdp
  reduce_dtype: float32                 # set bfloat16 to halve gradient comms bandwidth

memory:
  chunked_loss: true
  float8_training: false                # set true on Hopper / Blackwell / MI300+
  float8_recipe: auto                   # auto (mxfp8 on Blackwell SM100+, else rowwise)
```

Launch on 4 GPUs:

```bash
torchrun --nproc_per_node=4 -m palingenesis.cli train --config sft_fast.yaml
```

## 4. What to watch & verify

1. **Before running:** `pgs validate-masking --config sft_fast.yaml --num_samples 100` to confirm only assistant tokens carry loss.
2. **During training:** watch `train/loss` (smooth decay), `grad_norm`, and `train/repeat_p` / `train/stop_p` (if training chat/reasoning models).
3. **After training:** evaluate both plain and thinking modes against your base model:

```bash
pgs eval --model outputs/sft_fast/final --tasks gsm8k,ifeval --k 4 --modes plain,think --out eval/sft
pgs compare eval/base/ifeval.plain.jsonl eval/sft/ifeval.plain.jsonl --require not_worse
```
