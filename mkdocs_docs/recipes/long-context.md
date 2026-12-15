# Long-Context Training (64k–256k+)

Training at 64k–256k+ tokens shifts the memory bottleneck from weights and optimizer state to **layer boundary activations**, **MLP intermediates**, and **attention logits**. palingenesis gives you three composable, exact-gradient mechanisms depending on your sequence length and GPU count.

## 1. Single GPU: Boundary Activation Offload + Tiled MLP (up to 256k+)

With `gradient_checkpointing: full` and `memory.activation_offload: auto` (or `true`), palingenesis uses `OffloadedCheckpointFunction` to asynchronously stream only each layer's boundary input tensor to pinned host RAM during forward and prefetch it before backward — with zero `saved_tensors_hooks` and zero internal graph breaks. Adding `memory.tiled_mlp: -1` tiles the MLP gate/up projections along the sequence dimension (~256 MiB/tile) so MLP intermediates never spike VRAM.

```yaml
# long_context_single_gpu.yaml
model:
  name_or_path: Qwen/Qwen3-0.6B
  torch_dtype: bfloat16
  attn_implementation: sdpa
  compile: true

data:
  dataset: path/to/long_docs.jsonl
  max_seq_length: 262144
  packing: false
  num_workers: 2

train:
  output_dir: outputs/long_256k
  max_steps: 500
  per_device_batch_size: 1
  gradient_accumulation_steps: 8
  learning_rate: 1.0e-5
  lr_scheduler: cosine
  warmup_ratio: 0.05
  optimizer: adamw_bf16
  gradient_checkpointing: full
  max_grad_norm: 1.0
  save_steps: 100
  keep_checkpoints: 2

memory:
  chunked_loss: true                    # in-place Triton Linear CE (~320 MiB buffer)
  activation_offload: auto              # enables boundary offload on discrete GPUs for seq >= 32768
  tiled_mlp: -1                         # auto (~256 MiB/tile) along the sequence dimension
```

!!! tip "Host RAM check"
    Boundary offload uses pinned host memory (capped at 40% of system RAM). Run `pgs profile --config long_context_single_gpu.yaml --gpu_memory_gb 80` before launching to verify both GPU VRAM and host RAM estimates.

## 2. Single GPU Ultra-Long Contexts: SeCO

When even a single layer's attention or K/V cache exceeds your GPU's VRAM (e.g. a larger model on a single 24–80 GB GPU), enable **SeCO** (`memory.seco: true`) to backpropagate chunk by chunk with exact gradients. Activation memory scales with `seco_chunk_size` rather than total sequence length:

```yaml
memory:
  chunked_loss: true
  seco: true
  seco_chunk_size: 4096
  seco_kv_offload: false                # set true (with sdpa) to also stream full-attention K/V from host RAM
```

See the [Long Sequences (SeCO) guide](../guides/long-sequences.md) for packed SeCO and hybrid Gated DeltaNet support.

## 3. Multi-GPU Long Contexts: Context Parallelism

When you have multiple GPUs on a node, split every sequence across ranks with `parallel.context_parallel: true` alongside FSDP2. Context Parallelism supports both full-attention models and Gated DeltaNet hybrids (such as Qwen3.5 / Qwen3-Next):

```yaml
parallel:
  strategy: fsdp
  fsdp: true
  context_parallel: true
  cp_degree: 4                          # splits each sequence across 4 GPUs (must divide world_size)

memory:
  chunked_loss: true
  tiled_mlp: -1
```

Launch with `torchrun`:

```bash
torchrun --nproc_per_node=4 -m palingenesis.cli train --config long_context_cp.yaml
```

## 4. What to watch

- `memory/peak_gb` and `memory/offload_host_gb` in the training log.
- `train/loss` parity when switching from short context to long context (avoid sudden LR spikes; keep `warmup_steps` enabled).
- Verify that the model still handles short prompts without degradation using `pgs eval` + `pgs compare`.
