# Long-Context Training (64k–256k+)

Training at 64k–256k+ tokens shifts the memory bottleneck from weights and optimizer state to **layer boundary activations**, **MLP intermediates**, and **attention recomputation**. palingenesis gives you three composable, exact-gradient mechanisms depending on your architecture, sequence length, and GPU count.

## 1. Single GPU (Start Here): Full GC + Tiled MLP + Boundary Offload + Attention Cache

For almost all dense models on discrete GPUs — and for hybrid models up to the point where a single linear-attention layer's activations exceed VRAM — start with `gradient_checkpointing: full`, `memory.tiled_mlp: -1`, `memory.activation_offload: auto` (or `true`), and `memory.cache_attention_outputs: auto` (or `true`):

- **Boundary offload** asynchronously streams only each layer's input hidden state to pinned host RAM and prefetches it before backward (zero `saved_tensors_hooks`, zero internal graph breaks).
- **Tiled MLP (`memory.tiled_mlp: -1`)** caps MLP gate/up intermediates to ~256 MiB/tile across `batch × seq` and elides the redundant recompute forward pass under `full` GC on pure pre-norm decoder layers (2× MLP forwards instead of 3×).
- **Attention output caching (`memory.cache_attention_outputs`)** saves forward FlashAttention outputs and LSE (offloaded alongside boundaries when `activation_offload` is on), skipping quadratic attention recomputation during backward for both dense and `data.packing: true` variable-length sequences with zero `torch.compile` graph breaks.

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
  packing: false                        # true also works with cache_attention_outputs + boundary offload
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
  cache_attention_outputs: auto         # skips attention recompute under full GC (dense & packed)
  tiled_mlp: -1                         # auto (~256 MiB/tile) across batch x seq
```

!!! tip "Host RAM check"
    Boundary offload uses pinned host memory (capped at 40% of system RAM). Run `pgs profile --config long_context_single_gpu.yaml --measure` or `pgs fit --config long_context_single_gpu.yaml` before launching to verify both GPU VRAM and host RAM on your machine.

## 2. Single GPU Ultra-Long Contexts (Hybrids & Unified Memory): SeCO

When a single layer's non-tiled activations exceed GPU VRAM — most commonly on **hybrid linear-attention / Gated DeltaNet models** at extreme sequence lengths, or on **unified-memory GPUs** where host offload frees no memory — enable **SeCO** (`memory.seco: true`) **together with `train.gradient_checkpointing: full`** to backpropagate chunk by chunk with exact gradients:

```yaml
train:
  gradient_checkpointing: full          # always pair with SeCO when memory is tight

memory:
  chunked_loss: true
  seco: true
  seco_chunk_size: 4096                 # 2048 for lower memory, 4096 for better GPU utilisation
  seco_kv_offload: true                 # with sdpa: streams full-attention K/V from pinned host RAM
```

See [Single GPU](../guides/single-gpu.md#full-tiled_mlp-activation_offload-vs-seco-how-to-decide) and [Long Sequences (SeCO)](../guides/long-sequences.md) for the exact trade-offs.

## 3. Multi-GPU & Multi-Node Long Contexts: Context Parallelism

When you have multiple GPUs, split every sequence across ranks with `parallel.context_parallel: true` alongside FSDP2 or multi-node HSDP. Choose `cp_rotate_method` to match your workload:

- **`allgather`** (default): head-tail balanced K/V all-gather with AC recompute K/V reuse (-33% gathers under `full` GC), `parallel.reduce_dtype` support, and P2P sliding-window halo exchange.
- **`ring`**: Zigzag Ring Attention with `O(T/N)` K/V memory and `(N-1)/N` comm/compute overlap in both forward and backward — best when full-sequence K/V buffers are large.
- **`ulysses`**: sequence↔head all-to-all — unlocks **`data.packing: true` with CP**, native 1×-width Gated DeltaNet (zero state gathering), and Gemma 2/3 logit soft-capping.

```yaml
parallel:
  strategy: auto                        # uses 3D HSDP+CP across nodes (dp_shard x cp inside NVLink)
  fsdp: true
  context_parallel: true
  cp_degree: 4                          # 0 = auto-capped to local GPUs per node (stays on NVLink)
  cp_rotate_method: ring                # allgather | ring | ulysses
  reduce_dtype: bfloat16                # halves gradient reduction traffic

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
