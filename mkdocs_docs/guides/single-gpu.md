# Single GPU

*Where the memory of a training step goes on one GPU, what each memory technique saves and costs, and how to find the fastest setting that fits.*

!!! abstract "Use this guide when"
    You train on one GPU and want to know what fits, which memory setting is the fastest that still fits, and what each memory technique costs. For sequences of 32k tokens and more, read [Long Sequences (SeCO)](long-sequences.md) next; for several GPUs, [Multi-GPU](multi-gpu.md).

## In short

```bash
pgs profile --config my.yaml --measure     # will it fit? two real optimizer steps, measured peak
pgs fit --config my.yaml                   # the fastest memory setting that fits this GPU
pgs train --config my.yaml                 # train
```

A config that already fits needs nothing else. The rest of this page explains where the memory goes, how to choose the right single-GPU memory stack for your model and sequence length, and what each technique saves and costs.

---

## Choosing a single-GPU memory stack

Memory on a single GPU splits into two budgets: **model state** (weights, gradients, optimizer state — fixed by model size and trainable parameters) and **activations** (which grow with batch size and sequence length). Work down the ladder below and stop as soon as your run fits, then verify with `pgs fit` or `pgs bench` on your own GPU:

| Step | Setting | What it shrinks | Cost / trade-off | When to use it |
|---|---|---|---|---|
| **1. Free baseline** | `memory.chunked_loss: true`, `train.optimizer: adamw_bf16` (or `lion8bit`) | Eliminates `[B, S, V]` full logits; cuts optimizer state vs. fp32 AdamW | Negligible; default in palingenesis | Always |
| **2. Checkpointing** | `train.gradient_checkpointing: selective` → `full` (plus `gradient_checkpointing_keep_layers: N` to tune continuously) | Drops per-layer intermediates; `full` keeps only layer boundary hidden states ($L \cdot S \cdot H \cdot 2\text{ B}$) plus one layer's recompute | Recomputes part (`selective`) or all (`full`) of each layer in backward | First lever whenever activations push peak VRAM over budget |
| **3. Sequence-tiled MLP** | `memory.tiled_mlp: -1` | Caps MLP gate/up intermediate peak (~256 MiB/tile across `B × S`) | Small; under `full` GC, pure pre-norm decoder layers skip the extra forward tile pass during backward recomputation (2× MLP forwards total instead of 3×) | Long sequences (`>= 16k–32k`) or large `B × S` where a single layer's MLP dominates peak VRAM |
| **4. Boundary offload + attention cache** | `memory.activation_offload: true` (or `auto`) with `gradient_checkpointing: full`, plus `memory.cache_attention_outputs: true` (or `auto`) | Streams only layer boundary inputs to pinned host RAM; optional attention cache saves forward FlashAttention outputs & LSE (also offloaded when `activation_offload` is on) | Overlaps with layer compute over PCIe; `cache_attention_outputs` removes quadratic attention recomputation in backward (dense and `data.packing: true`) | Discrete GPUs when layer boundaries grow large (`>= 16k–32k+`), as long as host RAM can hold the boundaries |
| **5. SeCO chunking** | `memory.seco: true` + `gradient_checkpointing: full` (+ `memory.seco_kv_offload: true`) | Bounds per-layer intermediates to `seco_chunk_size` instead of full sequence length `S` | Higher compute (Stage 1 + Stage 2 + recompute, multiple backbone passes) and keeps K/V gradients on GPU | Narrow regimes where `full + tiled_mlp + activation_offload` no longer fits (see below) |
| **6. Model-state cuts** | LoRA (`lora.enabled: true`), `train.freeze_non_attention`, `memory.gradient_release: true`, or `parallel.cpu_offload: true` | Shrinks trainable weights, gradients, or moves weights & optimizer to host RAM | Fewer trainable params, `GA=1` (`gradient_release`), or PCIe/CPU step bound (`cpu_offload`) | When model weights + optimizer state alone exceed VRAM |

### `full + tiled_mlp + activation_offload` vs. SeCO: how to decide

It is tempting to turn on `memory.seco: true` as soon as sequences grow past 8k–16k tokens, but **full activation checkpointing combined with `tiled_mlp` and boundary `activation_offload` is almost always faster and lower-memory on dense models**:

- **Never run SeCO without `gradient_checkpointing: full` when memory is tight.** With `gradient_checkpointing: none`, SeCO keeps all $L$ layers' full activations alive for one chunk at a time — which routinely uses *more* GPU memory than `full` checkpointing over the entire sequence.
- **On dense full-attention models on discrete GPUs**, `full + tiled_mlp + activation_offload` beats SeCO in both throughput and peak GPU memory across most practical long-context lengths (provided host RAM can hold the offloaded boundaries):
  - `full` checkpointing runs 2× forward compute per step (or less with `cache_attention_outputs`), whereas SeCO with `full` GC runs 3× forward compute (Stage 1 no-grad pass + Stage 2 pass + GC recompute) across $2k - 1$ separate backbone passes.
  - SeCO's K/V gradient buffer (`grad_k`, `grad_v`) always resides on GPU — even with `seco_kv_offload: true` — so on dense models (especially low-GQA or MHA architectures) its GPU footprint grows linearly with sequence length and can exceed the GPU footprint of boundary-offloaded `full` checkpointing.
  - With `data.packing: true`, `full` checkpointing runs a single zero-padding varlen FlashAttention pass (and supports `cache_attention_outputs`), while SeCO unpacks documents and re-batches short ones with padding.
- **When SeCO genuinely wins on a single GPU:**
  1. **Hybrid linear-attention / Gated DeltaNet models** (such as Qwen3.5 or Qwen3-Next) at very long contexts where a **single linear-attention layer's** non-tiled $O(S)$ activations exceed GPU memory. Because only a fraction of layers keep a K/V cache (the rest pass bounded Markov states across chunk boundaries), SeCO + `full` GC + `seco_kv_offload` fits sequences that `full + tiled_mlp + activation_offload` cannot hold.
  2. **Unified-memory GPUs** (such as DGX Spark), where `activation_offload` does not free memory because host and device share one pool — SeCO can still cut activation footprint on hybrid or high-GQA models at extreme lengths.
  3. **SpaCO (`memory.spaco_budget < chunks`)**, when backward compute is the bottleneck and a stochastic gradient estimate over sampled chunks is acceptable.
  4. **SeCO-only objectives**, specifically `data.repeat_unlikelihood` and `data.stop_unlikelihood`.

When in doubt, measure on your own GPU, model, and sequence length with `pgs fit --config my.yaml` (for the fastest setting that fits) or `pgs bench --config my.yaml --variant ...` (to compare exact step time and peak memory side by side).

---

## The problem

A 4B parameter model in bf16 is 8 GB. AdamW stores two fp32 states per parameter: 32 GB for the optimizer alone. Add gradients (8 GB) and activations (about 12 GB at a few thousand tokens per batch), and a full fine-tune with AdamW needs about 60 GB.

There are three ways down: train fewer parameters (LoRA, see the [LoRA guide](lora.md), or freeze part of the model), store less per trained parameter (a smaller optimizer state, no stored gradients), and keep fewer activations. The table below is the `qwen35_4b/a100_40gb.yaml` config, which uses all three: about 16 GiB, but it is **not a full fine-tune**. `train.freeze_non_attention` freezes the linear-attention layers of the hybrid Qwen3.5 model, so only about 36% of the weights train (the full-attention layers, the embeddings and the head).

---

## Where the memory goes (and doesn't)

| Component | Naive | Palingenesis | How |
|-----------|:-----:|:------------:|-----|
| Weights | 8 GB | 8 GB | No change (bf16 is already minimal) |
| Optimizer | 32 GB | **1.4 GiB** | Lion 8-bit (1 byte/param), on the 36% of weights that train (`freeze_non_attention`) |
| Gradients | 8 GB | **0 GB** | Gradient release: each grad freed after use |
| Activations | 12 GB | **~2.5 GiB** | Selective AC: keep attention outputs and every other matmul, recompute the rest |
| **Total** | **60 GB** | **~16 GiB** | `pgs profile --config configs/qwen35_4b/a100_40gb.yaml` |

`pgs profile --measure` runs two real optimizer steps and reports the measured peak for your config.

### Trading speed for memory: `pgs fit`

Activation memory grows with the sequence, and every setting that lowers it costs speed: activation checkpointing recomputes part (`selective`) or all (`full`) of each layer in the backward, and SeCO (`memory.seco`) runs the sequence chunk by chunk. Which one is the fastest that still fits depends on the model, the sequence length and the GPU, so measure it:

```bash
pgs fit my.yaml            # budget: this GPU
pgs fit my.yaml --gpu 24   # budget: 24 GiB
```

Each setting runs the real trainer for a few steps on worst-case rows (every row at `data.max_seq_length`) in its own process; the report gives the peak and the throughput of each, and recommends the fastest one under the budget with the options to set. The settings it measures:

- the config as it is, then the three activation-checkpointing modes, `none`, `selective` and `full`;
- the same three modes with their saved activations offloaded to host memory (`memory.activation_offload`, [below](#activation-offload));
- SeCO at chunk sizes of 8192, 4096, 2048 and 1024 tokens (those shorter than `data.max_seq_length`), then the smallest chunk with its K/V cache offloaded (`memory.seco_kv_offload`);
- full checkpointing with parameters, gradients and optimizer state in CPU memory (`parallel.cpu_offload`, [below](#models-larger-than-the-gpu-cpu-offload)), the most frugal and the slowest. Settings the config cannot take (SeCO with DPO, for example) are listed as skipped.

| Option | Default | Meaning |
|---|---|---|
| `--gpu` | this GPU's memory | budget in GiB |
| `--headroom` | `0.92` | share of the budget the measured peak may use (allocator fragmentation and everything else on the GPU take the rest) |
| `--steps` | `3` | optimizer steps per setting (the last one is timed) |
| `--first-fit` | off | stop at the first setting that fits |
| `--json` | off | print the report as JSON on stdout (progress goes to stderr) |
| `--section.option value` | | config overrides, as for `pgs train` |

Each setting's row is printed when it is measured. The report ends with up to three settings, then the command to train with (and the same as config lines, when the config has to change):

```
  Fastest    as configured (selective checkpointing)
             7.2 GiB, 5,270 tok/s
  Balanced   selective checkpointing + activation offload
             4.7 GiB, 5,048 tok/s: 35% less memory, 4% slower
  Smallest   full checkpointing + CPU offload
             3.3 GiB, 3,206 tok/s: 54% less memory, 39% slower
```

(Qwen2.5-0.5B-Instruct, one 8,192-token row per micro-batch, on a 12 GB RTX 3060.) `Fastest` is the recommendation. `Balanced` is the lowest peak among the settings that keep at least 90% of its speed, and `Smallest` the lowest peak of all; each is left out when it saves less than 10% of the memory. The speed is that of one optimizer step: read differences of a few percent as noise.

On a cluster, send the output to a file as usual (`sbatch`, `> fit.log`): it is the same report without the live line and the colours, each row written as soon as it is measured, headed by the start time, the host and the Slurm job.

When nothing fits, `pgs fit` exits with code 1, says how far the closest setting is from the limit and suggests what to change: `data.max_seq_length` or `train.per_device_batch_size` (raise `train.gradient_accumulation_steps` to keep the effective batch), freezing part of the model (`train.freeze_non_attention` on hybrids), or splitting sequences over GPUs (`parallel.context_parallel`).

Qwen3.5-0.8B, one 16,384-token row per micro-batch, on an H100:

| Setting | Peak | Tokens/s |
|---|:---:|:---:|
| `gradient_checkpointing: none` | 34.9 GiB | 19,900 |
| `selective` (default) | 19.4 GiB | 18,100 |
| `full` | 11.5 GiB | 16,600 |
| SeCO, 8192-token chunks | 15.9 GiB | 13,000 |
| SeCO, 4096-token chunks | 14.0 GiB | 10,500 |
| SeCO, 1024-token chunks | 10.3 GiB | 2,800 |

With memory to spare, `none` is the fastest; `full` gives up 17% of the speed for a third of the memory. On this model and length SeCO is slower than full checkpointing at a higher peak: it pays off on sequences that full checkpointing cannot hold.

!!! note "Throughput is measured on worst-case rows"
    Every row is at `data.max_seq_length`, so the peak is an upper bound for the run; shorter rows train faster in every setting.

### Where the time and the memory go: `pgs bench`

`pgs fit` picks a setting; `pgs bench` explains a run. It measures a config and any variants of it the same way
(tokens/s over a window of steady steps, peak memory) and, with `--profile`, breaks the step down: GPU time by kind
of work and by the function whose work it is, forward / backward / recompute / optimizer, the operations that make
the CPU wait for the GPU, what is in memory at the peak of a step and which line allocated it, and torch.compile's
graph breaks.

```bash
pgs bench --config my.yaml --profile 2                                        # one config, explained
pgs bench --config my.yaml --variant base: --variant sel:train.gradient_checkpointing=selective \
                           --variant eager:model.compile=false --repeat 2     # compare settings
```

Read the findings first, just above the final comparison: they name the largest costs (a function with its share of GPU
time, the GPU idle share and the sync points behind it, gradients held between steps, graph breaks). Options:
[CLI reference](../reference/cli.md#bench).

### Activation offload

Activation checkpointing trades memory for recompute; activation offload trades it for PCIe traffic. The tensors the transformer layers save for the backward wait in pinned host memory instead of on the GPU: they are copied out during the forward and back during the backward on a side CUDA stream, while other layers compute.

```yaml
memory:
  activation_offload: true
train:
  gradient_checkpointing: full   # what moves depends on the checkpointing mode (table below)
```

What moves, per `train.gradient_checkpointing`:

| Checkpointing | Moved to host memory | Left on the GPU |
|---|---|---|
| `none` | every activation the layers save (above `activation_offload_min_bytes`) | the last layer's, the layers in flight or prefetched |
| `selective` | each layer's input, plus the outputs the selective policy keeps (attention, every other matmul) on torch versions whose checkpoint routes them through saved-tensor hooks (`respect_saved_tensors_hooks`); older torch: the layer inputs only (logged) | the recomputed rest |
| `full` | each layer's input, via boundary-offload `OffloadedCheckpointFunction` (zero `saved_tensors_hooks`, zero internal graph breaks) | one layer's recompute |

The schedule works per transformer layer, as Megatron-LM's offloading does:

- **Forward.** Each layer's boundary D2H copy starts as soon as that layer begins computing and overlaps with the next `activation_offload_in_flight` layers; under boundary offload (`gradient_checkpointing: full`), at most `in_flight` prior layers remain pinned on the GPU waiting for their transfers to complete.
- **Backward.** Reaching layer *i* prefetches the saved tensors of layers *i-1* ... *i-*`activation_offload_prefetch` while layer *i*'s backward runs. When both a layer boundary and a cached attention output are offloaded, each tensor gets its own CUDA completion event so layer recomputation (norms, QKV projections, RoPE) starts as soon as the boundary arrives while the attention output finishes its H2D transfer.
- **RNG state.** Layers with no active dropout skip `preserve_rng_state` automatically, avoiding unnecessary per-layer RNG save/restore overhead during checkpointing.
- **Not offloaded:** the last layer (its backward comes first), tensors saved outside the layers (embeddings, final norm, loss), parameters and their casts, and tensors below `activation_offload_min_bytes` (1 MiB).
- **Layout.** A tensor saved by several ops is copied once, and a dense permuted tensor keeps its strides, so the copies are plain `memcpy`s and the backward sees the same layout.

The values come back bit-identical. The gradients are those of a run without offload: bit for bit on CPU, and within the run-to-run difference of two identical runs on a GPU, whose kernels are not deterministic. `tests/test_activation_offload.py` checks equal gradients on tiny Qwen3 and Qwen3.5 models under every checkpointing mode, packed rows, SeCO chunks, gradient accumulation, `retain_graph` and compiled layers, and an equal trainer loss with and without offload.

| Option | Default | Meaning |
|---|---|---|
| `memory.activation_offload` | `false` | `false`, `true`, or `auto` (enables boundary offload on discrete GPUs when `data.max_seq_length >= 32768` and not unified memory) |
| `memory.activation_offload_min_bytes` | `1048576` | smaller saved tensors stay on the GPU |
| `memory.activation_offload_in_flight` | `1` | layers whose device-to-host copies may overlap later layers' forward (>= 1) |
| `memory.activation_offload_prefetch` | `1` | layers fetched ahead of the backward (0: when their backward starts) |
| `memory.activation_offload_boundaries_only` | `false` | move only each checkpointed layer's inputs; what selective checkpointing keeps stays (needs `selective` or `full`) |

**Host memory.** The offloaded tensors live in pinned memory carved from 256 MiB chunks that every step reuses (torch's caching host allocator would round each tensor up to a power of two). The arena is bounded by 40% of the machine's RAM, split between the GPUs of the node, and it does not add a chunk that would leave less than a tenth of the RAM available (other processes, files in `/dev/shm` and the page cache the run needs count against it; pinned pages cannot be swapped, and a process that pins past what is available is killed by the kernel). Past either bound the step stops with an error naming the options that move less (checkpointing, `boundaries_only`, a shorter sequence). `pgs profile` reports the estimate (`Offloaded activations: ... GiB [host memory]`), and the log line has `memory/offload_gb` (moved per micro-batch) and `memory/offload_host_gb` (the arena).

**Composes with** (tested on CPU):

- the three checkpointing modes, packing, gradient accumulation, and the chunked loss (it runs outside the layers);
- SeCO: each chunk's forward and backward are one offload pass. With `seco_kv_offload` both stream over PCIe, and the config warns;
- compiled layers. With `model.compile` the layer-boundary hooks run eagerly: there is a graph break before and after each compiled layer, and the layer body stays one graph. `scripts/gpu_checks/offload_fused_optim.sh` measures the step time and gradients with and without.

Each FSDP2 rank offloads its own activations and the host budget is split between a node's ranks, but FSDP2 on several GPUs, context parallel, gradient release, DPO and off-policy distillation have not been run with it ([status](../reference/status.md)). Tensor and pipeline parallelism (`parallel.tp_degree` / `pp_degree` > 1) are refused by the config.

**When it pays.** Offload costs PCIe bandwidth (about 25 GB/s each way on PCIe 4.0): it is free when a layer's copies take less time than the next layer's compute, which favours long sequences and large hidden sizes, and it is most useful where recompute is the expensive alternative. `pgs fit` measures it next to the checkpointing modes and SeCO and picks the fastest setting that fits; the GPU check script above reports peak memory and step time against no checkpointing and selective checkpointing on Qwen3.5-2B at 4k and 16k tokens.

**Measured** with that script (Qwen3.5-2B, one A100 80GB PCIe, torch 2.11, one row, forward + backward, one run):

| 4,096 tokens | Peak GPU memory | Time | Moved to host |
|---|---|---|---|
| `none` | 20.9 GiB | 0.38 s | |
| `none` + offload | 10.0 GiB | 1.17 s (3.1x) | 12.8 GiB, 516 tensors |
| `selective` | 12.0 GiB | 0.53 s | |
| `selective` + offload | 11.7 GiB | 0.53 s (1.01x) | 0.36 GiB, 23 tensors (layer inputs: this torch does not route what selective keeps) |
| `full` | 9.4 GiB | 0.46 s | |
| `full` + offload | 9.0 GiB | 0.47 s (1.02x) | 0.36 GiB, 23 tensors |

What the table shows:

- **Offloading everything is slow here.** Without checkpointing, offload halves the peak but takes three times as long, and full checkpointing alone is both smaller and faster: recompute beats PCIe at this size.
- **On top of full checkpointing, offload is nearly free.** It saves what the layer inputs weigh: 4% of the peak at 4k. In the trainer at 16,384 tokens (full checkpointing, `adamw_bf16` on the multi-tensor kernels) the peak went from 19.1 GiB to 17.7 GiB (7%) at the same throughput (about 10,150 tokens/s either way).
- **Gradients are unchanged.** With and without offload they differed by 2.5e-3 relative L2 at 4k under each mode, the same as two runs without offload.
- **Compiled layers** (Qwen3-0.6B, selective, 4k): 0.236 s per step with offload against 0.195 s without (1.21x), and no new graph breaks.
- **262,144-token context with boundary offload** (Qwen3-0.6B, `full` GC + `activation_offload: true`, one A100 80GB): **21.11 GiB** peak allocated VRAM at **1,213 tok/s** (2.85 GiB less reserved VRAM than saved-tensor hooks).

### Attention output caching under full checkpointing (`memory.cache_attention_outputs`)

Under `train.gradient_checkpointing: full`, every layer normally recomputes its full attention forward pass during backward. Because attention cost scales quadratically with document length, that recomputation becomes a major fraction of step time at long contexts.

`memory.cache_attention_outputs` (`auto`, `true`, or `false`) caches each layer's forward FlashAttention output and log-sum-exp (`lse`) so the backward pass feeds them straight into FlashAttention backward without re-running attention forward:

- Works with both **unpacked dense** sequences and **`data.packing: true`** variable-length packed sequences (`model.attn_implementation: sdpa`, CUDA).
- Implemented via registered `torch.library` custom ops, so `model.compile: true` traces cleanly with **zero graph breaks**.
- Composes with `memory.activation_offload: true`: the cached attention outputs stream to pinned host RAM alongside the layer boundaries and prefetch back with independent CUDA events, delivering faster long-context steps with virtually no extra GPU memory.
- `auto` (the default) enables it automatically when boundary offload is active under `full` checkpointing at `data.max_seq_length >= 16384`. Set `true` explicitly to use it on GPU even without offload, or `false` to disable.
- Automatically skipped when incompatible (e.g. sliding window, logit soft-capping, SeCO, context/tensor/pipeline parallelism, or packed DPO).

### Sequence-tiled MLP (`memory.tiled_mlp`) and partial checkpointing

For long contexts or large per-device token counts (`batch × seq`), the MLP gate/up projections can dominate single-layer peak activation memory even under full checkpointing. `memory.tiled_mlp: -1` (auto, ~256 MiB/tile) or a positive token tile size splits the MLP along the token dimension (`B × S`) without changing gradients:

- Pre-allocates the output buffer once (avoiding a 2× `torch.cat` peak) and enforces the token budget across `batch × seq`, not just `seq`.
- Under `gradient_checkpointing: full`, pure pre-norm decoder layers (Llama, Qwen2/3/3.5, Mistral, DeepSeek-V3, Phi-3, SmolLM3 without active dropout) elide the redundant MLP tile pass during backward recomputation — running **2× MLP forwards total instead of 3×**. Layers where downstream norms or gates consume the MLP output (such as Gemma 2/3 `post_feedforward_layernorm` or MoE `shared_expert`) automatically keep the recomputed output so gradients stay exact across all architectures.

When full or selective checkpointing leaves spare VRAM on a GPU, `train.gradient_checkpointing_keep_layers: N` leaves the last `N` transformer layers uncheckpointed for a continuous memory/speed trade-off between checkpointed and uncheckpointed training (boundary offload automatically aligns its layer count with the checkpointed prefix).

The 16k forward + backward without checkpointing peaks at 58.6 GiB; offloading all of it would pin about 51 GiB of host memory and was not measured.

After torchtune's `OffloadActivations` (BSD-3) and the layer-wise CPU offload of Megatron-LM / Transformer Engine (Apache-2.0); re-implemented, no code copied.

---

## The optimization stack

### Gradient release (FORGE, [arXiv:2606.22932](https://arxiv.org/abs/2606.22932))

The standard training loop:

1. Forward: compute loss
2. Backward: compute ALL gradients (all live simultaneously in memory)
3. Optimizer step: read all gradients, update all weights
4. Zero gradients

Step 2 holds every gradient at once, although the optimizer processes them one tensor at a time.

Gradient release registers a hook on each parameter. The moment a gradient is computed during backward, the hook fires: it runs the optimizer step for that parameter, then frees the gradient. By the time backward finishes, all weights are updated and all gradients are gone.

Peak gradient memory: about one tensor (the largest trained parameter; for Qwen3.5-4B the embedding matrix, about 1.3 GB in bf16) instead of all of them (8 GB for 4B).

```yaml
memory:
  gradient_release: true
train:
  gradient_accumulation_steps: 1  # Required — can't accumulate freed grads
  per_device_batch_size: 4        # Use the freed memory for bigger batch
```

!!! note "The trade-off"
    Gradient release requires `gradient_accumulation_steps: 1`. But the memory it frees lets you increase the real batch size — so effective batch stays the same or increases.

### Lion 8-bit

AdamW keeps two fp32 buffers (momentum and variance): 8 bytes per parameter. Lion keeps one (momentum only, sign-based update): 4 bytes. With bitsandbytes 8-bit quantization (`lion8bit`): 1 byte.

The catch: every Lion update element has magnitude 1, so at the same learning rate Lion moves the weights more than AdamW. The [Lion paper](https://arxiv.org/abs/2302.06675) recommends a learning rate 3–10× *smaller* than AdamW's. `learning_rate` is passed to the optimizer as is.

```yaml
train:
  optimizer: lion8bit
  learning_rate: 3.0e-6   # vs ~1e-5 to 2e-5 for AdamW fine-tuning
```

### Hyperball ([arXiv:2606.16899](https://arxiv.org/abs/2606.16899))

In a Transformer, a weight matrix that sits between two normalization layers is *scale-invariant*: the loss depends on its direction, not its magnitude. Weight decay then acts mainly as an indirect control of the *angular* learning rate.

Hyperball makes this explicit. Each attention/MLP matrix is kept at its initial Frobenius norm $R$. The base optimizer only supplies a *direction* $u$, and every step moves the matrix by a fixed fraction of its norm:

$$
W \leftarrow R \cdot \operatorname{normalize}\!\big(W - \eta R \operatorname{normalize}(u)\big), \qquad \operatorname{normalize}(X) = \frac{X}{\lVert X \rVert_F}
$$

where $R$ is the matrix's norm at the first step, $u$ the base optimizer's update direction and $\eta$ the angular step (`train.hyperball_lr`, scaled by the LR schedule).
{: .pg-where }

$\eta$ is an **angular** step. The optimizer's scale and the gradient scale drop out, and weight decay is replaced by the constraint. See the [optimizer reference](../reference/optimizers.md#hyperball) for details.

The paper reports a 20–30% token-equivalent speedup at 1B+ scale, measured in pretraining with Muon. It is experimental and not independently reproduced. It also reports better LR transfer across scales. Memory cost: one snapshot bucket (≤1 GiB).

```yaml
train:
  hyperball: true
  hyperball_lr: 0.0    # 0 = calibrate each matrix to the base optimizer's first step
```

### Power-decay scheduler

[arXiv:2602.06797](https://arxiv.org/abs/2602.06797) derives LR schedules from functional scaling laws. In its model of pretraining, for capacity exponent $\beta > 3$, cosine saturates and power decay with $\gamma \approx 2\beta - 1 \approx 4$ does better (the schedule is in the [optimizer reference](../reference/optimizers.md#power_decay)). It has not been benchmarked in palingenesis for fine-tuning; cosine is the library default and the baseline to compare against.

```yaml
train:
  lr_scheduler: power_decay
```

### Models larger than the GPU: CPU offload

When the weights, gradients and optimizer state do not fit the GPU at all (an 8B model with fp32 master weights needs about 128 GB for them), keep them in host memory:

```yaml
parallel:
  cpu_offload: true          # parameters, gradients, optimizer state in pinned CPU memory
train:
  gradient_checkpointing: full
  optimizer: adamw_bf16      # with model.torch_dtype: bfloat16: halves the host memory (8 B/param)
```

On one GPU this runs FSDP2 over a process group of one rank (started for you, no `torchrun` needed), as `pgs rl` does with `train.cpu_offload`: each layer's weights are copied to the GPU for its forward and backward, gradients go back to the CPU, and the optimizer steps there. The GPU holds one layer's weights and the activations. Budget host RAM of about 16 B/param with fp32 weights and `adamw`, 8 B/param with bf16 weights and `adamw_bf16`, plus pinned staging. Each step moves the weights over PCIe twice and the gradients once, so throughput is far below an in-GPU run: use it when nothing else fits (`pgs fit` tries it last). A run on one process with offload trains to the same weights as without (`tests/test_single_gpu_offload.py`, CPU). Measure it on your machine with `pgs fit --config my.yaml`, which reports its peak and tokens/s next to the other settings.

### Attention kernels on Hopper and Blackwell

With `attn_implementation: sdpa` (the default) every attention call, packed variable-length rows and SeCO chunks included, runs torch's built-in FlashAttention-2 kernel. On Hopper (H100, H200) FlashAttention-3 and on Blackwell (B200, B300) FlashAttention-4 are faster at long sequences (the FlashAttention-3 paper, [arXiv:2407.08608](https://arxiv.org/abs/2407.08608), reports 1.5-2x the forward speed of FlashAttention-2 on H100; palingenesis has not measured either). torch can put either behind the same ops, so nothing else in the trainer changes:

```yaml
model:
  attn_implementation: sdpa
  flash_kernel: auto    # FA3 on Hopper, FA4 on Blackwell, when installed; otherwise the built-in kernel
```

At startup the chosen kernel runs a forward and backward of dense and variable-length attention on the model's head shape next to the built-in kernel; `auto` keeps the built-in kernel when a package is missing or the check fails, an explicit `fa3` / `fa4` stops with a config error instead. The log line `attention: ... flash kernel: fa3` says which one trains. Measure the gain on your GPU and model before a long run:

```bash
python scripts/bench_attention.py --model <model> --seqs 4096,16384,65536   # attention alone, fwd + bwd
python scripts/bench_attention.py --model <model> --e2e --seq 16384          # the whole model
```

`flash_attention_3` and `flash_attention_4` are also accepted as `attn_implementation` (transformers' own flash path, like `flash_attention_2`).

---

## Which config for which GPU

| GPU | VRAM | Config | Batch × sequence |
|-----|------|--------|-------------|
| A100-40GB | 40 GB | `qwen35_4b/a100_40gb.yaml` | 2 × 2048 |
| A100-80GB | 80 GB | `qwen35_4b/a100_80gb.yaml` | 4 × 4096 |
| H100-80GB | 80 GB | `qwen35_4b/h100_80gb.yaml` | 8 × 8192, FP8 |
| B200 | 192 GB | `qwen35_4b/b200.yaml` | 32 × 8192 |

Check any of them on your GPU with `pgs profile --config <config> --measure` before a long run. For a GPU not in the table (a 24 GB card, say), start from the closest config and let `pgs fit --config <config> --gpu 24` find the setting that fits.

---

## Running

```bash
./run.sh configs/qwen35_4b/a100_80gb.yaml
```

The `run.sh` script auto-detects your GPU count and launches appropriately. For single GPU, it's equivalent to:

```bash
torchrun --standalone --nproc_per_node=1 -m palingenesis.train --config configs/qwen35_4b/a100_80gb.yaml
```

!!! note "First step is slow (30-60 seconds)"
    `torch.compile` traces the computation graph on the first forward pass (and once more for each new batch shape early on). Don't cancel because step 1 looks frozen — it's compiling.

---

## What to expect

Console output:

```
step=50 loss=2.3412 lr=4.50e-05 tok/s=6102 grad_norm=1.412 dt=1.20s total=3000 left=59m00s
step=100 loss=1.8931 lr=4.50e-05 tok/s=6234 grad_norm=1.127 dt=1.20s eval=1.9204 total=3000 left=58m30s
step=150 loss=1.6705 lr=4.40e-05 tok/s=6180 grad_norm=0.981 dt=1.20s total=3000 left=57m10s
```

(illustrative values; other fields, such as `ce=`, `entropy=` or `moe[...]`, appear when the features that produce them are on)

- `tok/s` — training throughput (tokens processed per second)
- `grad_norm` — gradient norm before clipping. Its scale depends on the model and the loss; judge it against the run's own recent values. `pgs monitor` does that.
- `eval` — validation loss (appears every `eval_every` steps, and once as `step=0 eval=... (before training)`)
- `eval_sources=name:loss,...` — with per-source eval sets (`data.eval_sources`), each source's loss follows the composite `eval`, so a regression on one source shows in the plain log ([per-capability eval](data.md#per-capability-eval-eval_sources))
- `dt` — wall-clock per step. Should be stable; spikes indicate GC stalls.
- `total`, `left` — the number of steps and the time left, evaluations and checkpoints included; `~` when the number of steps is an estimate

Healthy training: loss decreases smoothly, grad_norm is stable, tok/s is constant.

---

## When things go wrong

| What you see | What's happening | What to do |
|------|------|------|
| Loss=NaN on step 1 | LR way too high | Divide `learning_rate` by 10 |
| Loss decreases then spikes | Bad batch hit | Normal (<1% of steps). If >5%, filter data. |
| Loss flat for 100+ steps early on | LR too low or all data is easy | Increase LR 2× (a slow decrease after the initial drop is normal) |
| OOM crash | Batch too big or seq too long | Reduce `per_device_batch_size` by 1, or run `pgs fit` for the fastest setting that fits |
| Throughput far below expectations | No compilation, no packing, or data loading | `model.compile: true`, `data.packing: true`, more `data.num_workers` |
| "SPIKE SKIPPED" in logs | Anomalous gradient detected | Palingenesis handled it. Investigate if frequent. |

!!! tip "The best debugging tool"
    ```bash
    pgs inspect --config your_config.yaml --num_samples 3
    ```
    This shows you exactly what the model sees: tokenized text, which tokens have loss, how masking works. Most "loss not decreasing" issues are data masking bugs.
