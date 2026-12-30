# Multi-GPU Training

*What actually happens when you add GPUs — and why convergence speed doesn't scale linearly.*

---

## The trade-off you're making

Adding GPUs gives you two things: more memory (model sharding) and more throughput (data parallelism). But it costs you communication time — every forward and backward now involves all-gathers and reduce-scatters across a PCIe/NVLink fabric.

More GPUs usually raise throughput, but not in proportion, and for a small model on a slow interconnect the communication can eat most of the gain. The question is which configuration is the most efficient for *your* model, *your* hardware and *your* convergence target.

---

## How FSDP2 works (and why per-layer sharding matters)

FSDP2 takes your model's parameters and distributes them across GPUs. Each GPU holds 1/N of every parameter. During forward, an all-gather reconstructs the full parameter for each layer just before it's used. During backward, a reduce-scatter sends gradient shards back.

The key insight: if you wrap the *entire model* as one FSDP unit, all parameters must be gathered at once (defeating the purpose). Instead, palingenesis wraps each transformer layer individually. This means:

- During forward: only one layer's parameters are fully materialized at a time
- Communication for layer N overlaps with computation of layer N-1
- Peak memory = model/N + one full layer + activations

This is how communication overlaps with compute: each layer is an independent unit, so the all-gather for the next layer can start while the current layer is still computing.

```yaml
parallel:
  strategy: auto               # auto | fsdp | hsdp | ddp
  fsdp: true
  reshard_after_forward: true  # the default: free each layer's gathered weights after its forward (less memory,
                               # one more all-gather in the backward); false keeps them (more memory, less traffic)
  reduce_dtype: float32        # float32 (exact accumulation) or bfloat16 (halves gradient comms bandwidth)
```

### Choosing a data-parallel strategy (`parallel.strategy`)

- **`auto` (default):** respects `parallel.fsdp`; picks `ddp` for LoRA runs that fit on a single GPU, `hsdp` across multi-node runs (`nnodes > 1`), and `fsdp` otherwise.
- **`ddp` (`DistributedDataParallel`):** keeps the base weights replicated with zero weight AllGathers. Best for LoRA and small models on PCIe multi-GPU machines (e.g. 2× RTX 5090), where FSDP AllGathers of frozen base weights would otherwise bottleneck PCIe.
- **`fsdp` (FSDP2):** shards parameters, gradients, and optimizer states across all ranks.
- **`hsdp` (2D FSDP2):** shards inside each node (fast NVLink) and replicates across nodes (slower InfiniBand/Ethernet).

Setting `parallel.reduce_dtype: bfloat16` halves gradient reduction bandwidth across FSDP2, HSDP, and DDP.

### Float8 recipes (`memory.float8_recipe`)

When `memory.float8_training: true`, `memory.float8_recipe` selects the scaling recipe: `auto` (selects `mxfp8` on Blackwell SM100+ when TorchAO supports it, otherwise `rowwise`), `rowwise`, `tensorwise`, or `mxfp8`.

---

## The optimizer changes (and why)

On a single GPU with gradient release, memory is the constraint. You use Lion8bit (minimal state) and fuse the step into backward (zero gradient memory).

With FSDP the model state is split across N GPUs, so memory is often less tight and the constraint can shift to *convergence speed*. Optimizers that aim at more progress per step become an option:

**Muon** — steepest descent under the spectral norm. Instead of treating each parameter as an independent scalar (like AdamW), Muon treats entire weight matrices as geometric objects. It orthogonalizes the momentum with five Newton-Schulz iterations of an odd quintic polynomial (Polar Express coefficients; rectangular matrices iterate on their Gram matrix), an approximation of the polar factor $UV^\top$ of its SVD, and updates in that direction. Reported faster than AdamW per step in pretraining; not benchmarked in palingenesis for fine-tuning.

**+ MONA** — before Muon orthogonalizes the momentum, MONA enriches it with curvature information. The gradient difference $G_k - G_{k-1}$ is approximately $H\,\Delta\theta$ — the Hessian times the parameter change. This points *away from sharp minima*. MONA accumulates these differences as an EMA and adds them to the gradient before orthogonalization.

**+ Hyperball** — after the optimizer updates the weights, Hyperball projects them back to their initial Frobenius norm. This removes the radial component of the update (which is meaningless for scale-invariant layers) and keeps only the angular movement. The optimizer now only changes *direction*, not magnitude.

The composition:

gradient → **MONA** (add curvature) → **Muon** (orthogonalize) → step → **Hyperball** (project to sphere)
{: .pg-flow }

Each stage operates on a different aspect of the update. The combination runs, but has not been benchmarked against AdamW for fine-tuning: treat it as experimental.

```yaml
train:
  optimizer: muon
  hyperball: true
  mona: true
  mona_beta_a: 0.975
  mona_lite: true
```

---

## Launch

```bash
./scripts/train_multi_gpu.sh configs/qwen35_4b/a100_80gb_multigpu.yaml
```

Or specify GPU count:

```bash
NGPUS=4 ./scripts/train_multi_gpu.sh configs/qwen35_4b/a100_80gb_multigpu.yaml
```

Direct torchrun equivalent:

```bash
torchrun --standalone --nproc_per_node=8 \
    -m palingenesis.train --config configs/qwen35_4b/a100_80gb_multigpu.yaml
```

---

## Why scaling is sublinear

Scaling is sublinear. Where the overhead goes:

1. **All-gather latency**: even with NVLink, gathering each layer's parameters takes time that can't fully overlap
2. **Reduce-scatter**: sending gradient shards back after backward
3. **Synchronization**: all ranks must finish each micro-batch before the next starts. The slowest rank (stochastic — depends on data) gates everyone.

You can reduce #3 by increasing the batch size per GPU (more compute per communication event). The A100 80 GB configs do this: `qwen35_4b/a100_80gb_multigpu.yaml` uses `per_device_batch_size: 8` against 4 in the single-GPU `a100_80gb.yaml`.

---

## Loss normalization (why it matters for correctness)

Each GPU processes different data. With packing, most sequences are fully packed — but at epoch boundaries or with variable-length documents, different GPUs can have different numbers of valid (non-masked) tokens.

If each GPU divides its loss by its *local* valid count, the gradient scale differs per GPU. FSDP's reduce-scatter averages gradients across ranks. The result: ranks with more padding tokens get disproportionate influence.

Palingenesis fixes this by all-reducing the valid token count *before* dividing:

```python
global_valid = local_valid.clone()
dist.all_reduce(global_valid, op=dist.ReduceOp.SUM)
loss = sum_of_token_losses / global_valid
```

Now every rank's loss contributes proportionally to how many real tokens it processed. This seems like a detail — but getting it wrong means your multi-GPU run converges to a different (worse) solution than single-GPU on the same data.

---

## Mixture-of-Experts models

FSDP gathers every layer's weights on every rank, and in a MoE model most of them are experts a token never uses.
`parallel.expert_parallel: true` keeps each rank's share of the experts in place and exchanges tokens instead
(experimental). Router balancing measures the expert load over all ranks either way. See
[Mixture-of-Experts Models](moe.md).

---

## Context Parallel

Context parallelism helps when one sequence's activations do not fit on one GPU even with full activation checkpointing (`pgs fit` tells you where that limit is for your model). It splits every sequence over a group of GPUs:

```yaml
parallel:
  strategy: auto               # uses 3D HSDP+CP across nodes (dp_shard x cp inside NVLink)
  fsdp: true                   # required: FSDP/HSDP sums gradients across the CP group
  context_parallel: true
  cp_degree: 4                 # GPUs per sequence; 0 (default): capped to local GPUs per node (stays on NVLink)
  cp_rotate_method: allgather  # allgather | ring | ulysses
  reduce_dtype: bfloat16       # optional: halves both FSDP/HSDP and CP K/V gradient traffic
```

With 8 GPUs and `cp_degree: 4` the mesh is 2 (data) x 4 (context). Each group of 4 GPUs reads the same rows and holds a quarter of each. On a single node FSDP shards parameters over all 8 ranks; across multiple nodes with `strategy: hsdp` (or `auto` when `local_world_size % cp_degree == 0`), palingenesis builds a **3-D `(dp_replicate, dp_shard, cp)` mesh** so both FSDP sharding (`dp_shard`) and context parallelism (`cp`) stay inside each node's NVLink domain while `dp_replicate` replicates across nodes. Context parallelism also composes with `parallel.expert_parallel: true` on MoE models (under 1-D FSDP).

### Choosing `parallel.cp_rotate_method`

Palingenesis supports three exact context-parallelism schedules. All three produce the exact same loss and gradients as an unsplit sequence:

| Method | Layout | Attention K/V memory | Overlap & communication | Packing (`data.packing: true`) | Special capabilities |
|---|---|---|---|---|---|
| **`allgather`** (default) | Head-tail ($2c$ chunks) | $O(T)$ transient K/V per layer | All-gather K/V in fwd; reuses gathered K/V during `full` GC recompute (-33% gathers); fused `reduce_dtype` reduce-scatter in bwd | No | P2P sliding-window halo exchange (`window - 1 <= chunk`, 0 full gathers); Gated DeltaNet state passing |
| **`ring`** | Head-tail ($2c$ chunks) | **$O(T / c)$** K/V & dK/dV | Async P2P ring (`batch_isend_irecv`) with $(c-1)/c$ comm/compute overlap in both fwd and bwd; 0 wasted causal blocks | No | Lowest K/V memory at ultra-long sequences; MLA (`D_k != D_v`) support |
| **`ulysses`** | Contiguous ($c$ chunks) | $O(T)$ over $H / c$ heads | Single fused sequence↔head `all_to_all_single` per attention layer (no backward K/V re-gather) | **Yes** (varlen `cu_seq_lens_q/k`) | **Native 1×-width Gated DeltaNet** (zero state gather); Gemma 2/3 logit soft-capping & sliding windows; MHA, GQA, and extreme GQA ($H_{kv} < c$) / MQA |

How to choose:

- Start with **`allgather`** for dense unpacked sequences when K/V fits comfortably (especially with GQA or sliding-window models where the P2P halo skips full-sequence gathers).
- Switch to **`ring`** when full-sequence K/V buffers become a memory bottleneck or when you want forward and backward communication overlapped with FlashAttention compute.
- Switch to **`ulysses`** whenever you need **`data.packing: true`**, **Gemma 2/3 attention soft-capping**, or **hybrid Gated DeltaNet models** at high `cp_degree` (each rank holds the full sequence for its share of heads, so DeltaNet runs at native 1× width with zero state gathering). Ulysses requires `cp_degree` to divide `num_attention_heads` (and `linear_num_value_heads` on Gated DeltaNet models).

**Computation (`allgather` / `ring`).** Embeddings, MLPs, norms and the loss are computed per token, so each GPU runs them on its own tokens. Attention needs the whole sequence:

- Under **`allgather`**, every attention layer all-gathers the sequence's K/V from the group, attends its own queries causally using global positions, and reduce-scatters K/V gradients in `parallel.reduce_dtype` (default `float32`). Under `train.gradient_checkpointing: full`, the gathered K/V from backward recomputation is reused immediately by the layer's backward pass, eliminating the third K/V all-gather per layer.
- Under **`ring`**, K/V blocks rotate around the CP group asynchronously via P2P transfers while each rank computes causal sub-blocks and merges them via exact online log-sum-exp, keeping K/V and dK/dV memory strictly $O(T/c)$.
- Under **`ulysses`**, an all-to-all transposes `(seq/c, H)` into `(seq, H/c)` before attention and back afterward, so standard causal or packed variable-length attention runs locally on the full sequence for each rank's heads.

The result is exact: loss and gradients equal those of the unsplit sequence. The tests verify all three modes (including packed varlen Ulysses, sliding-window halo, Gated DeltaNet, 3-D HSDP+CP, and CP+EP) across multiple ranks.

**Layout.** Under `allgather` and `ring`, each sequence is cut into $2c$ chunks, where $c$ is `cp_degree`, and GPU $r$ holds chunks $r$ and $2c - 1 - r$ (head-tail load balancing) so every GPU does equal causal attention work. Rows are right-padded to a multiple of $2c$ (or $c$ for `ulysses`, which uses contiguous slices because every rank attends over the full sequence). Padding carries no label, and labels are shifted on the whole row before sharding so cross-boundary tokens keep their targets.

<figure class="pg-figure">
<div class="pg-figure__canvas">
<svg class="pg-fig" viewBox="0 0 700 270" role="img" aria-labelledby="fig-cp-title fig-cp-desc">
<title id="fig-cp-title">Context parallelism with 8 GPUs and cp_degree 4: a 2 by 4 mesh and the head-tail layout of one sequence</title>
<desc id="fig-cp-desc">Left: 8 GPUs form a mesh of 2 data-parallel groups by 4 context ranks; the 4 GPUs of a group read the same rows. Right: each sequence is cut into 8 chunks, numbered 0 to 7. Context rank r holds chunks r and 7 minus r: rank 0 holds 0 and 7, rank 1 holds 1 and 6, rank 2 holds 2 and 5, rank 3 holds 3 and 4. In every attention layer each rank all-gathers the K/V of all chunks and attends its own queries causally, so every rank attends to 9 key chunks in total.</desc>
<text class="t-label" x="10" y="20">mesh · 2 data × 4 context</text>
<text class="t-muted t-small" x="10" y="78">data 0</text>
<rect class="box" x="62" y="58" width="30" height="30" rx="3"/>
<text class="t-mono" x="77" y="77" text-anchor="middle">0</text>
<rect class="box" x="98" y="58" width="30" height="30" rx="3"/>
<text class="t-mono" x="113" y="77" text-anchor="middle">1</text>
<rect class="box" x="134" y="58" width="30" height="30" rx="3"/>
<text class="t-mono" x="149" y="77" text-anchor="middle">2</text>
<rect class="box" x="170" y="58" width="30" height="30" rx="3"/>
<text class="t-mono" x="185" y="77" text-anchor="middle">3</text>
<text class="t-muted t-small" x="10" y="124">data 1</text>
<rect class="box" x="62" y="104" width="30" height="30" rx="3"/>
<text class="t-mono" x="77" y="123" text-anchor="middle">0</text>
<rect class="box" x="98" y="104" width="30" height="30" rx="3"/>
<text class="t-mono" x="113" y="123" text-anchor="middle">1</text>
<rect class="box" x="134" y="104" width="30" height="30" rx="3"/>
<text class="t-mono" x="149" y="123" text-anchor="middle">2</text>
<rect class="box" x="170" y="104" width="30" height="30" rx="3"/>
<text class="t-mono" x="185" y="123" text-anchor="middle">3</text>
<text class="t-muted t-small" x="62" y="46">context rank r</text>
<path class="line-quiet" d="M58,54 H204 V92 H58 Z"/>
<text class="t-muted t-small" x="10" y="176">One data group reads</text>
<text class="t-muted t-small" x="10" y="191">the same rows; its 4 GPUs</text>
<text class="t-muted t-small" x="10" y="206">split each sequence.</text>
<text class="t-muted t-small" x="10" y="226">FSDP shards the</text>
<text class="t-muted t-small" x="10" y="241">parameters over all 8.</text>
<line class="rule" x1="226" y1="14" x2="226" y2="256"/>
<text class="t-label" x="244" y="20">one sequence · 2 × cp_degree = 8 chunks</text>
<rect class="box" x="290" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="310.0" y="48" text-anchor="middle">0</text>
<rect class="box" x="334" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="354.0" y="48" text-anchor="middle">1</text>
<rect class="box" x="378" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="398.0" y="48" text-anchor="middle">2</text>
<rect class="box" x="422" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="442.0" y="48" text-anchor="middle">3</text>
<rect class="box" x="466" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="486.0" y="48" text-anchor="middle">4</text>
<rect class="box" x="510" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="530.0" y="48" text-anchor="middle">5</text>
<rect class="box" x="554" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="574.0" y="48" text-anchor="middle">6</text>
<rect class="box" x="598" y="32" width="40" height="24" rx="2"/>
<text class="t-mono" x="618.0" y="48" text-anchor="middle">7</text>
<text class="t-muted t-small" x="290" y="74">sequence order →</text>
<text class="t-small" x="244" y="113">r = 0</text>
<rect class="box-accent" x="290" y="96" width="40" height="24" rx="2"/>
<text class="t-mono" x="310.0" y="112" text-anchor="middle">0</text>
<rect class="box-quiet" x="334" y="96" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="378" y="96" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="422" y="96" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="466" y="96" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="510" y="96" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="554" y="96" width="40" height="24" rx="2"/>
<rect class="box-accent" x="598" y="96" width="40" height="24" rx="2"/>
<text class="t-mono" x="618.0" y="112" text-anchor="middle">7</text>
<text class="t-muted t-small" x="648" y="113">1 + 8</text>
<text class="t-small" x="244" y="147">r = 1</text>
<rect class="box-quiet" x="290" y="130" width="40" height="24" rx="2"/>
<rect class="box-accent" x="334" y="130" width="40" height="24" rx="2"/>
<text class="t-mono" x="354.0" y="146" text-anchor="middle">1</text>
<rect class="box-quiet" x="378" y="130" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="422" y="130" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="466" y="130" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="510" y="130" width="40" height="24" rx="2"/>
<rect class="box-accent" x="554" y="130" width="40" height="24" rx="2"/>
<text class="t-mono" x="574.0" y="146" text-anchor="middle">6</text>
<rect class="box-quiet" x="598" y="130" width="40" height="24" rx="2"/>
<text class="t-muted t-small" x="648" y="147">2 + 7</text>
<text class="t-small" x="244" y="181">r = 2</text>
<rect class="box-quiet" x="290" y="164" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="334" y="164" width="40" height="24" rx="2"/>
<rect class="box-accent" x="378" y="164" width="40" height="24" rx="2"/>
<text class="t-mono" x="398.0" y="180" text-anchor="middle">2</text>
<rect class="box-quiet" x="422" y="164" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="466" y="164" width="40" height="24" rx="2"/>
<rect class="box-accent" x="510" y="164" width="40" height="24" rx="2"/>
<text class="t-mono" x="530.0" y="180" text-anchor="middle">5</text>
<rect class="box-quiet" x="554" y="164" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="598" y="164" width="40" height="24" rx="2"/>
<text class="t-muted t-small" x="648" y="181">3 + 6</text>
<text class="t-small" x="244" y="215">r = 3</text>
<rect class="box-quiet" x="290" y="198" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="334" y="198" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="378" y="198" width="40" height="24" rx="2"/>
<rect class="box-accent" x="422" y="198" width="40" height="24" rx="2"/>
<text class="t-mono" x="442.0" y="214" text-anchor="middle">3</text>
<rect class="box-accent" x="466" y="198" width="40" height="24" rx="2"/>
<text class="t-mono" x="486.0" y="214" text-anchor="middle">4</text>
<rect class="box-quiet" x="510" y="198" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="554" y="198" width="40" height="24" rx="2"/>
<rect class="box-quiet" x="598" y="198" width="40" height="24" rx="2"/>
<text class="t-muted t-small" x="648" y="215">4 + 5</text>
<text class="t-muted t-small" x="696" y="88" text-anchor="end">key chunks</text>
<rect class="box-accent" x="244" y="236" width="14" height="12" rx="2"/><text class="t-small" x="264" y="246">chunks the rank holds (its queries, K/V, labels)</text>
<rect class="box-quiet" x="244" y="254" width="14" height="12" rx="2"/><text class="t-small" x="264" y="264">K/V all-gathered in each attention layer, not kept for backward</text>
</svg>
</div>
<figcaption>Context parallelism with 8 GPUs and <code>cp_degree: 4</code>. Rank <em>r</em> holds chunks <em>r</em> and 7 − <em>r</em>, so with causal attention every rank attends to the same number of key chunks (right column).</figcaption>
</figure>

**Normalisation.** The loss is the sum over every GPU's tokens divided by the global count of trained tokens. The logged `train/loss` is summed over the context-parallel group. Evaluation is split the same way.

**Supported layers:**

| Layer | Status |
|---|---|
| Full causal attention (Llama, Qwen2/3, Mistral, Gemma 3 global layers) | Supported across `allgather`, `ring`, and `ulysses`. Fused flash kernel on CUDA (bf16 / fp16), exact math kernel otherwise. |
| Sliding-window attention (Gemma 3 local layers, Qwen3 / Mistral windows) | Supported. Under `allgather`, uses P2P boundary halo exchange (0 full gathers) whenever `sliding_window - 1 <= chunk_size`; native sliding-window attention under `ulysses`. |
| Attention logit soft-capping (Gemma 2 / 3) | Supported under `cp_rotate_method: ulysses`; refused under `allgather` / `ring`. |
| Gated DeltaNet linear attention and its causal convolution (Qwen3.5, Qwen3.5-MoE, Qwen3-Next) | Supported. Under `ulysses`, runs at native 1× width over each rank's heads with P2P conv1d halo (works with `data.packing: true`). Under `allgather` / `ring`, uses exact state passing (below). |
| Other recurrent / linear-attention layers (Mamba, OLMo hybrid's Gated DeltaNet, other short convolutions) | Refused at startup. |
| Chunked attention (Llama 4), attention sinks, ALiBi | Refused. |
| `data.packing: true` | Supported with `cp_rotate_method: ulysses`; refused with `allgather` / `ring`. |
| Left padding, DPO, SeCO | Refused by config validation or at the first batch. |

**Linear attention (`allgather` / `ring` state passing).** A Gated DeltaNet layer carries a state $S$ (per head, key dim $\times$ value dim) along the sequence:

$$
S_t = A_t S_{t-1} + B_t, \qquad A_t = g_t \left(I - \beta_t k_t k_t^{\top}\right), \qquad B_t = \beta_t k_t v_t^{\top}
$$

where $k_t$, $v_t$ are the token's key and value, $g_t$ its decay gate and $\beta_t$ its write strength. Over a chunk, the final state and the outputs are therefore affine in the state entering it. Each GPU:

- runs the layer's kernel on its chunks with the values extended by zero columns and initial state $[\,0 \mid I\,]$ — except on rank 0's first chunk (where the entering state is identically zero, so it runs at native 1× value width) and skipping the outgoing state computation on the final chunk $2c - 1$;
- all-gathers each chunk's $(A, B)$ (one collective per layer, as in LASP-2, [arXiv:2502.07563](https://arxiv.org/abs/2502.07563), here with the matrix transitions of the delta rule), composes the entering state in sequence order, and corrects its outputs in the layer's compute dtype.

The backward is autograd through the composition and the kernel; the gathered states' gradients are reduce-scattered back to the GPUs that own those chunks. The short causal convolution in front of the delta rule exchanges only the $\text{kernel} - 1$ boundary tokens with its neighbor rank via P2P halo transfer and passes them directly as `initial_states` to `causal_conv1d_fn` when supported (avoiding full-chunk concatenation copies). Under `cp_rotate_method: ulysses`, Gated DeltaNet avoids state passing altogether: after an all-to-all across heads, each rank runs the standard 1×-width DeltaNet kernel across the full sequence (including packed `cu_seqlens`) for its share of heads.

Gated DeltaNet: [arXiv:2412.06464](https://arxiv.org/abs/2412.06464); the chunkwise delta rule: [arXiv:2406.06484](https://arxiv.org/abs/2406.06484). flash-linear-attention ships a context-parallel path of its own (`fla.ops.cp`, single varlen rows); palingenesis's paths use only the public kernel, so they work with any batch size, on the torch fallback, and across all CP methods.

A runtime check backs up the startup checks. Under context parallelism every decoder layer must have run its sequence mixer through it in each forward (attention, or both the convolution and the delta rule of a Gated DeltaNet layer), or the step raises. A model whose layers bypass transformers' attention interface therefore fails loudly instead of silently attending within one GPU's slice.

**Placement and cost.** Keep the context-parallel group within a node (NVLink). When `cp_degree: 0` (the default), palingenesis caps `cp_degree` to `LOCAL_WORLD_SIZE` (picking the largest divisor within a single node rather than assuming 8 GPUs per node), so 2-GPU or 4-GPU nodes never silently span CP across InfiniBand. Across multiple nodes, `strategy: hsdp` (or `auto`) builds a 3-D `(dp_replicate, dp_shard, cp)` mesh so both FSDP sharding and CP traffic stay on intra-node NVLink. Under `allgather`, communication is not overlapped with attention (use `ring` to overlap P2P K/V transfers with compute, or `ulysses` for a single all-to-all without backward K/V re-gathers).

For a single GPU, see [Single GPU](single-gpu.md#choosing-a-single-gpu-memory-stack) (`full` checkpointing + `tiled_mlp` + boundary `activation_offload` + `cache_attention_outputs`, and [SeCO](long-sequences.md) for hybrid models or unified memory at extreme lengths).

---

## Tensor and pipeline parallelism

FSDP2 alone gathers every layer whole on every GPU and keeps a whole micro-batch's activations per GPU. Past a
point (a 70B layer, 32B at long sequences, or a node count where FSDP's all-gathers dominate) split the layers
themselves:

```yaml
parallel:
  fsdp: true            # required: FSDP2 is the data-parallel dimension (it shards nothing when it has one rank)
  tp_degree: 4          # tensor parallel: heads / MLP columns of every layer over 4 GPUs of a node
  pp_degree: 2          # pipeline parallel: the layers in 2 stages
  pp_schedule: 1f1b     # gpipe | 1f1b | interleaved_1f1b | looped_bfs | interleaved_zero_bubble | zbv | dualpipev
  pp_microbatches: 4    # per train.per_device_batch_size rows (must divide it); 0 = one row each
```

`torchrun --nproc_per_node 8` with this config runs a 2 (pp) x 1 (dp) x 4 (tp) mesh; 16 GPUs make it 2 x 2 x 4.
The mesh is pp x dp x cp x tp, outermost first: a tensor-parallel group is consecutive ranks (one node's
NVLink), pipeline stages cross nodes. `tp_degree x pp_degree (x cp_degree)` must divide the number of
processes; the rest is data parallel.

**Supported models.** Tensor parallelism: Llama, Mistral, Qwen2, Qwen3, Qwen3-MoE, Qwen3.5 and Gemma, Gemma 2,
Gemma 3 (`model_type` `llama`, `mistral`, `qwen2`, `qwen3`, `qwen3_moe`, `qwen3_5`, `gemma`, `gemma2`, `gemma3`
and their text-only variants). Pipeline parallelism: the same without Gemma and Gemma 2 (their backbones rescale
the embeddings in a way every stage would repeat). Other models are refused at startup with the list.

**Tensor parallelism** (`palingenesis.tensor_parallel`, on `torch.distributed.tensor.parallel`):

- Attention: q / k / v column-parallel, o row-parallel, each rank holds `heads / tp` query and K/V heads
  (q_norm / k_norm per head, weights shared). MLP: gate / up column-parallel, down row-parallel.
- Sequence parallelism between the blocks: the residual stream and the norms are split along the sequence; each
  block starts with one all-gather and ends with one reduce-scatter (2 + 2 per layer and direction, nothing
  else). Activation memory per GPU is about 1 / tp.
- Qwen3.5 Gated DeltaNet layers are split by heads as well (transformers' own tensor-parallel plan leaves them
  whole): key and value heads, the short convolution's channels and the decay parameters follow their heads,
  and the gated norm's weight is shared. The fused q / k / v projection and the convolution are stored rank by
  rank, so each GPU's slice is exactly what transformers' forward expects for its heads (no copy at run time).
  vLLM shards these layers by heads the same way at load time.
- Qwen3-MoE: every rank routes the whole sequence and runs `moe_intermediate_size / tp` columns of every expert
  (expert tensor parallelism); the router is replicated, and router balancing counts every token once.
- The embeddings, the final norm and the output head are **not** split: each rank applies them to its own
  `1 / tp` of the sequence, and FSDP2 shards them over the data x tensor ranks. The loss therefore runs
  unchanged, with every backend (chunked cross-entropy, Cut Cross-Entropy, plain cross-entropy, the gated
  objectives, per-token weights): each rank computes `1 / tp` of the logits, which is what a vocabulary-parallel
  cross-entropy (Megatron's, torchtitan's `loss_parallel`) saves too, without a custom softmax that the fused
  kernels cannot use. The price is one all-gather of the embeddings and head per step (FSDP's, overlapped).
- Rows are padded to a multiple of `tp_degree` tokens (packed rows get a padding document), so any length works.
- Liger's fused norm / SwiGLU / RoPE kernels take plain tensors, and the split norms run on DTensors: they are
  not applied under tensor parallelism (logged); `model.compile: true` fuses the same operations.
- `async_tp: true` (with `model.compile: true`) lets inductor split each all-gather / reduce-scatter and the
  matmul next to it into chunks over symmetric memory (torch's micro-pipelined TP, as torchtitan). H100-class
  GPUs with NVLink; not checked on A100.

**Pipeline parallelism** (`palingenesis.pipeline_parallel`, on `torch.distributed.pipelining`):

- The layers are split into `pp_degree x stages_per_rank` stages, the embeddings and the head counting as
  `pp_first_stage_less_layers` / `pp_last_stage_less_layers` layers (torchtitan's balancing). Looped schedules
  place stages `r, r + pp, ...` on rank `r`; zbv / dualpipev place them in a V.
- Each stage runs transformers' own forward with the other stages' layers replaced by parameter-less stand-ins,
  so rotary embeddings, packed masks and per-layer choices (Qwen3.5's linear / full attention, Gemma3's sliding
  windows) are computed exactly as without pipelining, and parameter names stay the model's own.
- The last stage computes the loss (chunked, CCE or plain cross-entropy) with the step's global token count.
- Every pipeline micro-batch has the same shape: rows are padded to `data.max_seq_length` (use `data.packing`
  to fill them). Gradient accumulation works as usual; each accumulation step runs the whole schedule, and the
  gradients are reduced at its end.
- Evaluation walks the stages forward only (any schedule).
- torch 2.11 and later are supported.
- Stage layers stay gathered between micro-batches (FSDP `reshard_after_forward: false` for them, as
  torchtitan): one all-gather per step instead of one per micro-batch.

**Checkpoints.** Sharded (DCP) checkpoints name every parameter as the model does. A pipelined run resumes
with another `pp_degree` or without pipelining, and the reverse. The rank-by-rank parameters of tensor
parallelism (Gated DeltaNet q / k / v and convolution, MoE gate / up) need the same `tp_degree` to resume:
the run checks it and refuses another one, instead of loading scrambled weights. The exported model
(`final/`, `best/model`) is always plain HF format: the exports gather every rank's shards, restore the
checkpoint layout, and the stages' parts are joined on rank 0.

### What composes with what

| | tensor parallel | pipeline parallel |
|---|---|---|
| FSDP2 data parallel (dp) | yes (dp x tp) | yes (pp x dp, pp x dp x tp) |
| context parallel | no (not validated: the sequence would be split twice; use one of the two) | no |
| expert parallel | no (an expert cannot have both layouts) | no |
| packing | yes | yes (per micro-batch) |
| activation checkpointing (full / selective), compile | yes | yes |
| losses: chunked CE, CCE, plain CE, per-token weights, observation loss | yes | yes (last stage) |
| DFT / DEFT / CADFT / InfoSFT | yes | no |
| MoE router balancing | yes (counts tokens once) | no (set `moe.balance: false`) |
| tied embeddings (Qwen3-0.6B, Qwen3.5-0.8B) | yes | no: the embeddings and the head live on different stages |
| DPO, off-policy distillation, SeCO, multimodal, float8, CPU offload, gradient release | no | no |
| Muon, AdaGC, Hyperball, MONA, Schedule-Free | no | no |
| activation offload (`memory.activation_offload`), fused optimizer (`train.fused_optimizer`) | no (refused by the config: both are validated on one process only; FSDP2 data parallel alone takes them by design) | no |
| `data.eval_sources` | no | no |
| EMA, base merge | no (their weight copies are plain tensors) | no |
| LoRA and plugins that wrap layers | refused at startup (the plan names every module it splits) | refused |
| `pgs rl`, `pgs distill` (OPD) | not yet: their trainers shard with FSDP2 only | not yet |

Everything marked no is rejected by configuration validation (or at startup, for what depends on the model)
with the reason. DPO and distillation need sequence log-probabilities / teacher targets split the same way;
SeCO and multimodal run a plain module; RL's policy side would also need the rollout engine's weight sync from
the split layout.

**Sizing.** `pgs profile --config ... --world_size 16` adds one rank's share of the memory under the config's
`tp_degree` / `pp_degree` (weights, optimizer and gradients split; activations divided by tp and held for the
micro-batches a stage keeps in flight).

**Checking and measuring.** `scripts/gpu_checks/tp_pp.sh` checks the tensor-parallel and pipeline plans against
the plain model (loss and every parameter's gradient), in float32 with tight tolerances and in bf16 against the
plain bf16 model's own distance from float32. `scripts/bench_parallel.py` measures tokens/s, MFU and peak memory of
FSDP, TP and PP layouts on a multi-GPU node (random weights from the model's config: 8B to 72B without downloads).

**Use `model.compile: true` with tensor parallelism.** Eagerly, every operation on a split tensor goes through
DTensor's Python dispatch: a fixed cost per layer, which a small model feels most (Qwen3-0.6B, 2 x 512 tokens,
one A100, one-rank mesh: 3.5k tokens/s against 13.2k for the plain model; the compiled tensor-parallel layers
run at 15.6k). The trainer warns when `tp_degree > 1` runs without it.

**When to use which.** Start with FSDP alone. Tensor parallelism is for layers or activations that FSDP alone
cannot fit, or all-gathers that stop overlapping with compute; pipeline parallelism avoids FSDP's per-layer
all-gathers over slower links between nodes. The 1F1B pipeline bubble is `(pp - 1) / (microbatches + pp - 1)` of
the step, so use enough micro-batches (`pp_microbatches` several times `pp_degree`); zero-bubble schedules remove
most of it. None of these layouts has been benchmarked against the others for this release: measure yours with
`scripts/bench_parallel.py`.

Design sources: Megatron-LM tensor parallelism (Shoeybi et al., [arXiv:1909.08053](https://arxiv.org/abs/1909.08053))
and sequence parallelism (Korthikanti et al., [arXiv:2205.05198](https://arxiv.org/abs/2205.05198)); GPipe
([arXiv:1811.06965](https://arxiv.org/abs/1811.06965)), 1F1B and interleaved schedules (Narayanan et al.,
[arXiv:2104.04473](https://arxiv.org/abs/2104.04473)), zero-bubble pipelines (Qi et al.,
[arXiv:2401.10241](https://arxiv.org/abs/2401.10241)), DualPipe (DeepSeek-V3,
[arXiv:2412.19437](https://arxiv.org/abs/2412.19437)); torchtitan ([arXiv:2410.06511](https://arxiv.org/abs/2410.06511),
BSD-3: mesh order, TP plans and SequenceParallel placement, stage balancing and placement, async TP, gradient
norm across meshes and stages, per-parameter optimizer state in pipelined checkpoints); PyTorch's
`torch.distributed.tensor.parallel` and `torch.distributed.pipelining`; Hugging Face transformers' `tp_plan`
(packed gate / up sharding). Re-implemented, no code copied.

---

## Practical expectations

Multi-GPU throughput has not been benchmarked for this release. Parameters, gradients and optimizer states are sharded across GPUs, so memory per GPU drops roughly with their count; the freed memory goes to larger batches or longer sequences. Measure your setup's tokens/s from the log (`tok/s`, and `train/tokens_per_sec_global` in wandb) over the first steps.
