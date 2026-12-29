# Health Monitoring

*Tiered diagnostics that detect problems before they ruin your run.*

---

## What gets logged every step

Core training dynamics, logged under `train/` and `eval/` on every `logging_steps` interval. All metrics share `train/global_step` as their x-axis, so wandb/trackio charts stay aligned across restarts.

| Metric | Meaning | What to watch for |
|--------|---------|-------------------|
| `train/loss` | Per-token **objective** value, averaged over the accumulation window. With DEFT/DFT-family losses this is the gated loss — numerically much smaller than a cross-entropy (0.05–0.2 is normal) | Smooth decrease. Spikes → data or LR issues |
| `train/ce_loss` | Unweighted cross-entropy on the same batches (logged under chunked DEFT, computed for free). This is the number comparable to `eval/loss` | Same scale as eval loss |
| `train/token_gate` | Mean token gate of the gated objective (DEFT $p^{\alpha}$, DFT $p$, InfoSFT, CADFT). Rising gate = model growing confident on its targets | Slow rise over training |
| `train/ppl` | `exp` of the true CE (`train/ce_loss` when available). Omitted when the objective is not a CE — `exp(DEFT)` would be meaningless | A ppl of 2-6 is typical mid-SFT |
| `train/lr` | Current learning rate from the scheduler | Matches your configured schedule |
| `train/grad_norm` | Global gradient norm before clipping (the norm global clipping or AdaGC measures) | Stable band. Growth → instability brewing |
| `train/tokens_per_sec` | This process's throughput in input tokens (padding excluded, prompts included) | Sudden drops → data loading bottleneck |
| `train/tokens_per_sec_global` | `train/tokens_per_sec` × world size | Cluster-level throughput |
| `train/trained_tokens_per_sec` | This process's throughput in loss-bearing tokens | Compare objectives and data by trained tokens |
| `train/tokens_total`, `train/trained_tokens_total` | Cumulative input / loss-bearing tokens (this process) | Compare runs by tokens, not steps |
| `train/step_time_s` | Wall time per optimizer step | Spikes → GC, checkpointing, or dataloader stalls |
| `train/spikes_skipped` | Cumulative steps skipped by spike detection | > 5% of steps → inspect the data (`pgs inspect`, the `pgs prepare` report) |
| `train/adagc_clips` | Cumulative per-tensor clips by AdaGC (if enabled) | Steady growth is fine; explosive growth → reduce LR |
| `train/epoch` | Current epoch | — |
| `eval/loss` | Validation loss (every `data.eval_every` steps) | The number that matters. Drives best-model tracking |
| `eval/ppl` | $\exp(\texttt{eval/loss})$ | Human-readable validation quality |
| `eval/<name>/loss`, `eval/<name>/ppl` | With `data.eval_sources`: each source's own loss; `eval/loss` is then their weighted composite. Also on the console log line as `eval_sources=<name>:<loss>,...` | One source rising while the composite falls = forgetting on that capability |
| `eval/regressions` | With `data.eval_sources`: how many sources are above their `regression_floor` (a warning names them) | Above 0 → consider reducing source weights, or stop |
| `eval/gap` | `eval/loss − train/ce_loss` — the generalization gap, CE vs CE (falls back to `train/loss` only when the objective is a plain CE) | Rising gap = overfitting. Stop or regularize |

With `logging.rl_readiness: true`, `health/output_entropy` is also recorded every logging step — including under chunked and CCE loss, where full logits are never materialized (a sample of positions is projected through the LM head instead).

---

## How it works

The `HealthMonitor` runs at three frequencies, each with increasing cost:

| Tier | Frequency | Design cost (not measured) | What it measures |
|------|-----------|------|------------------|
| 1 | Every logging step | buffered values only | Loss statistics, token efficiency, output entropy |
| 2 | Every 10 steps (`logging.health_tier2_every`) | a few milliseconds | Gradient direction stability, GNS, CUDA memory |
| 3 | Every 100 steps (`logging.health_tier3_every`) | a few hundred milliseconds | Weight norms, stable rank, model drift from init |

The costs are the design targets in `palingenesis/health.py`; they grow with the model size.

All metrics are logged to wandb/trackio automatically.

!!! tip "Short test runs"
    Tier 3 first fires at `health_tier3_every` (default step 100). For smoke tests with `max_steps: 50`, lower it (e.g. `health_tier3_every: 25`) or you'll get no stable-rank/drift data at all. Both cadences should be multiples of `train.logging_steps` — health metrics are only collected on logging steps.

---

## Key signals

### Gradient cosine similarity (`health/grad_cosine_sim`)

How consistent is the gradient direction between consecutive steps?

- \> 0.5: very stable, consistent learning
- 0.1 – 0.5: normal noise level
- < 0.1: oscillating, LR may be too high
- < 0: fighting itself, definitely reduce LR

### Noise of the loss (`health/loss_noise`, also logged as `health/gns`)

$n \cdot \operatorname{Var}(L) / \operatorname{mean}(L)^2$ over the last (at most 8) recorded losses: how much the loss jumps from
one batch to the next. It mixes the noise of the batches with the spread of difficulty in the data.

!!! warning "Not a gradient noise scale"
    `health/gns` has kept its name for old dashboards, and earlier versions of this page read it as the critical batch
    size of McCandlish et al. (2018). It is computed from losses, not from gradients: do not compare it with the batch
    size. The gradient noise scale takes the gradients of separate micro-batches, which the trainer does not read, as
    each one would wait for the GPU.

### Stable rank (`health/stable_rank_min`)

$$
\operatorname{stable\_rank}(W) = \frac{\lVert W \rVert_F^2}{\sigma_{\max}(W)^2}
$$

where $\sigma_{\max}$ is the largest singular value. It measures the effective dimensionality of a weight matrix (between 1 and its rank).
{: .pg-where }

Declining stable rank = the matrix is collapsing toward rank-1 = representation collapse. If any key matrix drops below 3.0, a warning is logged.

### Output entropy (`health/output_entropy`)

Only active when `logging.rl_readiness: true`. Measures the average entropy of the model's output distribution on valid tokens.

Declining entropy = model becoming overconfident = bad for subsequent RL. See [SFT → RL guide](../guides/sft-to-rl.md).

### CUDA memory (`health/cuda_peak_gb`, `health/cuda_allocated_gb`, `health/cuda_utilization_pct`)

Peak and current memory allocated by PyTorch on the process's GPU, in GB ($10^9$ bytes; `nvidia-smi` shows MiB), and
the allocated share of the GPU's total memory in percent. The peak is reset after each tier-2 read. Memory reserved by
the caching allocator but not allocated is not counted.

### Change of the weight norms (`health/weight_drift_mean`, `health/weight_drift_max`)

$\bigl|\lVert W \rVert - \lVert W_0 \rVert\bigr| / \lVert W_0 \rVert$, with $W_0$ the weights when this process started training (a resumed
run starts from its checkpoint). It is a change of size, not the distance from $W_0$, which is larger: weights that turn
without growing have none of it. A small value does not show that the model forgot nothing: evaluate on general tasks.
A change above 50% on any matrix is a sign that something is wrong (learning rate, weight decay).

---

## Automatic warnings

The health monitor logs warnings when it detects:

- Stable rank below 3.0 on any key matrix
- Weight norm imbalance > 100× between layers
- A weight norm that changed by more than 50% since the start
- Output entropy below `rl_entropy_floor` (if RL-readiness enabled)

These appear as standard Python `WARNING` log messages, `alarm at step N: ...`, once when the condition starts;
`progress: alarm cleared at step N: ...` says when it is over. `health/warnings` counts those that last at each read.

---

## Usage

Health monitoring is always active. No configuration needed. Metrics appear in your wandb/trackio dashboard (and any
`logging.trackers` backend) under the `health/` prefix.

The console line does not print them: it shows the loss, the learning rate, throughput, the gradient norm, the step
time, the total number of steps and the time left, plus the output entropy with `logging.rl_readiness`, MoE router statistics and evaluation results when present:

```
step=100 loss=1.2345 lr=2.00e-05 tok/s=12345 grad_norm=0.812 dt=1.53s total=5000 left=2h05m
```

!!! note "Gradient metrics and `gradient_release`"
    `health/grad_cosine_sim` and `health/gw_ratio/*` inspect raw gradients after the optimizer step (gradient zeroing is deferred until after the health check). Under `memory.gradient_release`, gradients are freed inside the backward pass, so these two metrics are unavailable — everything else still works.

---

## Tracker robustness

Metrics logging is designed so it can never cost you a run:

- **Crash-resume continues the same run.** The wandb run id is persisted to `{output_dir}/tracker_run_id.json`. Restarting with `train.resume_from: auto` appends to the existing wandb run; a fresh start in the same `output_dir` gets a new run id instead (reattaching would make wandb silently drop rows below the old history step). trackio resumes by project + run name. One training = one dashboard, no matter how many restarts.
- **Backend failures don't kill training.** wandb/trackio init and log calls are wrapped; a network hiccup logs a warning (rate-limited) and training continues.
- **One x-axis for everything.** `wandb.define_metric` pins all metrics to `train/global_step`, so `train/*`, `eval/*`, and `health/*` panels line up exactly — across restarts too.

---

## Diagnostic commands

Commands that check a run before, during and after training; their flags are in the [CLI reference](cli.md):
[`pgs diagnose`](cli.md#diagnose) (memory estimate, masking, config sanity before training),
[`pgs inspect`](cli.md#inspect) and [`pgs validate`](cli.md#validate) (which tokens get loss),
[`pgs profile`](cli.md#profile) (memory estimate), [`pgs monitor`](cli.md#monitor) (a running job, from its log) and
[`pgs loss`](cli.md#loss) (a finished run's loss curve).

---

## Training dynamics troubleshooting

*Every pathology, its symptoms, how to diagnose it, and the config fix.*

| Problem | Symptoms | Diagnosis | Fix |
|---------|----------|-----------|-----|
| **LR too high** | Loss NaN/spikes, `grad_cosine_sim < 0` | `train/grad_norm` exploding | `learning_rate` ÷ 3 |
| **LR too low** | Loss flat, slow convergence | eval not improving for 500+ steps | `learning_rate` × 2 |
| **Overfitting** | eval↑ while train↓ | `eval/loss` diverging from `train/loss` | `epochs: 2`, `base_merge: true` |
| **Catastrophic forgetting** | Eval on general tasks degrades | `health/weight_drift_max > 0.5` | `base_merge: true`, `pretrain_replay_dataset` |
| **Layer imbalance** | One layer learns 10× faster than others | `health/gw_ratio/layer_X` >> others | `llrd_decay: 0.9` |
| **Representation collapse** | Model outputs become repetitive | `health/stable_rank_min < 3` | Reduce LR, enable `sym_noise` |
| **Entropy collapse (RL)** | Output diversity disappearing | `health/output_entropy` below `logging.rl_entropy_floor` (default 1.0; a warning is logged) | `pre_rl: true`, stop early |
| **Data quality issues** | Loss noisy, frequent spikes | `SPIKE SKIPPED` > 5% of steps | Inspect the rows (`pgs inspect`); `pgs prepare` drops broken rows and duplicates |
| **Packing cross-contamination** | Loss differs from the unpacked run on the same data | Compare a few steps with `data.packing: false` | Report it: packed conversations are isolated by design (palingenesis.packing) |
| **Memory pressure** | OOM or CUDA malloc fails | `health/cuda_utilization_pct` (allocated share of GPU memory) above ~95% | Reduce `per_device_batch_size`, `train.gradient_checkpointing: full`, `memory.activation_offload: true`; [`pgs fit`](cli.md#fit) measures what fits |
| **Slow throughput** | tok/s below expected | `train/tokens_per_sec`, [`pgs monitor`](cli.md#monitor) | `model.compile: true`, `data.packing: true`, larger batch, more `data.num_workers` |
| **Source overfitting (multi-dataset)** | One source's eval degrades | `eval/<name>/loss` with `data.eval_sources` | Lower that source's `weight` in `data.sources` |

---

*For entropy monitoring in the context of RL preparation, see [SFT → RL Transition](../guides/sft-to-rl.md).*
