# Autopilot

*`pgs autopilot` sizes a run for your GPU, sweeps the learning rate with short trials, then trains with the chosen
rate and a fixed set of options.*

!!! abstract "Use it when"
    You start with a new model or dataset on one GPU and do not know a good learning rate. Once you know one, write the config by hand ([when to use manual instead](#when-to-use-manual-instead)). Every decision is in `autopilot_report.json` ([Phase 4](#phase-4-report)).

---

## The problem with learning rates

Too high: the model diverges (the loss blows up, weights become NaN). Too low: training is stable but barely moves. The best learning rate depends on the model size, batch size, data, sequence length and training length, and is not known in advance. The usual approach is to take a value from a paper, train for a while, check, and try again. Autopilot automates that search with short trials.

---

## What it does

```bash
pgs autopilot \
    --model Qwen/Qwen3.5-4B \
    --dataset your_data.jsonl \
    --val_dataset your_heldout.jsonl \
    --output ./autopilot-output \
    --max_steps 5000
```

| Option | Default | Meaning |
|---|---|---|
| `--model` | `meta-llama/Llama-3.1-8B-Instruct` | model to train |
| `--dataset` | (required) | training data: a local file, a prepared directory or a Hub dataset |
| `--dataset_split` | `train_sft` | split of `--dataset` (Hub datasets) |
| `--val_dataset` | none | held-out data for scoring the sweep and for best-model tracking ([below](#validation-data)) |
| `--val_split` | `test_sft` | split of `--val_dataset` |
| `--output` | `./autopilot-output` | output directory; also where the resume state lives |
| `--max_steps` | `5000` | optimizer steps of the full run |
| `--seq_length` | `4096` | `data.max_seq_length` of every run |
| `--lr_sweep_steps` | `100` | optimizer steps per sweep trial |
| `--ablate` | off | also run the data and loss ablations of [Phase 2.5](#phase-25-ablations-optional) |

`pgs autopilot` runs in one process and trains on one GPU. The profile counts every visible GPU, though, and sizes the
batch, gradient accumulation and FSDP as if all of them trained: on a machine with several GPUs, make one visible
(`CUDA_VISIBLE_DEVICES=0 pgs autopilot ...`).

### Validation data

Without `--val_dataset`, both the learning-rate choice and the best-checkpoint tracking of the full run use rows of
the **training** split, so they measure fit to the training data, not generalisation. Pass a held-out set.

### Phase 1: Profile

Reads the GPU's name, memory, compute capability, bf16 and FP8 support, and the number of GPUs, and estimates the model
size from its config (layers × 12 × hidden² + 2 × vocabulary × hidden). From these it sets:

- `per_device_batch_size`: the sequences whose activations fit in 80% of the GPU memory after weights, gradients and
  AdamW state, at most 4;
- `gradient_accumulation_steps`: enough for about 32 sequences per optimizer step, at most 32;
- `parallel.fsdp` when more than one GPU is visible, and `parallel.context_parallel` above 16,384 tokens with at least
  4 GPUs (neither has an effect in the single process autopilot runs);
- `memory.float8_training` for models of 3B parameters or more on GPUs where FP8 is validated (NVIDIA SM89 and newer:
  L40S, H100, B200);
- `train.bf16` where the GPU supports it.

### Phase 2: LR sweep

**Coarse sweep (5 trials).** Five learning rates spaced 0.6 decades apart (from 1.2 decades below to 1.2 above) around
a center from a scaling-law estimate ([below](#the-lr-estimation-model)).

**Refinement (3 trials).** A parabola is fit in $(\log_{10} \text{LR},\ \text{loss})$ space to the coarse results
that did not fail. When it opens upward, fits with $R^2 \geq 0.7$ and has its minimum within a decade of the tried
range, three trials are placed at its minimum and 0.15 decades either side. Otherwise they are placed between the two
best coarse trials.

Each trial is a real `pgs train` run of `--lr_sweep_steps` steps with the Phase 3 settings at that learning rate. Its
final checkpoint (with the EMA weights, as Phase 3 saves them) is then scored by its loss on up to 30 batches of the
validation data. A trial that raises an error counts as failed. Every trial runs to the end: there is no early
termination.

The winner is the trial with the lowest validation loss. Then a **horizon correction**: a learning rate found at 100
steps is too high for 5000, so the winner is multiplied by

$$
\left(\frac{\text{sweep\_steps}}{\text{full\_steps}}\right)^{0.088}
$$

where 0.088 is the horizon exponent reported in [arXiv:2409.19913](https://arxiv.org/abs/2409.19913) (at 100 against
5000 steps the factor is 0.71). The correction is limited to a factor of 5 either way, and the result is clamped to
$[10^{-6},\ 5 \cdot 10^{-4}]$. If every trial fails, the learning rate is 2e-5, uncorrected.

Each trial's directory under `<output>/_sweep/` is deleted after the trial.

### Phase 2.5: Ablations (optional)

With `--ablate`, ten short runs at the chosen learning rate (twice `--lr_sweep_steps` each) compare data and loss
variants (epochs, packing, training on tool outputs, progressive turn weights, DEFT, CADFT, SymNoise strength) by
validation loss. The results go to the report; they do not change Phase 3.

### Phase 3: Full training

`pgs train` with the chosen learning rate (`min_learning_rate` a tenth of it) and these settings, whatever your data:

- loss: DEFT, plus SymNoise (`sym_noise_alpha: 5`);
- optimizer: AdamW, or Lion 8-bit when the estimated activation budget is under 10 GB; AdamC weight decay, AdaGC
  per-tensor clipping, Hyperball, EMA of the weights (every 10 steps);
- schedule: `power_decay`;
- memory: selective activation checkpointing, chunked loss, `memory.selective_diff`, Liger kernels, `model.compile`;
- data: streaming, length-grouped batching without packing, and the data defaults for everything else (no loss on
  tool outputs, uniform turn weights);
- evaluation every `max_steps / 20` steps (at least 10) on the validation data, with best-model tracking;
- a checkpoint every `max_steps / 10` steps (at least 100), and `train.resume_from: auto`;
- tracking: Weights & Biases on, project `palingenesis-autopilot`, run name `autopilot-lr<lr>`. Log in to W&B first
  (or set `WANDB_MODE=offline`).

Several of these are single-paper techniques (see [research](../architecture/research.md)). For a plain baseline,
write the config by hand with the swept learning rate from the report.

### Phase 4: Report

Writes `autopilot_report.json`:

```json
{
  "best_lr": 1.47e-5,
  "recommended_config": {"train.per_device_batch_size": 4, "train.gradient_accumulation_steps": 8, "...": "..."},
  "sweep_results": [{"lr": 2.1e-5, "final_loss": 1.83, "score": 1.83, "diverged": false}],
  "ablation_results": [],
  "hardware": {"gpu_name": "NVIDIA A100-SXM4-80GB", "memory_gb": 79.3, "...": "..."},
  "model": "Qwen/Qwen3.5-4B",
  "dataset": "your_data.jsonl",
  "max_steps": 5000,
  "seq_length": 4096
}
```

(illustrative values)

---

## The LR estimation model

The center of the coarse sweep comes from scaling laws:

$$
\text{LR}_{\text{center}} = C \cdot N^{-0.5} \cdot f(B), \qquad f(B) = 2^{1.5} \, \frac{B / B_{\text{crit}}}{(1 + B / B_{\text{crit}})^{1.5}}
$$

where $N$ is the estimated model size in billions of parameters, $B$ the effective batch in tokens per optimizer step (batch × sequence length × accumulation × GPUs), $B_{\text{crit}}$ = 100K tokens, and $C = 8.5 \cdot 10^{-5}$; the center is clamped to $[5 \cdot 10^{-6},\ 5 \cdot 10^{-4}]$.
{: .pg-where }

The $N^{-0.5}$ factor follows [arXiv:2503.04715](https://arxiv.org/abs/2503.04715). The batch factor $f$ is a simplified form of the non-monotone relation between Adam's best learning rate and the batch size ([arXiv:2405.14578](https://arxiv.org/abs/2405.14578)):

- Below $B_{\text{crit}}$: $f < 1$, a lower center
- At $B_{\text{crit}}$: $f = 1$
- Above $B_{\text{crit}}$: $f < 1$, a lower center

$C$ and $B_{\text{crit}}$ are fixed heuristics, not fitted to your setup; the sweep's 2.4 decades leave room for them to be off.

---

## When autopilot is wrong

| Scenario | What happens | Fix |
|----------|-------------|-----|
| All sweep trials fail | Falls back to LR = 2e-5 | Read the trial errors in the log; check the data with `pgs validate` |
| The chosen LR looks wrong for the full run | The sweep scored short trials, and the horizon correction is a fixed exponent | Run the sweep again into a new `--output` (a re-run into the same directory skips the finished sweep), for example with a larger `--lr_sweep_steps`; or delete `autopilot_state.json` there |
| OOM during Phase 3 | The profile underestimated memory (it is a formula, not a measurement) | Take the settings from the report, lower `per_device_batch_size`, and train with a hand-written config (`pgs fit` finds a setting that fits) |
| Very small batch (<4K tokens per step) | The batch factor lowers the center a lot | The sweep still covers ±1.2 decades around it |
| Best checkpoint chosen on training rows | No `--val_dataset` | Pass a held-out set |

`autopilot_report.json` holds what was decided; take it into a manual config and iterate from there.

---

## Resumable

Every phase writes to `autopilot_state.json` in `--output`. Re-running the same command skips completed phases:

```bash
# First run: profiles, sweeps, starts training → interrupted at step 2000
pgs autopilot --model ... --dataset ... --output ./out

# Second run: skips profile and sweep, resumes training from the last checkpoint
pgs autopilot --model ... --dataset ... --output ./out
```

The state does not record the arguments: a re-run with another model, dataset or `--lr_sweep_steps` into the same
`--output` reuses the cached profile and learning rate. Use a new `--output` for a new search.

---

## When to use manual instead

| Situation | Recommendation |
|-----------|:---:|
| First time with a new model or dataset, one GPU | **Autopilot** |
| You already know a good LR | Manual (no sweep overhead) |
| Several GPUs or nodes | Manual (autopilot trains on one GPU) |
| Rapid data iteration (trying 10 datasets) | Manual (a sweep per dataset is expensive) |
| You want plain cross-entropy, a specific optimizer or no W&B | Manual (autopilot's Phase 3 settings are fixed) |
| Production runs that must be reproducible | Manual (an explicit config is auditable) |

---

## Output

```
autopilot-output/
├── autopilot_state.json    # completed phases, profile, chosen LR (resume state)
├── autopilot_report.json   # decisions and results
├── best/                   # lowest eval loss
│   └── model/
├── final/                  # end of training, with the EMA weights
└── step-*/                 # periodic checkpoints (train.keep_checkpoints, default 5)
```
