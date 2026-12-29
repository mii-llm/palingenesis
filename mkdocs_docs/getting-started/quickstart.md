# Quickstart

*Install, train a small model for 500 steps on a public dataset, then switch to your own data.*

## 1. Install

```bash
git clone https://github.com/mii-llm/palingenesis.git
cd palingenesis
uv sync --extra train --extra logging
source .venv/bin/activate
```

Other ways to install (pip, other CUDA versions): see [Installation](install.md).

Installed from PyPI instead? `pgs init sft` writes the same config as `sft.yaml` in the current directory: use it
wherever this page says `configs/quickstart.yaml`.

## 2. Run

```bash
./run.sh configs/quickstart.yaml
```

The first run downloads the model (Qwen3-0.6B, ~1.5 GB) and starts streaming UltraChat. After the setup, one line per
optimizer step (the numbers below only show the format; yours depend on the GPU and the data):

```
step=1 loss=1.8423 lr=8.00e-07 tok/s=310 grad_norm=4.215 dt=52.10s total=500    ← first step: compilation
step=2 loss=1.7961 lr=1.60e-06 tok/s=14820 grad_norm=3.874 dt=1.09s total=500 left=9m03s   ← normal speed
step=3 loss=1.8107 lr=2.40e-06 tok/s=15102 grad_norm=3.502 dt=1.07s total=500 left=8m57s
...
```

!!! note "The first step is slow"
    `torch.compile` (`model.compile`, on by default) compiles the model during the first steps of every run; the
    following steps show the real speed.

How to read the line:

| Field | Meaning |
|---|---|
| `loss` | the training objective, averaged over the accumulation window: it should fall |
| `lr` | the learning rate from the schedule: it rises linearly over the first `train.warmup_ratio` of the steps (5%: 25 of 500 here), then decays |
| `tok/s` | training throughput |
| `grad_norm` | gradient norm before clipping; judge it against the run's own recent values |
| `dt` | wall-clock time of the step |
| `eval` | with an eval set (`data.eval_dataset` or `data.eval_sources`): the validation loss, every `data.eval_every` steps, and once as `step=0 eval=... (before training)` |
| `eval_sources` | with `data.eval_sources`: each source's own loss, `eval_sources=<name>:<loss>,...`, after the composite `eval` |

Checkpoints go to `train.output_dir` (`./output` here): a resumable `step-N/` every `train.save_steps` steps, of which the newest `train.keep_checkpoints` (default 5) are kept, and the final model in `final/`. See [Your First Training](first-training.md) for the layout and `best/`. Re-running the same command resumes from the newest complete checkpoint; `train.resume_from: null` in the config starts from scratch.

## 3. Use your own data

Edit `configs/quickstart.yaml`:

```yaml
model:
  name_or_path: your-org/your-model

data:
  dataset: path/to/your_data.jsonl
  messages_field: messages
```

Your data should be JSONL with chat messages:

```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

!!! tip "Clean data in two commands"
    Before training on raw data, let palingenesis drop broken rows and duplicates and report what your data holds — same config, one extra command, no GPU:

    ```bash
    pgs prepare --config configs/quickstart.yaml
    pgs train --config configs/quickstart.yaml --preprocess.enabled true
    ```

    See the [Data Preparation guide](../guides/data.md).

## 4. What happened?

Behind the scenes, palingenesis applied:

- **Chat-template masking** — only assistant turns get loss (tool calls and end-of-turn tokens included)
- **Cross-entropy loss** on those tokens (token-weighting objectives such as DEFT are [opt-in](../reference/loss.md))
- **Power-decay LR** schedule, which `configs/quickstart.yaml` sets (`train.lr_scheduler: power_decay`; the library
  default is cosine)
- **Chunked loss** — the full logits are never materialized, whatever the vocabulary
- **Length-grouped batches** — with more than one row per batch, rows of similar length are batched together, so
  little compute goes to padding
- **Best-model tracking** — with an eval set (`data.eval_dataset`, or `preprocess.eval_holdout` with `pgs prepare`),
  the lowest-eval-loss checkpoint is saved to `best/model`

Apart from the schedule, these are the defaults.

New to training? [How training works](how-training-works.md) explains each of these, and the log line above, from the start.

## Next

- [How training works](how-training-works.md): what the loss, the masking and these settings mean, and which method fits your goal
- [Your first real training](first-training.md)
- [Single GPU optimization](../guides/single-gpu.md): what fits, and `pgs fit` for the fastest memory setting
- [LoRA](../guides/lora.md): adapters on a frozen base (`pgs init lora`)
- [Autopilot mode](../guides/autopilot.md)
- [CLI reference](../reference/cli.md) and [configuration reference](../reference/configuration.md)
