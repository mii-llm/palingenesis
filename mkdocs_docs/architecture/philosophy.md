# Philosophy

*The decisions behind the defaults.*

## Full fine-tuning by default, LoRA as a plugin

Full fine-tuning is the default: every weight of the model is trained. LoRA is available as a plugin
([LoRA guide](../guides/lora.md)) for the cases where it is the better tool.

The memory that once made adapters necessary can often be removed in other ways:

- `memory.gradient_release` steps the optimizer inside the backward pass, so no full gradient buffer is kept (it needs
  `train.gradient_accumulation_steps: 1` and is not compatible with Muon).
- `train.optimizer: lion8bit` keeps one 8-bit state per parameter (1 byte) instead of AdamW's two moments (4 bytes per
  parameter in bf16, 8 in fp32).
- Selective activation checkpointing (`train.gradient_checkpointing: selective`, the default) keeps the outputs of
  the expensive operations (attention, every other matmul) and recomputes the rest in the backward pass.
- On a hybrid model, `train.freeze_non_attention: true` trains only the attention pathway and leaves the
  linear-attention layers frozen.

With all four, `pgs profile` on `configs/qwen35_4b/a100_40gb.yaml` estimates a Qwen3.5-4B fine-tune (36% of the
weights trainable) at about 16 GiB.

A low-rank adapter limits the update to rank `r` and has been reported to introduce directions the base model did not
have ("intruder dimensions"); full fine-tuning can change any weight and needs no merge step or adapter handling at
serving time. LoRA is the better choice:

- for many per-task adapters on one base
- for models too large for full-weight gradients and optimizer state on the GPUs at hand
- when keeping the base model's abilities matters more than learning the most (LoRA tends to forget less, when its
  learning rate and alpha are set well)
- in RL, where an episode carries little information and a low rank was reported to suffice

LoRA saves the gradients and optimizer state of the base weights. It does not save activations, so long sequences still
need checkpointing or SeCO.

## Conservative defaults, research options one line away

The library defaults are the standard baseline: cross-entropy, a cosine schedule, AdamW and global-norm clipping.
Every other technique has to beat them on your task. The options from recent papers are one config line each, and
several shipped configs turn some of them on:

| Decision | Library default | Option | Status |
|----------|-----------------|--------|--------|
| Loss | Cross-entropy | DEFT, DFT, InfoSFT, CADFT (`plugins.deft`, ...) | Paper claims (math reasoning, from base models); not reproduced here |
| Scheduler | Cosine | Power-decay, WSD (`train.lr_scheduler`) | Derived for pretraining; not benchmarked here for fine-tuning |
| Gradient memory | Full gradient buffer | Gradient release (`memory.gradient_release`) | Exact; needs `gradient_accumulation_steps: 1`, not with Muon |
| Optimizer | AdamW | `lion8bit`, `muon`, `adamw_bf16`, 8-bit AdamW (`train.optimizer`) | Lion needs a 3-10× lower learning rate than AdamW |
| Weight update | Standard step | Hyperball projection (`train.hyperball`) | Speedups reported in pretraining; experimental for fine-tuning |
| Gradient clipping | Global norm | Per-tensor AdaGC (`train.adagc`) | Experimental |

The implementations are checked against their papers' definitions; their benefit on your task is something to measure
([Research](research.md)).

## From SFT to RL with one config format

The same YAML conventions and the same `pgs` CLI cover the whole post-training sequence: `pgs train` for SFT, DPO,
off-policy distillation and continued pretraining, `pgs distill` for on-policy distillation, and `pgs rl` for
reinforcement learning with verifiable rewards and multi-turn tool environments
([Reinforcement Learning](../guides/rl.md)).

The SFT stage is built to hand over to RL: `logging.rl_readiness: true` tracks the model's output entropy and warns
when it falls below `logging.rl_entropy_floor`, and `plugins.pre_rl` is an SFT objective that keeps entropy up
([SFT → RL transition](../guides/sft-to-rl.md)).

## Data: measure selection against random

Which samples help depends on the model, the data budget and where the responses come from. `pgs prepare` cleans the
data (rows training would drop, duplicates, a held-out split) and can score every sample with the model you will
train, on exactly the tokens training will use. Scoring is off by default: in the comparison in the
[data guide](../guides/data.md#what-the-measurements-say), and in published replications, selecting by that score
did not beat a random subset. In the same comparison the larger lever was the *source* of the responses: on the same
prompts, the model's own verified answers kept its math and instruction following better than the dataset's answers.
Compare any selection against a random subset of the same size on your task.

## Structure

- **One config, one CLI.** A run is a YAML file (typed dataclasses in `config.py`, `rl/config.py`, `opd/config.py`)
  plus dotted command-line overrides, started by a `pgs` subcommand.
- **Three trainers.** The `pgs train` loop (`palingenesis.train.train`), `RLTrainer` and `OPDTrainer`. Each runs
  in-process from Python as well ([Training from a notebook](../getting-started/notebook.md)).
- **Plugins for what the config does not cover.** `palingenesis.hooks.TrainerPlugin` has optional hooks for
  replacing layers, adding losses, optimizer parameter groups, metrics and export; LoRA and QAT are built on it
  ([Plugins](../reference/plugins.md)).
- **Two kinds of checkpoint.** Resumable step checkpoints (`step-N` in `pgs train`, `step_N` in `pgs rl` and
  `pgs distill`; sharded DCP state under FSDP) and exports in the Hugging Face format (`final/`, `best/model`) that
  load with `from_pretrained`.

Modules that implement a technique from a paper cite it (arXiv id) in their docstrings or comments. The code documents
the implementation; this page documents the decisions.
