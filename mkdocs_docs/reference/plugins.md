# Plugins

*Opt-in training objectives and regularisers, each after a specific paper, and your own trainer plugins.*

This page has two parts: the built-in switches under `plugins:` (DEFT, SymNoise, Pre-RL, DFT / CADFT / InfoSFT / BV-SFT, Schedule-Free), and [trainer plugins](#trainer-plugins), your own code (or a shipped plugin) inside `pgs train` (and, with [some hooks](#in-pgs-distill-and-pgs-rl), `pgs distill` and `pgs rl`). Three trainer plugins ship with the library:

| Plugin | Entry point | What it does | Guide |
|---|---|---|---|
| `palingenesis.lora:LoRA` | `lora` | low-rank adapters on a frozen base, folded export and PEFT adapter | [LoRA](../guides/lora.md) |
| `palingenesis.qat:TernaryQAT` | `ternary-qat` | ternary quantisation-aware training (scale scheme, code rule, estimator and scale mode chosen in the config) | [Ternary QAT](../guides/ternary-qat.md), [Off-Policy Distillation](../guides/offpolicy-distillation.md#quantisation-aware-training-while-distilling) |
| `palingenesis.qat:FloatQAT` | `float-qat` | FP4 / FP8 quantisation-aware training (NVFP4, MXFP4, FP8), checkpoints for vLLM | [Quantisation-Aware Training](../guides/qat.md) |

---

## DEFT

Dynamic Entropy Fine-Tuning (off by default). See [Loss Functions](loss.md) for details, including a measurement where it hurt.

```yaml
plugins:
  deft: true
```

---

## SymNoise (NEFTune++)

Adds symmetric noise to the input embeddings during the forward pass, a regulariser in the family of NEFTune.

```yaml
plugins:
  sym_noise: true
  sym_noise_alpha: 5.0   # noise magnitude; higher = stronger regularization
```

"Symmetric" refers to the noise distribution: each embedding coordinate gets $\pm\alpha/\sqrt{L d}$ with equal probability, with $\alpha$ = `sym_noise_alpha`, $L$ the sequence length and $d$ the embedding width (Bernoulli, where NEFTune uses uniform noise). Noise is added only in training mode; evaluation and inference see clean embeddings.

---

## Pre-RL mode

For an SFT stage before RL: tokens with high predictive entropy or a large KL to a reference get no cross-entropy, but
an entropy bonus and a KL penalty instead, to keep the output diversity RL explores with. The reference is the model
as training starts, evaluated on the micro-batch being trained; refused on MoE models. Details:
[Loss Functions](loss.md#pre-rl).

```yaml
plugins:
  pre_rl: true
  pre_rl_entropy_coeff: 0.1   # weight of the entropy bonus
  pre_rl_kl_coeff: 0.5        # weight of the KL penalty
```

!!! warning "Loss objectives don't stack"
    One objective per run: enabling more than one of `deft`, `dft`, `cadft`, `info_sft`, `bv_sft`, `pre_rl` is a configuration error. DEFT, DFT, CADFT, InfoSFT and BV-SFT run chunked under `memory.chunked_loss` (never the full logits); `pre_rl` compares full logits with a reference copy, so it forms them whatever `chunked_loss` says.

See [SFT → RL Transition](../guides/sft-to-rl.md) for the full guide.

---

## DFT / CADFT / InfoSFT / BV-SFT

Other token-weighting schemes. DEFT contains DFT as its confident-token limit; InfoSFT, CADFT and BV-SFT weight differently. All run chunked under `memory.chunked_loss`, and at most one objective can be enabled. Formulas: [Loss Functions](loss.md#dft).

| Plugin | Token weight | Option |
|--------|--------------|--------|
| `dft` | $p_\theta(y_t)$, the model's probability of the target | |
| `cadft` | DFT's weight times a per-row weight that shrinks rows whose mean NLL is far above the batch's | `cadft_beta` (1.0) |
| `info_sft` | $q\,[\operatorname{logit}(\bar p) - \operatorname{logit}(q)]_+$, $q = p_\theta(y_t)$, normalized to mean 1 | `info_sft_pbar` (0.93) |
| `bv_sft` | $(4\,p_t(1-p_t))^\gamma$, $p_t = p_\theta(y_t)$, normalized to mean 1 (peaks at the $p_t = 0.5$ frontier; suppresses both rare outliers and already-certain boilerplate) | `bv_sft_gamma` (0.5) |

---

## Schedule-Free

Schedule-Free AdamW (Defazio et al., NeurIPS 2024): iterate averaging instead of a learning-rate schedule.

```yaml
plugins:
  schedule_free: true
```

It replaces **both** the optimizer and the scheduler: `train.optimizer` and `train.lr_scheduler` are ignored, and
the run uses `schedulefree.AdamWScheduleFree` (betas 0.9 / 0.95, `train.learning_rate`, `train.weight_decay`, no
weight decay on biases, norms and embeddings, warmup of `train.warmup_ratio` of the steps). Requires
`pip install "palingenesis[optim]"` (or `pip install schedulefree`). Refused with `optimizer: adamw_bf16`,
`train.hyperball`, `train.mona` and `train.fused_optimizer`.

Evaluation, checkpoints, the best and final models and the weights sent to an asynchronous evaluator use the
averaged weights (`optimizer.eval()`); training steps run on the point the gradients are taken at, and a resume puts
it back.

---

## Trainer plugins

Your own code inside `pgs train` (SFT and [off-policy distillation](../guides/offpolicy-distillation.md)): substitute layers, add loss terms and regularisers, change teacher targets, set optimizer groups, ramp anything with training progress, log metrics, fold weights on export. A plugin is a subclass of `palingenesis.hooks.TrainerPlugin` overriding the hooks it needs; every hook is optional.

```yaml
plugins:
  custom:
    - my_package.plugins:MyPlugin                       # module:Class
    - {class: ./plugins/qat.py:MyQAT, args: {bits: 2}}  # a file, with constructor arguments
    - my-registered-plugin                              # an entry point of group "palingenesis.plugins"
```

```python
from palingenesis.train import train
train(config, plugins=[MyPlugin(), "my_package.plugins:Other"])   # after the config's
```

A package registers plugins for the short form with an entry point:

```toml
[project.entry-points."palingenesis.plugins"]
my-registered-plugin = "my_package.plugins:MyPlugin"
```

### Hooks, in the order they run

| Hook | When | Use it to |
|---|---|---|
| `setup(ctx)` | once, after the config is validated, before anything loads | check or adjust `ctx.config` |
| `transform_model(model, ctx)` | once, after the student loads, **before** float8, activation checkpointing, FSDP and compile | substitute layers, wrap the embedding or the head, freeze, add modules or parameters (they are then sharded, checkpointed and resumed like the rest) |
| `feature_requests(ctx)` | once (needs `distill.enabled`) | return `FeatureSpec`s: student / teacher module outputs to capture and match at the trained positions |
| `param_groups(model, ctx)` | once, before the scheduler is built | return overrides `{"params": [...] or "names": regex, "lr", "eps", "weight_decay", "betas"}`; the parameters move to groups of their own (the schedule still applies relative to the group's lr) |
| `on_train_start(model, ctx)` | once, before the first step, after a resume | calibration, statistics, initial snapshots |
| `on_forward_start(model, batch, ctx)` | every micro-batch | set step-dependent module state (quantisation strength, temperatures) |
| `transform_targets(targets, batch, ctx)` | every micro-batch with a teacher | reweight tokens (`targets.token_weights`), change teacher targets, drop teachers |
| `loss(inputs, ctx)` | every micro-batch, after the forward | return a scalar or `{name: scalar}`: extra loss terms (logged as `plugins/<name>/<key>`) |
| `on_before_optimizer_step(model, optimizer, ctx)` | each step, gradients complete, before clipping | mask gradients, add regulariser gradients |
| `on_after_optimizer_step(model, optimizer, ctx)` | each step, after `optimizer.step()` | clamp or project weights |
| `metrics(model, ctx)` | logging steps | return scalars (logged as `plugins/<name>/<key>`); `ctx.log(key, value)` from any hook |
| `export_state_dict(state, model, ctx)` | final and best-model exports (never resume checkpoints) | fold quantised weights, rename, drop training-only tensors; `state` is the full state dict under the architecture's names |
| `on_export_saved(path, ctx)` | after each of those exports is written (rank 0) | write files next to it, e.g. a packed quantised copy (`ctx.export_dir` is the export's directory) |
| `rollout_weights(named, ctx)` | `pgs distill` / `pgs rl`: every weight push to the rollout engine | return the (name, tensor) pairs the engine loads (the weights the plugin's forward computes with) |
| `state_dict()` / `load_state_dict(state)` | every checkpoint / resume | plugin state, saved as `plugins.pt` next to the checkpoint |
| `on_train_end(model, ctx)` | after the last step, before the final save | final statistics |

`ctx` (`PluginContext`) carries the config, `trainer` (`train`, `distill` or `rl`), `step` (optimizer steps done), `total_steps`, `progress` (0 to 1), `rank`, `world_size`, `dp_world_size`, `device`, `is_fsdp`, `output_dir` and, when distilling, the `distiller` (its teachers and caches). `palingenesis.hooks.Ramp(start, end, start_value, end_value, shape)` is a schedule over `progress` (`linear`, `cosine`, `step`); `Ramp.parse` accepts a number or a mapping, so ramps can come straight from plugin arguments.

### `loss` inputs and scaling

`LossInputs` holds the model, the batch, the student's final hidden states `[B, T, H]` (with gradient), the shifted labels, `rows` (flat indices of the trained positions), the captured `features` (`{name: (student [N, Ds], teacher [N, Dt])}`), the teacher targets, the output head, the global token denominator and the accumulation steps.

The trainer adds a plugin's term multiplied by $1 / (\text{gradient accumulation steps} \times \text{data-parallel ranks})$: gradients are summed over the accumulation window and over ranks, so return a **per-rank mean** (for example a mean over this rank's tokens). For a sum over tokens normalised like the main loss, multiply by `inputs.token_sum_scale`.

Loss hooks run where the trainer has the student's forward in hand (SFT with chunked / cut / plain cross-entropy, the gated objectives, off-policy distillation). Paths that run their own backward refuse them at startup: SeCO, DPO, `plugins.pre_rl`, `memory.gradient_release`. Put gradient-level terms in `on_before_optimizer_step` instead: they work on every `pgs train` and `pgs distill` path except `memory.gradient_release` (and are not supported in `pgs rl`, where the optimizer steps fp32 masters or shards).

### FSDP

- Modules added in `transform_model` exist before FSDP wraps the model: they are sharded, their gradients reduced and their weights checkpointed like the rest.
- In the optimizer-step hooks, parameters and gradients are sharded DTensors. FSDP2 shards dimension 0, so `p.to_local()` holds whole rows: per-row and per-group statistics are local; a per-tensor statistic needs an all-reduce over `p.device_mesh.get_group()` (see `palingenesis.qat`).
- `export_state_dict` receives the gathered full state on rank 0; files to write next to the exported model go under `ctx.export_dir` (`final/`, `best/model/`).

### Example: a regulariser and a metric

```python
import torch
from palingenesis.hooks import Ramp, TrainerPlugin

class L2ToStart(TrainerPlugin):
    """Pull the weights towards their initial values with a ramped strength (gradient-level)."""

    name = "l2_to_start"

    def __init__(self, lam=1e-4):
        self.lam = Ramp(0.0, 0.2, 0.0, lam)

    def on_train_start(self, model, ctx):
        # Note: on resume, `on_train_start` runs after weights are restored; guard if you restore an anchor
        # in `load_state_dict`, or reload the base checkpoint as the anchor instead of cloning resumed weights.
        if not hasattr(self, "start"):
            self.start = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def on_before_optimizer_step(self, model, optimizer, ctx):
        lam = self.lam(ctx.progress)
        for n, p in model.named_parameters():
            if p.grad is not None and n in self.start:
                p.grad.add_(2 * lam * (p - self.start[n]))

    def metrics(self, model, ctx):
        return {"lambda": self.lam(ctx.progress)}
```

`palingenesis.qat.TernaryQAT` is a complete example (layer substitution, a straight-through quantiser, a strength ramp, a grid regulariser, latent clamping, optimizer groups, hidden-state targets, folded export): see [Quantisation-aware training while distilling](../guides/offpolicy-distillation.md#quantisation-aware-training-while-distilling).

### In pgs distill and pgs rl

The on-policy trainers run trainer plugins from their own `plugins:` section (`plugins: {custom: [...]}`, the same
entries as `plugins.custom` here), with the hooks that make sense there:

| Hook | pgs distill | pgs rl |
|---|---|---|
| `setup`, `transform_model` (before sharding), `on_train_start`, `metrics`, `state_dict` / `load_state_dict`, `on_train_end` | yes | yes |
| `on_forward_start` | once per optimizer step, before its forwards, with an empty batch | same |
| `export_state_dict`, `on_export_saved` | the `final` export | the `final` export |
| `rollout_weights(named, ctx)` | every weight push to a vLLM engine | every weight push (FSDP: gathered, every rank) |
| `param_groups`, `on_before_optimizer_step`, `on_after_optimizer_step` | yes | refused at startup |
| `loss`, `transform_targets`, `feature_requests` | refused | refused |

`rollout_weights` returns the (name, tensor) pairs the engine loads: a plugin whose forward differs from the plain
architecture (fake quantisation) returns what its forward computes with, so the engine samples from the model being
trained. The engine also receives them before the first rollout. Resume checkpoints (`step_*`) hold the architecture's
tensors only; what a plugin adds lives in `plugins.pt` through its `state_dict`. Plugins are refused with `lora.rank`
in `pgs rl`. `on_export_saved(path, ctx)` runs after an export is written (rank 0; `palingenesis.qat:FloatQAT` writes
the packed checkpoint next to it).

