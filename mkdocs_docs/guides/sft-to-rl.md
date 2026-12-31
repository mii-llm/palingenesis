# SFT → RL Transition

*Which SFT checkpoint to hand to GRPO: the one with the lowest SFT loss is not necessarily the best start for RL.*

---

!!! abstract "When to read this"
    You are running SFT now and plan [reinforcement learning](rl.md) (GRPO) or [DPO](dpo.md) on the result. In short: turn on [entropy monitoring](#detection-entropy-monitoring), [stop early](#1-stop-early), keep the SFT and RL data disjoint, and hand RL the [EMA checkpoint](#4-use-the-ema-checkpoint-for-rl). A complete config is at the [end of the page](#the-full-config).

## The mechanism of failure

Early in SFT the output distribution is broad: given a prompt, the model assigns non-trivial probability to many continuations, some right and some wrong. The distribution has *entropy*.

As SFT progresses, the model becomes confident on the training data and puts most of the probability on the reference continuation. Loss decreases and benchmarks often improve, while the *width* of the distribution shrinks: the entropy drops.

GRPO samples K rollouts per prompt, scores them, and reinforces the better ones relative to the worse ones. If the K rollouts are nearly identical, their rewards do not vary, the advantages are zero and the gradient vanishes: RL learns nothing on that prompt.

This is a property of the SFT checkpoint, not of GRPO: training too long on imitation removes the exploration that RL needs.

---

## The evidence

- [arXiv:2606.18487](https://arxiv.org/abs/2606.18487) reports, on Qwen2.5-Coder-3B, that pre-RL pass@1 rises monotonically with SFT depth while the peak pass@10 reached by GRPO afterwards falls (from 0.806 to 0.481): the checkpoint with the highest pass@1 is not the best start for RL.
- [arXiv:2606.09932](https://arxiv.org/abs/2606.09932) reports that excessive SFT produces over-confident token distributions that are harder to optimize in the RL stage.

The conclusion: **the best SFT checkpoint for RL is not necessarily the one with the lowest SFT loss.**

---

## Detection: entropy monitoring

palingenesis tracks output entropy during training when you enable it:

```yaml
logging:
  rl_readiness: true
  rl_entropy_floor: 1.0    # nats; the default
```

Every logging step it takes up to 64 positions that get loss in the current batch, computes the entropy of the model's next-token distribution there, and logs it as `health/output_entropy` (`health/output_entropy_ema` is the mean over recent logging steps, `health/entropy_trend` its relative change). With chunked loss and Cut Cross-Entropy, where the full logit tensor is never materialized, only the sampled positions are projected through the LM head, so the cost is negligible. It is refused with `memory.seco` and with pipeline parallelism (`parallel.pp_degree > 1`), which keep no full-sequence hidden states.

When the moving average drops below `rl_entropy_floor`, the log shows a warning once:

```
⚠️  RL-READINESS WARNING: Output entropy collapsed to 0.93 (floor=1.00). If you plan RL after SFT, consider stopping NOW. ...
```

and `health/rl_readiness_warning` turns to 1.

---

## The rules

### 1. Stop early

Do not pick the RL starting point by SFT loss. Save checkpoints along the run (for example once per epoch), and compare a few of them with a short RL pilot on the same prompts: the one RL improves most is the one to continue from. Entropy (below) narrows the candidates.

### 2. Keep SFT and RL data disjoint

[arXiv:2604.13515](https://arxiv.org/abs/2604.13515) reports interference when the same problems appear in both the SFT and the GRPO training sets: the model gets "imitate this solution" from SFT and "explore beyond this solution" from RL. Use separate data splits.

### 3. Preserve diversity actively

Stopping early is not the only lever: two SFT objectives directly protect exploration diversity for downstream RL:

- **`plugins.bv_sft: true`** (Bernoulli-Variance SFT; [Loss Functions](../reference/loss.md#bv-sft)): weights each token by $(4\,p_t(1-p_t))^\gamma$ ($\gamma = 0.5$ default), normalized to mean 1. Because it suppresses both $p_t \to 0$ outliers (forgetting and repetition loops) and $p_t \to 1$ boilerplate (the mode-sharpening that collapses `pass@k` under DFT), it keeps `pass@k` diversity intact without needing a reference model or full logits (runs chunked under `memory.chunked_loss`, and works with MoE models).
- **`plugins.pre_rl: true`** ([arXiv:2605.29303](https://arxiv.org/abs/2605.29303)): explicitly splits tokens by entropy and KL against a frozen copy of the starting model.

```yaml
plugins:
  pre_rl: true           # one objective per run: no deft/dft/cadft/info_sft/bv_sft
  pre_rl_entropy_coeff: 0.1
  pre_rl_kl_coeff: 0.5
```

`pre_rl` splits tokens by entropy and by KL from the reference: the model as training starts (the paper's base model), evaluated on the batch being trained. "Safe" tokens (low entropy, low KL) get normal cross-entropy. "Unsafe" tokens, where the distribution is still wide or already drifting, are excluded from imitation and instead get:

- **Entropy bonus**: $+H(p_\theta)$, which rewards output diversity
- **KL anchor**: $-\mathrm{KL}(p_\theta \,\Vert\, p_{\text{ref}})$, which penalizes drift from the reference distribution

As a loss to minimise, each term averaged over its own tokens:

$$
L = \mathrm{CE}_{\text{safe}} \;-\; c_H \, \overline{H(p_\theta)}_{\text{unsafe}} \;+\; c_{\mathrm{KL}} \, \overline{\mathrm{KL}(p_\theta \,\Vert\, p_{\text{ref}})}_{\text{unsafe}}
$$

where $p_\theta$ is the model's next-token distribution, $p_{\text{ref}}$ the starting model's, $c_H$ is `pre_rl_entropy_coeff` and $c_{\mathrm{KL}}$ is `pre_rl_kl_coeff`.
{: .pg-where }

Together, these slow the entropy collapse while still allowing the model to learn the task format.

!!! warning "pre_rl is one objective among alternatives, not an add-on"
    The training loop runs **exactly one** loss objective; enabling `pre_rl` together with `deft`, `dft`, `cadft`, `info_sft` or `bv_sft` is a configuration error, and it is refused with `memory.seco`. It needs the full logits, so `memory.chunked_loss` is not used while it is on (a log line says so): batch × seq × vocab logits are materialized, plus float32 copies inside the loss and the reference's logits, roughly 15–20 GB extra at batch 4 × seq 4096 × 150k vocabulary. The reference costs one copy of the weights (each GPU keeps its own shards) and one forward without gradients per micro-batch. Refused on MoE models (the reference forward would count in the router balancing).

`train.base_merge` (experimental) is another lever: every `base_merge_every` steps it moves the weights a fraction `base_merge_ratio` back toward the starting model (`base_merge_method: lerp` or `slerp`). It also modifies the weights outside the optimizer, so combining it with `train.ema` logs a warning that the interaction is unverified at scale: use one of the two.

### 4. Use the EMA checkpoint for RL

With `train.ema: true`, the final export is the exponential moving average of the weights over training, less tied to the last batches than the raw final weights. `<output_dir>/final/` holds the EMA weights; the periodic `step-N/` checkpoints hold the raw weights at that step.

---

## Reading the entropy

There are no calibrated thresholds: the entropy of the next-token distribution depends on the model, its tokenizer, the data and the share of templated tokens, and the papers above do not give values to compare with. Read it relative to the start of the run:

- **Compare with the first logged value.** A steady fall over the run, and a `health/entropy_trend` that stays negative, is the pattern to act on; a drop in the first steps while the model learns the format is expected.
- **Set `rl_entropy_floor` from your own runs.** The default (1.0 nats) is a coarse alarm. Once an RL pilot has shown which SFT checkpoints still train well, set the floor near the entropy of the last good one.
- **Confirm with sampling.** Sample K completions per prompt from a candidate checkpoint at the RL temperature: if they are nearly identical on most prompts, GRPO will have little signal there (`pgs screen` measures the share of prompts with zero reward variance).

---

## Recovery (if you have already over-trained)

If entropy has collapsed but you need an RL-viable checkpoint:

**Option 1: Interpolate back toward the start.** Mix the overtrained model with the model SFT started from:

$$
\theta_{\text{new}} = 0.7\,\theta_{\text{SFT}} + 0.3\,\theta_{\text{base}}
$$

```bash
pgs merge interpolate runs/base runs/sft/final --lam 0.7 -o runs/sft_interp_0.7
```

This partially restores the starting model's distribution. Evaluate a few values of `lam` ([Model Merging](merging.md#choosing-lam-and-adopting-a-merge)). `train.base_merge` applies the same pull periodically during training, not to a finished checkpoint.

**Option 2: Use an earlier checkpoint.** The periodic checkpoints saved during training each have a different entropy. Pick by entropy and by an RL pilot rather than by the lowest loss.

**Option 3: Re-train with `pre_rl: true`.** This costs another training run.

---

## The full config

```yaml title="For RL-bound SFT"
train:
  epochs: 2
  ema: true
  ema_decay: 0.999

plugins:
  pre_rl: true           # cannot combine with deft / dft / cadft / info_sft / bv_sft
  pre_rl_entropy_coeff: 0.1
  pre_rl_kl_coeff: 0.5

logging:
  rl_readiness: true
  rl_entropy_floor: 1.0
```

This produces a checkpoint that has learned the task format on the tokens that are safe to imitate, keeps more output diversity for GRPO to explore, and is anchored near the reference distribution.

**Next:** [Reinforcement Learning](rl.md) to train it, [Health Monitoring](../reference/health.md) for the other `health/*` metrics, and the [configuration reference](../reference/configuration.md) for every key above.
