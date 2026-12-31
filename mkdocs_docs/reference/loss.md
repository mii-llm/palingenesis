# Loss Functions

*The SFT loss of `pgs train`: how each trained token counts, and how the logits are kept from filling GPU memory.
Cross-entropy by default; token-weighting objectives are opt-in.*

---

| Loss | How it is enabled | Use it when |
|---|---|---|
| [Cut Cross-Entropy](#cut-cross-entropy) | the default when the `cut-cross-entropy` package is installed and the [conditions](#cut-cross-entropy) hold | always, when it applies: the logits are never formed |
| [Chunked cross-entropy](#chunked-cross-entropy) | the default otherwise (`memory.chunked_loss: true`) | large vocabularies or long sequences: at most one slice of the logits exists at a time |
| [Plain cross-entropy](#plain-cross-entropy) | `memory.chunked_loss: false` | debugging; small models and short sequences |
| [DEFT](#deft), [DFT](#dft), [CADFT](#cadft), [InfoSFT](#infosft), [BV-SFT](#bv-sft) | `plugins.deft` / `dft` / `cadft` / `info_sft` / `bv_sft: true` | experiments; read the [measurement](#deft) first |
| [Pre-RL](#pre-rl) | `plugins.pre_rl: true` | an SFT stage before RL, when output diversity matters |

The three cross-entropy paths compute the same loss. The token-weighting objectives (`deft`, `dft`, `cadft`,
`info_sft`, `bv_sft`, `pre_rl`) are exclusive: enabling more than one is a configuration error. Other modes have their own
objectives: [DPO](../guides/dpo.md#objectives), [off-policy distillation](../guides/offpolicy-distillation.md#losses),
[on-policy distillation](../guides/distillation.md#teachers-and-losses) and [RL](../guides/rl.md#the-objective).

**Precision.** The loss arithmetic runs in float32 for bf16, fp16 and fp32 models, and in float64 for a float64 model
(`palingenesis.loss.loss_dtype`).

---

## Cut Cross-Entropy

Cut Cross-Entropy (Apple, ICLR 2025) computes cross-entropy without forming the `[tokens, vocab]` logit tensor: a
Triton kernel takes the dot product with the target token's output row and the log-sum-exp over the vocabulary block
by block in on-chip memory. The loss then needs memory for the hidden states, not for the logits. For scale: the
float32 logits of 4 × 8192 tokens with a 262k vocabulary take 34 GB.

```bash
pip install "palingenesis[loss]"   # or: pip install cut-cross-entropy
```

It is used, in place of chunked cross-entropy, when all of these hold:

- `memory.chunked_loss: true` (the default) and the package imports;
- `model.compile: false`. With compile on, the chunked cross-entropy is used instead: on a Qwen3.5-2B run on an A100
  it was faster (10.1k against 9.1k tokens/s; peak 17.5 against 16.8 GiB), so CCE is the memory option there;
- no token-weighting objective is enabled (they need the probabilities) and `train.stable_softmax` is false;
- the model's output head has no logit transform (Cohere's `logit_scale`, Gemma's final soft-capping: these use
  chunked cross-entropy);
- the run is plain SFT: SeCO, DPO and off-policy distillation compute their own losses;
- the GPU can compile its kernels. On AMD GPUs other than gfx942 at `memory.float32_matmul_precision: high` it cannot
  (tf32 Triton dots): chunked cross-entropy is used with a warning, and `float32_matmul_precision: highest` lets it run.

The log says `Using Cut Cross-Entropy (Apple): zero logit materialization` when it is active.

On CUDA, the chunked cross-entropy (and the full-logits path, and SeCO's chunk loss) computes each slice through
torch.compile'd kernels that read the logits in their own dtype and compute in float32, whether or not
`model.compile` is on: the same float32 arithmetic without a float32 copy of the logits. On SeCO with Qwen3.5-0.8B
and 32k-token rows on an A100, this took the loss's kernels from 651 to 280 ms per step and the peak from 33.9 to
30.0 GiB. The first step compiles it (seconds); if compiling fails, a warning says so and the loss is computed
eagerly.

---

## Chunked cross-entropy

Only positions with a label reach the output head: their hidden states are gathered and projected a slice at a time,
each slice's loss back-propagated at once, so the peak is one slice of logits and the head's work is proportional to
the trained tokens. The number of slices is computed for each batch from its token count and the vocabulary size,
about 2 GB of float32 logits per slice (`LOSS_CHUNK_TARGET_GB` in `palingenesis/train.py`).

```yaml
memory:
  chunked_loss: true   # the default
```

`memory.loss_num_chunks` is accepted for old configs but has no effect (a warning says so).

With FSDP, the head stays unsharded during the slice loop (no repeated all-gathers) and its gradient reduce-scatter
runs once, after the last slice.

---

## Plain cross-entropy

$$
L = -\frac{1}{N} \sum_t \log p_\theta(y_t)
$$

where $y_t$ is the target token at trained position $t$ and $N$ the number of trained tokens (see
[normalization](#loss-normalization)).
{: .pg-where }

Used with `memory.chunked_loss: false`, or when the output head cannot be found. Forms the full `[B, S, V]` logits.

---

## DEFT

Dynamic Entropy Fine-Tuning (arXiv:2602.11424). Each token's cross-entropy is multiplied by a stop-gradient gate:

$$
\ell_t = -\operatorname{sg}\!\big(p_t^{\alpha_t}\big)\,\log p_t, \qquad \alpha_t = \sum_v p_v^2
$$

where $p_t$ is the model's probability of the target token, $p_v$ its probability of vocabulary entry $v$, and
$\operatorname{sg}$ a stop-gradient.
{: .pg-where }

$\alpha_t$ is the collision probability, $e^{-H_2}$ with $H_2$ the Rényi-2 entropy: near 0 for a diffuse prediction,
near 1 for a concentrated one. The gradient on the target logit is $-p_t^{\alpha_t}(1 - p_t)$. A diffuse prediction
keeps (almost) the full cross-entropy gradient; a confident one behaves like DFT's $p_t$ gate, suppressing tokens the
model confidently disagrees with. No hyperparameters.

```yaml
plugins:
  deft: true
```

The paper reports gains fine-tuning **base** math models on NuminaMath (Qwen2.5-Math-1.5B, MATH-500: 41.7 with
cross-entropy, 61.4 with DEFT).

!!! warning "On a post-trained model it can do worse than cross-entropy"
    One run per objective: Qwen3-0.6B (post-trained, non-thinking), 30k NuminaMath-CoT conversations, the paper's
    recipe (1 epoch, learning rate 5e-5, cosine, warmup 0.1, fp32 master weights), greedy evaluation:

    | | MATH-500 | GSM8K |
    |---|---|---|
    | Base model | 52.8 | 64.0 |
    | Cross-entropy | 35.0 | 55.3 |
    | DEFT | 30.2 | 48.5 |
    | DFT | 5.0 | 2.6 (collapsed into repetition) |

    All three degraded a model that was already good at math at this learning rate, the token-weighted ones more.
    Compare against cross-entropy on your own model and held-out data before enabling one.

## DFT

Dynamic Fine-Tuning (Wu et al., 2025): each token's cross-entropy is weighted by $\operatorname{sg}(p_t)$, so a token
the model finds unlikely contributes little. `plugins.dft: true`. DEFT's confident limit.

## CADFT

Compatibility-Aware DFT (arXiv:2606.11206): DFT's $p_t$ gate times a per-row weight $\exp(-\beta \max(z_b, 0))$, where
$z_b$ is the z-score of row $b$'s mean NLL within the batch: rows much harder than the batch's average are
down-weighted. `plugins.cadft: true`, $\beta$ = `plugins.cadft_beta` (default 1.0).

## InfoSFT

Information-aware token weighting (arXiv:2605.14967): the gate is
$q\,[\operatorname{logit}(\bar p) - \operatorname{logit}(q)]_+$ with $q = p_t$, divided by its mean over the batch's
trained tokens (so the loss keeps the scale of cross-entropy). Tokens the model already predicts with probability
above $\bar p$ get no weight. `plugins.info_sft: true`, $\bar p$ = `plugins.info_sft_pbar` (default 0.93).

## BV-SFT

Bernoulli-Variance SFT: each token's cross-entropy is multiplied by a stop-gradient gate peaked at the learning
frontier ($p_t = 0.5$) and normalized to mean 1 over the micro-batch's trained tokens:

$$
r_t = \big(4\,p_t(1 - p_t)\big)^\gamma, \qquad w_t = \frac{\operatorname{sg}(r_t)}{\bar r + 10^{-8}}, \qquad \ell_t = -w_t \log p_t
$$

where $\gamma$ = `plugins.bv_sft_gamma` (default 0.5, giving $r_t = 2\sqrt{p_t(1-p_t)}$) and $\bar r$ is the mean of
$r_t$ over trained tokens in the micro-batch.
{: .pg-where }

Unlike cross-entropy (which amplifies rare $p_t \to 0$ tokens) and DFT (which keeps full weight on already-certain
$p_t \to 1$ tokens and sharpens away `pass@k` diversity), BV-SFT down-weights both extremes and concentrates updates
where the model is actively uncertain. Keeping $\bar w = 1$ preserves standard SFT learning rates. Enable with
`plugins.bv_sft: true`.

### Chunked token-gated objectives

With `memory.chunked_loss: true` (the default), DEFT, DFT, InfoSFT, CADFT and BV-SFT are computed chunk by chunk along
the sequence, never forming the full `[B, S, V]` logits; the result equals the full-logit definitions
(`tests/test_chunked_gated_losses.py`, `tests/test_bv_sft.py`). InfoSFT, CADFT and BV-SFT need batch statistics
(mean weight or per-row NLL z-scores), which one extra no-grad pass over the chunks provides. Per-token objectives
(`deft`, `dft`, `info_sft`, `bv_sft`) skip projecting masked prompt and padding positions through `lm_head`.

## Pre-RL

`plugins.pre_rl: true` (arXiv:2605.29303): tokens whose predictive entropy is above 2 nats or whose KL to a reference
is above 0.5 nats get no cross-entropy; they get an entropy bonus (`plugins.pre_rl_entropy_coeff`) and a KL penalty
(`plugins.pre_rl_kl_coeff`) instead, to keep the output diversity a later RL stage explores with. The reference is
the model as training starts, evaluated on the micro-batch being trained (one copy of the weights, each rank its
shards, and one forward without gradients per micro-batch). Always forms the full logits (no chunking, no Cut
Cross-Entropy), and is normalized per micro-batch, not as below. Not with `data.turn_scaling`,
`train.stable_softmax` or MoE models.

---

## Loss normalization

The cross-entropy paths and the token-gated objectives use `sum` reduction divided by the micro-batch's trained-token
count, summed over the data-parallel ranks, times the gradient-accumulation steps:

$$
L = \frac{\sum_t \ell_t}{N_{\text{global}} \cdot G}
$$

where $\ell_t$ is the per-token loss, $N_{\text{global}}$ the micro-batch's trained tokens all-reduced across
data-parallel ranks, and $G$ = `train.gradient_accumulation_steps`.
{: .pg-where }

Within a micro-batch every trained token then has the same weight whatever rank it lands on; a per-rank mean would
give the tokens of a rank with fewer trained tokens a larger weight.

---

*For the research behind these objectives, see [Architecture → Research](../architecture/research.md).*
