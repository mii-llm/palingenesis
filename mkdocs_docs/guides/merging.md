# Model Merging

`palingenesis.merge` combines checkpoints that share an architecture, in weight space, without training. Use it for:

- **partial interpolation back:** pull an SFT, RL or distillation endpoint that overshot back toward its start;
- **adding an expert:** add what an expert learned on top of a shared base to another model (task arithmetic);
- **soups:** average same-origin checkpoints;
- **materializing:** make a partial training checkpoint loadable.

Merging costs seconds and no GPU; evaluating the result is the real cost. Use it after training, when you have
checkpoints to combine; use [Margin Surgery](surgery.md) when one decision moved, and the
[`pgs merge` reference](../reference/cli.md#merge) for every flag.

```bash
pgs merge interpolate runs/start/final runs/rl/final --lam 0.3 -o runs/rl_interp_0.3
pgs merge task-arithmetic --base Qwen/Qwen3.5-0.8B runs/agent/final:1 runs/expert/final:0.3 -o runs/agent_plus_expert
pgs merge transplant --anchor runs/s660 runs/s660:runs/s661:0.8 runs/s655:runs/s659:0.35 -o runs/v3
pgs merge transplant --anchor runs/start runs/start:runs/rl:1.0 --exclude embed_head -o runs/rl_trunk_only
pgs merge geometry cr3=runs/s655:runs/s660 cr2=runs/s655:runs/s659 harbor=runs/s660:runs/s661 --by-module
pgs merge soup runs/a/final runs/b/final runs/c/final -o runs/soup
pgs merge search runs/start/final runs/rl/final --eval-cmd "python eval_one.py {model}" --exclude-blocks embed_head -o runs/best_merge --json
pgs merge linear runs/a/final:0.7 runs/b/final:0.3 -o runs/mix
pgs merge materialize runs/sft/step-200/model --template runs/sft/final -o runs/sft_step200
```

```python
from palingenesis import merge

merge.interpolate("runs/start/final", "runs/rl/final", 0.3, "runs/rl_interp_0.3")
merge.task_arithmetic("Qwen/Qwen3.5-0.8B", ["runs/agent/final", "runs/expert/final"], [1.0, 0.3], "runs/agent_plus_expert")
report = merge.soup(["runs/a/final", "runs/b/final"], "runs/soup")
print(report)            # e.g. "soup: 488 tensors -> runs/soup"
```

## Operations

In the formulas, $W_i$ are the source models' weights (one tensor at a time), $W_{\text{base}}$ the shared base, $k$
the number of models, and $\lambda$, $a_i$, $l_i$ the coefficients you pass (`lam`, the weights).

| Operation | Formula | Typical use |
|---|---|---|
| `interpolate(start, end, lam)` | $W = W_{\text{start}} + \lambda\,(W_{\text{end}} - W_{\text{start}})$ | keep part of a fine-tuning's gain and drop its side effects ($\lambda$ = .3–.5); $\lambda$ outside $[0, 1]$ extrapolates |
| `linear(models, weights)` | $W = \sum_i a_i W_i$, with $\sum_i a_i = 1$ | weighted mixes of siblings (`unnormalized=True` allows other sums) |
| `soup(models)` | $W = \frac{1}{k}\sum_i W_i$ | averaging same-origin runs (seeds, sibling stages) |
| `task_arithmetic(base, models, weights)` | $W = W_{\text{base}} + \sum_i l_i\,(W_i - W_{\text{base}})$ | add each model's change from a shared base; with weights `[1, lam]`, model A keeps all of its own training and gains $\lambda$ of B's ([Ilharco et al., 2023](https://arxiv.org/abs/2212.04089)) |
| `transplant(anchor, deltas, include, exclude)` | $W = W_{\text{anchor}} + \sum_i l_i\,(W_{\text{end},i} - W_{\text{start},i})$ on selected tensors | multi-parent task arithmetic for branched RL/SFT lineages; optional `include` / `exclude` filters restrict grafting to architecture-agnostic module buckets (`embed_head`, `linear_attn`, `self_attn`, `mlp`, `norm`, `vision`) or tensor-name substrings ([Ilharco et al., 2023](https://arxiv.org/abs/2212.04089); [Ortiz-Jiménez et al., 2023](https://arxiv.org/abs/2305.12827)) |
| `delta_geometry(pairs, eps, by_module)` | streaming float64 $\lVert \Delta_i \rVert_2$, RMS, active share ($\lvert \Delta_i \rvert > \varepsilon$), pairwise cosine, and joint-active sign agreement | inspect task-vector alignment, sparsity, and per-block energy share (`by_module=True` / `--by-module`) before choosing a merge rule ([McClendon, 2026](https://arxiv.org/abs/2607.16062); [RAM](https://arxiv.org/abs/2601.13572)) |
| `model_stock(base, models)` | $W = W_{\text{base}} + t\,\big(\tfrac{1}{k}\sum_i W_i - W_{\text{base}}\big)$, with $t$ per tensor (below) | several fine-tunes of one base: keeps what they agree on and shrinks toward the base where they disagree ([Model Stock](https://arxiv.org/abs/2403.19522)); `filter_wise=True` gives one $t$ per output row |
| `ram(base, models, eps)` | per element: a change ($\lvert W_i - W_{\text{base}} \rvert > \varepsilon$, $\varepsilon$ = `eps`) made by one model is kept whole; changes made by several are averaged | combining RL-trained experts, whose task vectors are sparse and nearly orthogonal ([RAM](https://arxiv.org/abs/2601.13572)): averaging would dilute each one's unique changes by $1/k$ |
| `merge_search(models, evaluator, ...)` | streaming sweep over endpoints, equal `soup`, scalar `interpolate` (`lambdas`), and block-excluded `transplant` (`exclude_blocks`) | automated Pareto & paired-bootstrap search (`pgs merge search`); builds one candidate at a time, deletes temp dirs immediately, and materializes only the winner to `-o` |
| `materialize(checkpoint, template)` | the checkpoint's tensors + the template's other tensors and files | intermediate training saves that hold only the trained (text) weights and a training config |

Model Stock's ratio, per tensor (per output row with `filter_wise=True`):

$$
t = \frac{k\,c}{1 + (k - 1)\,c}
$$

where $c$ is the mean pairwise cosine of the task vectors $W_i - W_{\text{base}}$ (clamped to $[0, 1]$): $c \to 1$
gives the plain average, $c \to 0$ keeps the base.
{: .pg-where }

Why task arithmetic for adding an expert rather than a linear merge: $a A + (1 - a) B$ also pulls A back toward the base
by $1 - a$, undoing part of A's training. $A + \lambda\,(B - W_{\text{base}})$ adds only what B learned.

### Which method for which situation

Measure the task vectors $W_i - W_{\text{base}}$ before choosing with `pgs merge geometry` (`delta_geometry`). Two numbers decide: how many weights each model changed
(the share above a small threshold such as 1e-5), and how aligned the changes are (pairwise cosine, and the share of
weights changed by both models whose signs agree). Typical patterns for short RL runs at a low learning rate:

- **Sparse task vectors.** A minority of the weights changes by more than 1e-5.
- **Separately trained experts are nearly orthogonal.** Pairwise cosines near 0, and sign agreement near 50% where two
  experts changed the same weight.
- **Checkpoints of one run share a path.** High cosine and sign agreement between an early and a late checkpoint.

| Situation | Suited | Not suited, and why |
|---|---|---|
| A run overshot (general skills drifted) | `interpolate` toward the start (WiSE-FT); `soup` or `model_stock` of its checkpoints (checkpoints of one run agree, so Model Stock's $t$ is close to 1: a mild shrink of the checkpoint average) | `ram` and TIES: checkpoints share signs, so there is nothing to disentangle |
| Combining experts trained separately from one base | `task_arithmetic` (keeps each whole; interference is low when the vectors are orthogonal); `ram` (also averages the overlapping elements) | `linear`, `soup`, `model_stock`: they divide each expert by about $k$ (for nearly orthogonal task vectors $c \approx 0$, so Model Stock's $t$ is small and the merge stays close to the base). TIES sign election at ~50% agreement is a coin flip. DARE's random drop + rescale adds noise to already sparse vectors |
| Branched RL/SFT tree (sibling branch from an earlier ancestor + downstream stage) | `transplant` (`anchor + Σ l_i (end_i - start_i)`): keeps `anchor` undiluted, pulls back a downstream stage, and grafts a near-orthogonal sibling delta from its own parent (verified via `pgs merge geometry`) | `linear` / `soup` over the tree: mixes in the earlier ancestor and dilutes `anchor`'s own intermediate stage |

A merge cannot remove a regression that an expert already has: check each expert alone before merging.

!!! warning "Drift boundary of linear merging (validated empirically)"
    Task arithmetic and `transplant` rely on staying close to the linearized tangent regime ([Ortiz-Jiménez et al., 2023](https://arxiv.org/abs/2305.12827)). On 0.8B RL lineages measured with `pgs merge geometry`:
    - **Low-drift, complementary branches** ($L_2 \lesssim 0.38$, pairwise $\cos \ge 0.14$): `transplant` beats both raw endpoints, 2-way interpolation, and checkpoint soups simultaneously.
    - **High cumulative drift across opposing decision boundaries** ($L_2 \gtrsim 0.45$, $>40\%$ active weights above $10^{-5}$, e.g. 100% tool-heavy coding RL followed by 100% abstention/calibration RL): linear merges can exhibit **concave boundary loss** (scoring below all endpoints on multi-turn agentic suites) even when global cosine is slightly positive. When `pgs merge geometry` shows high cumulative norm and active share across antagonistic stages, co-train both domains in the same RL batches instead of merging sequentially.

### Ternary models

A linear merge of ternary models is not ternary. `pgs merge ternary` (`requantize`, `vote`, `ties`, `consensus`) writes a ternary model and verifies it: see [Ternary QAT: merging](ternary-qat.md#merging-ternary-models).

## Guarantees

- **Tensors are matched by name**, so checkpoints sharded differently merge correctly. Every shape must match.
- **Math runs in float32**, one tensor at a time, so memory stays at one output shard plus one tensor per source. The result
  is saved in the template's dtype, or `dtype=` / `--dtype`.
- **The output mirrors the template:** its tensor set, its shard layout and index, and its non-weight files (config,
  tokenizer, chat template, generation and processor configs). Training-only files are not copied. The template defaults to
  the start (`interpolate`) or the first model; set it with `template=` / `--template`.
- **Missing tensors:** a tensor that some source lacks is an error by default. `missing="template"` copies the template's
  tensor unchanged, and the report counts how many were copied.
- **Extra tensors:** tensors present in a source but not in the template are an error by default; `extra="drop"` leaves
  them out.
- **Integer buffers** are copied, and must be equal across sources. Non-finite merged values are an error.
- **Provenance:** `merge_config.json` in the output records the method, sources, coefficients, base, template, dtype,
  rounding, seed, edit survival and counts.
- **Sources** can be local directories or Hugging Face model ids.

`pgs merge` refuses to write into a non-empty directory unless you pass `--overwrite`.

## Precision of small edits

Public checkpoints are stored in bf16, so their weights already sit on the bf16 grid. bf16 keeps 8 significant bits:
one ulp is $2^{-7}$ to $2^{-8}$ of a weight's magnitude. An edit far smaller than that, such as a merge with a small `lam`
between close siblings or a margin-surgery step ($\lVert \Delta \rVert$ around $10^{-3}$ to $10^{-5}$ of $\lVert W \rVert$), is computed correctly in float32. Saving it
with round-to-nearest then sends almost every element back to its original value, so the edit vanishes: in simulation
1–6% of it survives.

**Stochastic rounding** (SR) rounds each element up with probability equal to the fraction of an ulp it has moved, so the
saved value is unbiased: $\mathbb{E}\big[\mathrm{SR}(w + d)\big] = w + d$. A few elements move by a whole ulp and the rest stay. Summed over
millions of elements, the saved change points along the intended edit and has its size (projection $\approx 1$). It is
noisier element by element (`norm_ratio` $> 1$). Edits computed from fp32 weights that are off the grid survive
round-to-nearest only on average. With bf16 sources nothing dithers them.

```bash
pgs merge interpolate runs/a/final runs/b/final --lam 0.05 --dtype bf16 --rounding stochastic --seed 0 -o runs/ab_0.05
```

```python
from palingenesis.checkpoint import save_hf_model
save_hf_model(model, tok, out, source_layout=True, dtype=torch.bfloat16, rounding="stochastic", seed=0)
```

- `--rounding {nearest,stochastic}` (default `nearest`) and `--seed` (default 0) exist on every `pgs merge` command
  except `ternary`, and `rounding=` / `seed=` on every merge function. Each tensor's noise is seeded from `(seed, name)`, so the output is
  reproducible and does not depend on tensor order or sharding. SR applies when the output dtype is bf16 or fp16.
  Casts to fp32 are exact anyway.
- **Measured survival:** every merge records `edit_survival` against the first model in `merge_config.json`:
  `projection` $= \langle W_{\text{saved}} - W_0,\ \Delta \rangle / \lVert \Delta \rVert^2$, `norm_ratio`
  $= \lVert W_{\text{saved}} - W_0 \rVert / \lVert \Delta \rVert$ and `changed_frac`, where $W_0$ is the first model and
  $\Delta$ the intended edit. It is computed per tensor while merging, which
  adds one float64 pass per tensor. With nearest rounding to a 16-bit dtype, a projection below 0.5 logs a warning. Use
  `--rounding stochastic` then.
- `save_hf_model(..., dtype=, rounding=, seed=)` casts the saved state the same way (`palingenesis.precision.cast_state_dict`).
  Tied weights stay tied, and `config.json` records the saved dtype. In the source layout (Qwen3.5 multimodal exports),
  only the trained weights are cast. Tensors copied from the source checkpoint (the vision tower) keep their stored
  dtype.
- **Serving formats:** `palingenesis.precision.simulate_cast(W, fmt)` rounds to `bf16`, `fp16`, `fp8_e4m3` or
  `fp8_e5m2`, using a per-tensor amax scale for fp8 as common fp8 serving does. Check whether an edit survives serving with
  `q = simulate_cast(W, fmt); edit_survival(q, q + delta, simulate_cast(W + delta, fmt))`. fp8 steps are 16–32× coarser
  than bf16. A sub-ulp edit survives fp8 serving of off-grid (fp32 or bf16) weights only on average, through the weights'
  own offsets on the fp8 grid, so check large enough tensors. GPTQ / AWQ int4 are not simulated: their rounding depends on
  calibration data and error feedback.

!!! check "How to check a merge"
    Read the `Edit` line of the report (`edit_survival` in `merge_config.json`): a projection near 1 means the edit was written (below 0.5 with
    nearest rounding, a warning is logged: re-run with `--rounding stochastic`). Then evaluate the merge on the same
    battery as its sources, as below.

## Choosing lam and adopting a merge

- **Gate every candidate:** evaluate a few lam values (e.g. .3 and .5) on the same battery as the endpoints, and adopt the
  largest lam that passes every gate against the start and keeps the gain you trained for. Merges cost seconds; evaluations
  are the cost.
- **Compare interpolating back with stopping early.** An interpolation of a finished SFT toward its start can keep most
  of the task gain while recovering instruction-following losses, which an intermediate checkpoint of the same run does
  not necessarily do (early checkpoints can loop more). Evaluate both before adopting either.
- **Build experts from the base** and add them with task arithmetic. Continue training from the merge, with the KL reference
  set to the merge, so later stages keep what it added.
- **Recipes reported on large models may not transfer to small ones.** Adding a delta from continued pretraining alone, or
  a "chat vector" ([Huang et al., 2023](https://arxiv.org/abs/2310.04799)), at full strength can collapse instruction
  following on a small model. Re-check such recipes at your scale, starting from a small lam.
- **Knowledge from raw text:** continued pretraining, then SFT, both from the base, added at a small lam; the recipe is in
  [Pretraining and Continued Pretraining](pretraining.md#continued-pretraining-of-an-instruction-tuned-model).
- Merge only checkpoints of the same architecture and the same origin (shared base or shared initialization).
