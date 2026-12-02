# Quantisation-Aware Training (FP4 / FP8)

*Train or distill a model so that it keeps its quality once its weights (and optionally activations) are stored in NVFP4, MXFP4 or FP8, then export a checkpoint vLLM serves.*

!!! tip "When to use this"
    - You will serve the model in NVFP4 / MXFP4 (Blackwell, or 4-bit weights on Ampere / Hopper) or FP8, and round-to-nearest quantisation (PTQ) loses too much.
    - The model is small (0.5B to a few B parameters): the fewer the parameters, the more a 4-bit grid costs.
    - You are distilling or fine-tuning anyway: QAT is the same run with fake quantisation in the forward.

    FP8 rarely needs QAT (its PTQ is close to lossless, see [Measured](#measured)). Measure first: `pgs quantize` writes the PTQ checkpoint in seconds.

!!! note "What is measured"
    One model (Qwen3.5-0.8B), one seed, one A100: PTQ, the packed checkpoints in vLLM, the dequantized export, and the QAT recipe below, which recovered more than half of the PTQ model's held-out KL for NVFP4 and MXFP4 without lowering a 200-item GSM8K proxy ([Measured](#measured)). The A100 has no FP4 / FP8 matmuls: training fake-quantises and vLLM serves weight-only, so there are no FP4 speed numbers here. On another model or task, compare the QAT model with `pgs quantize` on held-out KL **and** a task metric before using it: a first recipe made the model worse ([the lesson](#the-first-recipe-a-lesson)).

## The two steps

```bash
# 1. PTQ baseline: how much does the format cost? (packed for vLLM + dequantized bf16 for any loader)
pgs quantize --model Qwen/Qwen3.5-0.8B --format nvfp4 --scales mse --out ptq-nvfp4 --dequantized ptq-nvfp4-bf16

# 2. If the gap is too large: QAT while distilling from the full-precision model
pgs train --config qat.yaml       # writes final/ (dequantized) and final-nvfp4/ (packed, vLLM)
vllm serve runs/qat/final-nvfp4
```

## Recipe: QAT with knowledge distillation

The recommended recipe is quantisation-aware distillation: the student is the model being quantised, the teacher is the same model at full precision, and the loss is the KL divergence between them (no labels needed). Matching the full-precision model's distribution recovers more than training the quantised model on the original labels, which also pulls it away from the behaviour it had (LLM-QAT, BitDistiller, NVIDIA ModelOpt's QAD; see [References](#references)).

```yaml
model:
  name_or_path: Qwen/Qwen3.5-0.8B
  torch_dtype: float32            # fp32 latent weights (bf16 compute with train.bf16): QAT's updates are small
data:
  dataset: data/self_generated.jsonl   # the model's own answers to thousands of distinct prompts (see the notes)
  max_seq_length: 1024
train:
  output_dir: runs/qat
  max_steps: 1000
  per_device_batch_size: 8
  learning_rate: 3.0e-6           # well below the SFT learning rate (see the notes)
  min_learning_rate: 3.0e-7
  warmup_ratio: 0.05
  weight_decay: 0.0
distill:
  enabled: true
  temperature: 1.0
  ce_weight: 0.0                  # pure KL to the teacher
  teachers:
    bf16: {model: Qwen/Qwen3.5-0.8B, dtype: bfloat16}   # the full-precision model
plugins:
  custom:
    - class: palingenesis.qat:FloatQAT
      args:
        format: nvfp4             # nvfp4 | mxfp4 | fp8 | fp8_block
        activations: none         # weight-only; nvfp4 / mxfp4 / fp8: weights and activations
        scales: mse               # MSE-optimal clipping searched before the first step
        freeze_scales_at: 0.9     # the last 10% train on the exported grid
        code_metrics: true        # log codes_changed: how much of the quantised model training moved
```

Notes on the recipe:

- **Data.** Self-generated text (the full-precision model's own sampled answers to diverse prompts) is in the teacher's distribution and needs no labels (LLM-QAT). It must cover what the model will be used for, in the prompt formats it will see, and no single template may dominate: the weights are free to change wherever the data does not constrain them, and with 4-bit weights every change is a whole quantisation step. Thousands of distinct prompts, each seen once, rather than a few hundred repeated. Mix in your SFT data if the model is also being fine-tuned.
- **Start from PTQ.** With `strength: 1` (the default) the first step is the PTQ model. `scales: mse` starts from the PTQ with the lower weight error; that is not always the better model (in the measurements below it lowers the weight error by about 1% and leaves the KL to the bf16 model unchanged for NVFP4, slightly worse for MXFP4), so compare both with `pgs quantize` if the starting point matters. A ramp (`strength: {start: 0.0, end: 0.1}`) eases the switch for a model that is also learning a new task.
- **Learning rate.** Lower than SFT. Adam moves every weight by about the learning rate per step whatever its gradient, and a latent weight that crosses a rounding boundary changes the quantised weight by a whole step: at 1e-5 a first run made no progress until the cosine schedule had brought the rate below about 5e-6. 3e-6 with a cosine to a tenth of it is the measured recipe (1000 steps of batch 8); `codes_changed` ended near 1.6% for MXFP4 in that run. A share that keeps growing while the held-out loss does not fall is noise, not recovery. Keep fp32 latent weights (`model.torch_dtype: float32`): bf16 weights round most such updates away.
- **Judge on held-out data and on the task.** The training KD falling is not the recovery: it also falls when the model fits the training prompts at the expense of everything else. Measure the KL to the bf16 model on held-out text, on the answer tokens (the ones KD trains; prompt tokens are unconstrained and can get worse), and a task metric with the deployment's prompt format.
- **Freeze.** `freeze_scales_at: 0.9` fixes the scales (no moving average: computed once from the weights at that step), so the last steps settle the weights on the grid that is exported.
- **On-policy distillation and RL.** The same plugin runs in `pgs distill` and `pgs rl` (`plugins: {custom: [...]}` in their configs): the rollout engine receives the quantised weights at every push, so the student samples from the model being trained. Start with off-policy KD in `pgs train`; OPD after it fixes what the quantised model does on its own samples.

What to watch (`plugins/float_qat/*`, every `metrics_every` steps): `qerr_mean` / `qerr_max` (relative squared weight error per layer), `saturated_blocks` (share of blocks with a clipped value: high after a freeze means the weights moved past their frozen scales), `clip_mean` (`scales: mse | learned`), `act_amax_max` (NVFP4 activations). `codes_changed` (with `code_metrics: true`) is the share of quantised values whose code differs from the start. The distillation loss (`train/kd_loss`) should fall, but see the note above on what that does and does not show.

### Measured

PTQ of Qwen3.5-0.8B (weight-only, `pgs quantize`), one A100 80GB, `scripts/gpu_checks/fp4_qat.sh`: KL(bf16 ‖ quantised) per token and top-1 agreement over 42k tokens of held-out self-generated text, accuracy on 200 GSM8K test items (greedy, non-thinking; bf16: 0.51; one standard error ≈ 0.035), relative squared weight error averaged over the 150 quantised layers.

| Format, scales | KL (nats) | Top-1 agreement | Accuracy | Weight error |
|---|---|---|---|---|
| `nvfp4`, `max` | 0.142 | 0.812 | 0.455 | 0.0090 |
| `nvfp4`, `mse` | 0.141 | 0.814 | 0.410 | 0.0089 |
| `mxfp4`, `max` | 0.221 | 0.769 | 0.350 | 0.0130 |
| `mxfp4`, `mse` | 0.232 | 0.771 | 0.355 | 0.0128 |
| `fp8`, `max` | 0.0092 | 0.946 | 0.530 | 0.00070 |
| `fp8_block`, `max` | 0.0091 | 0.948 | 0.535 | 0.00070 |

So on a model this small, FP4 PTQ is far from free (NVFP4 loses about 5 points of the proxy, MXFP4 about 16, and a fifth of the next-token choices change), FP8 PTQ is within noise, and the dequantized export computes exactly what the fake-quantised forward computes (maximum logit difference 0). The packed NVFP4 and MXFP4 checkpoints load in vLLM 0.26 on the A100 (accuracy 0.415 and 0.365, within noise of their dequantized twins' 0.455 and 0.350). Only 25% and 20% of the greedy answers were identical to the twins': answers of hundreds of tokens diverge at the first near-tie between two kernels, so that share says little. The check now compares what matters, the log-probability of every token of fixed texts between vLLM on the packed checkpoint and transformers on the twin, against the same statistic for one set of weights in the two engines.

The packed checkpoints compute what their dequantized twins compute: over 6593 tokens of 20 fixed texts, the log-probability vLLM gives each token with the packed checkpoint differs from the one transformers gives with the twin by 0.022 to 0.025 nats on average for all four formats, which is the difference between the two engines on one and the same set of weights (0.022 to 0.026), and well below what the quantisation itself changes (0.29 to 0.40 for FP4, 0.07 to 0.08 for FP8). FP8 and block FP8 weights load on the A100 through Marlin (accuracy 0.54 and 0.505 against 0.53 and 0.535 for their twins).

### QAT with the recipe above

Same model, GPU and script. Training: 1000 steps of batch 8 at 3e-6 (cosine to 3e-7), forward KL to the bf16 model at temperature 1, `scales: mse`, scales frozen at 90%, on 8000 self-generated rows, each seen once: half answers to GSM8K **train** questions in the evaluation's prompt format, half answers to open questions (48 topics × 16 templates). Held-out text: other reasoning questions and other topics. KL on the answer tokens (the ones KD trains) and on all tokens; accuracy on 200 GSM8K test items (bf16: 0.51); the share of answers with a boxed result and the share cut at the 512-token limit.

| | PTQ `mse` → QAT, `nvfp4` | PTQ `mse` → QAT, `mxfp4` |
|---|---|---|
| Held-out KL, answer tokens | 0.0954 → 0.0432 (55% recovered) | 0.1419 → 0.0605 (57% recovered) |
| Held-out KL, all tokens | 0.1286 → 0.0668 | 0.2134 → 0.1048 |
| GSM8K accuracy | 0.415 → 0.435 | 0.355 → 0.500 |
| Answers with a boxed result | 0.65 → 0.725 | 0.70 → 0.82 |
| Answers cut at the length limit | 0.365 → 0.28 | 0.305 → 0.185 |
| Training KD, start → end | 0.0692 → 0.0344 | 0.1233 → 0.0483 |

Both formats meet the check's expectation (at least half of the PTQ model's held-out answer-token KL recovered, accuracy not lowered). MXFP4 gains the most: its QAT model is within noise of bf16 on the proxy, and about 1.6% of its quantised values changed code during the run. More answers finish with a boxed result inside the token limit, so part of the accuracy gain may be format rather than arithmetic.

What this does not show: one model of 0.8B parameters, one seed, a 200-item proxy (one standard error ≈ 0.035, so NVFP4's +0.02 is not a measured gain, only "not lowered"), a training set that contains the evaluation's task family (train split, never the test items), weight-only quantisation, and no inference speed (fake quantisation in training; vLLM's weight-only kernels on the A100).

### The first recipe: a lesson

A first recipe, 300 steps at 1e-5 on 2400 rows of which half were answers to one arithmetic template and the rest a few hundred prompts sampled several times, halved the training KD (NVFP4 0.110 → 0.054), left the held-out all-token KL where PTQ had it (0.140 → 0.141) and lowered GSM8K accuracy from 0.415 to 0.24 (MXFP4: 0.355 → 0.225). The export was not at fault (vLLM on the packed checkpoint and transformers on the dequantized one agreed, and both scored 0.24): the run fitted its narrow prompts at a learning rate that changed quantised values faster than the data could constrain them. Hence the three rules of the recipe: many distinct prompts that cover the use, a learning rate well below SFT's, and a verdict from held-out KL and a task metric, never from the training loss.

## Formats

| `format` | Elements | Scales | Block | Native hardware | vLLM on A100 / H100 | Checkpoint |
|---|---|---|---|---|---|---|
| `nvfp4` | E2M1 (FP4) | E4M3 per block + fp32 per tensor | 16 | Blackwell (W4A4) | weight-only (W4A16, Marlin) | compressed-tensors `nvfp4-pack-quantized` |
| `mxfp4` | E2M1 (FP4) | E8M0 (power of two) | 32 | Blackwell (W4A4) | weight-only (W4A16, Marlin) | compressed-tensors `mxfp4-pack-quantized` |
| `fp8` | E4M3 | fp32 per output row | row | Hopper, Ada, Blackwell | weight-only (W8A16, Marlin) below CC 8.9; W8A8 from CC 8.9 when trained with `activations: fp8` | compressed-tensors `float-quantized` (channel) |
| `fp8_block` | E4M3 | fp32 per 128 × 128 tile | 128 × 128 | Hopper, Blackwell | weight-only below CC 8.9; W8A8 from CC 8.9 (always: see below) | compressed-tensors `float-quantized` (block + dynamic inputs) |

Definitions (palingenesis.qat.formats; the conventions of compressed-tensors, vLLM and torchao):

- **E2M1** values ±{0, 0.5, 1, 1.5, 2, 3, 4, 6}, round to nearest even, saturating at 6 (OCP MX v1.0).
- **NVFP4**: `global_scale = 448·6 / amax(tensor)` (stored as a divisor), `block_scale = e4m3(clamp(amax(block)/6 · global_scale, 2⁻⁶, 448))`, `W ≈ (q · block_scale) · (1 / global_scale)`, in that order in float32 (what vLLM's kernel computes). The lower clamp keeps vLLM's Marlin kernel (which zeroes smaller block scales) and the training forward identical. Layers an engine fuses into one matmul (q/k/v, gate/up, the Gated DeltaNet input projections) share the per-tensor scale, as vLLM keeps one per fused layer (`fused_groups`).
- **MXFP4**: `scale = 2^e` with `e` from the block's amax; `mx_rounding`: `floor` (the OCP reference, may clip the block max), `even` (default: compressed-tensors' and torchao's rule, rounds up from a significand of 1.75), `ceil` (never clips).
- **FP8**: `scale = amax / 448` per row or per 128 × 128 tile, E4M3 with round to nearest even.
- Non-finite weights give NaN outputs (they are never quantised away); an all-zero block quantises to zeros.

### Weight-only and weights + activations

`activations: none` (default) quantises the weights only: what every GPU can serve. `activations: fp8 | nvfp4 | mxfp4` also quantises each linear layer's input, per token, with dynamic scales (`fp8` with `fp8_block` weights: per token and 128 inputs, as vLLM's FP8 block scheme). NVFP4 activations have a static per-tensor scale at inference (`input_global_scale`): the plugin records the largest input seen (all ranks), uses it from the freeze on, and exports it. Activation formats run as trained only on hardware that has them (FP8: Hopper / Ada; FP4: Blackwell); on an A100, vLLM runs such a checkpoint with bf16 activations.

`fp8_block` is the exception to "weight-only is what every GPU serves as trained": vLLM (0.26) loads a block-scaled FP8 checkpoint only with its dynamic FP8 input scheme (compressed-tensors' `FP8_BLOCK` preset), so the packed checkpoint always carries it. A GPU without FP8 matmuls (compute capability below 8.9) ignores it and runs weight-only; Ada, Hopper and Blackwell also quantise each layer's input. To serve there exactly as trained, train `fp8_block` with `activations: fp8`, or use `format: fp8`, whose weight-only checkpoint stays weight-only everywhere. The plugin logs this at startup.

### Scales

| `scales` | What it does |
|---|---|
| `max` | each block's scale from its largest value (round-to-nearest PTQ) |
| `mse` | a clipping factor per output row (per 128 rows for `fp8_block`), searched over `clip_steps` values from 1 to `clip_min` to minimise the row's squared error; fixed afterwards |
| `learned` | the same factors, initialised by the search, trained with LSQ gradients in their own optimizer group (`clip_lr`) and kept in [`clip_min`, 1] by projection; `pgs train` and `pgs distill` only |

## Export

Every export (`final/`, `best/model/`) of a run with the plugin gives two models:

- **`final/`**: the dequantized model (`export: dequantized`, default), in the original architecture and dtype. Its weights are exactly what the training forward computed with (the exported tensors equal the fake-quantised ones bit for bit; an fp32 run's export, loaded in bf16, gives the bf16 weights its autocast forward used), so it evaluates the quantised model on any hardware and in any loader. `export: latent` writes the latent weights instead (to continue training elsewhere; learned clipping factors are not kept).
- **Packed and dequantized hold the same weights.** A test decodes the packed tensors with a re-implementation of vLLM's weight-only (Marlin) loading (nibble order, block-scale encoding and its 2⁻⁶ floor, the reciprocal of the stored global scale, one global scale per fused layer) and compares with the dequantized export bit for bit, in float32. A bf16 dequantized NVFP4 or FP8 model is that weight rounded to bf16 (relative error up to 2⁻⁹, far below the quantisation error); a dequantized MXFP4 model is exact in bf16 (values times a power of two).
- **`final-<format>/`**: the packed checkpoint in the compressed-tensors format (`quant_method: compressed-tensors`), with the tokenizer and config of `final/`. `vllm serve final-nvfp4` loads it. Layers left in full precision (the head, the embedding, excluded layers, shapes the block does not divide, a vision tower) are listed in `ignore`; a `quantization_report.json` holds each layer's error. Written for the format pairs vLLM has a scheme for: `nvfp4` / `mxfp4` with `none` or their own activations, `fp8` / `fp8_block` with `none` or `fp8` (`quantized_export: auto`).

compressed-tensors is chosen over ModelOpt's format because it is the one vLLM loads for all four formats here (ModelOpt has NVFP4 and FP8 but no dense MXFP4); both run NVFP4 through the same kernels.

`pgs quantize` is the PTQ path with the same code: `--format`, `--activations`, `--scales max|mse`, `--mx_rounding`, `--exclude`, `--calibration FILE` (lines of text; needed for NVFP4 activations), `--out` (packed), `--dequantized` (bf16).

## Plugin arguments

| Argument | Default | Meaning |
|---|---|---|
| `format` | `nvfp4` | `nvfp4`, `mxfp4`, `fp8`, `fp8_block` |
| `activations` | `none` | `none`, `fp8`, `nvfp4`, `mxfp4` (dynamic, per token) |
| `include` | `["(^\|\.)layers\.\d+\."]` | regular expressions of the `nn.Linear` names to quantise (default: the decoder layers: attention, MLP, Gated DeltaNet projections; not a vision tower) |
| `exclude` | `["\.in_proj_[ab]$", "\.mlp\.gate$", "\.shared_expert_gate$", "(^\|\.)(visual\|vision_tower\|vision_model\|audio_tower\|audio_model\|multi_modal_projector)\."]` | regular expressions of names kept in full precision (default: Gated DeltaNet's per-head decay / gate projections, too narrow for the 4-bit kernels and numerically sensitive, MoE routers, and vision / audio encoders, which an engine cannot load packed); a list replaces the default |
| `quantize_embedding` / `quantize_head` | `false` | also fake-quantise the embedding / output head (exported dequantized in both checkpoints: vLLM keeps them in bf16) |
| `scales` | `max` | `max`, `mse`, `learned` |
| `clip_min`, `clip_steps` | `0.5`, `16` | the clipping search range and resolution; the learned factors stay in [`clip_min`, 1] |
| `clip_lr` | `1e-3` | learning rate of the learned factors (0: `train.learning_rate`) |
| `mx_rounding` | `even` | MXFP4 exponent rounding: `floor`, `even`, `ceil` |
| `strength` | `1.0` | quantisation strength, a number or a ramp `{start, end, start_value, end_value, shape}` over training progress: `W + strength · (W_q − W)` |
| `freeze_scales_at` | `null` | fraction of training at which the scales are fixed |
| `fused_groups` | q/k/v, gate/up, `in_proj_qkv`/`in_proj_z`, `in_proj_b`/`in_proj_a` | sibling layers that share NVFP4's per-tensor scale and are quantised all or none |
| `export` | `dequantized` | `dequantized` or `latent` (the model in `final/`) |
| `quantized_export` | `auto` | write `final-<format>/` (`auto`: when vLLM has a scheme for the pair; `true`: error otherwise) |
| `layer_metrics` | `false` | also log `qerr/<layer>` and `saturated/<layer>` |
| `metrics_every` | `50` | steps between the (gathering) error metrics |
| `code_metrics` | `false` | also log `codes_changed`, the share of quantised values whose code differs from the start of the run (keeps one byte per quantised weight; after a resume, from the resumed step) |

Layers whose shape the block does not divide stay in full precision (logged at startup, listed in `ignore`). With FSDP the forward sees whole weights, so per-tensor and fused scales are exact; the metrics, the clipping search and the rollout push gather each weight once. The fake quantisation computes in float32 next to each matmul: a step-time overhead (forward + backward, Qwen3.5-0.8B, bf16, 4 × 1024 tokens on an A100, against 0.204 s plain: `fp8` / `fp8_block` 1.23×, `mxfp4` 1.40×, `nvfp4` 1.49×, `fp8` with FP8 activations 1.44×, `nvfp4` with NVFP4 activations 1.98×), and slow HF-backend generation (vLLM rollouts load the dequantized weights instead).

## Hardware notes

- **Training** needs no low-precision hardware: the forward fake-quantises in float32 and computes in bf16.
- **Turing / Ampere** (compute capability 7.5 to 8.7: T4 is 7.5, A100 is 8.0; measured on an A100): no FP4 / FP8 matmuls. vLLM serves NVFP4 and MXFP4 weights (Marlin: 4-bit weights, bf16 activations; memory and bandwidth savings) and FP8 weights (W8A16, Marlin, which needs compute capability 7.5 or newer and takes the E4M3 weights `pgs quantize` writes). Weight-only formats leave activations, attention and the KV cache in bf16. FlashAttention 2 needs compute capability 8.0 or newer. For FP8 weights, use Marlin: vLLM 0.26's default FP8 weight kernel (Humming, compiled with NVRTC at the first forward) failed to compile on an A100 (`__nv_fp8_e8m0` is undefined), with or without an FP8 KV cache. Start the engine with `--linear-backend marlin` or `VLLM_DISABLED_KERNELS=HummingFP8ScaledMMLinearKernel`. The GPU check retries that way and reports which kernels served. An FP8 KV cache on these GPUs: [below](#fp8-kv-cache-on-ampere).
- **Ada / Hopper** (compute capability 8.9 / 9.0; L40S, H100): FP8 W8A8 natively; FP4 weights through Marlin.
- **Blackwell (B200, RTX 50)**: NVFP4 and MXFP4 W4A4 natively (CUTLASS).

Rotations before quantisation (Hadamard transforms as in HALO, QuaRot or Quartet) spread outliers and help FP4 further, but the inference engine must apply the same rotation online; the checkpoints written here do not carry one, so the plugin does not rotate. Block scales of 16 / 32 values already isolate most outliers.

### FP8 KV cache on Ampere

`--kv-cache-dtype fp8` (E4M3 by default) stores the KV cache in FP8 independently of the weight format. On an A100 with vLLM 0.26, the attention backend decides whether it starts:

| Attention backend | FP8 KV cache on an A100 |
|---|---|
| FlashAttention | refused at startup (`kv_cache_dtype not supported`) |
| Triton | refused (native FP8 needs compute capability 8.9 or newer) |
| FlashInfer | works; vLLM picks it automatically. It compiles kernels at startup, so `ninja` must be on `PATH`: activate the virtual environment rather than calling its `python` directly |

vLLM 0.26 ignores the `VLLM_ATTENTION_BACKEND` environment variable (it logs "Unknown vLLM environment variable"); set the backend with `--attention-backend` (the `attention_backend` engine argument).

```bash
source .venv/bin/activate         # puts ninja on PATH for FlashInfer's startup compilation
vllm serve final-fp8 --linear-backend marlin --kv-cache-dtype fp8
```

What it buys and costs, measured on an A100 with vLLM 0.26 on Qwen3.5-0.8B checkpoints from `pgs quantize` (KV-cache capacity at the same memory setting; drift over 8 Italian and English prompts, greedy, 256 tokens; uncalibrated FP8 scales, which vLLM warns may cost accuracy):

| Weights | KV cache | KV-cache capacity (tokens) |
|---|---|---|
| bf16 | bf16 | 793k |
| FP8 | bf16 | 820k (+3%) |
| FP8 | FP8 | 1,307k (+65%) |

- **Capacity.** FP8 weights free only about 0.8 GB on a 0.8B model. The FP8 cache gives +65%, not 2×, because only Qwen3.5's full-attention layers (about 1 in 4) keep a KV cache; the recurrent state of the linear-attention layers stays bf16.
- **Drift.** Greedy outputs split early (1 of 8 identical). Before the first differing token, the median log-probability gap was about 0.001 in each comparison: FP8 weights against bf16, the FP8 cache against a bf16 cache on FP8 weights, and both together against bf16 (largest single gaps 0.2 to 0.5). On bf16 weights, in a separate run, the FP8 cache moved token probabilities about 5× more than switching the attention backend did (median gap 0.006 against 0.001). The one checkable arithmetic answer was unchanged. Eight prompts measure drift, not quality.

Use an FP8 KV cache for long-context or high-concurrency serving, where +65% capacity matters, after checking it on a real evaluation with calibrated scales. For ordinary serving keep a bf16 cache.

## References

- Bengio, Léonard, Courville. *Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation.* arXiv:1308.3432 (straight-through estimator).
- Esser et al. *Learned Step Size Quantization.* ICLR 2020, arXiv:1902.08153 (LSQ).
- Hinton, Vinyals, Dean. *Distilling the Knowledge in a Neural Network.* arXiv:1503.02531.
- Liu et al. *LLM-QAT: Data-Free Quantization Aware Training for Large Language Models.* arXiv:2305.17888 (KD from the full-precision model on self-generated data).
- Du et al. *BitDistiller: Unleashing the Potential of Sub-4-Bit LLMs via Self-Distillation.* arXiv:2402.10631.
- Chen et al. *EfficientQAT: Efficient Quantization-Aware Training for Large Language Models.* arXiv:2407.11062.
- NVIDIA TensorRT Model Optimizer (Apache-2.0): QAT and quantisation-aware distillation (QAD) guides and the NVFP4 checkpoint format; NVIDIA, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference* (2025); NVIDIA, *Pretraining Large Language Models with NVFP4*, arXiv:2509.25149.
- Open Compute Project. *OCP Microscaling Formats (MX) Specification v1.0* (2023); Rouhani et al. *Microscaling Data Formats for Deep Learning*, arXiv:2310.10537.
- Micikevicius et al. *FP8 Formats for Deep Learning.* arXiv:2209.05433; DeepSeek-AI, *DeepSeek-V3 Technical Report*, arXiv:2412.19437 (128 × 128 block-scaled FP8).
- PyTorch torchao (BSD-3-Clause): `torchao.quantization.qat` and `torchao.prototype.mx_formats` (MX scale rounding modes, NVFP4 scale clamping).
- vLLM project, compressed-tensors and llm-compressor (Apache-2.0): the checkpoint format and its loaders.
- Ashkboos et al. *HALO: Hadamard-Assisted Lower-Precision Optimization for LLMs.* arXiv:2501.02625.

The implementation follows these specifications and papers; no code was copied from the projects above.
