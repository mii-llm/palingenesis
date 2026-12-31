<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/mii-llm/palingenesis/main/assets/pgs-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/mii-llm/palingenesis/main/assets/pgs-light.svg">
    <img src="https://raw.githubusercontent.com/mii-llm/palingenesis/main/assets/pgs-light.svg" alt="palingenesis" width="100%">
  </picture>
</p>

<h3 align="center">Post-train LLMs from one config, one CLI, and one Python SDK.</h3>
<p align="center">SFT, Agentic RL, on-policy &amp; off-policy distillation, DPO/ProD, LoRA, QAT, evaluation, and merging.</p>

<p align="center">
  <a href="#install"><b>Install</b></a> ·
  <a href="#what-you-can-do">What you can do</a> ·
  <a href="#everyday-use">Everyday use</a> ·
  <a href="#python-sdk">Python SDK</a> ·
  <a href="#hardware-and-scale">Hardware</a> ·
  <a href="#working-with-coding-agents">Coding agents</a> ·
  <a href="#guides">Guides</a>
</p>

<p align="center">
  <a href="https://pypi.org/project/palingenesis/"><img src="https://img.shields.io/pypi/v/palingenesis?color=2ea043" alt="PyPI"></a>
  <a href="https://github.com/mii-llm/palingenesis/releases/latest"><img src="https://img.shields.io/github/v/release/mii-llm/palingenesis?label=release&color=1f6feb" alt="Latest release"></a>
  <a href="https://pypi.org/project/palingenesis/"><img src="https://img.shields.io/pypi/pyversions/palingenesis" alt="Python 3.11+"></a>
  <a href="https://github.com/mii-llm/palingenesis/blob/main/LICENSE"><img src="https://img.shields.io/github/license/mii-llm/palingenesis" alt="Apache-2.0 license"></a>
  <a href="https://mii-llm.github.io/palingenesis/"><img src="https://img.shields.io/badge/docs-mii--llm.github.io%2Fpalingenesis-6f42c1" alt="Documentation"></a>
</p>

**palingenesis** is a post-training engine built around one typed config format, one CLI (`pgs`), and one Python SDK (`import palingenesis as pgs`), covering data prep, SFT, continued pretraining, preference optimization, on-policy and off-policy distillation, multi-turn agentic RL, trajectory auditing, evaluation, and model merging.

Every stage shares the same foundation so nothing silently drifts between training, rollouts, and evaluation: loss masks come from the chat template itself, RL scores the exact token IDs the rollout engine generated without re-tokenizing, memory optimizations preserve exact gradients, and `pgs eval` runs benchmarks with the trainer's own prompt rendering, tool parsing, and rewards. Saved checkpoints are plain Hugging Face weights (or standard PEFT adapters) that load directly into `from_pretrained`, vLLM, or SGLang.

---

## Install

Install with [uv](https://docs.astral.sh/uv/) on Linux + NVIDIA GPU:

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "palingenesis[train,logging]" --torch-backend cu129   # CUDA 12.9 (driver >= 575)
pgs init sft                                                         # writes ./sft.yaml
pgs train --config sft.yaml
```

<details>
<summary><b>Other install methods</b> · uv project with lockfile, pip, from source, optional extras</summary>

**In a `uv` project (locked versions across machines):**

```bash
uv init --python 3.12 my-training && cd my-training
uv add torch --index pytorch-cu129=https://download.pytorch.org/whl/cu129
uv add "palingenesis[train,logging]"
uv run pgs init sft && uv run pgs train --config sft.yaml
```

**With `pip`:** install CUDA `torch` **first** (PyPI's default Linux wheel targets CUDA 13.x / driver ≥ 580 and silently sees no GPU on older drivers):

```bash
pip install "torch>=2.11" --index-url https://download.pytorch.org/whl/cu129
pip install "palingenesis[train,logging]"
```

**From source** (locked, tested versions; the CUDA 12.9 index is configured in `pyproject.toml`):

```bash
git clone https://github.com/mii-llm/palingenesis.git && cd palingenesis
uv sync --extra train --extra logging   # add --extra hybrid for Qwen3.5 packing, --extra vllm for RL/OPD rollouts
source .venv/bin/activate
pgs train --config configs/quickstart.yaml
```

**Optional extras:**

| Extra | What it adds |
| --- | --- |
| `train` | `liger-kernel`, `bitsandbytes`, `flash-linear-attention` (fast linear-attention Triton kernels for Qwen3.5 / Qwen3-Next) |
| `hybrid` | `causal-conv1d` (faster hybrid models and required for packed Qwen3.5 sequences; compiles with `nvcc`) |
| `vllm` / `vllm-server` | vLLM 0.26 rollout engines and multi-LoRA teacher servers for `pgs rl`, `pgs distill`, and `pgs eval` |
| `rl` / `mcp` / `agent-sandbox` | Symbolic math verification (`math-verify`), MCP server environments, Kubernetes Agent Sandbox |
| `float8` / `multimodal` | `torchao` FP8/MXFP8 training on Hopper/Blackwell; `torchvision` image preprocessing for Qwen-VL |
| `logging` / `prepare` / `loss` | `wandb` & `trackio`; embedding dedup/filtering; Apple `cut-cross-entropy` |

</details>

Other platforms: [Installation guide](https://mii-llm.github.io/palingenesis/getting-started/install/) · [AMD GPUs (ROCm)](https://mii-llm.github.io/palingenesis/getting-started/amd/) · [DGX Spark](https://mii-llm.github.io/palingenesis/getting-started/dgx-spark/) · [Containers & Kubernetes](https://mii-llm.github.io/palingenesis/getting-started/containers/).

---

## What you can do

- **Fine-tune dense, hybrid, MoE, and vision-language models** from a 12 GB workstation GPU to multi-node clusters: full fine-tuning by default, or LoRA / QAT as drop-in plugins.
- **Train multi-turn tool-using agents with verifiable RL** against Python classes, MCP servers, Docker Harbor tasks across 12 agent harnesses, or multi-role `scenario:` teams, with zero re-tokenization drift between sampler and trainer.
- **Scale long-context RL, DPO, and OPD with Cascade Split-Prefix FlashAttention (`packing: tree`):** forwards every shared prompt and multi-turn trajectory prefix once across sibling completions (and across the frozen KL reference) with zero $O(G \cdot P)$ K/V gather, zero atomic scatter, unified pure-attention and hybrid Gated DeltaNet state inheritance, and startup forward+backward exactness verification — powered by PyTorch's built-in FlashAttention-2 with no external `flash-attn` install required.
- **Distill one or many teachers on-policy or off-policy:** cross-tokenizer distillation (`xtok`), verified self-distillation (`model: self`), and multi-adapter MOPD sharing one frozen base across N specialist teacher adapters and a LoRA student.
- **Fix real failure modes systematically:** audit RL environments for reward-hacking holes before burning GPU hours (`pgs env test`), detect and cure tool-call/thinking loops (`pgs loops`), and diff regressions into length-matched DPO repair pairs (`pgs diff-run`).
- **Evaluate and compare checkpoints honestly:** run benchmarks with the exact chat template, tool parser, and thinking modes you trained with (`pgs eval`), and decide improvements with paired permutation tests and confidence intervals (`pgs compare`).
- **Run everything from CLI or Python:** YAML + `--section.option` overrides on the terminal, or `pgs.SFT`, `pgs.RL`, `pgs.OPD`, `pgs.DPO`, `pgs.KD`, and `pgs.Eval` in scripts and notebooks.

Expand any area below for commands, key capabilities, and guides:

<details>
<summary><b>Supervised fine-tuning &amp; continued pretraining</b> · <code>pgs train</code>, <code>pgs prepare</code>, <code>pgs autopilot</code></summary>

- **Template-derived masking:** whole assistant turns are trained as the chat template renders them (reasoning blocks, tool calls, and end-of-turn tokens included); `tools` render into the prompt; `"loss": false` keeps turns as context only.
- **Packing &amp; long context:** document-isolated `flash_attention_2` / `sdpa` packing (including Qwen3.5 / Qwen3-Next hybrid states), context parallelism (`parallel.context_parallel`), and exact single-GPU chunked backprop (**SeCO**, verified against full backprop across 29 architectures).
- **Anti-loop &amp; agentic controls:** `data.loop_recovery`, `data.reasoning_loop_recovery`, `data.repeat_unlikelihood`, and `data.stop_unlikelihood` work on the standard training path (no SeCO required), plus `data.include_observations` for tool-output modeling.
- **Mixture-of-Experts &amp; multimodal:** global-batch load-balancing loss, router z-loss, DeepSeek-V3 selection-bias updates, and `multimodal.enabled: true` for Qwen-VL image conversations.
- **Continued pretraining &amp; data prep:** `pgs prepare` drops broken rows and duplicates with the exact training config; `pgs autopilot` profiles your GPU, sweeps LR, and trains to completion.

```bash
pgs prepare --config configs/qwen35_4b/a100_80gb.yaml
pgs train --config configs/quickstart.yaml
pgs autopilot --model Qwen/Qwen3.5-4B --dataset data.jsonl
```

Guides: [Data](https://mii-llm.github.io/palingenesis/guides/data/) · [Agentic training](https://mii-llm.github.io/palingenesis/guides/agentic-training/) · [Long sequences (SeCO)](https://mii-llm.github.io/palingenesis/guides/long-sequences/) · [MoE](https://mii-llm.github.io/palingenesis/guides/moe/) · [Multimodal](https://mii-llm.github.io/palingenesis/guides/multimodal/) · [Pretraining](https://mii-llm.github.io/palingenesis/guides/pretraining/) · [Autopilot](https://mii-llm.github.io/palingenesis/guides/autopilot/)

</details>

<details>
<summary><b>Agentic RL, environments &amp; multi-role scenarios</b> · <code>pgs rl</code>, <code>pgs env</code>, <code>pgs scenario</code>, <code>pgs screen</code></summary>

- **Token-exact rollouts on vLLM &amp; SGLang:** the trainer scores the exact sampled token IDs and tool observations without re-tokenizing; supports colocated sleep/wake engines, remote engine pools, and asynchronous staleness (`max_staleness`).
- **Cascade Split-Prefix Tree Packing (`train.packing: tree`):** shares prompt and multi-turn branch prefixes across all sibling rollouts and the frozen KL reference in a single packed trie, using 2-level Cascade FlashAttention (zero $O(G \cdot P)$ K/V gather, zero `index_add_` atomic scatter, exempt from `packing_gather_tokens` splitting, with per-level Gated DeltaNet state inheritance on hybrid models and built-in PyTorch FlashAttention-2 — no external `flash-attn` package needed). Unlocks long-horizon multi-turn RL and large-`group_size` batches on tight VRAM budgets without splitting groups across micro-batches.
- **Objectives &amp; exploration controls:** GRPO (`masked_is`), CISPO (with optional `is_floor`), ASPO, GSPO, IPO, REINFORCE, leave-one-out / CIPS baselines, `loss.pass_k` training for `pass@k`, Adaptive Entropy Modulation (AEM), ECHO observation loss, and **DUET-style adaptive rollout allocation** (per-batch budget calibration, checkpoint persistence, and failed-retry boost).
- **Mid-episode forking &amp; bootstrapping:** fork sibling trajectories right before the first tool error (`rollout.branch_at_error`) or repeating turn (`rollout.branch_at_loop`), triage zero-pass prompts (`pgs screen --triage`), rescue zero-pass tasks with `rollout.hint_field`, and anneal grammar-guided warmup (`rollout.guided_steps`).
- **14 audited built-in environments &amp; Harbor:** verify oracle pass and degenerate-policy rejection with `pgs env test <name>` before spending a second of GPU time; connect Python classes, MCP servers, OpenEnv, Verifiers, NeMo Gym, or Docker **Harbor** tasks across 12 emulated agent harnesses (`palingenesis-default@1..4`, `opencode`, `pi`, `qwen-code`, `hermes`, `goose`, `OpenHands`, `kimi-cli`, `mini-swe-agent`, `swe-agent`, `terminus-2`).
- **Multi-role `scenario:` RL:** train cooperating or adversarial roles (`solve_check`, `critique_revise`, `handoff`, `lead_workers`, `plan_execute`) with per-role advantage normalization and `pgs scenario check` pre-flight audits.

```bash
pgs env test text-to-sql --json          # audit reward before training (no GPU)
pgs rl --config configs/rl_math.yaml
pgs rl --config configs/rl_harbor.yaml
```

Guides: [RL](https://mii-llm.github.io/palingenesis/guides/rl/) · [Environments](https://mii-llm.github.io/palingenesis/guides/environments/) · [Harbor](https://mii-llm.github.io/palingenesis/guides/harbor/) · [Harness profiles](https://mii-llm.github.io/palingenesis/guides/harness-profiles/) · [Multi-agent](https://mii-llm.github.io/palingenesis/guides/multi-agent/)

</details>

<details>
<summary><b>On-policy &amp; off-policy distillation (including multi-adapter MOPD)</b> · <code>pgs distill</code>, <code>pgs distill-cache</code>, <code>pgs distill-self</code></summary>

- **On-policy distillation (`pgs distill`):** the student generates with its live weights (HF, vLLM, or SGLang) and one or more teachers score those exact tokens using fused Triton full-vocabulary reverse KL (`full_rkl`), `topk_kl`, `rs_kd`, or cross-tokenizer byte-chunk alignment (`xtok`) when student and teacher vocabularies differ.
- **Multi-adapter MOPD &amp; LoRA students:** consolidate N specialist PEFT adapters (`teachers.<name>.adapter`) into one student without duplicating base weights. Teachers on the same base share a single frozen `bf16` base (or attach **zero-copy** directly onto a `lora.rank > 0` student), while `backend: vllm` teachers share one multi-LoRA vLLM server. Student LoRA syncs via `rollout.push: fold` (plain-model decode speed, DoRA-compatible) or `rollout.push: native` (fast PEFT adapter hot-swap with level-1 sleep).
- **Verified self-distillation &amp; agent traces:** `teachers.<name>.model: self` + `pgs distill-self` distills a model's own verified Think traces into concise Plain behavior; `format: agent_traces` branches directly on the student's own multi-turn failure states.
- **Off-policy KD (`pgs train` with `distill.enabled: true`):** online teachers or sharded, content-addressed top-k caches built with `pgs distill-cache`, context distillation, and hidden-state targets.

```bash
pgs distill --config configs/distill_math.yaml
pgs distill --config configs/distill_multi.yaml
pgs init kd && pgs train --config kd.yaml
```

Guides: [On-policy distillation](https://mii-llm.github.io/palingenesis/guides/distillation/) · [Off-policy distillation](https://mii-llm.github.io/palingenesis/guides/offpolicy-distillation/) · [Distillation &amp; QAT recipe](https://mii-llm.github.io/palingenesis/recipes/distillation-and-qat/)

</details>

<details>
<summary><b>Preference optimization &amp; loop repair</b> · <code>pgs train</code>, <code>pgs loops</code>, <code>pgs dpo mine</code>, <code>pgs diff-run</code></summary>

- **Preference objectives:** DPO, IPO, SLiC-HF, robust DPO, length-normalised DPO (`dpo.length_norm`), R-DPO (`dpo.length_penalty`), SFT anchor (`dpo.sft_weight`), and reference-free stagnation-aware **ProD** (`dpo.loss_type: prod`) for multi-turn agentic traces.
- **Cascade tree prompt-sharing (`dpo.packing: tree`):** forwards each shared prompt once instead of four times across chosen/rejected policy and reference passes via zero-gather 2-level Cascade FlashAttention (built-in PyTorch FlashAttention-2, exact forward+backward verified at startup, pure-attention and hybrid Gated DeltaNet models).
- **DeLoop &amp; closed-loop regression repair:** `pgs loops find` measures tool-call and thinking loops, `pgs loops pairs` mines clean action-preference pairs (`configs/loops_actions.yaml`), `pgs loops check` verifies loops dropped without breaking healthy re-tests, and `pgs diff-run --mine-out` turns eval regressions into length-matched DPO repair pairs.

```bash
pgs train --config configs/dpo_qwen35_08b.yaml
pgs loops pairs eval/base -o loops/actions.jsonl && pgs train --config configs/loops_actions.yaml
pgs loops check eval/base eval/fixed
```

Guides: [DPO &amp; ProD](https://mii-llm.github.io/palingenesis/guides/dpo/) · [CLI: loops &amp; diff-run](https://mii-llm.github.io/palingenesis/reference/cli/)

</details>

<details>
<summary><b>LoRA &amp; quantisation-aware training (FP4 / FP8 / Ternary)</b> · <code>plugins.custom</code>, <code>pgs quantize</code></summary>

- **LoRA plugin (`palingenesis.lora:LoRA`):** rank-r adapters with rsLoRA, DoRA, and LoRA+ (`lr_ratio`), exporting both merged HF weights and a standard PEFT `adapter/` directory; also first-class via `lora:` in `pgs rl` and `pgs distill`.
- **FP4 / FP8 QAT (`palingenesis.qat:FloatQAT`):** NVFP4, MXFP4, FP8, and blockwise FP8 fake quantisation while distilling from the `bf16` model (works in SFT, KD, OPD, and RL), exporting packed checkpoints vLLM serves directly; measure the PTQ gap first with `pgs quantize`.
- **1.58-bit Ternary QAT (`palingenesis.qat:TernaryQAT`):** BitNet-style ternary weights with strength ramping.

```bash
pgs init lora && pgs train --config lora.yaml
pgs train --config configs/qat_nvfp4_qwen35_08b.yaml
pgs train --config configs/ternary_qat_qwen35_08b.yaml
```

Guides: [LoRA](https://mii-llm.github.io/palingenesis/guides/lora/) · [FP4 / FP8 QAT](https://mii-llm.github.io/palingenesis/guides/qat/) · [Ternary QAT](https://mii-llm.github.io/palingenesis/guides/ternary-qat/) · [Plugins](https://mii-llm.github.io/palingenesis/reference/plugins/)

</details>

<details>
<summary><b>Evaluation, trajectory audits, merging &amp; surgery</b> · <code>pgs eval</code>, <code>pgs compare</code>, <code>pgs audit</code>, <code>pgs merge</code></summary>

- **Training-aligned evaluation (`pgs eval`):** built-in tasks (`gsm8k`, `math500`, `mmlu`, `mmlu_pro`, `ifeval`, `bbh`, `humaneval`, `mbpp`, `gpqa_diamond`, `bfcl_simple`, Italian `belebele_it` / `mmmlu_it`), your own YAML tasks, agentic environments, and `lm-evaluation-harness` YAML files as they are. Evaluated in each thinking mode (`--modes plain,think`), with `--contamination` 13-gram leakage checks and async non-blocking eval on spare GPUs/nodes during training.
- **Statistical comparisons (`pgs compare`):** paired bootstrap confidence intervals, permutation tests, and `pass@k`; exits `1` when `--require not_worse` is violated.
- **Rollout &amp; trajectory forensics (`pgs rollouts`, `pgs audit`):** inspect finish shares, tool error rates, latencies, loops, grader access, and reward-hacking signals across training steps or Harbor jobs, with an evidence-backed `AGENT_AUDIT.md`.
- **Merging &amp; interpretability:** interpolation, soups, task arithmetic, streaming Pareto merge search (`pgs merge search`), margin surgery (`pgs surgery`), and internal probe inspection (`pgs internals`).

```bash
pgs eval --model runs/sft/final --suite core --k 4 --modes plain,think --out eval/sft
pgs compare eval/base/gsm8k.think.jsonl eval/sft/gsm8k.think.jsonl --require not_worse --margin 0.02
pgs audit runs/rl --out runs/rl/audit
pgs merge interpolate base tuned --lam 0.3 -o merged
```

Guides: [Evaluation](https://mii-llm.github.io/palingenesis/guides/evaluation/) · [Trajectory audit](https://mii-llm.github.io/palingenesis/guides/trajectory-audit/) · [Observability](https://mii-llm.github.io/palingenesis/guides/observability/) · [Merging](https://mii-llm.github.io/palingenesis/guides/merging/) · [Margin surgery](https://mii-llm.github.io/palingenesis/guides/surgery/)

</details>

---

## Everyday Use

A typical post-training cycle uses one config file from pre-flight check to final evaluation.

### 1. Check data, masking, and GPU memory before burning compute

```bash
pgs diagnose --config sft.yaml --mode pre       # config sanity, memory estimate, masking check
pgs inspect  --config sft.yaml --num_samples 3  # see exact rendered tokens and loss mask
pgs fit      --config sft.yaml                  # benchmarks checkpointing/offload modes on your GPU
```

`pgs fit` runs a few real optimizer steps in fresh subprocesses across memory settings (no checkpointing, selective/full checkpointing, activation offload, CPU offload) and tells you the **fastest configuration that fits your GPU**, without spreadsheet guessing.

### 2. Train, monitor, and profile

```bash
pgs train --config sft.yaml --train.learning_rate 1e-5
pgs monitor --log_file output/train.log         # verdict, trends, alarms, next command
pgs bench --config sft.yaml --profile 2         # per-kernel GPU time, sync points, peak memory by line
```

Every run writes structured scalars to `<output_dir>/metrics.jsonl`, resolved configs to `<output_dir>/*_config.json`, and clean plain-text logs when redirected to a file or run with `--plain`. Re-running the same `pgs train`, `pgs rl`, or `pgs distill` command automatically resumes from the last complete checkpoint in the same wandb/trackio run.

### 3. Audit rollouts, evaluate, and compare

```bash
pgs rollouts --dir runs/rl --json               # truncation, tool errors, loops, zero-variance share
pgs audit runs/rl --out runs/rl/audit           # suspicious successes, step flips, reward-hacking checks
pgs eval --model runs/rl/final --tasks gsm8k,ifeval --k 4 --modes plain,think --out eval/rl
pgs compare eval/base/gsm8k.think.jsonl eval/rl/gsm8k.think.jsonl --require not_worse
```

`pgs compare` judges checkpoints on the paired difference interval (`diff [lo, hi]`, `p_perm`), not on two uncoupled means.

---

## Python SDK

Every trainer and evaluator is also a clean Python recipe designed for scripts and Jupyter notebooks (automatic `RunScope` cleanup on `KeyboardInterrupt`, no leaked CUDA state or threads, and `import palingenesis` never imports `torch` eagerly):

```python
import palingenesis as pgs

# 1. Pre-flight check without touching a GPU, then train
run = pgs.SFT(
    model="Qwen/Qwen3.5-0.8B",
    data="data/train.jsonl",
    output_dir="./runs/sft",
    lr=2e-5,
    steps=500,
    lora_rank=16,                       # omit for full fine-tuning (the default)
)
assert run.check(data=True).ok          # validates config, plugins, and sample masking
result = run.run()

# 2. Evaluate and compare statistically
base = pgs.Eval(model="Qwen/Qwen3.5-0.8B", tasks="gsm8k,ifeval", k=4, modes=["plain", "think"]).run()
tuned = result.eval(tasks="gsm8k,ifeval", k=4, modes=["plain", "think"])
print(pgs.compare(base, tuned))
```

Need custom layer substitutions, extra losses, optimizer groups, or export folding? Subclass `pgs.TrainerPlugin` (the same hook interface that powers LoRA, NVFP4/FP8 QAT, and Ternary QAT) and pass `plugins=[MyPlugin()]`. For custom RL, pass plain Python functions or environments straight into `pgs.RL(model=..., rewards={"correct": my_fn}, env=MyEnv, data=rows)`.

See [Training from a notebook](https://mii-llm.github.io/palingenesis/getting-started/notebook/) and [Plugins](https://mii-llm.github.io/palingenesis/reference/plugins/).

---

## Design principles

- **Correct by construction.** Every loss path, packed sequence boundary, multi-GPU reduction, SeCO chunked backward, and MoE router loss is tested numerically against an unchunked single-process reference. If a model's chunked or packed forward cannot match its full forward, `palingenesis` refuses to run rather than silently training on wrong gradients.
- **Full fine-tuning first, LoRA when it wins.** Chunked cross-entropy (full logits are never materialized), selective activation checkpointing, activation offload to pinned host RAM, gradient release, 8-bit optimizers, fused Triton multi-tensor optimizer steps, and SeCO make full-weight training practical even on single GPUs. LoRA and QAT plug in cleanly when you need per-task adapters, tight memory budgets, or minimal forgetting.
- **Conservative baselines, research options one line away.** Defaults are plain cross-entropy, AdamW, cosine decay, and global-norm clipping. Recent research techniques (DEFT, DFT, InfoSFT, Hyperball, ProD, AEM, ASPO, DUET-style allocation, CMR, power-decay) cite their arXiv IDs in code and stay opt-in so every trick has to beat the baseline on your task.
- **One config across the whole lifecycle.** SFT, CPT, DPO/ProD, off-policy KD, on-policy distillation, RL, QAT, and evaluation share the same typed YAML conventions, dotted CLI overrides, resumable checkpoints, and Hugging Face exports.

More in [Philosophy](https://mii-llm.github.io/palingenesis/architecture/philosophy/) and [Architecture overview](https://mii-llm.github.io/palingenesis/architecture/overview/).

---

## Hardware and scale

| Setup | What to use | Guide / Config |
| --- | --- | --- |
| **Single workstation GPU (12–24 GB)** | Chunked loss, selective/full AC, activation offload, 8-bit optimizers, LoRA, SeCO (`pgs fit` picks the fastest) | [Single GPU](https://mii-llm.github.io/palingenesis/guides/single-gpu/) · [`configs/single_gpu.yaml`](https://github.com/mii-llm/palingenesis/blob/main/configs/single_gpu.yaml) |
| **Single A100 / H100 / B200 (40–192 GB)** | Full fine-tuning, `torch.compile`, FP8 / MXFP8, colocated vLLM rollouts with sleep mode | [`configs/qwen35_4b/a100_40gb.yaml`](https://github.com/mii-llm/palingenesis/blob/main/configs/qwen35_4b/a100_40gb.yaml) · [`h100_80gb.yaml`](https://github.com/mii-llm/palingenesis/blob/main/configs/qwen35_4b/h100_80gb.yaml) |
| **Multi-GPU (1 node)** | `torchrun` with FSDP2 / HSDP / DDP, Context Parallelism (`cp_degree`), Tensor Parallelism (`tp_degree`), Expert Parallelism (`expert_parallel`) | [Multi-GPU](https://mii-llm.github.io/palingenesis/guides/multi-gpu/) · [`scripts/train_multi_gpu.sh`](https://github.com/mii-llm/palingenesis/blob/main/scripts/train_multi_gpu.sh) |
| **Multi-node SLURM &amp; Kubernetes** | Sharded DCP checkpoints, Pipeline Parallelism (`pp_degree`), spare-node async `pgs eval watch`, OCI images | [Multi-node](https://mii-llm.github.io/palingenesis/guides/multi-node/) · [Containers](https://mii-llm.github.io/palingenesis/getting-started/containers/) · [`scripts/train_slurm.sh`](https://github.com/mii-llm/palingenesis/blob/main/scripts/train_slurm.sh) |
| **AMD Instinct (ROCm)** | Verified on MI250 (bf16 SFT/DPO/OPD/RL, FSDP2, vLLM ROCm rollouts); `Dockerfile.rocm` | [AMD GPUs](https://mii-llm.github.io/palingenesis/getting-started/amd/) · [`Dockerfile.rocm`](https://github.com/mii-llm/palingenesis/blob/main/Dockerfile.rocm) |
| **NVIDIA DGX Spark (GB10)** | Unified-memory setup and sizing | [DGX Spark](https://mii-llm.github.io/palingenesis/getting-started/dgx-spark/) |

```bash
./scripts/train_multi_gpu.sh configs/qwen35_4b/a100_80gb_multigpu.yaml         # one node, all GPUs
sbatch scripts/train_slurm.sh configs/qwen35_35b_moe/a100_80gb_multigpu.yaml  # SLURM
```

---

## Working with coding agents

`palingenesis` is designed to be operated cleanly by both humans and AI coding agents:

- **[`AGENTS.md`](https://github.com/mii-llm/palingenesis/blob/main/AGENTS.md)** ships at the repository root with a full diagnostic decision tree covering NaNs, flat loss, OOMs, throughput bottlenecks, repetition loops, RL reward-hacking audits, multi-role setups, MoE collapse, and evaluation comparisons.
- **Structured diagnostics everywhere:** `pgs diagnose`, `pgs fit`, `pgs inspect`, `pgs validate`, `pgs monitor`, `pgs loss`, `pgs rollouts`, `pgs audit`, `pgs env test`, `pgs compare`, and `pgs bench --profile` all support `--json` (JSON on stdout, progress on stderr), exit `0` when healthy, `1` when issues are found, and `2` on config mistakes, and print explicit `OK:` / `WARNING:` / `CRITICAL:` verdicts with the exact `Next` commands.
- **No magic wrappers:** every trainer is readable Python under `src/palingenesis/`, so pointing a coding agent at `AGENTS.md` and your config makes it straightforward to diagnose a run, write a custom `TrainerPlugin` or RL environment, or tailor a recipe to your hardware.

---

## Validation status

`palingenesis` moves quickly. Rather than pretending every combination has been run at 100-GPU scale, we maintain an explicit **[Validation Status](https://mii-llm.github.io/palingenesis/reference/status/)** table separating:

- features verified end-to-end on real GPUs (with measured numbers and check scripts in `scripts/gpu_checks/`),
- features verified mathematically against exact references in the CPU test suite, and
- experimental paths not yet benchmarked at scale.

Check that page before betting a long cluster run on a new option.

---

## Guides

| Getting started | Recipes | Core guides | Reference |
| --- | --- | --- | --- |
| [Installation](https://mii-llm.github.io/palingenesis/getting-started/install/) | [Fast SFT &amp; LoRA](https://mii-llm.github.io/palingenesis/recipes/sft-and-lora/) | [Reinforcement Learning](https://mii-llm.github.io/palingenesis/guides/rl/) | [Configuration](https://mii-llm.github.io/palingenesis/reference/configuration/) |
| [Quickstart](https://mii-llm.github.io/palingenesis/getting-started/quickstart/) | [Long-Context (64k–256k+)](https://mii-llm.github.io/palingenesis/recipes/long-context/) | [On-Policy Distillation](https://mii-llm.github.io/palingenesis/guides/distillation/) | [CLI Reference](https://mii-llm.github.io/palingenesis/reference/cli/) |
| [Your First Training](https://mii-llm.github.io/palingenesis/getting-started/first-training/) | [Agentic RL &amp; Harbor](https://mii-llm.github.io/palingenesis/recipes/agentic-rl/) | [DPO &amp; ProD](https://mii-llm.github.io/palingenesis/guides/dpo/) | [Loss Functions](https://mii-llm.github.io/palingenesis/reference/loss/) |
| [Training from a Notebook](https://mii-llm.github.io/palingenesis/getting-started/notebook/) | [Reasoning &amp; Thinking](https://mii-llm.github.io/palingenesis/recipes/reasoning-rl/) | [Evaluation](https://mii-llm.github.io/palingenesis/guides/evaluation/) | [Optimizers](https://mii-llm.github.io/palingenesis/reference/optimizers/) |
| [How Training Works](https://mii-llm.github.io/palingenesis/getting-started/how-training-works/) | [Distillation, ProD &amp; QAT](https://mii-llm.github.io/palingenesis/recipes/distillation-and-qat/) | [SFT → RL Transition](https://mii-llm.github.io/palingenesis/guides/sft-to-rl/) | [Validation Status](https://mii-llm.github.io/palingenesis/reference/status/) |

Full documentation: [mii-llm.github.io/palingenesis](https://mii-llm.github.io/palingenesis/) · All shipped configs: [`configs/`](https://github.com/mii-llm/palingenesis/tree/main/configs).

---

## Development

```bash
uv sync --extra all       # dev tools (pytest, ruff) are included by default
pytest tests/             # ~2,100 tests; GPU tests skip automatically without a GPU
ruff check .              # lint
mkdocs serve              # local docs preview (pip install mkdocs-material)
```

Read [Contributing](https://mii-llm.github.io/palingenesis/contributing/) before opening a pull request.

## Acknowledgements

`palingenesis` stands on the open-source ecosystem that makes post-training reproducible:
[PyTorch](https://pytorch.org/),
[Hugging Face Transformers](https://github.com/huggingface/transformers),
[vLLM](https://github.com/vllm-project/vllm),
[SGLang](https://github.com/sgl-project/sglang),
[Liger Kernel](https://github.com/linkedin/Liger-Kernel),
[Flash Linear Attention](https://github.com/fla-org/flash-linear-attention),
[bitsandbytes](https://github.com/bitsandbytes-foundation/bitsandbytes),
[safetensors](https://github.com/huggingface/safetensors),
[TorchAO](https://github.com/pytorch/ao),
and the open-weights and research communities whose models, papers, and benchmarks push this field forward.

## License

[Apache-2.0](https://github.com/mii-llm/palingenesis/blob/main/LICENSE).

---

<p align="center"><i>A new form emerging from what came before.</i></p>
