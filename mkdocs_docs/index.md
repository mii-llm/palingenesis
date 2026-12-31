---
template: home.html
description: "Post-train LLMs from one config: SFT, Agentic RL, on-policy distillation, DPO/ProD, QAT, and merging."
hide:
  - navigation
  - toc
---

<section class="pg-section pg-source" markdown>

## What it does

<div class="pg-body pg-rows" markdown>

<div class="pg-recipe" data-group="Train" data-keys="sft finetune fine-tune fine-tuning supervised chat train" markdown>

### Supervised fine-tuning

Including agentic traces with tool calls and reasoning.

```bash
pgs train --config configs/quickstart.yaml
```

<p class="pg-more" markdown>[Data](guides/data.md) [Agentic](guides/agentic-training.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="rl rlvr agentic grpo cispo rewards rollouts policy cascade tree packing" markdown>

### Agentic RL

Verifiable rewards, multi-turn tool use, GRPO/CISPO with AEM & DUET, zero-gather Cascade tree packing (`packing: tree`), vLLM and SGLang rollouts.

```bash
pgs rl --config configs/rl_math.yaml
```

<p class="pg-more" markdown>[RL guide](guides/rl.md) [Cascade tree packing](guides/rl.md#packing-micro-batches)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="agents tools mcp harbor docker harness swe" markdown>

### Agent environments

Python classes, MCP servers, OpenEnv, NeMo Gym, Harbor tasks in Docker, with emulated harness dialects (opencode, pi, OpenHands, …).

```bash
pgs rl --config configs/rl_harbor.yaml
```

<p class="pg-more" markdown>[Harbor](guides/harbor.md) [Harness profiles](guides/harness-profiles.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="opd distill distillation teacher student kd" markdown>

### On-policy distillation

The student samples, one or more teachers score those tokens, reverse KL.

```bash
pgs distill --config configs/distill_math.yaml
```

<p class="pg-more" markdown>[Distillation](guides/distillation.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="kd distill distillation teacher cache qat" markdown>

### Off-policy distillation

Fixed data against one or more teachers' distributions (online, or a cached top-k), context distillation, hidden-state targets, multi-GPU, plugins for QAT.

```bash
pgs init kd && pgs train --config kd.yaml
```

<p class="pg-more" markdown>[Off-policy distillation](guides/offpolicy-distillation.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="dpo ipo slic preference pairs alignment" markdown>

### Preference optimization

DPO, ProD, IPO, SLiC-HF, robust and length-normalised DPO, SFT anchor, tree prefix-sharing packing.

```bash
pgs train --config configs/dpo_qwen35_08b.yaml
```

<p class="pg-more" markdown>[DPO](guides/dpo.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="qat fp4 fp8 nvfp4 mxfp4 quantisation quantization quantize ptq" markdown>

### FP4 / FP8 quantisation-aware training

A plugin: NVFP4, MXFP4 and FP8 fake quantisation while distilling from the bf16 model (SFT, KD, OPD, RL); packed checkpoints vLLM serves; `pgs quantize` for PTQ.

```bash
pgs train --config configs/qat_nvfp4_qwen35_08b.yaml
```

<p class="pg-more" markdown>[QAT](guides/qat.md) [Ternary QAT](guides/ternary-qat.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="lora adapters peft dora rslora low-rank" markdown>

### LoRA

A plugin: frozen base, rank-r adapters (rsLoRA, DoRA, LoRA+), merged export and PEFT adapter; full fine-tuning stays the default.

```bash
pgs init lora && pgs train --config lora.yaml
```

<p class="pg-more" markdown>[LoRA](guides/lora.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="merge soup interpolate task arithmetic" markdown>

### Model merging

Interpolation, soups, task arithmetic.

```bash
pgs merge interpolate START END --lam 0.3 -o OUT
```

<p class="pg-more" markdown>[Merging](guides/merging.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="data prepare filter score select clean" markdown>

### Data preparation

Drop broken rows and duplicates, hold out an eval set, with the same config you train with.

```bash
pgs prepare --config configs/qwen35_4b/a100_80gb.yaml
```

<p class="pg-more" markdown>[Data](guides/data.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="pretrain pretraining cpt continued continual raw text corpus domain language adaptation" markdown>

### Continued pretraining

Raw text with a loss on every token: a domain, a language or a corpus, from the base model, merged into the instruct model afterwards. The guide writes `cpt.yaml` step by step.

```bash
pgs train --config cpt.yaml
```

<p class="pg-more" markdown>[Pretraining](guides/pretraining.md) [Merging](guides/merging.md)</p>

</div>

<div class="pg-recipe" data-group="Train" data-keys="autopilot auto sweep learning rate lr profile" markdown>

### Autopilot

Profiles the GPU, sweeps the learning rate, trains to completion.

```bash
pgs autopilot --model Qwen/Qwen3.5-4B --dataset data.jsonl
```

<p class="pg-more" markdown>[Autopilot](guides/autopilot.md)</p>

</div>

</div>

</section>

<section class="pg-section pg-source" markdown>

## When something is off

<div class="pg-body pg-rows" markdown>

<div class="pg-recipe" data-group="Fix" data-keys="nan inf diverge diverges exploding explode spike" markdown>

### Loss is NaN or spikes

**LR too high.** Loss NaN/spikes, `grad_cosine_sim < 0`.

<p class="pg-fact" markdown><span>Diagnosis</span> `train/grad_norm` exploding</p>

<p class="pg-fact" markdown><span>Fix</span> `train.learning_rate` ÷ 3</p>

<p class="pg-more" markdown>[Training dynamics troubleshooting](reference/health.md#training-dynamics-troubleshooting) [When things go wrong](guides/single-gpu.md#when-things-go-wrong)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="stuck plateau not decreasing no improvement slow convergence" markdown>

### Loss is flat

**LR too low.** Loss flat, slow convergence.

<p class="pg-fact" markdown><span>Diagnosis</span> eval not improving for 500+ steps</p>

<p class="pg-fact" markdown><span>Fix</span> `train.learning_rate` × 2</p>

```bash
pgs inspect --config your_config.yaml --num_samples 3
```

This shows you exactly what the model sees: tokenized text, which tokens have loss, how masking works. Most "loss not decreasing" issues are data masking bugs.

<p class="pg-more" markdown>[Training dynamics troubleshooting](reference/health.md#training-dynamics-troubleshooting) [When things go wrong](guides/single-gpu.md#when-things-go-wrong)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="oom cuda malloc memory vram crash" markdown>

### Out of memory

**Memory pressure.** OOM or CUDA malloc fails.

<p class="pg-fact" markdown><span>Diagnosis</span> `health/cuda_utilization_pct` (allocated memory as a share of the GPU's) near 100</p>

<p class="pg-fact" markdown><span>Fix</span> Reduce `train.per_device_batch_size`, increase `memory.loss_num_chunks`; `pgs fit` finds the fastest setting that fits</p>

<p class="pg-more" markdown>[Single GPU](guides/single-gpu.md) [Long sequences](guides/long-sequences.md) [Troubleshooting](reference/health.md#training-dynamics-troubleshooting)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="slow throughput speed tok/s tokens per second" markdown>

### Training is slow

**Slow throughput.** tok/s below expected.

<p class="pg-fact" markdown><span>Diagnosis</span> `tok/s` in the log line; `pgs monitor --log_file train.log --brief`</p>

<p class="pg-fact" markdown><span>Fix</span> keep `model.compile` on (the default), increase `train.per_device_batch_size`, `data.num_workers`; `data.packing` with `flash_attention_2`</p>

<p class="pg-more" markdown>[Training dynamics troubleshooting](reference/health.md#training-dynamics-troubleshooting)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="overfit overfitting generalisation generalization gap" markdown>

### Eval loss rises while train loss falls

**Overfitting.** eval↑ while train↓.

<p class="pg-fact" markdown><span>Diagnosis</span> `eval/loss` diverging from `train/loss`</p>

<p class="pg-fact" markdown><span>Fix</span> fewer `train.epochs`, a lower `train.learning_rate`; deploy `best/model` (the lowest eval loss)</p>

<p class="pg-more" markdown>[Training dynamics troubleshooting](reference/health.md#training-dynamics-troubleshooting)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="repetition repeat loops collapse rank" markdown>

### Outputs become repetitive

**Loops after SFT.** The trained model repeats itself, rambles to the token limit or never stops calling tools.

<p class="pg-fact" markdown><span>Diagnosis</span> `loop_share` and `truncated_share` in the `pgs eval` summary, at deployment sampling and in each thinking mode</p>

<p class="pg-fact" markdown><span>Fix</span> `data.loop_recovery`, `data.reasoning_loop_recovery`; `data.repeat_unlikelihood`, `data.stop_unlikelihood`; on-policy distillation on the model's own episodes</p>

<p class="pg-more" markdown>[Agentic training](guides/agentic-training.md) [Distillation](guides/distillation.md)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="forgetting forgot cpt pretrain pretraining continued tool calls instruct general" markdown>

### Skills lost after continued pretraining

**Forgetting.** General or chat skills drop while the domain loss falls.

<p class="pg-fact" markdown><span>Diagnosis</span> `eval/<name>/loss` of a general held-out source rising</p>

<p class="pg-fact" markdown><span>Fix</span> CPT the base, not the instruct model; replay general text; merge at small λ</p>

<p class="pg-more" markdown>[Held-out loss and forgetting](guides/pretraining.md#held-out-loss-and-forgetting) [Instruction-tuned models](guides/pretraining.md#continued-pretraining-of-an-instruction-tuned-model)</p>

</div>

<div class="pg-recipe" data-group="Fix" data-keys="entropy diversity rl sft overtrain" markdown>

### Output diversity disappears before RL

**Entropy collapse in SFT.** An SFT stage meant to precede RL leaves the model too certain to explore.

<p class="pg-fact" markdown><span>Diagnosis</span> with `logging.rl_readiness: true`: `health/output_entropy` below `logging.rl_entropy_floor` (1.0), which the run warns about</p>

<p class="pg-fact" markdown><span>Fix</span> stop the SFT earlier; `plugins.pre_rl: true` (an SFT objective that keeps entropy)</p>

<p class="pg-more" markdown>[SFT → RL transition](guides/sft-to-rl.md) [Troubleshooting](reference/health.md#training-dynamics-troubleshooting)</p>

</div>

</div>

</section>

<section class="pg-section" markdown>

## What you can rely on

<div class="pg-body pg-ways" markdown>

<div markdown>

### Correct by construction

The loss path is checked step by step against a plain reference loop; packed conversations never see each other; multi-GPU gradients equal single-GPU ones; saved models load with plain `from_pretrained`.

[Architecture](architecture/overview.md)

</div>

<div markdown>

### Masking from the chat template

Whole assistant turns are trained as the template renders them, tool calls and end-of-turn tokens included; `tools` are rendered into the prompt; `"loss": false` keeps a message as context only.

[Agentic training](guides/agentic-training.md)

</div>

<div markdown>

### Token-exact RL

What the trainer scores is exactly what the sampler produced, tool results included; nothing is re-tokenized. Rewards are checked answers, hidden tests, LLM judges or any Python function.

[RL guide](guides/rl.md)

</div>

<div markdown>

### Memory

Chunked losses (the full logits are never materialised), selective activation checkpointing, gradient release, 8-bit optimizers. A Qwen3.5-4B fine-tune (attention pathway, 36% of the weights) fits in about 16 GiB.

[Single GPU](guides/single-gpu.md)

</div>

<div markdown>

### Long sequences on one GPU

SeCO: chunk-by-chunk training with a cache gives the exact gradient, verified against full backpropagation on tiny models of 29 architectures, including the Qwen3.5 and Qwen3-Next hybrids; a model whose chunked forward does not match its full forward is refused.

[Long sequences](guides/long-sequences.md)

</div>

<div markdown>

### Training you can inspect

wandb and trackio with grad norm, spike and clip counters, loss noise, entropy and the generalisation gap on one step axis; best-checkpoint tracking on eval loss.

[Health monitoring](reference/health.md)

</div>

<div markdown>

### Resumable

Re-running the same `pgs train` command resumes from the last complete checkpoint in `train.output_dir`, in the same tracker run; `train.resume_from: null` starts from scratch. `pgs rl` and `pgs distill` do the same.

</div>

<div markdown>

### Scale out

FSDP across GPUs, multi-node SLURM with sharded checkpoints, and a container image for Kubernetes.

[Multi-GPU](guides/multi-gpu.md)

</div>

<div markdown>

### Research options, one line each

DEFT / DFT / InfoSFT token weighting, Hyperball, power-decay schedules: implemented to their papers' definitions; the benefits are as reported by the papers, not reproduced here.

[The research](architecture/research.md)

</div>

</div>

</section>

<section class="pg-section" markdown>

## Install

<div class="pg-body pg-prose" markdown>

=== "From source"

    ```bash
    git clone https://github.com/mii-llm/palingenesis.git && cd palingenesis
    uv sync --extra train --extra logging && source .venv/bin/activate
    ./run.sh configs/quickstart.yaml
    ```

=== "uv"

    ```bash
    uv venv --python 3.12 && source .venv/bin/activate
    uv pip install "palingenesis[train,logging]" --torch-backend cu129   # torch's CUDA 12.9 build (driver >= 575)
    pgs init sft                     # writes ./sft.yaml: set your model and dataset
    pgs train --config sft.yaml
    ```

=== "pip"

    ```bash
    pip install "torch>=2.11" --index-url https://download.pytorch.org/whl/cu129   # FIRST: the CUDA 12.9 build (driver >= 575)
    pip install "palingenesis[train,logging]"
    pgs init sft                     # writes ./sft.yaml: set your model and dataset
    pgs train --config sft.yaml
    ```

Any Hugging Face causal LM. The repository ships configs for Qwen3.5 (0.8B, 4B, 35B-A3B MoE), Qwen3, Llama 3.1 and Gemma 4; linear-attention hybrids such as Qwen3.5 train in full (`train.freeze_non_attention` is a memory option that trains only their attention pathway).

[Full installation guide](getting-started/install.md)

</div>

</section>

<section class="pg-section" markdown>

## Start here

<div class="pg-body pg-ways" markdown>

<div markdown>

### First time?

Install, then run 500 steps of a small model on a public dataset.

[Quickstart](getting-started/quickstart.md)

</div>

<div markdown>

### New to training?

Tokens, loss, masking, and which method fits your goal.

[How training works](getting-started/how-training-works.md)

</div>

<div markdown>

### Have agentic data?

Reasoning traces, tool calls, multi-turn. Native support.

[Agentic guide](guides/agentic-training.md)

</div>

<div markdown>

### Planning RL after SFT?

Monitor entropy, do not overtrain: why, and what to watch.

[SFT → RL](guides/sft-to-rl.md)

</div>

</div>

</section>
