# palingenesis

<p align="center">
  <img src="https://raw.githubusercontent.com/mii-llm/palingenesis/main/assets/pgs.webp" alt="palingenesis" width="100%">
</p>

**Post-train LLMs and agents from one config: SFT, multi-turn RL in tool environments, on-policy distillation, DPO and
merging.**

[Documentation](https://mii-llm.github.io/palingenesis/) · [Quickstart](https://mii-llm.github.io/palingenesis/getting-started/quickstart/) · [Configs](https://github.com/mii-llm/palingenesis/tree/main/configs)

Install with [uv](https://docs.astral.sh/uv/) (Linux + NVIDIA GPU):

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install "palingenesis[train,logging]" --torch-backend cu129   # torch's CUDA 12.9 build (driver >= 575)
pgs init sft                     # writes ./sft.yaml: set your model and dataset
pgs train --config sft.yaml
```

In a uv project, with a lockfile (the same versions on every machine):

```bash
uv init --python 3.12 my-training && cd my-training
uv add torch --index pytorch-cu129=https://download.pytorch.org/whl/cu129   # pin torch to the CUDA 12.9 index
uv add "palingenesis[train,logging]"
uv run pgs init sft && uv run pgs train --config sft.yaml
```

With pip, install torch from PyTorch's CUDA index **first**: plain `pip install palingenesis` on Linux pulls PyPI's
default torch, built for the newest CUDA (13.x, driver >= 580), which installs fine on an older driver and then sees no
GPU.

```bash
pip install "torch>=2.11" --index-url https://download.pytorch.org/whl/cu129
pip install "palingenesis[train,logging]"
```

Other CUDA versions: [Installation](https://mii-llm.github.io/palingenesis/getting-started/install/).

From source (the locked, tested versions; the CUDA torch index is configured for you):

```bash
git clone https://github.com/mii-llm/palingenesis.git && cd palingenesis
uv sync --extra train --extra logging     # .venv with CUDA-enabled torch (+ --extra hybrid for Qwen3.5: faster, needed to pack)
source .venv/bin/activate
pgs train --config configs/quickstart.yaml
```

In a notebook or a script: `palingenesis.train.train(config)` on one GPU, see
[Training from a notebook](https://mii-llm.github.io/palingenesis/getting-started/notebook/).
AMD GPUs (ROCm): [Training on AMD GPUs](https://mii-llm.github.io/palingenesis/getting-started/amd/).

## What it does

| | Command | Guide |
|---|---|---|
| **Supervised fine-tuning**, including agentic traces with tool calls and reasoning | `pgs train --config configs/quickstart.yaml` | [Data](https://mii-llm.github.io/palingenesis/guides/data/), [Agentic](https://mii-llm.github.io/palingenesis/guides/agentic-training/) |
| **Reinforcement learning**: verifiable rewards, multi-turn tool use, GRPO / CISPO with AEM, DUET adaptive rollout budgeting, ECHO observation loss, and ScaleRL prompt retirement, vLLM / SGLang rollouts | `pgs rl --config configs/rl_math.yaml` | [RL](https://mii-llm.github.io/palingenesis/guides/rl/) |
| **Agent environments & multi-role RL**: 14 built-in audited environments (`pgs env test`), Python classes, MCP servers, OpenEnv, NeMo Gym, Harbor tasks in Docker across 12 emulated harness dialects (`palingenesis-default@1..4`, opencode, pi, qwen-code, hermes, goose, OpenHands, kimi-cli, mini-swe-agent, swe-agent, terminus-2), and multi-role `scenario:` pipelines | `pgs rl --config configs/rl_harbor.yaml` | [Environments](https://mii-llm.github.io/palingenesis/guides/environments/), [Harbor](https://mii-llm.github.io/palingenesis/guides/harbor/), [Harness profiles](https://mii-llm.github.io/palingenesis/guides/harness-profiles/), [Multi-agent](https://mii-llm.github.io/palingenesis/guides/multi-agent/) |
| **On-policy distillation**: the student samples, one or more teachers score those tokens, reverse KL | `pgs distill --config configs/distill_math.yaml` | [Distillation](https://mii-llm.github.io/palingenesis/guides/distillation/) |
| **Off-policy distillation**: fixed data against one or more teachers' distributions (online, or a cached top-k), context distillation, hidden-state targets, multi-GPU, plugins for QAT | `pgs init kd && pgs train --config kd.yaml` | [Off-policy distillation](https://mii-llm.github.io/palingenesis/guides/offpolicy-distillation/) |
| **Preference optimization**: DPO, IPO, SLiC-HF, robust and length-normalised DPO, stagnation-aware reference-free ProD (`dpo.loss_type: prod`), tree prompt-sharing packing, SFT anchor | `pgs train --config configs/dpo_qwen35_08b.yaml` | [DPO](https://mii-llm.github.io/palingenesis/guides/dpo/) |
| **FP4 / FP8 quantisation-aware training** (plugin): NVFP4, MXFP4, FP8 fake quantisation while distilling from the bf16 model (SFT, KD, OPD, RL); packed checkpoints vLLM serves; `pgs quantize` for PTQ | `pgs train --config configs/qat_nvfp4_qwen35_08b.yaml` | [QAT](https://mii-llm.github.io/palingenesis/guides/qat/) |
| **LoRA** (plugin): frozen base, rank-r adapters (rsLoRA, DoRA, LoRA+), merged export and PEFT adapter; full fine-tuning stays the default | `pgs init lora && pgs train --config lora.yaml` | [LoRA](https://mii-llm.github.io/palingenesis/guides/lora/) |
| **Continued pretraining**: raw text with a loss on every token (a domain, a language, a corpus), from the base model, merged into the instruct model afterwards | `pgs train --config cpt.yaml` (written in the guide) | [Pretraining](https://mii-llm.github.io/palingenesis/guides/pretraining/) |
| **Model merging**: interpolation, soups, task arithmetic | `pgs merge interpolate START END --lam 0.3 -o OUT` | [Merging](https://mii-llm.github.io/palingenesis/guides/merging/) |
| **Data preparation**: drop broken rows and duplicates, hold out an eval set, with the same config you train with | `pgs prepare --config configs/qwen35_4b/a100_80gb.yaml` | [Data](https://mii-llm.github.io/palingenesis/guides/data/) |
| **Autopilot**: profiles the GPU, sweeps the learning rate, trains to completion | `pgs autopilot --model Qwen/Qwen3.5-4B --dataset data.jsonl` | [Autopilot](https://mii-llm.github.io/palingenesis/guides/autopilot/) |

## Highlights

- **Correct by construction.** The loss path is checked step by step against a plain reference loop; packed conversations
  never see each other; multi-GPU gradients equal single-GPU ones; saved models load with plain `from_pretrained`.
- **Masking from the chat template itself.** Whole assistant turns are trained as the template renders them, tool calls and
  end-of-turn tokens included; `tools` are rendered into the prompt; `"loss": false` keeps a message as context only.
- **Token-exact RL.** What the trainer scores is exactly what the sampler produced, tool results included; nothing is
  re-tokenized. Rewards are checked answers, hidden tests, LLM judges or any Python function.
- **Memory.** Chunked losses (the full logits are never materialised), selective activation checkpointing, gradient
  release, 8-bit optimizers. A Qwen3.5-4B fine-tune (attention pathway, 36% of the weights) fits in about 16 GiB.
  `pgs fit` measures which memory settings are the fastest that fit your GPU.
- **Long sequences on one GPU (SeCO).** Chunk-by-chunk training with a cache gives the exact gradient, verified against full
  backpropagation on tiny models of 29 architectures, including the Qwen3.5 and Qwen3-Next hybrids; a model whose
  chunked forward does not match its full forward is refused.
- **Mixture-of-Experts models.** Routers are balanced in every trainer (load-balancing loss with the expert load measured
  over the global batch, router z-loss, DeepSeek-V3's selection-bias update), with per-layer load and entropy in the log;
  RL replays the experts the rollout engine chose. Gradients tested against the written-out losses on five families.
- **Training you can inspect and profile.** wandb and trackio with grad norm, spike and clip counters, gradient noise scale, entropy and
  the generalisation gap on one step axis; best-checkpoint tracking on eval loss; `pgs rollouts` and `pgs audit` for rollout behavior and reward-hacking inspection; `pgs bench --profile` for per-kernel GPU time, sync points, peak memory by line, and `torch.compile` graph breaks.
- **Evaluation that agrees with training.** `pgs eval --model X --suite core` runs tasks defined in YAML (GSM8K,
  MATH-500, MMLU, MMLU-Pro, IFEval, BBH, HumanEval, MBPP, function calling, Italian-language tasks (Belebele,
  MMMLU), your own, agentic environments, or task files of lm-evaluation-harness as they are) with the trainer's own
  prompt rendering, tool parsing and rewards, in each thinking mode: one engine per run, scoring next to generation,
  multiple choice with one prefill per question; `pgs compare` gives paired tests between two checkpoints.
- **Resumable.** Re-running the same `pgs train` command resumes from the last complete checkpoint in
  `train.output_dir`, in the same tracker run (`train.resume_from: null` starts from scratch); `pgs rl` and
  `pgs distill` do the same.
- **Scale out.** FSDP across GPUs, multi-node SLURM with sharded checkpoints, and a container image for Kubernetes.
- **Research options, one line each.** DEFT / DFT / InfoSFT token weighting, Hyperball, power-decay schedules: implemented to
  their papers' definitions; the benefits are as reported by the papers, not reproduced here.

## Hardware

| GPU | Model | Config |
|-----|-------|--------|
| A100 40 GB | Qwen3.5-4B, attention pathway (36% of weights) | `configs/qwen35_4b/a100_40gb.yaml` |
| A100 80 GB | Qwen3.5-4B, batch 4 | `configs/qwen35_4b/a100_80gb.yaml` |
| H100 80 GB | Qwen3.5-4B, FP8 | `configs/qwen35_4b/h100_80gb.yaml` |
| 8× A100 80 GB | Qwen3.5-35B-A3B (MoE) | `configs/qwen35_35b_moe/a100_80gb_multigpu.yaml` |

```bash
./scripts/train_multi_gpu.sh configs/qwen35_4b/a100_80gb_multigpu.yaml           # one node, all GPUs
sbatch scripts/train_slurm.sh configs/qwen35_35b_moe/a100_80gb_multigpu.yaml     # SLURM
```

Containers and Kubernetes: [Containers](https://mii-llm.github.io/palingenesis/getting-started/containers/).

## Development

```bash
pytest tests/                 # test suite
mkdocs serve                  # docs locally (pip install mkdocs-material)
```

## License

[Apache-2.0](https://github.com/mii-llm/palingenesis/blob/main/LICENSE).

*A new form emerging from what came before.*
