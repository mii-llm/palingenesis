# Installation

## Prerequisites

1. **Linux with an NVIDIA GPU.** The default install targets CUDA 12.9, which needs an NVIDIA driver ≥ 575 (`nvidia-smi` shows the driver version). AMD Instinct GPUs (ROCm) install differently: see [Training on AMD GPUs](amd.md). NVIDIA DGX Spark (Arm CPU, memory shared between CPU and GPU): see [Training on NVIDIA DGX Spark](dgx-spark.md).
2. **[uv](https://docs.astral.sh/uv/)** (recommended): `curl -LsSf https://astral.sh/uv/install.sh | sh`
3. **Python 3.11 or 3.12.** uv downloads one if needed.

## Install

=== "uv (recommended)"

    ```bash
    uv venv --python 3.12 && source .venv/bin/activate
    uv pip install "palingenesis[train,logging]" --torch-backend cu129   # torch's CUDA 12.9 build (driver >= 575)
    pgs init sft                      # writes ./sft.yaml, an example config to edit
    pgs train --config sft.yaml
    ```

    `--torch-backend cu129` takes torch from PyTorch's CUDA 12.9 index and everything else from PyPI, in one command.

    For a project you keep, a uv project locks every version (`uv.lock`), so each machine installs the same set:

    ```bash
    uv init --python 3.12 my-training && cd my-training
    uv add torch --index pytorch-cu129=https://download.pytorch.org/whl/cu129   # pins torch to the CUDA 12.9 index
    uv add "palingenesis[train,logging]"
    uv run pgs init sft
    uv run pgs train --config sft.yaml
    ```

    `uv add torch --index ...` writes the index and the torch source into `pyproject.toml`, so `uv sync` on another
    machine takes the same CUDA build.

=== "pip"

    `pip install palingenesis` pulls torch from PyPI, whose Linux wheels target the newest CUDA (torch 2.14: CUDA 13.0, NVIDIA driver ≥ 580). Package metadata cannot name PyTorch's index, so on Linux install torch from a CUDA index your driver supports **before** palingenesis:

    ```bash
    python -m venv .venv && source .venv/bin/activate
    pip install "torch>=2.11" --index-url https://download.pytorch.org/whl/cu129   # Linux: FIRST, the CUDA build
    pip install "palingenesis[train,logging]"
    pgs init sft                      # writes ./sft.yaml, an example config to edit
    pgs train --config sft.yaml
    ```

`pgs init --list` shows the shipped examples (`sft`, `dpo`, `distill`, `kd`, `lora`, `rl`). The larger configs referenced in these docs (`configs/...`) are in the [repository](https://github.com/mii-llm/palingenesis/tree/main/configs). macOS installs work for data tooling and tests, not training (no CUDA).

From a source checkout:

=== "uv sync"

    ```bash
    git clone https://github.com/mii-llm/palingenesis.git
    cd palingenesis
    uv sync --extra train --extra logging   # creates .venv, installs the locked versions
    source .venv/bin/activate
    ```

    This installs exactly the versions in `uv.lock`, the tested set. On Linux, torch comes from PyTorch's CUDA 12.9 index automatically (configured in `pyproject.toml`).

    Training Qwen3.5 or another model with linear-attention layers? Add `--extra hybrid`: it compiles causal-conv1d against your torch (a few minutes, needs `nvcc`), which makes those layers faster and is required to pack their sequences.

=== "uv pip"

    ```bash
    git clone https://github.com/mii-llm/palingenesis.git
    cd palingenesis
    uv venv --python 3.12 && source .venv/bin/activate
    uv pip install -e ".[train,logging]"
    ```

    `uv pip` needs an active virtual environment. It also reads the CUDA 12.9 torch source from `pyproject.toml`.

=== "pip"

    ```bash
    git clone https://github.com/mii-llm/palingenesis.git
    cd palingenesis
    python -m venv .venv && source .venv/bin/activate
    pip install torch --index-url https://download.pytorch.org/whl/cu129   # FIRST: CUDA build of torch
    pip install -e ".[train,logging]"
    ```

    Install torch first. Plain pip ignores uv's index configuration, so it would otherwise install PyPI's default torch. The same applies to installing a built wheel: wheel metadata cannot name a package index.

!!! warning "Torch installs, but sees no GPU?"
    PyPI's default Linux torch wheels target the newest CUDA (torch 2.14 needs CUDA 13.0, i.e. driver ≥ 580). On an older driver, `torch.cuda.is_available()` is `False`, or you get "The NVIDIA driver on your system is too old". Install torch from a CUDA index your driver supports:

    ```bash
    uv pip install torch --index-url https://download.pytorch.org/whl/cu129   # driver >= 575
    uv pip install torch --index-url https://download.pytorch.org/whl/cu128   # driver >= 570, without the vllm extra (vLLM 0.26 has no cu128 build)
    ```

!!! warning "`cannot import name 'ScalingType' from 'torch.nn.functional'`"
    torchao (from the `float8` extra) is newer than your torch. transformers imports torchao whenever it's installed, so model creation fails. Upgrade torch as above rather than pinning an old one, or uninstall torchao if you don't train in float8.

## Optional extras

| Extra | What it adds | Install when... |
|-------|-------------|-----------------|
| `train` | Liger Kernel, flash-linear-attention (Linux), bitsandbytes | Always (core training dependencies) |
| `hybrid` | causal-conv1d (compiled against your torch: a few minutes, needs `nvcc`) | Qwen3.5 / Qwen3-Next: ~25% faster, and required for `data.packing` on these models |
| `float8` | torchao | Float8 training (`memory.float8_training`) on H100/B200 |
| `vllm` | vLLM 0.26 (CUDA 12.9 build) with the matching torchvision, torchaudio and torchcodec (Linux) | Fast rollouts in [`pgs rl`](../guides/rl.md) and rollouts and vLLM teachers in [`pgs distill`](../guides/distillation.md) |
| `vllm-server` | the `vllm` extra and ray (vLLM 0.26's CUDA IPC weight transfer imports it) | The server rollout backend, `rollout.backend: vllm_server` (experimental) |
| `rl` | math-verify | Symbolic answer checking for the math reward of `pgs rl` |
| `mcp` | the MCP client | MCP servers as RL environments |
| `agent-sandbox` | the Kubernetes Agent Sandbox client | Sandboxed RL environments on Kubernetes |
| (SGLang) | not an extra: `pip install sglang==0.5.17` in an environment of its own (it pins torch and transformers), then palingenesis there | `rollout.backend: sglang` / `sglang_server` ([Rollout engines](../guides/rl.md#rollout-engines-vllm-or-sglang)) |
| `multimodal` | torchvision (and pillow), the build matching your torch | Image training ([multimodal guide](../guides/multimodal.md)) |
| `logging` | wandb, trackio | You want experiment tracking dashboards |
| `loss` | Cut Cross-Entropy (Triton kernel) | Training with `model.compile: false` and a 256K+ vocabulary (Gemma); with compile on, the compiled chunked loss is used |
| `optim` | ScheduleFree | Using schedule-free mode |
| `prepare` | sentence-transformers | The standalone `palingenesis.tfp` ordering utility (not used by `pgs prepare`) |
| `all` | `train`, `float8`, `logging`, `loss`, `optim`, `prepare`, `rl`, `mcp`, `multimodal` | Development; not `hybrid`, `vllm`, `vllm-server` or `agent-sandbox` |

## Verify

```bash
pgs version
```

Expected (versions from `uv.lock`):

```
palingenesis  0.3.8
  Installed in            /home/me/palingenesis/src/palingenesis
  Commit                  3c5e05a2f1d0
  Python                  3.11.15, Linux-6.8.0-136-generic-x86_64-with-glibc2.39
  PyTorch                 2.11.0+cu129
  Transformers            5.12.1
  GPU                     1x NVIDIA A100-SXM4-80GB (80 GB), CUDA 12.9, arch sm_80
  Liger Kernel            0.8.0
  flash-linear-attention  0.5.2
  causal-conv1d           not installed
  bitsandbytes            0.49.2
  vLLM                    not installed
```

If the GPU line says torch sees no GPU, your PyTorch build has no CUDA support or needs a newer driver: install torch from a CUDA index your driver supports, as above.

## Supported models

Any model loadable with `AutoModelForCausalLM.from_pretrained()` can be trained; chat SFT also needs a chat template.
The repository ships configs for these models:

| Family | Models (Hub id) | Configs | Notes |
|--------|-----------------|---------|-------|
| Qwen3.5 | `Qwen/Qwen3.5-0.8B`, `Qwen/Qwen3.5-4B`, `Qwen/Qwen3.5-35B-A3B` (MoE) | `configs/qwen35_08b*`, `configs/qwen35_4b*`, `configs/qwen35_35b_moe/` | Hybrid: linear-attention (Gated DeltaNet) and attention layers. All layers train by default; `train.freeze_non_attention: true` trains only the attention pathway to save memory. The `hybrid` extra makes the linear-attention layers faster and is needed to pack. |
| Qwen3 | `Qwen/Qwen3-0.6B` | `configs/quickstart.yaml`, `configs/qwen3_08b.yaml` | |
| Llama 3.1 | `meta-llama/Llama-3.1-8B-Instruct` | `configs/llama3_8b.yaml` | |
| Gemma 4 | `google/gemma-4-E2B-it`, `google/gemma-4-E4B-it`, `google/gemma-4-12B-it` | `configs/gemma4_*.yaml` | 262K vocabulary: keep the chunked loss (`memory.chunked_loss`, the default) or use Cut Cross-Entropy (the `loss` extra). |

The test suite runs tiny random models of many more architectures (Llama, Mistral, Qwen2, Qwen3-MoE, Gemma 2 and 3,
GPT-OSS, Phi-3, OLMo 2 and 3, Mixtral, GLM-4, Jamba, Falcon-H1, Nemotron-H and others: `tests/seco_archs.py`).

## Supported data formats

Your training data must be in one of:

- **JSONL** with chat messages (recommended):
  ```json
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
  ```

- **HuggingFace Dataset** with a messages field:
  ```bash
  pgs train --config config.yaml  # config points to HF dataset name
  ```

Multi-turn conversations (any number of user/assistant/system turns) are supported. Tool-calling traces with `tool` and `observation` roles work too: `data.include_observations: true` also trains on tool outputs (an auxiliary loss, weight `data.observation_weight`).

## Without a GPU

Data preparation (`pgs prepare`) runs on CPU; only its optional model scoring wants a GPU. Training needs a GPU
(NVIDIA, or AMD with ROCm): there is no CPU training mode.
