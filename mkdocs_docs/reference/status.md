# Validation Status

This page lists the features that are implemented and covered by the CPU test suite but have not been run on a GPU,
or have been run on a GPU only in part, and the features whose effect on training has not been measured. The
"Check" column names the script under `scripts/gpu_checks/` (or `scripts/`) that would validate the open part, or
"none" when no such script exists yet. A row leaves this table when its GPU check has passed and the guide states the
result.

The CPU tests run tiny randomly initialised models. "Tested on CPU" therefore means that the computation is checked
against a reference (equal log-probs, losses and gradients, or the documented protocol), not that the feature is fast
or helps training on a real model.

## Training and RL features

| Feature | Keys / command | Verified | Not verified | Check |
|---|---|---|---|---|
| Asynchronous RL at high staleness ([guide](../guides/rl.md#asynchronous-rl-at-high-staleness)) | `rollout.max_staleness` 4 to 8, `loss.type: decoupled`, `rollout.stale: mask`, `rollout.sync: publish` | CPU tests (`tests/test_rl_async.py`). One A100 run (Qwen3.5-0.8B, GSM8K, one seed): staleness 8 with `masked_is` and with `rollout.inflight: tag`, colocated vLLM | Several seeds, models and tasks; the `vllm_server` arms (engine in another process); `decoupled` gave no gain in that run | `scripts/gpu_checks/async_rl.sh` |
| Generations in flight at a weight update ([guide](../guides/rl.md#generations-in-flight-at-an-update)) | `rollout.inflight: tag` / `resume` | CPU tests; `tag` on colocated vLLM in the run above | `resume` (abort and continue under the new weights) on vLLM; `remote` workers started with `--inflight` | `scripts/gpu_checks/async_rl.sh` |
| Fail-safe weight pushes to remote engines ([guide](../guides/rl.md#fail-safe-weight-pushes-to-engines-in-other-processes)) | `rollout.backend: remote`, `rollout.push_verify`, `rollout.push_link: nccl`, `rollout.push_dtype`, `rollout.min_engines` | CPU tests (`tests/test_rl_pool_safe.py`), the push protocol with a Gloo link between processes | `push_link: nccl` (needs two GPUs) and its speed against TCP; push throughput and `pool/lag` on a real network; a worker lost on another node; `min_engines` under torchrun with FSDP | `scripts/gpu_checks/async_rl.sh` (one machine, Gloo link only); none for NCCL across GPUs |
| Multi-role RL ([guide](../guides/multi-agent.md)) | `scenario:`, `roles:`, `rollout.push: fold` / `native`, `train.replicate_base` | CPU tests with tiny models (`tests/test_rl_scenarios.py`) | Any GPU run: `rollout.backend: vllm_server` with one server per adapter, folded and native adapter pushes, replicated bases on several ranks | none |
| LoRA in RL ([guide](../guides/lora.md#lora-in-rl)) | `lora.rank`, `lora.alpha` in a `pgs rl` config | CPU tests with tiny models and the `hf` backend (`tests/test_rl_lora.py`) | Any GPU run: the vLLM weight push, the bf16 base next to float32 adapters under autocast, FSDP on more than one rank, 8-bit optimizers, MoE policies | none |
| SGLang with LoRA adapters or routing replay ([guide](../guides/rl.md#rollout-engines-vllm-or-sglang)) | `lora.rank` with named adapters on `remote` SGLang workers; `rollout.routing_replay` with `sglang` backends | CPU tests (`tests/test_sglang_rollout.py`). The plain SGLang backends pass `scripts/gpu_checks/sglang.sh` on one A100 | Named adapters through `load_lora_adapter`, and routing replay, on a GPU | none |
| MoE routing replay on vLLM ([guide](../guides/moe.md#rl-routing-replay)) | `rollout.routing_replay` (default `off`) | CPU tests (`tests/test_moe.py`): replaying the model's own routing changes nothing; another routing is followed exactly. The `hf` backend | The vLLM path end to end (colocated engine and server); replay against a real MoE deployment at scale | none |
| RL packed micro-batches ([guide](../guides/rl.md#packing-micro-batches)) | `train.packing: varlen` / `tree` in `pgs rl` (default `padded`) | Log-probs and gradients equal to `padded` on one A100 for Qwen3-0.6B, Qwen3.5-0.8B and Qwen3.5-2B; step times measured | The threshold below which short runs are copied instead of shared has not been re-measured | `scripts/gpu_checks/rl_packing.sh` |
| Score centering ([guide](../guides/rl.md#score-centering)) | `loss.score_centering: topk` | CPU tests of the math (`tests/test_rl_sampling_support.py`) | Its effect on training: A/B it against `off` at equal steps before relying on it | none |
| ActGRA with an 8-bit remainder ([reference](optimizers.md#actgra-rl)) | `train.optimizer: actgra`, `train.actgra_rounding: remainder8` | CPU tests (`tests/test_actgra.py`) | A comparison in training | `scripts/gpu_checks/actgra_check.py` |
| DPO prompt-sharing packing ([guide](../guides/dpo.md#prompt-sharing-packing-dpopacking)) | `dpo.packing: varlen` / `tree` | CPU tests in float64 (`tests/test_dpo_packing.py`); on one A100: bf16 equality within the padded-vs-padded noise floor on Qwen3.5-0.8B and 2B, the float32 pass on Qwen3.5-0.8B, speed-ups measured | The float32 pass on other models | `scripts/gpu_checks/dpo_tree.sh` |
| Expert parallelism ([guide](../guides/moe.md#expert-parallelism)) | `parallel.expert_parallel` | Losses and gradients equal to one process on 2 and 4 CPU ranks; a short run reaches the same weights as FSDP alone | Any run on several GPUs: speed, multi-node | none |
| MoE balancing under context parallelism ([guide](../guides/moe.md)) | `moe.*` with `parallel.context_parallel` | Each rank counts its slice of the rows (by construction) | A run on GPUs | none |
| Tensor and pipeline parallelism ([guide](../guides/multi-gpu.md#tensor-and-pipeline-parallelism)) | `parallel.tp_degree`, `parallel.pp_degree` | Plans against the plain model (loss and every gradient) on one GPU's CUDA kernels; a `tp_degree: 2` split on two CPU processes | Throughput on several GPUs and nodes: the expected gains in the guide are estimates | `scripts/gpu_checks/tp_pp.sh` (one GPU); `scripts/bench_parallel.py` (multi-GPU node) |
| Multi-tensor optimizer kernels under FSDP2 ([reference](optimizers.md#multi-tensor-kernels-trainfused_optimizer)) | `train.fused_optimizer` with several ranks | One GPU: exactness, memory, speed | Several GPUs (each rank steps its local shards) | `scripts/gpu_checks/offload_fused_optim.sh` (one GPU) |
| SeCO speed details ([guide](../guides/long-sequences.md#measured-and-not-measured)) | `memory.seco` | Memory, time and exactness measured on one A100 | The time saved by running the last chunk once; packed against unpacked SeCO on a real length mix; time outside the kernels for small chunks | `scripts/bench_seco.py` |
| Multimodal training and RL ([guide](../guides/multimodal.md#what-is-verified)) | `multimodal.enabled`, `model.multimodal` in RL | CPU tests on tiny Qwen3.5 models (`tests/test_multimodal*.py`); the pipeline's ids and pixels equal `AutoProcessor`'s | Training on a GPU, real checkpoints, FSDP runs, the flash and linear-attention packed kernels with images, the in-process vLLM engine with images, serving an export with vLLM | none |
| A vLLM teacher for agent traces ([guide](../guides/distillation.md#a-vllm-teacher-for-agent-traces)) | `teachers.<name>.backend: vllm` with an agent_traces source, e.g. a 27B teacher with `vllm_args: ["--quantization", "fp8"]` | Against a mock server on CPU: the loss equals `topk_kl` turn by turn | A real teacher server: memory of the teacher and the trainer together, speed | none |
| A vLLM server rollout engine in `pgs distill` ([guide](../guides/distillation.md)) | `rollout.backend: vllm_server` | CPU tests | Marked experimental; no GPU measurement is documented | none |
| Off-policy distillation at scale ([guide](../guides/offpolicy-distillation.md#limitations)) | `distill.enabled` | CPU tests and small models: losses against references, chunked equal to unchunked, two-process FSDP equal to one process, cache round trips | Large-model GPU runs | none |
| Reading model internals ([guide](../guides/internals.md)) | `pgs internals`, `palingenesis.internals` | CPU tests and small models (`tests/test_internals.py`) | Large models | none |
| Margin surgery ([guide](../guides/surgery.md#limits)) | `pgs surgery` | One small model size; single device | Other model sizes; calibrated int4 quantizers (GPTQ, AWQ) | none |
| Common-mode rejection ([guide](../guides/cmr.md)) | `cmr:` in `pgs rl` and `pgs distill` | CPU tests (`tests/test_cmr.py`); single GPU only | Its effect on decision benchmarks | none |
| Observation loss in SFT ([guide](../guides/agentic-training.md#observation-loss-include_observations)) | `data.include_observations` in `pgs train` | CPU tests of the loss (`tests/test_observation_loss.py`) | Its effect on SFT quality | none |
| Stable softmax ([reference](configuration.md#train)) | `train.stable_softmax` | CPU tests (`tests/test_stable_softmax.py`) | Its effect on training quality | none |

## Environments, evaluation and tooling

| Feature | Keys / command | Verified | Not verified | Check |
|---|---|---|---|---|
| Environment catalogue on a GPU ([guide](../guides/environments.md#limits)) | `pgs env run` | CPU only: a scripted engine in the tests, a 0.6B model through the `hf` backend | Every built-in environment with vLLM; the catalogue's `reference` results are empty until then | `scripts/gpu_checks/envs.sh` |
| `pgs eval` against lm-evaluation-harness and lighteval ([guide](../guides/evaluation.md)) | `pgs eval` | Agreement per task with `python -m palingenesis.eval.conformance` | Speed and accuracy against both harnesses on one GPU | `scripts/gpu_checks/eval_bench.sh` |
| Observability recipes ([guide](../guides/observability.md)) | an MLflow tracker (`logging.trackers`), MLflow model registration, vLLM OTLP traces through `rollout.vllm_args` | Written against MLflow 3's and vLLM 0.26's documented APIs; not part of the library | A run against an MLflow server; the traces with these trainers | none |

## Hardware

| Platform | Verified | Not verified | Check |
|---|---|---|---|
| NVIDIA DGX Spark (GB10, aarch64, unified memory; [page](../getting-started/dgx-spark.md)) | The Spark-specific code paths, with a simulated GB10 in the unit tests | Any run on the hardware; vLLM on the machine; float8 | none |
| AMD Instinct ([page](../getting-started/amd.md)) | MI250 (gfx90a): bf16 SFT, DPO, OPD and RL, FSDP2 on 2 and 8 GCDs, `flash_attention_2` with a ROCm build, vLLM 0.26 ROCm rollouts | MI300 / MI350: the aiter Hub attention kernel and vLLM rollouts; `rollout.backend: vllm_server` on every AMD GPU; causal-conv1d built for ROCm | none |
