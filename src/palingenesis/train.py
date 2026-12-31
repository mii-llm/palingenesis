"""
Main training loop — ultra-optimized for long-sequence agentic SFT.

Optimizations stacked:
  1. FSDP2 (fully_shard) — per-parameter sharding, communication overlap
  2. Context Parallel — sequence sharding across GPUs via Ring Attention
  3. Liger Kernel — fused RMSNorm, SwiGLU, RoPE, CrossEntropy (Triton)
  4. Chunked CE Loss — never materializes full [B, S, V] logit tensor
  5. Selective Activation Checkpointing — save SDPA + half matmuls, recompute rest
  6. torch.compile per-layer — graph optimization without full-model recompile
  7. bf16 mixed precision with fp32 gradient reduction
  8. Global valid-token normalization — correct loss scaling across DP ranks

Launch:
    # Single A100
    torchrun --standalone --nproc_per_node=1 -m palingenesis.train --config config.yaml

    # 8x A100
    torchrun --standalone --nproc_per_node=8 -m palingenesis.train --config config.yaml

    # Multi-node
    torchrun --nnodes=2 --nproc_per_node=8 --rdzv_backend=c10d \\
             --rdzv_endpoint=$MASTER:29500 -m palingenesis.train --config config.yaml
"""

import contextlib
import logging
import math
import os
import re
import shlex
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from palingenesis import accelerator, multimodal, runlog, runstats
from palingenesis.checkpoint import (
    TRAINING_META_FILE,
    BestModelTracker,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
    save_final,
)
from palingenesis.config import Config, ConfigError
from palingenesis.context_parallel import ContextParallel, ContextParallelError, check_model_support, route_attention
from palingenesis.data import (
    IGNORE_INDEX,
    OBSERVATION_FIELD,
    _load_dataset_source,
    build_dataloader,
    build_dataset,
    build_pretokenized_dataloader,
    estimate_pretokenized,
    estimate_run,
    materialize_pretokenized,
    pretokenize_fingerprint,
    pretokenized_cache_valid,
)
from palingenesis.distributed import (
    _find_transformer_layers,
    apply_ddp,
    apply_fsdp,
    barrier,
    build_mesh,
    cleanup_distributed,
    clip_grad_norm_,
    data_coordinates,
    fsdp_mesh,
    init_single_process_group,
    is_main,
    main_value,
    rank_values,
    resolve_parallel_strategy,
    setup_distributed,
)
from palingenesis.dpo import (
    PackedPairs,
    PreferenceDataset,
    PreferenceEvaluator,
    accumulate_dpo_metrics,
    build_preference_dataloader,
    collate_preferences,
    disable_dropout,
    finalize_dpo_metrics,
    packed_reference_logps,
    preference_step,
    reference_logps,
    sft_token_mask,
)
from palingenesis.health import HealthMonitor
from palingenesis.hooks import (
    LossInputs,
    PluginContext,
    PluginError,
    PluginManager,
    apply_param_groups,
    load_plugins,
)
from palingenesis.kernels import apply_activation_checkpointing, apply_liger_kernel, model_type_of
from palingenesis.logging import Tracker, _will_resume, setup_logging
from palingenesis.logits import (
    PostProcessedHead,
    backbone_of,
    final_hidden_states,
    output_head,
    scored_ce_sum,
    verify_output_head,
)
from palingenesis.loss import (
    cce_available,
    chunked_cross_entropy_loss,
    counted_tokens,
    cross_entropy_loss,
    cut_cross_entropy_loss,
    repeat_unlikelihood,
    shift_labels,
    shift_weights,
)
from palingenesis.moe import RouterBalancer
from palingenesis.moe_experts import ExpertParallel, set_experts_implementation
from palingenesis.multimodal import VisionProcessor
from palingenesis.optim import AdamCCorrection, build_optimizer, build_scheduler, clip_or_measure_grad_norm_
from palingenesis.packing import (
    PackedBatch,
    check_packing_support,
    has_linear_attention,
    missing_linear_attention_kernels,
)
from palingenesis.perf import (
    AdaGC,
    BaseModelMerge,
    CUDAPrefetcher,
    GCControl,
    ModelEMA,
    SpikeDetector,
    StepProfiler,
)
from palingenesis.plugins import (
    GATED_OBJECTIVES,
    ReferenceWeights,
    SymNoiseHook,
    build_schedule_free_optimizer,
    bv_sft_loss,
    cadft_loss,
    chunked_gated_loss,
    deft_loss,
    dft_loss,
    infosft_weighted_loss,
    pre_rl_loss,
)
from palingenesis.seco import PACKED_VARLEN, chunkwise_forward_backward, use_chunk_attention
from palingenesis.tensor_parallel import TensorParallelError
from palingenesis.terminal import duration
from palingenesis.tree_packing import forward_packed

logger = logging.getLogger(__name__)


# Logits budget per fallback loss chunk (FSDP2 / gated / non-Triton; CUDA bias-free
# linear heads use the 128 MiB in-place fused Triton Linear CE kernel directly).
LOSS_CHUNK_TARGET_GB = 0.25

PROGRESS_EVERY_S = 1800.0  # how often a dated `progress:` line comes between the step lines
SKIPPED_IN_A_ROW = 10  # updates skipped for a non-finite gradient norm before the log warns that nothing trains


def _dynamic_num_chunks(
    batch_tokens: int, vocab_size: int, target_gb: float = LOSS_CHUNK_TARGET_GB, *, bytes_per_logit: int = 4
) -> int:
    """Loss chunks for the ACTUAL batch, not the max_seq_length worst case.

    Each chunk materializes [tokens/chunks, vocab] logits; keep that under
    target_gb. Compiled cross-entropy reads bf16 logits (2 bytes) without
    materialising an fp32 copy; eager CE upcasts to fp32 (4 bytes). Fewer chunks
    = fewer sequential lm_head fwd+bwd passes = faster, but the count is not
    capped: a cap let one slice grow with the sequence (at 1M tokens and a 248k
    vocabulary, 64 chunks were 16k rows, ~16 GB of fp32 logits each).
    """
    logit_gb = batch_tokens * vocab_size * bytes_per_logit / 1e9
    return max(1, math.ceil(logit_gb / target_gb))


def _lockstep(batches, group):
    """The batches while every rank has one (see the epoch loop); `group` None: one rank."""
    iterator = iter(batches)
    while True:
        try:
            batch, has = next(iterator), 1
        except StopIteration:
            batch, has = None, 0
        if group is not None:
            flag = torch.tensor([has], dtype=torch.int32)
            dist.all_reduce(flag, op=dist.ReduceOp.MIN, group=group)
            has = int(flag.item())
        if not has:
            return
        yield batch


@dataclass(slots=True)
class _WindowMeta:
    """Exact token and pair normalizers for one micro-batch within its gradient-accumulation window."""

    micro_step: int
    ga: int
    is_last: bool
    local_valid: int
    window_valid: float
    local_pairs: int = 0
    local_chosen: int = 0
    window_pairs: int = 0
    window_chosen: int = 0


def _cpu_valid_tokens(batch: dict[str, torch.Tensor]) -> int:
    """Exact shifted valid-token count on CPU without cloning `labels`."""
    labels = batch.get("labels")
    if labels is None or labels.shape[1] <= 1:
        return 0
    valid = labels[:, 1:] != IGNORE_INDEX
    pos = batch.get("position_ids")
    if pos is not None:
        valid = valid & (pos[:, 1:] != 0)
    obs = batch.get(OBSERVATION_FIELD)
    if obs is not None:
        valid = valid & (obs[:, 1:] == 0)
    return int(valid.sum().item())


def _cpu_dpo_counts(batch: dict[str, torch.Tensor], dpo) -> tuple[int, int]:
    """Exact (pairs, chosen_sft_tokens) on CPU for one DPO micro-batch."""
    raw_labels = batch["labels"]
    num_pairs = raw_labels.shape[0] // 2
    if dpo.sft_weight <= 0.0:
        return num_pairs, 0
    sft_pair_weight = batch.get("sft_pair_weight")
    if dpo.sft_scope == "all" and sft_pair_weight is None:
        chosen = int((raw_labels[:num_pairs, 1:] != IGNORE_INDEX).sum().item()) if raw_labels.shape[1] > 1 else 0
    else:
        chosen = int(
            sft_token_mask(shift_labels(raw_labels), num_pairs, dpo.sft_scope, dpo.sft_edit_window, sft_pair_weight)
            .sum()
            .round()
            .item()
        )
    return num_pairs, chosen


class _AccumWindowIter:
    """Prefetch each gradient-accumulation window on CPU so every micro-batch normalizes by the
    window's exact global valid-token (or DPO pair/chosen-token) sum.

    Sits upstream of CUDAPrefetcher: zero extra GPU memory, overlapped H2D transfers preserved,
    and one CPU gloo all_reduce per optimizer step instead of GA GPU syncs.
    """

    def __init__(
        self,
        batches,
        *,
        ga_for_step,
        start_step: int,
        max_steps: int,
        skip_count: int,
        lockstep_group,
        cpu_replicas: int,
        dpo=None,
    ):
        self._batches = batches
        self._ga_for_step = ga_for_step
        self._start_step = start_step
        self._max_steps = max_steps
        self._skip_count = skip_count
        self._group = lockstep_group
        self._cpu_replicas = max(1, cpu_replicas)
        self._dpo = dpo
        self.meta_queue: deque[_WindowMeta] = deque()
        self.saw_batch = False
        self.last_micro_step = -1

    def __iter__(self):
        it = iter(self._batches)
        micro_idx = 0
        shown = time.monotonic()
        while micro_idx < self._skip_count:
            if time.monotonic() - shown >= 30:
                shown = time.monotonic()
                logger.info(f"startup: skipped {micro_idx:,} of {self._skip_count:,} micro-steps for resume")
            try:
                next(it)
            except StopIteration:
                return
            self.saw_batch = True
            self.last_micro_step = micro_idx
            micro_idx += 1

        win_step = self._start_step
        while True:
            if self._max_steps > 0 and win_step >= self._max_steps:
                return
            ga = max(1, int(self._ga_for_step(win_step)))
            win: list[tuple[int, dict[str, torch.Tensor]]] = []
            for _ in range(ga):
                try:
                    raw = next(it)
                except StopIteration:
                    break
                self.saw_batch = True
                self.last_micro_step = micro_idx
                win.append((micro_idx, raw))
                micro_idx += 1
            if len(win) < ga:
                return

            local_valids = [_cpu_valid_tokens(b) for _, b in win]
            win_valid_local = sum(local_valids)
            if self._dpo is not None:
                dpo_counts = [_cpu_dpo_counts(b, self._dpo) for _, b in win]
                local_pairs = [p for p, _ in dpo_counts]
                local_chosens = [c for _, c in dpo_counts]
                win_pairs_local = sum(local_pairs)
                win_chosen_local = sum(local_chosens)
            else:
                local_pairs = [0] * ga
                local_chosens = [0] * ga
                win_pairs_local = 0
                win_chosen_local = 0

            if self._group is not None:
                vec = torch.tensor([win_valid_local, win_pairs_local, win_chosen_local], dtype=torch.int64)
                dist.all_reduce(vec, op=dist.ReduceOp.SUM, group=self._group)
                win_valid = max(vec[0].item() / self._cpu_replicas, 1.0)
                win_pairs = max(int(round(vec[1].item() / self._cpu_replicas)), 1) if self._dpo is not None else 0
                win_chosen = max(int(round(vec[2].item() / self._cpu_replicas)), 1) if self._dpo is not None else 0
            else:
                win_valid = float(max(win_valid_local, 1))
                win_pairs = max(win_pairs_local, 1) if self._dpo is not None else 0
                win_chosen = max(win_chosen_local, 1) if self._dpo is not None else 0

            for k, (m_idx, raw) in enumerate(win):
                self.meta_queue.append(
                    _WindowMeta(
                        micro_step=m_idx,
                        ga=ga,
                        is_last=(k == ga - 1),
                        local_valid=local_valids[k],
                        window_valid=win_valid,
                        local_pairs=local_pairs[k],
                        local_chosen=local_chosens[k],
                        window_pairs=win_pairs,
                        window_chosen=win_chosen,
                    )
                )
                yield raw
            win_step += 1


def _resolve_total_steps(config: Config, world_size: int, make_dataloader, device=None, estimate=None) -> int:
    """The number of optimizer steps for the LR schedule (warmup + decay horizon).

      1. ``train.max_steps`` set (> 0): used verbatim.
      2. Epoch-based: ``estimate()`` gives the per-rank micro-batches per epoch without a
         pass over the data (row counts from metadata, a sample of rows through the real
         pipeline: palingenesis.data_size), so training starts at once, streaming included.
         It is a schedule horizon, accurate to a few percent: past it the LR holds at its
         floor, and short of it the decay stops a little early. The data decides when an
         epoch actually ends; the log compares the two.
      3. ``train.exact_steps``, or no estimator for this pipeline (DPO pairs): the whole
         pipeline is scanned once and its micro-batches counted, as before.

    ``steps/epoch = floor(micro_batches / GA)`` (the DataLoader drops the trailing partial
    batch, the loop the trailing partial accumulation window), times ``epochs``.
    """
    if config.train.max_steps > 0:
        logger.info(f"LR schedule: total_steps={config.train.max_steps} (from train.max_steps)")
        return config.train.max_steps

    grad_accum = config.train.gradient_accumulation_steps
    ga_ramp_enabled = 0 < config.train.ga_ramp_start < grad_accum
    if ga_ramp_enabled:
        raise ConfigError(
            "train.max_steps must be set when train.ga_ramp_start is used: the "
            "gradient-accumulation factor ramps with training progress, which itself "
            "depends on the total step count (circular). Set train.max_steps explicitly."
        )
    exact = config.train.exact_steps or estimate is None
    if exact and config.data.streaming:
        raise ConfigError(
            "train.exact_steps scans the whole pipeline, which a stream cannot be counted by: set "
            "train.max_steps, or leave exact_steps off to estimate the length from the data's metadata."
        )
    if exact:
        logger.info("Counting exact training steps: scanning the data pipeline once (train.exact_steps)…")
        micro_per_epoch = sum(1 for _ in make_dataloader())
        how = f"EXACT: counted {micro_per_epoch} micro-batch(es)/epoch"
    else:
        start = time.perf_counter()
        try:
            est = estimate()
        except ValueError as e:
            raise ConfigError(f"Cannot size the run from the data's metadata ({e}): set train.max_steps.") from e
        micro_per_epoch = est.micro_batches_per_epoch
        how = (
            f"estimated {micro_per_epoch} micro-batch(es)/epoch per rank in {time.perf_counter() - start:.1f}s "
            f"(±{100 * est.relative_error:.1f}%; {est.describe()})"
        )
    steps_per_epoch = micro_per_epoch // grad_accum

    # Multi-rank: ranks step in lockstep, so the run is bounded by the rank with
    # the fewest steps. Agree on the minimum so the schedule matches every rank.
    if device is not None and dist.is_available() and dist.is_initialized() and world_size > 1:
        t = torch.tensor([steps_per_epoch], dtype=torch.long, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        steps_per_epoch = int(t.item())

    total_steps = steps_per_epoch * config.train.epochs
    if total_steps < 1:
        raise ConfigError(
            f"Computed 0 optimizer steps: {micro_per_epoch} micro-batch(es)/epoch with "
            f"gradient_accumulation_steps={grad_accum} gives <1 step/epoch. The dataset is "
            "too small for a single optimizer step at this batch size × GA — reduce "
            "gradient_accumulation_steps / per_device_batch_size, or add more data."
        )
    logger.info(
        f"LR schedule: total_steps={total_steps} ({steps_per_epoch} optimizer step(s)/epoch × "
        f"{config.train.epochs} epoch(s); {how} ÷ GA {grad_accum})"
    )
    return total_steps


def eval_reader(config, tokenizer, eval_ds):
    """The held-out set's reader, matching training: raw text with all-token loss when every data source is
    `mode: pretrain` (a CPT run; a chat reader would find no messages and silently disable validation), otherwise
    chat with the same masking as training (train_on_reasoning, last_turn_only): otherwise eval measures a different
    token set than the one being optimized. Observation tokens count only under observation_normalization "token",
    where they are trained like the assistant's; with "conversation" (the default) the observation term is a small
    auxiliary loss and eval measures the assistant's tokens. turn_scaling is irrelevant here: eval computes
    unweighted CE."""
    from palingenesis.data import ChatDataset, PretrainDataset

    sources = config.data.sources or []
    if sources and all((src or {}).get("mode", "sft") == "pretrain" for src in sources):
        first = (sources[0].get("text_field", "text"), sources[0].get("append_eos", True))
        if any((s.get("text_field", "text"), s.get("append_eos", True)) != first for s in sources[1:]):
            logger.warning(
                "data.eval_dataset is read with the first source's text_field and append_eos "
                f"({first[0]!r}, {first[1]!r}); the sources differ. Use data.eval_sources to read each held-out "
                "set its own way."
            )
        return PretrainDataset(
            eval_ds,
            tokenizer,
            config.data.max_seq_length,
            text_field=sources[0].get("text_field", "text"),
            append_eos=sources[0].get("append_eos", True),
        )
    return ChatDataset(
        eval_ds,
        tokenizer,
        config.data.max_seq_length,
        config.data.messages_field,
        rank=0,
        world_size=1,
        include_observations=config.data.include_observations and config.data.observation_normalization == "token",
        observation_weight=1.0,
        observation_normalization="token",
        train_on_reasoning=config.data.train_on_reasoning,
        last_turn_only=config.data.last_turn_only,
        tools_field=config.data.tools_field,
    )


@dataclass
class TrainResult:
    """What train() returns: where the model went and how the run ended (on rank 0 the metrics are the last values
    logged, e.g. metrics["train/loss"], metrics["eval/loss"]; best_eval_loss is set when an eval set was configured)."""

    output_dir: str
    global_step: int = 0
    steps_this_run: int = 0
    total_time_s: float = 0.0
    tokens_total: int = 0
    metrics: dict[str, float] = field(default_factory=dict)
    best_eval_loss: float | None = None
    best_step: int | None = None


def _probe_text(measured: dict) -> str:
    """The probes' figures for the end of the log line (logging.update_ratio_every, train_probe_rows, source_loss_every)."""
    text = f" update_ratio={measured['update/ratio']:.2e}" if "update/ratio" in measured else ""
    for key in ("", "_se", "_change", "_change_se"):
        if f"train_probe/loss{key}" in measured:
            text += f" train_probe{key}={measured[f'train_probe/loss{key}']:.4f}"
    names = [k.split("/")[1] for k in measured if k.startswith("source/") and k.endswith("/loss")]
    if names:
        text += " by_source=" + ",".join(f"{n}:{measured[f'source/{n}/loss']:.4f}" for n in names)
    return text


def _per_source_eval(metrics: dict) -> str:
    """' eval_sources=name:loss,...' for the log line when per-source eval sets are configured (eval_sources), so
    forgetting on one source shows in the plain log, not only in the tracker."""
    parts = [
        f"{k[len('eval/') : -len('/loss')]}:{v:.4f}"
        for k, v in sorted(metrics.items())
        if k.startswith("eval/") and k.endswith("/loss") and k.count("/") == 2
    ]
    return f" eval_sources={','.join(parts)}" if parts else ""


def _folds_clipping(config: Config, optimizer, world_size: int, stepped_by_wrapper: bool = False) -> bool:
    """Whether gradient clipping is folded into the multi-tensor Triton optimizer step: one process, no
    gradient_release, the Triton kernels in use (`optimizer.triton`, enabled by `train.fused_optimizer` or
    automatically for `adamw_bf16` on CUDA), and one `optimizer.step()` per training step. A wrapper that steps
    the optimizer several times per training step (Hyperball: once per bucket of constrained matrices) would see
    the clip factor, which the first step() consumes, in that call only: torch's clipping then rescales the
    gradients as usual."""
    return bool(
        world_size == 1
        and not config.memory.gradient_release
        and not stepped_by_wrapper
        and getattr(optimizer, "triton", False)
        and callable(getattr(optimizer, "clip_grad_norm_", None))
    )


def _materialize_in_memory_dataset(data, label: str = "data"):
    """Normalize an in-memory Python list/tuple or HF Dataset for SFT/DPO training; refuse one-shot generators."""
    import collections.abc
    import inspect

    if inspect.isgenerator(data) or isinstance(data, collections.abc.Iterator):
        raise ConfigError(
            f"{label}= cannot be a one-shot generator or iterator (epochs and sharding need a sequence or Dataset); "
            "materialize it with list(...) first."
        )
    if hasattr(data, "shard") and hasattr(data, "shuffle") and hasattr(data, "__len__"):
        if len(data) == 0:
            raise ConfigError(f"{label}= dataset is empty.")
        return data
    if isinstance(data, (list, tuple)):
        if not data:
            raise ConfigError(f"{label}= list is empty.")
        from datasets import Dataset

        return Dataset.from_list(list(data))
    raise ConfigError(f"{label}= must be a list of dicts or a HuggingFace Dataset, got {type(data).__name__}.")


def train(
    config: Config,
    plugins: list | None = None,
    *,
    data=None,
    eval_data=None,
    tokenizer=None,
) -> TrainResult:
    """Run SFT / DPO / off-policy distillation training to completion and return a TrainResult.

    Callable in-process (a script or a notebook, one GPU) or under torchrun. Whatever happens (an error, a
    KeyboardInterrupt), the experiment trackers are closed and the process group is torn down.

    plugins: palingenesis.hooks.TrainerPlugin objects (or "module:Class" strings), run after the ones the
    config lists in `plugins.custom`.
    data / eval_data: optional in-memory list of row dicts or HuggingFace Dataset (instead of loading from disk/Hub).
    tokenizer: optional pre-loaded tokenizer to reuse instead of loading from `config.model.name_or_path`."""
    return _run(config, {"plugins": plugins, "data": data, "eval_data": eval_data, "tokenizer": tokenizer})


def train_steps(
    config: Config,
    plugins: list | None = None,
    *,
    data=None,
    eval_data=None,
    tokenizer=None,
    step_control=None,
):
    """Generator form of `train()` yielding one `Step` per optimizer step and returning `TrainResult`."""
    return _run_iter(
        config,
        {
            "plugins": plugins,
            "data": data,
            "eval_data": eval_data,
            "tokenizer": tokenizer,
            "step_control": step_control,
        },
    )


def _run_iter(config: Config, run: dict, *, _sync: bool = False):
    """Generator backbone of `_run()`: yields `Step`s when `run['step_control']` is set and returns `TrainResult`."""
    _new_run(run)
    ok = False
    interrupted = False
    main = os.environ.get("RANK", "0") == "0"
    try:
        with runlog.status(lambda: _state(run)) if main else contextlib.nullcontext():
            result = _train(config, run) if _sync else (yield from _train_iter(config, run))
        ok = True
        return result
    except GeneratorExit:
        interrupted = True
        logger.warning("end: interrupted (run closed early %s)", _where(run))
        raise
    except BaseException as error:  # now: closing the trackers and the process group can take minutes, or hang
        runlog.failed(logger, error, _where(run), run["checkpoint"])
        raise
    finally:
        if run["gc_ctrl"] is not None:  # restore auto GC even on KeyboardInterrupt or error
            run["gc_ctrl"].cleanup()
        if run["offloader"] is not None:  # its hooks on the model's layers, its pinned host memory
            run["offloader"].close()
        if run["async_eval"] is not None:  # the push sender; a started evaluator ends by itself
            run["async_eval"].close(wait=False)
        if run["tracker"] is not None:
            run["tracker"].finish(exit_code=0 if (ok or interrupted) else 1)
        cleanup_distributed()


def _run(config: Config, run: dict) -> TrainResult:
    """train() with the state of the run in the caller's hands (see _new_run)."""
    gen = _run_iter(config, run, _sync=True)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value


def _new_run(run: dict) -> None:
    """The state of a run that outlives _train_on: what train() closes at the end (gc_ctrl, tracker, offloader,
    async_eval), and for the log what it is doing (phase), the last step done and the last complete checkpoint."""
    for key in ("gc_ctrl", "tracker", "offloader", "async_eval", "step", "checkpoint"):
        run.setdefault(key, None)
    run.setdefault("phase", "starting")
    run.setdefault("started", time.monotonic())


def _state(run: dict) -> runlog.State:
    pace, doing = run.get("pace"), run["phase"]
    if pace is None:
        return runlog.State(doing)
    doing = "" if doing == "training" else doing
    return runlog.State(doing, run["step"] or 0, pace.total, pace.left(), run.get("figures", ""))


def _where(run: dict) -> str:
    phase, step = run.get("phase", "starting"), run.get("step")
    return f"while {phase}" + (f", after step {step}" if step and "step" not in phase else "")


@contextlib.contextmanager
def _phase(run: dict, what: str, prefix: str = "startup", spent: str = ""):
    """runlog.phase, remembered in the run: an error or a signal says what it interrupted. spent: what its time counts
    as in the end summary."""
    before, run["phase"], start = run["phase"], what, time.perf_counter()
    with runlog.phase(logger, what, prefix):
        yield
    if spent and "spent" in run:
        run["spent"].add(spent, time.perf_counter() - start)
    run["phase"] = before


def _train_iter(config: Config, run: dict):
    """Generator form of `_train()`."""
    if "PYTORCH_CUDA_ALLOC_CONF" not in os.environ and "PYTORCH_ALLOC_CONF" not in os.environ:
        _alloc_conf = "expandable_segments:True,garbage_collection_threshold:0.8"
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = _alloc_conf
        try:
            torch.cuda.memory._set_allocator_settings(_alloc_conf)
        except Exception:  # noqa: BLE001 — older PyTorch or already initialized with incompatible backend
            pass

    rank, local_rank, world_size = setup_distributed()
    if world_size == 1 and config.parallel.cpu_offload:
        init_single_process_group()
    setup_logging(rank)
    if not torch.cuda.is_available():
        raise accelerator.NoGPUError(accelerator.no_gpu_message())
    accelerator.check_visible_devices()
    device = torch.device(f"cuda:{local_rank}")

    logger.info(f"rank={rank} local_rank={local_rank} world_size={world_size}")
    if world_size > 1 and not config.parallel.fsdp and config.parallel.strategy == "auto":
        raise ConfigError(
            f"{world_size} ranks with parallel.fsdp: false would train {world_size} separate models: "
            "set parallel.fsdp: true, parallel.strategy: ddp, or run one process."
        )
    return (yield from _train_on_iter(config, run, run.get("plugins"), rank, world_size, device))


def _train(config: Config, run: dict) -> TrainResult:
    gen = _train_iter(config, run)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value


def _train_on(config: Config, run: dict, extra_plugins, rank: int, world_size: int, device) -> TrainResult:
    """The training run proper on `device`: a CUDA device in training, the CPU in the library's tests."""
    gen = _train_on_iter(config, run, extra_plugins, rank, world_size, device)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value


def _train_on_iter(config: Config, run: dict, extra_plugins, rank: int, world_size: int, device):
    """Generator backbone of `_train_on`: yields `Step` when `run['step_control']` is set, returns `TrainResult`."""
    _new_run(run)
    facts = [("output", config.train.output_dir)]
    if rank == 0:
        config_path = Path(config.train.output_dir) / "train_config.json" if config.train.output_dir else None
        facts += runstats.config_facts(config, config_path)
        facts.append(("versions", runstats.versions_fact()))
    runlog.launched(logger, run.get("command"), *facts)

    # ── Config validation (raises on hard incompatibilities) ─────────────
    for warning in config.validate():
        logger.warning(f"Config warning: {warning}")

    # ── Trainer plugins (palingenesis.hooks) ──────────────────────────────
    plugin_ctx = PluginContext(config=config, rank=rank, world_size=world_size, output_dir=config.train.output_dir)
    plugin_ctx.device = device
    plugin_mgr = PluginManager(load_plugins(config.plugins.custom, extra_plugins), plugin_ctx)
    if plugin_mgr:
        logger.info(f"Trainer plugins: {', '.join(PluginManager._name(p) for p in plugin_mgr)}")
        _check_plugin_paths(config, plugin_mgr)
        plugin_mgr.setup()

    # ── Reproducibility ───────────────────────────────────────────────────
    torch.manual_seed(config.train.seed + rank)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.train.seed + rank)
    torch.set_float32_matmul_precision(config.memory.float32_matmul_precision)

    # ── Liger Kernel (BEFORE model load) ──────────────────────────────────
    # With torch.compile, inductor fuses the same ops (norms, SwiGLU, RoPE) and was
    # faster in our measurements; dynamo also cannot trace through Liger's autograd
    # functions (compilation fails), so compile takes precedence.
    liger_applied = False
    if config.model.use_liger_kernel and config.model.compile:
        logger.info(
            "Liger Kernel not applied: model.compile fuses the same ops (set model.compile: false to use Liger)"
        )
    elif config.model.use_liger_kernel and config.parallel.tp_degree > 1:
        # its fused norm / SwiGLU / RoPE autograd functions take plain tensors; tensor-parallel norms run on DTensors
        logger.info("Liger Kernel not applied: parallel.tp_degree > 1 (use model.compile to fuse the same ops)")
    elif config.model.use_liger_kernel:
        liger_applied = apply_liger_kernel(model_type_of(config.model.name_or_path, config.model.trust_remote_code))
        if liger_applied:
            from palingenesis.sdk.scope import record_irreversible

            record_irreversible("liger_kernel", True)

    # ── Tokenizer ─────────────────────────────────────────────────────────
    if run.get("tokenizer") is not None:
        tokenizer = run["tokenizer"]
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            config.model.name_or_path,
            trust_remote_code=config.model.trust_remote_code,
            padding_side="right",
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # ── Images (palingenesis.multimodal): the tokenizer carries the model's vision processor, so
    # every reader built from it (training, evaluation, DPO pairs) expands and positions images alike ──
    vision = None
    if config.multimodal.enabled:
        vision = VisionProcessor.from_pretrained(
            config.model.name_or_path,
            tokenizer,
            min_pixels=config.multimodal.min_pixels,
            max_pixels=config.multimodal.max_pixels,
            trust_remote_code=config.model.trust_remote_code,
        )
        multimodal.attach(tokenizer, vision)
        logger.info(
            f"Multimodal: {vision.model_type} images, {vision.patch_size * vision.merge_size} px per token side, "
            f"{vision.min_pixels}..{vision.max_pixels} pixels per image"
        )

    # ── Model ─────────────────────────────────────────────────────────────
    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    model_dtype = dtype_map[config.model.torch_dtype]
    # The dtype train.bf16 computes in: the weights' own (bf16/fp16), or bf16 for fp32 master
    # weights. Autocasting to the weights' dtype would make fp32 weights compute in fp32:
    # no fused attention, fp32 GEMMs and activations (measured 1.7x slower on Qwen3.5-0.8B).
    compute_dtype = torch.bfloat16 if model_dtype == torch.float32 else model_dtype

    # flash_attention_2 / Hub kernels: a clear error now, not an ImportError deep in from_pretrained
    accelerator.check_attn_implementation(config.model.attn_implementation)
    # multimodal: the checkpoint's own architecture (language model + vision tower + projector)
    load_model = multimodal.load_model if vision is not None else AutoModelForCausalLM.from_pretrained
    if config.model.init == "random":
        # training from scratch: the architecture of the config, fresh weights, the same on every rank
        from palingenesis import model_init

        with _phase(run, "initializing the model"):
            model = model_init.random_init(
                config.model.name_or_path,
                seed=model_init.init_seed(config),
                dtype=model_dtype,
                attn_implementation=config.model.attn_implementation,
                trust_remote_code=config.model.trust_remote_code,
                tokenizer=tokenizer,
            )
    else:
        logger.info(f"Loading model: {config.model.name_or_path}")
        with _phase(run, "loading the model"):
            model = load_model(
                config.model.name_or_path,
                torch_dtype=model_dtype,
                attn_implementation=config.model.attn_implementation,
                trust_remote_code=config.model.trust_remote_code,
                low_cpu_mem_usage=True,  # Load shard-by-shard, no 2x RAM spike
            )
    if vision is not None:
        multimodal.check_model(model, vision)
        multimodal.set_vision_trainable(model, config.multimodal.train_vision_tower, config.multimodal.train_projector)
    multimodal.disable_cache(model)
    if plugin_mgr:
        model = plugin_mgr.transform_model(model)
    # ── MoE: expert compute, router balancing over the global batch, routing statistics ──
    set_experts_implementation(model, config.moe.experts_implementation)
    router_balancer = RouterBalancer.attach(model, config.moe)
    if config.plugins.pre_rl and router_balancer is not None:
        raise ConfigError(
            "plugins.pre_rl is not supported on MoE models: its reference forward would be counted in the "
            "router balancing and statistics"
        )

    # ── Data-parallel strategy & device mesh (DDP / FSDP2 / HSDP / CP / TP / PP) ──
    from palingenesis.lora import LoRALinear

    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    fits_single_gpu = False
    if world_size > 1 and device.type == "cuda":
        _base_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
        _train_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
        fits_single_gpu = (_base_bytes + 4 * _train_bytes) < 0.6 * accelerator.memory_budget_bytes(device)
    parallel_strategy = resolve_parallel_strategy(
        config.parallel,
        world_size,
        has_lora=has_lora,
        fits_single_gpu=fits_single_gpu,
    )
    mesh = build_mesh(world_size, config.parallel, strategy=parallel_strategy)
    is_ddp = parallel_strategy == "ddp" and world_size > 1
    # FSDP2 / HSDP: several ranks, or one GPU with CPU offload (parameters, gradients and optimizer state in host memory)
    is_fsdp = parallel_strategy in ("fsdp", "hsdp") and mesh is not None
    is_distributed = is_fsdp or is_ddp
    # Ranks that hold different data. The ranks of a context-, tensor- or pipeline-parallel group split the
    # same rows, so they read the same shard of the data.
    data_rank, data_world = data_coordinates(mesh, rank, world_size)
    plugin_ctx.is_fsdp = is_fsdp
    plugin_ctx.dp_world_size = _dp_world_size(mesh) if is_fsdp else (world_size if is_ddp else 1)

    # ── Pipeline parallel: this rank keeps its stages' layers only (palingenesis.pipeline_parallel); `model` is
    # from here on this rank's part of it (optimizer, checkpoints, export), the stage modules share its layers ──
    pipe = None
    if config.parallel.pp_degree > 1:
        from palingenesis.pipeline_parallel import PipelineParallel

        if router_balancer is not None:
            raise ConfigError(
                "parallel.pp_degree > 1 with MoE router balancing is not supported (the balancing gradient needs every "
                "token's routing before the first backward; pipeline micro-batches interleave them). Set moe.balance: "
                "false, or use tensor / expert parallelism for MoE models."
            )
        if plugin_mgr and plugin_mgr.implementing("loss"):
            raise ConfigError("parallel.pp_degree > 1: plugin loss terms are not computed on the last stage yet.")
        tp_multiple = config.parallel.tp_degree
        pipe = PipelineParallel(
            model,
            mesh,
            config.parallel,
            seq_len=-(-config.data.max_seq_length // tp_multiple) * tp_multiple,
            flatten_packed=False,
        )
        model = pipe.model

    # ── Off-policy distillation: teachers, caches, feature hooks (before AC / FSDP / compile) ──
    distiller = None
    if config.distill.enabled:
        from palingenesis.distill.distiller import build_distiller

        with _phase(run, "loading the distillation teachers"):
            distiller = build_distiller(
                config,
                tokenizer,
                device,
                mesh=mesh if is_fsdp else None,
                extra_features=plugin_mgr.feature_requests() if plugin_mgr else None,
            )
        if vision is not None and distiller.caches:
            raise ConfigError(
                f"multimodal.enabled with cached teachers ({', '.join(distiller.caches)}) is not supported: cached "
                "targets are keyed by the tokens, and the same tokens with other pixels have other targets. Use "
                "an online teacher (distill.teachers.<name>.model)."
            )
        distiller.attach_features(model, next(model.parameters()).device)
        plugin_ctx.distiller = distiller
        if config.data.packing:
            for teacher in distiller.online.values():
                check_packing_support(
                    teacher.model, teacher.spec.attn_implementation or config.model.attn_implementation
                )
    elif plugin_mgr and plugin_mgr.feature_requests():
        raise PluginError("a plugin requests teacher features (feature_requests) but distill.enabled is false")

    if has_linear_attention(model) and (missing := missing_linear_attention_kernels()):
        logger.warning(
            f"{', '.join(missing)} not installed: the linear-attention layers run on transformers' torch "
            "fallback, several times slower and with more memory (~6x at 2k tokens, ~20x at 32k on Qwen3.5). "
            "Install with `uv sync --extra train --extra hybrid` (see the installation guide)."
        )

    # ── DPO reference policy (frozen; no activation checkpointing, no compile) ──
    from palingenesis.dpo import REFERENCE_FREE_LOSS_TYPES

    dpo = config.dpo if config.dpo.enabled else None
    ref_model = None
    _dpo_ref_lora = None
    if dpo is not None:
        if dpo.loss_type not in REFERENCE_FREE_LOSS_TYPES:
            # Adapter-free DPO reference: when LoRA keeps every base weight frozen and no separate
            # reference_model / EMA / base_merge mutates the base, score reference log-probs with
            # adapters switched off instead of loading a second full copy of the model.
            if not dpo.reference_model and not config.train.ema and not config.train.base_merge and plugin_mgr:
                from palingenesis.lora import LoRA

                lora_plugins = [p for p in plugin_mgr if isinstance(p, LoRA) and getattr(p, "modules", None)]
                if len(lora_plugins) == 1 and not any(
                    p.requires_grad for n, p in model.named_parameters() if "lora_" not in n
                ):
                    _dpo_ref_lora = lora_plugins[0]
            if _dpo_ref_lora is not None:
                logger.info("DPO: using adapter-free LoRA reference (frozen base weights, 0 extra model memory)")
            else:
                ref_path = dpo.reference_model or config.model.name_or_path
                logger.info(f"DPO: loading frozen reference model: {ref_path}")
                with _phase(run, "loading the reference model"):
                    ref_model = load_model(
                        ref_path,
                        torch_dtype=model_dtype,
                        attn_implementation=config.model.attn_implementation,
                        trust_remote_code=config.model.trust_remote_code,
                        low_cpu_mem_usage=True,
                    )
                multimodal.disable_cache(ref_model)
                ref_model.requires_grad_(False)
                ref_model.eval()
                if vision is not None:
                    multimodal.check_model(ref_model, vision, "the DPO reference model")
        else:
            logger.info(f"DPO ({dpo.loss_type}): reference-free objective (no frozen reference model)")
        if dpo.disable_dropout:
            n = disable_dropout(model)
            if n:
                logger.info(f"DPO: disabled {n} dropout module(s) in the policy")

    @contextlib.contextmanager
    def _dpo_ref_mode():
        if _dpo_ref_lora is None:
            yield
            return
        was_training = model.training
        model.eval()
        try:
            with _dpo_ref_lora.disabled():
                yield
        finally:
            if was_training:
                model.train()

    # ── Tensor parallel: split every layer over the "tp" group (before AC, compile and FSDP, as torchtitan) ──
    tp = None
    if config.parallel.tp_degree > 1:
        from palingenesis.tensor_parallel import apply_tensor_parallel

        tp = apply_tensor_parallel(model, mesh["tp"], pipeline=pipe is not None)
        if pipe is not None:
            pipe.tp = tp
        if router_balancer is not None:
            router_balancer.replicas = tp.size
        if config.parallel.async_tp:
            _enable_async_tp(tp)
        if not config.model.compile:
            # every operation on a split tensor goes through DTensor's Python dispatch: a fixed cost per layer that
            # dominates small models (scripts/gpu_checks/tp_pp.sh reports it); the compiled layers do not pay it
            logger.warning(
                "parallel.tp_degree > 1 without model.compile: the tensor-parallel layers run through DTensor's eager "
                "dispatch (several times slower on small models). Set model.compile: true."
            )

    # ── Float8 / Blackwell MXFP8 Training (H100+/B200 speedup, before AC and FSDP) ──
    if config.memory.float8_training:
        from palingenesis.float8 import apply_float8_training

        apply_float8_training(model, recipe=config.memory.float8_recipe)

    # ── Sequence-Tiled MLP (bounds peak MLP intermediate to ~256 MiB at 262k-1M tokens) ──
    if config.memory.tiled_mlp != 0:
        from palingenesis.tiled_mlp import apply_tiled_mlp

        apply_tiled_mlp(model, tile_tokens=config.memory.tiled_mlp)
    elif not liger_applied and not config.model.compile and config.train.gradient_checkpointing == "none":
        # Eager no-GC without Liger: recompute silu(gate) in backward (~25% MLP activation savings).
        from palingenesis.kernels import apply_lean_swiglu

        apply_lean_swiglu(model)

    # ── Resolve activation offload (supports bool or "auto") ─────────────
    from palingenesis.activation_offload import (
        BoundaryOffloadManager,
        OffloadOptions,
        resolve_activation_offload,
    )

    _unified_mem = accelerator.is_unified_memory()
    _auto_offload_compat = (
        config.parallel.tp_degree == 1 and config.parallel.pp_degree == 1 and (dpo is None or dpo.packing == "padded")
    )
    offload_active = resolve_activation_offload(
        config.memory.activation_offload,
        max_seq_length=config.data.max_seq_length,
        unified_memory=_unified_mem,
        is_cuda=device.type == "cuda",
    ) and (config.memory.activation_offload is True or _auto_offload_compat)
    offload_options = (
        OffloadOptions(
            min_bytes=config.memory.activation_offload_min_bytes,
            in_flight=config.memory.activation_offload_in_flight,
            prefetch=config.memory.activation_offload_prefetch,
            boundaries_only=config.memory.activation_offload_boundaries_only,
        )
        if offload_active
        else None
    )

    # ── Packing: documents must stay apart in every layer type (palingenesis.packing) ──
    # SeCO runs every packed document as a row of its own (seco._packed_plan): nothing to check.
    flatten_packed = False
    if config.data.packing and not config.memory.seco:
        check_packing_support(model, config.model.attn_implementation)
        _, _, _pack_head_dim = accelerator.attention_heads(model.config)
        _sdpa_varlen_ok = (
            config.model.attn_implementation == "sdpa"
            and device.type == "cuda"
            and config.train.bf16
            and _pack_head_dim > 0
            and _pack_head_dim <= 256
            and _pack_head_dim % 8 == 0
            and not getattr(model.config, "sliding_window", None)
            and not getattr(model.config, "attn_logit_softcapping", None)
        )
        flatten_packed = (
            accelerator.is_flash_varlen(config.model.attn_implementation)
            or has_linear_attention(model)
            or _sdpa_varlen_ok
            or (config.parallel.context_parallel and config.parallel.cp_rotate_method == "ulysses")
        )
    if pipe is not None:
        pipe.flatten_packed = flatten_packed

    # For full GC + activation offload on discrete GPUs (not unified memory), wrap each layer with
    # OffloadedCheckpointWrapper so boundary hidden_states stream to HostArena with zero saved-tensor
    # hooks and zero internal compile graph breaks. Also hosts FlashAttention output caching under full GC.
    use_boundary_offload = offload_active and config.train.gradient_checkpointing == "full" and not _unified_mem
    _cache_attn_compat = (
        config.train.gradient_checkpointing == "full"
        and device.type == "cuda"
        and config.model.attn_implementation == "sdpa"
        and not config.memory.seco
        and not config.parallel.context_parallel
        and config.parallel.tp_degree == 1
        and config.parallel.pp_degree == 1
        and (dpo is None or dpo.packing == "padded")
        and not getattr(model.config, "sliding_window", None)
        and not getattr(model.config, "attn_logit_softcapping", None)
    )
    _cache_attn_cfg = config.memory.cache_attention_outputs
    cache_attn_active = _cache_attn_compat and (
        (_cache_attn_cfg is True)
        or (_cache_attn_cfg == "auto" and use_boundary_offload and config.data.max_seq_length >= 16384)
    )
    boundary_offloader = None
    if use_boundary_offload or cache_attn_active:
        _all_layers = len(_find_transformer_layers(model))
        n_ckpt_layers = max(0, _all_layers - int(config.train.gradient_checkpointing_keep_layers or 0))
        if not n_ckpt_layers:
            if use_boundary_offload and not _all_layers:
                raise ConfigError(
                    "memory.activation_offload: no transformer layers found in the model to offload from."
                )
            cache_attn_active = False
        else:
            boundary_offloader = BoundaryOffloadManager(
                n_ckpt_layers,
                device,
                offload_options,
                offload_boundaries=use_boundary_offload,
                cache_attention=cache_attn_active,
                offload_attention=use_boundary_offload,
            )
            run["offloader"] = boundary_offloader

    # ── Activation Checkpointing (before FSDP, before compile) ────────────
    # Activation offload with selective checkpointing: what the policy keeps goes through the offload hooks too
    # (on torch versions that support it), unless only the layers' inputs are to move.
    offload_sac = offload_active and config.train.gradient_checkpointing == "selective"
    apply_activation_checkpointing(
        model,
        mode=config.train.gradient_checkpointing,
        respect_saved_tensors_hooks=(not config.memory.activation_offload_boundaries_only) if offload_sac else None,
        keep_layers=config.train.gradient_checkpointing_keep_layers,
        offload_manager=boundary_offloader,
    )

    # ── sdpa: fused attention kernels under autocast (see seco.use_chunk_attention) ──
    # Only route through seco._attention when actually needed (SeCO, packed varlen/tree,
    # head_dim > 128 GQA, fp32, explicit FA3/FA4 override, or full-GC attention output caching);
    # standard bf16 dense SDPA uses native HF SDPA directly so torch.compile traces a single clean graph per layer.
    if config.model.attn_implementation == "sdpa":
        heads, kv_heads, head_dim = accelerator.attention_heads(model.config)
        _need_chunk_attn = (
            config.memory.seco
            or flatten_packed
            or (dpo is not None and dpo.packing != "padded")
            or head_dim > 128
            or not config.train.bf16
            or config.model.flash_kernel != "builtin"
            or cache_attn_active
        )
        rerouted = use_chunk_attention(model) if _need_chunk_attn else False
        split = tp.size if tp is not None else 1  # this rank's heads under tensor parallelism
        kernel = accelerator.activate_flash_kernel(
            config.model.flash_kernel, "sdpa", heads // split, kv_heads // split, head_dim, device=device
        )
        logger.info(
            f"attention: {'fused (flash) path' if rerouted else 'native sdpa'} "
            f"({getattr(model.config, '_attn_implementation', None)}), flash kernel: {kernel}"
        )

    # ── dpo.packing varlen / tree: the policy and the reference checked and routed for packed rows (before
    # FSDP wraps the modules; fails fast on a model that cannot run them exactly) ──
    dpo_packing = None  # (the policy's PackingSupport, the reference's)
    if dpo is not None and dpo.packing != "padded":
        dpo_packing = _prepare_dpo_packing(config, model, ref_model, device, router_balancer, plugin_mgr)

    # ── Hybrid model freeze (DeltaNet/SSM layers frozen, only attention trains) ──
    if config.train.freeze_non_attention:
        _freeze_non_attention_layers(model)

    # ── Embedding / LM-head freeze (keeps large-vocab embed_head anchored during SFT / KD / DPO) ──
    if config.train.freeze_embeddings:
        _freeze_embeddings(model)

    # counted before FSDP shards them; under tensor / pipeline parallelism this rank's part
    n_params = sum(p.numel() for p in model.parameters())
    n_trained = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # ── Selective Differentiation (arxiv:2404.12406): eliminate activation memory for frozen layers ──
    if config.memory.selective_diff and config.train.freeze_non_attention:
        from palingenesis.memory import apply_selective_diff_v2

        apply_selective_diff_v2(model)

    # ── FSDP2 / HSDP / DDP ───────────────────────────────────────────────
    if is_fsdp and pipe is not None:
        logger.info("Applying FSDP2 (fully_shard) to each pipeline stage")
        # a stage keeps its layers gathered across its micro-batches (torchtitan's default under pipelining)
        pipe.build(device, lambda m: apply_fsdp(m, mesh, config.parallel, bf16=config.train.bf16, reshard_layers=False))
    elif is_fsdp:
        logger.info(
            f"Applying {'HSDP' if parallel_strategy == 'hsdp' else 'FSDP2'} "
            f"(fully_shard, reduce_dtype={config.parallel.reduce_dtype})"
        )
        # Expert parallel: the experts stay on their rank, sharded on the same mesh, outside FSDP's gathers
        expert_parallel = None
        if config.parallel.expert_parallel:
            expert_parallel = ExpertParallel.apply(
                model,
                fsdp_mesh(mesh),
                compute_dtype=compute_dtype if config.train.bf16 else None,
                padded=config.moe.experts_implementation == "padded",
            )
            if expert_parallel is not None and router_balancer is not None:
                router_balancer.expert_ranks = expert_parallel.world
        model = apply_fsdp(
            model,
            mesh,
            config.parallel,
            bf16=config.train.bf16,
            ignored_params=expert_parallel.parameters if expert_parallel is not None else None,
        )
        if ref_model is not None:
            ref_model = apply_fsdp(ref_model, mesh, config.parallel, bf16=config.train.bf16)
    elif is_ddp:
        logger.info(
            f"Applying DDP (gradient_as_bucket_view=True, reduce_dtype={config.parallel.reduce_dtype}, "
            f"world_size={world_size})"
        )
        model = apply_ddp(model, device, config.parallel)
        if ref_model is not None:
            ref_model = ref_model.to(device)
    else:
        if config.parallel.expert_parallel:
            logger.warning("parallel.expert_parallel: one process (or no FSDP), nothing to split; training without it")
        model = model.to(device)
        if ref_model is not None:
            ref_model = ref_model.to(device)

    # ── Context Parallel: each rank holds a slice of every sequence (palingenesis.context_parallel) ──
    cp = None
    if config.parallel.context_parallel and mesh is not None and "cp" in (mesh.mesh_dim_names or ()):
        cp = ContextParallel.from_mesh(
            mesh["cp"],
            rotate_method=config.parallel.cp_rotate_method,
            reduce_dtype=config.parallel.reduce_dtype,
        )
        cp.deactivate()  # nothing left active by an earlier run in this process
        cp_models = [("the model", model)]
        if distiller is not None:
            cp_models += [(f"teacher {name}", t.model) for name, t in distiller.online.items()]
        for label, m in cp_models:
            check_model_support(m, label, rotate_method=cp.rotate_method, cp_size=cp.size)
            route_attention(m, _find_transformer_layers(m))
        _cp_desc = {
            "allgather": "K/V all-gather, head-tail load balancing",
            "ring": "zigzag ring attention (O(T/N) K/V memory, overlapped P2P), head-tail load balancing",
            "ulysses": "Ulysses sequence<->head all-to-all (supports packing & native 1x DeltaNet)",
        }.get(cp.rotate_method, cp.rotate_method)
        logger.info(
            f"Context parallel: {cp.size} ranks per sequence ({_dp_world_size(mesh)} data-parallel group(s)), "
            f"method={cp.rotate_method} ({_cp_desc})"
        )
    elif config.parallel.context_parallel:
        logger.warning("parallel.context_parallel: one process, nothing to split; training without it")

    # ── torch.compile (per-layer for efficiency) ──────────────────────────
    if config.model.compile:
        logger.info(
            f"Compiling model layers (backend={config.model.compile_backend}, mode={config.model.compile_mode})"
        )
        _compile_layers(model, backend=config.model.compile_backend, mode=config.model.compile_mode)

    # ── Activation offload: saved activations in pinned host memory (palingenesis.activation_offload) ──
    if _unified_mem:
        _offloads = [
            name
            for name, on in (
                ("memory.activation_offload", config.memory.activation_offload is True),
                ("memory.seco_kv_offload", config.memory.seco and config.memory.seco_kv_offload),
                ("parallel.cpu_offload", config.parallel.cpu_offload),
            )
            if on
        ]
        if _offloads:
            logger.warning(
                f"{', '.join(_offloads)} on a unified-memory GPU (shared with host RAM) saves no memory: the "
                "offloaded copy draws from the same physical RAM pool and only adds copy traffic. Turn it off."
            )
    offloader = boundary_offloader
    if boundary_offloader is not None and use_boundary_offload:
        from palingenesis.activation_offload import describe

        msg = describe(offload_options, config.train.gradient_checkpointing, False, boundary_wrapper=True)
        if cache_attn_active:
            msg += "; caching FlashAttention outputs via HostArena across full-GC recompute"
        logger.info(msg)
    elif cache_attn_active:
        logger.info("attention output cache: caching FlashAttention (out, logsumexp) on GPU across full-GC recompute")
    elif offload_active:
        from palingenesis.activation_offload import ActivationOffloader, describe
        from palingenesis.kernels import sac_routes_saved_tensors_hooks

        offload_layers = _find_transformer_layers(model)
        if not offload_layers:
            raise ConfigError("memory.activation_offload: no transformer layers found in the model to offload from.")
        offloader = ActivationOffloader(offload_layers, device, offload_options, params=model.parameters())
        run["offloader"] = offloader  # train() closes it, also on errors
        sac_hooks = sac_routes_saved_tensors_hooks()
        logger.info(describe(offload_options, config.train.gradient_checkpointing, sac_hooks))
        if offload_sac and not sac_hooks and not config.memory.activation_offload_boundaries_only:
            logger.info(
                f"activation offload: torch {torch.__version__} keeps what selective checkpointing saves out of "
                "saved-tensor hooks: only the layers' inputs move (gradient_checkpointing: none or full moves more)"
            )
        if config.model.compile:
            logger.info(
                "activation offload with model.compile: the layer-boundary hooks run eagerly, a graph break before "
                "and after each compiled layer"
            )

    # ── Dataset ───────────────────────────────────────────────────────────
    logger.info("Loading dataset(s)")
    run["phase"] = "loading the data"
    _estimate = None  # sizes the LR schedule without a pass over the data (None: exact scan)
    bs = config.train.per_device_batch_size
    # off-policy distillation: teacher renderings, source tags for routing, cached targets (in the workers)
    kd_data = {}
    kd_transform = None
    if distiller is not None:
        kd_data = {"teacher_views": distiller.teacher_views(), "tag_sources": distiller.needs_source_tags}
        kd_transform = distiller.batch_transform()
    # The row probes need the rows' sources, on the CPU only (keys the batch does not carry to the GPU unless the
    # distillation wants them)
    row_probes = config.logging.train_probe_rows > 0 or config.logging.source_loss_every > 0
    probe_keys = ("input_ids", "source_ids") if row_probes else ()
    probe_only = () if not row_probes or kd_data.get("tag_sources") else ("source_ids",)
    if row_probes and config.data.sources:
        kd_data["tag_sources"] = True
    in_memory_data = run.get("data")
    _manual_mode = bool(run.get("step_control") is not None and run["step_control"].manual)
    if _manual_mode and in_memory_data is None:
        dataloader = None
        _make_dataloader = lambda: ()  # noqa: E731
        logger.info("  Manual step-0 researcher mode: skipping train dataloader")
    elif in_memory_data is not None:
        if config.preprocess.enabled:
            raise ConfigError("data= cannot be combined with preprocess.enabled (preprocess replaces the dataset).")
        if config.data.pretokenize:
            raise ConfigError(
                "data= cannot be combined with data.pretokenize; disable data.pretokenize for in-memory data."
            )
        if config.data.sources:
            raise ConfigError(
                "data= cannot be combined with data.sources; clear data.sources or pass a single dataset."
            )
        dataset = _materialize_in_memory_dataset(in_memory_data, "data")
        dataset_id = "<python>"
        streaming_shuffle_buffer = 0
        shuffle_rows = True
        logger.info(f"  In-memory dataset: {len(dataset):,} rows")
        if dpo is not None:

            def _make_dataloader():
                return build_preference_dataloader(
                    dataset,
                    tokenizer,
                    config.data,
                    dpo,
                    data_rank,
                    data_world,
                    config.train.per_device_batch_size,
                    streaming_shuffle_buffer=0,
                    shuffle_seed=config.train.seed,
                    shuffle=True,
                )

            def _estimate():
                from palingenesis.dpo import estimate_preferences

                return estimate_preferences(dataset_id, dataset, tokenizer, config.data, dpo, data_world, bs)

            if dpo.packing != "padded" and dpo.micro_tokens > 0:
                _estimate = None
        else:

            def _make_dataloader():
                return build_dataloader(
                    dataset,
                    tokenizer,
                    config.data,
                    data_rank,
                    data_world,
                    config.train.per_device_batch_size,
                    streaming_shuffle_buffer=0,
                    shuffle=True,
                    batch_transform=kd_transform,
                    **kd_data,
                )

            def _estimate():
                return estimate_run(config.data, tokenizer, data_world, bs, dataset=dataset, dataset_id=dataset_id)

        dataloader = _make_dataloader()
    elif config.data.pretokenize:
        # Materialize the fully-assembled (tokenized → masked → mixed → packed)
        # stream once, then load tensors directly. Cache is fingerprinted, so any
        # change to tokenizer/template/seqlen/sources/masking rebuilds it.
        cache_dir = config.data.pretokenize_path
        fingerprint = pretokenize_fingerprint(config, tokenizer)

        def _materialize(reason: str) -> None:
            logger.info(f"  Pre-tokenizing dataset → {cache_dir} (reason: {reason})…")
            if config.data.sources:

                def _factory():
                    # world_size=1 → materialize the COMPLETE stream; sharding
                    # happens at load time across ranks/workers.
                    return build_dataset(config.data, tokenizer, config.data, 0, 1, bs)
            else:
                src = _load_dataset_source(config.data.dataset, config.data.dataset_split, config.data.streaming)
                src = (
                    src.shuffle(seed=config.train.seed, buffer_size=10_000)
                    if config.data.streaming
                    else src.shuffle(seed=config.train.seed)
                )

                def _factory():
                    return build_dataset(src, tokenizer, config.data, 0, 1, bs)

            n = materialize_pretokenized(_factory, cache_dir, fingerprint, config, tokenizer)
            logger.info(f"  Pre-tokenized {n} sequence(s) → {cache_dir}")

        _ensure_pretokenized(cache_dir, fingerprint, _materialize)

        def _make_dataloader():
            return build_pretokenized_dataloader(
                cache_dir,
                tokenizer,
                config.data,
                data_rank,
                data_world,
                config.train.per_device_batch_size,
                batch_transform=kd_transform,
            )

        def _estimate():  # the cache's row count is its number of training sequences
            return estimate_pretokenized(cache_dir, data_world, bs)

        dataloader = _make_dataloader()
    elif config.data.sources:
        logger.info(f"  Multi-source mode: {len(config.data.sources)} datasets")
        for src in config.data.sources:
            logger.info(
                f"    {src.get('dataset', '?')} (weight={src.get('weight', 'its share of the rows')}, mode={src.get('mode', 'sft')})"
            )

        def _make_dataloader():
            return build_dataloader(
                config.data,
                tokenizer,
                config.data,
                data_rank,
                data_world,
                config.train.per_device_batch_size,
                batch_transform=kd_transform,
                **kd_data,
            )

        def _estimate():
            return estimate_run(config.data, tokenizer, data_world, bs)

        dataloader = _make_dataloader()
    else:
        # Preprocess integration: when enabled, train on the prepared output
        # (produced by `pgs prepare --config <same config>`) instead of the raw dataset.
        dataset_id = config.data.dataset
        preserve_order = False
        if config.preprocess.enabled:
            from palingenesis.prepare import find_prepared_dataset, find_prepared_eval

            prepared = find_prepared_dataset(config.preprocess.output_dir)
            if prepared is None:
                raise FileNotFoundError(
                    f"preprocess.enabled=true but no prepared dataset found in "
                    f"'{config.preprocess.output_dir}'. Run first:\n"
                    f"  pgs prepare --config <this config>"
                )
            dataset_id = str(prepared)
            # Curriculum ordering is meaningful — don't shuffle it away
            preserve_order = config.preprocess.strategy == "curriculum"
            if preserve_order and config.data.length_group_buffer > 0:
                config.data.length_group_buffer = 0
                logger.info("  Curriculum strategy: length-grouped batching disabled to preserve ordering")
            logger.info(f"  Using prepared dataset: {prepared} (strategy={config.preprocess.strategy})")
            _log_prepared_meta(config.preprocess.output_dir)

            # Auto-use the held-out eval set written by `pgs prepare` (if the
            # user didn't point eval_dataset elsewhere). Disjoint from the
            # training pool → a trustworthy same-distribution eval/gap.
            if not config.data.eval_dataset:
                eval_file = find_prepared_eval(config.preprocess.output_dir)
                if eval_file is not None:
                    config.data.eval_dataset = str(eval_file)
                    logger.info(f"  Using held-out eval set: {eval_file}")

        logger.info(f"  Single dataset: {dataset_id}")
        dataset = _load_dataset_source(dataset_id, config.data.dataset_split, config.data.streaming)
        # A new order every epoch, inside the dataset (data._shard_then_shuffle): a global
        # permutation for map-style data, a buffer after sharding for streams.
        streaming_shuffle_buffer = 10_000 if config.data.streaming and not preserve_order else 0
        shuffle_rows = not config.data.streaming and not preserve_order

        if dpo is not None:
            # Preference pairs: per_device_batch_size PAIRS per micro-batch.
            def _make_dataloader():
                return build_preference_dataloader(
                    dataset,
                    tokenizer,
                    config.data,
                    dpo,
                    data_rank,
                    data_world,
                    config.train.per_device_batch_size,
                    streaming_shuffle_buffer=streaming_shuffle_buffer,
                    shuffle_seed=config.train.seed,
                    shuffle=shuffle_rows,
                )

            def _estimate():
                from palingenesis.dpo import estimate_preferences

                return estimate_preferences(dataset_id, dataset, tokenizer, config.data, dpo, data_world, bs)

            if dpo.packing != "padded" and dpo.micro_tokens > 0:
                _estimate = None  # pairs per micro-batch follow their lengths: counted by a scan (or max_steps)
        else:

            def _make_dataloader():
                return build_dataloader(
                    dataset,
                    tokenizer,
                    config.data,
                    data_rank,
                    data_world,
                    config.train.per_device_batch_size,
                    streaming_shuffle_buffer=streaming_shuffle_buffer,
                    shuffle=shuffle_rows,
                    batch_transform=kd_transform,
                    **kd_data,
                )

            def _estimate():
                return estimate_run(config.data, tokenizer, data_world, bs, dataset=dataset, dataset_id=dataset_id)

        dataloader = _make_dataloader()

    # ── Optimizer + Scheduler ─────────────────────────────────────────────
    total_steps = (
        (config.train.max_steps if config.train.max_steps > 0 else 1000)
        if _manual_mode and in_memory_data is None
        else _resolve_total_steps(config, data_world, _make_dataloader, device, _estimate)
    )
    # "~" in the log lines: the number of steps is an estimate, the data decides when the run ends
    approx = "" if config.train.max_steps > 0 or config.train.exact_steps or _estimate is None else "~"
    run["phase"] = "starting"
    plugin_ctx.total_steps = total_steps
    # Parameter-group overrides (plugins: latent weights, scales; distillation projections), applied
    # before the scheduler records each group's learning rate.
    group_overrides = plugin_mgr.param_groups(model) if plugin_mgr else []
    if distiller is not None and distiller.projections is not None and config.distill.feature_lr > 0:
        group_overrides.append({"names": r"(^|\.)distill_aux\.", "lr": config.distill.feature_lr})

    def _override_groups(optimizer):
        if group_overrides:
            moved = apply_param_groups(optimizer, model, group_overrides)
            logger.info(f"Parameter-group overrides: {moved} parameter(s) in {len(group_overrides)} group(s)")

    if config.plugins.schedule_free:
        warmup_steps = int(total_steps * config.train.warmup_ratio)
        optimizer = build_schedule_free_optimizer(
            model, config.train.learning_rate, config.train.weight_decay, warmup_steps
        )
        _override_groups(optimizer)
        optimizer.train()  # Schedule-Free steps only in train mode (see _averaged_weights)
        scheduler = None  # Schedule-Free doesn't need a scheduler
    else:
        optimizer = build_optimizer(
            model,
            config.train.learning_rate,
            config.train.weight_decay,
            config.train.llrd_decay,
            use_muon=(config.train.optimizer == "muon"),
            optimizer_name=config.train.optimizer,
            muon=config.train.muon_options(),
            seed=config.train.seed,
            bf16_rounding=config.train.bf16_rounding,
            fused=config.train.fused_optimizer,
        )
        _override_groups(optimizer)
        _min_lr = (
            config.train.min_learning_rate
            if config.train.min_learning_rate is not None
            else 0.1 * config.train.learning_rate
        )
        scheduler = build_scheduler(
            optimizer,
            config.train.lr_scheduler,
            total_steps,
            config.train.warmup_ratio,
            _min_lr / config.train.learning_rate,
        )

    # ── AdamC: Corrected Weight Decay (prevents end-of-training gradient explosion) ──
    _adamc = (
        AdamCCorrection(optimizer, config.train.learning_rate) if config.train.adamc and scheduler is not None else None
    )

    # ── Hyperball: norm-constrained attention/MLP matrices (arxiv:2606.16899) ──
    _hyperball = None
    if config.train.hyperball:
        from palingenesis.optim import Hyperball, is_hyperball_param

        constrained = [p for n, p in model.named_parameters() if p.requires_grad and is_hyperball_param(n, p)]
        if constrained:
            _hyperball = Hyperball(optimizer, constrained, angular_lr=config.train.hyperball_lr)
            logger.info(
                f"Hyperball: {len(constrained)} matrices constrained, angular step "
                + (
                    f"{config.train.hyperball_lr:.2e}"
                    if config.train.hyperball_lr
                    else "calibrated per matrix to the base optimizer's first update"
                )
            )

    # ── MONA: curvature-aware acceleration for Muon/Lion (arxiv:2605.26842) ──
    _mona = None
    if config.train.mona:
        from palingenesis.optim import MONAAcceleration

        _mona = MONAAcceleration(model, beta_a=config.train.mona_beta_a, lite=config.train.mona_lite)
        logger.info(f"MONA acceleration enabled (beta_a={config.train.mona_beta_a}, lite={config.train.mona_lite})")

    # ── Gradient Release (FORGE, arxiv:2606.22932): optimizer step fused into backward ──
    _grad_release = None
    if config.memory.gradient_release:
        if config.train.gradient_accumulation_steps > 1:
            logger.warning(
                "gradient_release requires gradient_accumulation_steps=1, disabling. "
                "Hint: increase per_device_batch_size instead (freed memory allows it)."
            )
        elif config.train.ga_ramp_start > 0:
            logger.warning("gradient_release incompatible with ga_ramp (dynamic accumulation), disabling.")
        elif config.train.optimizer == "muon":
            logger.warning("gradient_release incompatible with Muon optimizer (needs full gradient), disabling.")
        else:
            from palingenesis.memory import GradientRelease

            _grad_release = GradientRelease(model, optimizer, adagc=None)
            _grad_release.enable()
            logger.info("Gradient release enabled: optimizer steps fused into backward pass")

    # Fold gradient clipping into the multi-tensor Triton step on one process
    # (enabled by train.fused_optimizer or automatically for adamw_bf16 on CUDA).
    fold_clipping = _folds_clipping(config, optimizer, world_size, stepped_by_wrapper=_hyperball is not None)
    if fold_clipping and config.train.max_grad_norm > 0 and not config.train.adagc:
        logger.info("Gradient clipping folded into the multi-tensor optimizer step")

    # ── Loss computation setup ──────────────────────────────────────────────
    use_chunked_loss = config.memory.chunked_loss
    use_cce = False  # Cut Cross-Entropy (Apple, ICLR 2025)
    # the cross-entropy through torch.compile's fused kernels (loss.precise_cross_entropy: no float32 copy of the
    # logits, the same float32 arithmetic) on CUDA, whether or not the model is compiled (a small function of its own;
    # it falls back to the eager computation if compiling fails); not over tensor-parallel logits (DTensors)
    _compiled_loss = torch.cuda.is_available() and config.parallel.tp_degree <= 1
    lm_head = None

    _has_unlikelihood = config.data.repeat_unlikelihood > 0 or config.data.stop_unlikelihood > 0
    _unlikely_keys = ("repeat_targets", "stop_targets") if _has_unlikelihood else ()

    # Determine which loss backend to use:
    # Priority: CCE (if available & no token-weighting plugins) > chunked CE > standard CE
    _needs_logits = (
        config.plugins.dft
        or config.plugins.cadft
        or config.plugins.deft
        or config.plugins.info_sft
        or config.plugins.bv_sft
        or config.plugins.pre_rl
        or config.train.stable_softmax  # its cross-entropy needs the logits (CCE never forms them)
    )

    # Token-gated objectives (DEFT, DFT, InfoSFT, CADFT) run chunked under
    # memory.chunked_loss (plugins.chunked_gated_loss); resolved below, once the
    # lm_head is found. pre_rl compares full logits with a reference: no chunking.
    _gated = next((o for o in GATED_OBJECTIVES if getattr(config.plugins, o)), None)
    _chunked_objective = None
    if config.plugins.pre_rl and use_chunked_loss:
        logger.info("plugins.pre_rl needs the full logits: memory.chunked_loss is not used")
        use_chunked_loss = False

    try:
        _loss_vocab_size = model.config.vocab_size
    except AttributeError:
        _loss_vocab_size = 128256

    seco = config.memory.seco
    if pipe is not None:
        # the last stage computes the loss (palingenesis.pipeline_parallel); same backend priority as below
        head = _get_lm_head(model)
        if (
            use_chunked_loss
            and cce_available()
            and not _needs_logits
            and type(head) is torch.nn.Linear
            and not isinstance(head, PostProcessedHead)
            and _cce_supported(config.memory.float32_matmul_precision)
        ):
            pipe.loss_kind = "cce"
        else:
            pipe.loss_kind = "chunked" if use_chunked_loss else "plain"
        pipe.stable = config.train.stable_softmax
        pipe.num_chunks = lambda n: _dynamic_num_chunks(n, _loss_vocab_size)
        use_chunked_loss = False
        logger.info(f"Pipeline loss on the last stage: {pipe.loss_kind} cross-entropy")
    elif seco:
        if world_size > 1:
            raise ConfigError(
                "memory.seco is verified on a single process only; multi-GPU (FSDP) SeCO is not "
                "supported yet. Use parallel.context_parallel for multi-GPU long sequences."
            )
        if config.data.packing and router_balancer is not None:
            raise ConfigError(
                "memory.seco with data.packing does not support MoE router balancing (the packed documents are "
                "backpropagated one after the other, and the balancing losses need every token's routing first). "
                "Set data.packing: false, or moe.balance: false."
            )
        lm_head = _get_lm_head(model)
        if lm_head is None:
            raise RuntimeError("SeCO needs the model's lm_head (model.lm_head) for the chunked loss.")
        use_chunked_loss = False  # SeCO runs chunked CE per sequence chunk itself
        from palingenesis.seco import verify_chunked_forward

        with _phase(run, "checking the chunked forward"):
            diff = verify_chunked_forward(model)
        logger.info(f"SeCO: chunked forward matches the full forward (relative difference {diff:.1e})")
        logger.info(
            f"SeCO: chunk_size={config.memory.seco_chunk_size} "
            + (f"SpaCO budget={config.memory.spaco_budget} chunks" if config.memory.spaco_budget else "(exact)")
        )
    elif distiller is not None:
        lm_head = _get_lm_head(model)
        if lm_head is None:
            raise RuntimeError("Off-policy distillation needs the model's output head (model.lm_head).")
        use_chunked_loss = False  # the distillation loss runs its own slices over the trained rows
        d = config.distill
        logger.info(
            f"Off-policy distillation: {d.divergence} (T={d.temperature}) x {d.kd_weight} + CE x {d.ce_weight}; "
            f"teachers: {', '.join(list(distiller.online) + list(distiller.caches))}"
            + (f"; features: {', '.join(f.name for f in distiller.features)}" if distiller.features else "")
        )
    elif dpo is not None:
        lm_head = _get_lm_head(model)
        if lm_head is None:
            raise RuntimeError("DPO needs the model's lm_head (model.lm_head) for chunked log-probs.")
        use_chunked_loss = False  # the DPO branch runs its own chunked passes
        logger.info(
            f"DPO: loss_type={dpo.loss_type} beta={dpo.beta} sft_weight={dpo.sft_weight} sft_scope={dpo.sft_scope} "
            f"ld_alpha={dpo.ld_alpha} label_smoothing={dpo.label_smoothing} "
            + (
                f"(packing={dpo.packing}, micro-batches of up to {dpo.micro_tokens} packed tokens)"
                if dpo_packing is not None and dpo.micro_tokens > 0
                else f"(per_device_batch_size={config.train.per_device_batch_size} pairs, packing={dpo.packing})"
            )
        )
    elif use_chunked_loss:
        lm_head = _get_lm_head(model)
        _chunked_objective = _gated if lm_head is not None else None
        if lm_head is None:
            logger.warning("Could not find lm_head, falling back to standard loss")
            use_chunked_loss = False
        elif (
            cce_available()
            and not config.model.compile
            and not _needs_logits
            and not _has_unlikelihood
            and type(lm_head) is torch.nn.Linear
            and not isinstance(lm_head, PostProcessedHead)
            and _cce_supported(config.memory.float32_matmul_precision)
        ):
            # CCE: zero-memory CE, replaces chunked when no plugin needs full logits. Not with model.compile: the
            # compiled chunked loss is faster (Qwen3.5-2B on an A100: 10.1k against 9.1k tokens/s, 0.7 GiB more)
            use_cce = True
            use_chunked_loss = False
            logger.info("Using Cut Cross-Entropy (Apple): zero logit materialization")
        else:
            # Chunk count is computed PER BATCH from actual tokens (see
            # _dynamic_num_chunks). A static count sized for max_seq_length
            # ran 64 sequential tiny lm_head fwd+bwd passes even on short
            # length-grouped batches — pure loop overhead.
            worst_case = _dynamic_num_chunks(
                config.train.per_device_batch_size * config.data.max_seq_length, _loss_vocab_size
            )
            kind = {
                "deft": "DEFT",
                "dft": "DFT",
                "info_sft": "InfoSFT",
                "cadft": "CADFT",
                "bv_sft": "BV-SFT",
            }.get(_chunked_objective, "CE")
            logger.info(
                f"Chunked {kind} loss: dynamic chunking (per-batch, ≤{LOSS_CHUNK_TARGET_GB:.2f}GB "
                f"logits per chunk; worst case {worst_case} chunks at seq {config.data.max_seq_length})"
            )

    # Chunked losses project hidden states themselves: check that the head they
    # use (lm_head + the model's logit transform, if any) reproduces the logits of
    # the model's own forward before training on it.
    if lm_head is not None:
        with _phase(run, "checking the output head"):
            diff = verify_output_head(model, lm_head)
        logger.info(f"Output head verified against the model's forward (relative difference {diff:.1e})")
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ── Tracker ───────────────────────────────────────────────────────────
    tracker = Tracker(config, is_main=is_main())
    # eval_tasks: `pgs eval` tasks on the model in training, by generation (palingenesis.eval.training)
    _task_eval = None
    _async_eval = None  # eval_tasks.placement async: an evaluator of its own (palingenesis.eval.async_eval)
    if config.eval_tasks.is_async:
        from palingenesis.eval.async_eval import RunInfo, make_async_eval

        _async_eval = make_async_eval(
            config.eval_tasks,
            RunInfo(
                trainer="train",
                model=config.model.name_or_path,
                output_dir=config.train.output_dir,
                every=config.eval_tasks.every or config.data.eval_every,
                total_steps=total_steps,
                seed=config.train.seed,
                max_model_len=config.data.max_seq_length,
                checkpoints={"prefix": "step-", "complete": TRAINING_META_FILE},
                weights_bytes=2 * sum(p.numel() for p in model.parameters()),
            ),
            main=is_main(),
            world=world_size,
            device=device if torch.cuda.is_available() else "cpu",
        )
        run["async_eval"] = _async_eval  # train() closes it, also on errors
    elif config.eval_tasks.enabled and is_main():
        if world_size > 1:
            logger.warning(
                "eval_tasks: skipped. pgs train runs evaluation tasks on a single process only (they generate with "
                "the model in training); run `pgs eval` on the saved checkpoints instead."
            )
        else:
            from palingenesis.eval.training import TrainingEval

            _task_eval = TrainingEval(
                config.eval_tasks,
                config.model.name_or_path,
                tokenizer,
                config.train.output_dir,
                every=config.data.eval_every,
                engine_options={"max_model_len": config.data.max_seq_length},
                seed=config.train.seed,
            )
    run["tracker"] = tracker  # train() closes it, also on errors

    # ── Health Monitor ────────────────────────────────────────────────────
    health = HealthMonitor(
        model,
        tier2_every=config.logging.health_tier2_every,
        tier3_every=config.logging.health_tier3_every,
        rl_readiness=config.logging.rl_readiness,
        rl_entropy_floor=config.logging.rl_entropy_floor,
    )

    # ── Best Model Tracker (saves best eval-loss checkpoint) ──────────────
    # Driven by either the single eval_dataset OR the multi-source composite score.
    def _export_to(path: Path | None):
        """The export function of a model saved at `path`: without distillation projections, then the
        plugins' export hooks (which see `path` as ctx.export_dir, or "" for in-memory pushes)."""

        def export(state: dict) -> dict:
            state = {k: v for k, v in state.items() if not _is_aux(k)}
            if tp is not None:  # the rank-by-rank parameters (linear-attention q/k/v, experts) back in order
                state = tp.canonical_state_dict(state)
            if not plugin_mgr:
                return state
            plugin_ctx.export_dir = str(path) if path is not None else ""
            try:
                return plugin_mgr.export_state_dict(state, model)
            finally:
                plugin_ctx.export_dir = ""

        if path is not None and plugin_mgr:
            export.after_save = plugin_mgr.on_export_saved  # files next to the written model (a quantised copy)
        return export

    @contextlib.contextmanager
    def _averaged_weights():
        """Schedule-Free trains one sequence of weights and evaluates another, their average: its optimizer's eval()
        puts the averaged weights in the model and train() puts the training ones back. Everything that evaluates or
        writes the model (evaluation, checkpoints, the final model, an asynchronous evaluator's weights) runs inside
        this; without Schedule-Free it does nothing."""
        if not config.plugins.schedule_free:
            yield
            return
        optimizer.eval()
        try:
            yield
        finally:
            optimizer.train()

    def _served_weights():
        """The weights an asynchronous evaluator gets (eval_tasks transport push): gathered as save_final does,
        through the export (tensor-parallel layout, plugins); see palingenesis.eval.async_eval.full_weights."""
        from palingenesis.eval.async_eval import full_weights

        export = _export_to(None)
        try:
            with _averaged_weights():
                return full_weights(model, fsdp=is_fsdp and dist.is_initialized(), main=is_main(), export=export)
        finally:
            if plugin_mgr:
                # In-memory push never calls on_export_saved; let plugins release any sidecar export buffers.
                plugin_mgr.on_export_discarded()

    _best_tracker = (
        BestModelTracker(
            config.train.output_dir,
            export=_export_to(Path(config.train.output_dir) / "best" / "model"),
            resume=_will_resume(config),
        )
        if (config.data.eval_dataset or config.data.eval_sources)
        else None
    )

    # ── Multi-source eval (per-capability losses + weighted composite) ─────
    # When eval_sources is set it REPLACES the single eval_dataset for eval +
    # best-model tracking (arxiv:2603.21606): each source is scored independently
    # (e.g. eval/lm/loss, eval/mcqa/loss) and a weighted composite drives
    # BestModelTracker — immune to the token-count domination that a single mixed
    # eval_dataset suffers. Every rank evaluates the same fixed set identically.
    _multi_evaluator = None
    if config.data.eval_sources:
        from palingenesis.multi_eval import MultiEvaluator

        _multi_evaluator = MultiEvaluator(config.data.eval_sources, tokenizer, config.data.max_seq_length, device)

    # ── Validation Set (optional) ─────────────────────────────────────────
    # Skipped when eval_sources is configured (the multi-evaluator takes over).
    eval_batches: list | None = None
    _pref_evaluator = None
    in_memory_eval = run.get("eval_data")
    if dpo is not None and (in_memory_eval is not None or config.data.eval_dataset):
        if in_memory_eval is not None:
            raw_eval_pairs = _materialize_in_memory_dataset(in_memory_eval, "eval_data")
            logger.info(f"Loading in-memory preference eval set: {len(raw_eval_pairs):,} rows")
        else:
            logger.info(f"Loading preference eval set: {config.data.eval_dataset} (split={config.data.eval_split})")
            raw_eval_pairs = _load_dataset_source(config.data.eval_dataset, config.data.eval_split, streaming=True)
        eval_pairs_ds = PreferenceDataset(
            raw_eval_pairs,
            tokenizer,
            config.data.max_seq_length,
            prompt_field=dpo.prompt_field,
            chosen_field=dpo.chosen_field,
            rejected_field=dpo.rejected_field,
            last_turn_only=config.data.last_turn_only,
            train_on_reasoning=config.data.train_on_reasoning,
            truncate_rejected=dpo.truncate_rejected,
            tools_field=config.data.tools_field,
            chat_template_kwargs=config.data.chat_template_kwargs,
            prod_c0=dpo.prod_c0 if dpo.loss_type == "prod" else 0.0,
            prod_alpha=dpo.prod_alpha,
        )
        eval_pairs = []
        for pair in eval_pairs_ds:
            eval_pairs.append(pair)
            if len(eval_pairs) >= config.data.eval_samples:
                break
        if eval_pairs:
            # Length-sorted batches of 4 pairs; eval metrics are per-pair means (order-free).
            eval_pairs.sort(key=lambda x: max(x["chosen"]["input_ids"].numel(), x["rejected"]["input_ids"].numel()))
            pad_id = tokenizer.pad_token_id or 0
            _pref_evaluator = PreferenceEvaluator(
                [
                    collate_preferences(eval_pairs[i : i + 4], pad_id, pad_to_multiple=64)
                    for i in range(0, len(eval_pairs), 4)
                ],
                loss_type=dpo.loss_type,
                beta=dpo.beta,
                label_smoothing=dpo.label_smoothing,
                ld_alpha=dpo.ld_alpha if dpo.ld_alpha < 1.0 else None,
                num_chunks_for=lambda n: _dynamic_num_chunks(n, _loss_vocab_size),
                length_norm=dpo.length_norm,
                length_penalty=dpo.length_penalty,
            )
            logger.info(f"  Preference eval set: {len(eval_pairs)} pairs ({eval_pairs_ds.stats})")
        else:
            logger.warning("  Preference eval set empty, disabling validation")
    elif (in_memory_eval is not None or config.data.eval_dataset) and not config.data.eval_sources:
        if in_memory_eval is not None:
            eval_ds = _materialize_in_memory_dataset(in_memory_eval, "eval_data")
            logger.info(f"Loading in-memory eval dataset: {len(eval_ds):,} rows")
        else:
            logger.info(f"Loading eval dataset: {config.data.eval_dataset} (split={config.data.eval_split})")
            eval_ds = _load_dataset_source(config.data.eval_dataset, config.data.eval_split, streaming=True)
        from palingenesis.data import _collate_fn

        eval_chat = eval_reader(config, tokenizer, eval_ds)
        # Pre-collect fixed eval samples (no streaming randomness)
        eval_batches = []
        count = 0
        for sample in eval_chat:
            eval_batches.append(sample)
            count += 1
            if count >= config.data.eval_samples:
                break
        if eval_batches:
            # Collate into small batches (batch 4 keeps the full-logits eval
            # forward ~5GB instead of ~20GB at batch 16), length-sorted so
            # each batch pads only to its own max (eval loss is a token-
            # weighted sum — order-free). pad_to_multiple matches training so
            # eval reuses the same torch.compile shape buckets.
            eval_batches.sort(key=lambda s: s["input_ids"].size(0))
            pad_id = tokenizer.pad_token_id or 0
            eval_collated = []
            for i in range(0, len(eval_batches), 4):
                batch = eval_batches[i : i + 4]
                eval_collated.append(_collate_fn(batch, pad_id, pad_to_multiple=64))
            eval_batches = eval_collated
            logger.info(f"  Eval set: {count} samples, {len(eval_batches)} batches")
        else:
            eval_batches = None
            logger.warning("  Eval set empty, disabling validation")

    # ── Plugins ───────────────────────────────────────────────────────────
    if config.plugins.sym_noise:
        # Instance stays alive via the forward hook it registers on the model
        SymNoiseHook(model, alpha=config.plugins.sym_noise_alpha)

    # Pre-RL: the KL reference is the model as training starts (taken before a resume loads a checkpoint)
    _pre_rl_reference = ReferenceWeights(model) if config.plugins.pre_rl else None

    # Base Model Merge: snapshot the pretrained weights BEFORE a resume overwrites the model
    _base_merge = (
        BaseModelMerge(model, merge_ratio=config.train.base_merge_ratio, method=config.train.base_merge_method)
        if config.train.base_merge
        else None
    )

    # ── Resume from Checkpoint ────────────────────────────────────────────
    start_step = 0
    start_epoch = 0
    start_micro = 0

    resume_path = _resolve_resume(config)

    if resume_path:
        with _phase(run, f"loading the checkpoint {resume_path}"):
            meta = load_checkpoint(
                model,
                optimizer,
                scheduler,
                resume_path,
                is_fsdp,
                device,
                layout=tp.layout() if tp is not None else None,
            )
        start_step = meta.get("step", 0)
        run["step"] = start_step
        if start_step > 0:
            run["checkpoint"] = resume_path
        start_epoch = meta.get("epoch", 0)
        # The checkpoint records the index of the LAST micro-batch it trained on: the
        # run continues with the next one, at the start of an accumulation window.
        start_micro = meta["micro_step"] + 1 if start_step > 0 and "micro_step" in meta else 0
        start_micro = _rescale_resume_position(start_micro, meta.get("data_ranks"), data_world)
        _warn_stream_change(config, meta)
        if config.plugins.schedule_free:
            optimizer.train()  # the checkpoint was written with the averaged weights in place (eval mode)
        logger.info(f"Resumed: step={start_step}, epoch={start_epoch}")
        if plugin_mgr:
            _load_plugin_state(plugin_mgr, resume_path)

    # ── Performance: GC Control ───────────────────────────────────────────
    gc_ctrl = GCControl(gc_every=100)
    run["gc_ctrl"] = gc_ctrl
    gc_ctrl.disable_auto_gc()

    # ── Spike Detection ───────────────────────────────────────────────────
    _profiler = StepProfiler.from_env() if is_main() and torch.cuda.is_available() else None
    _spike_detector = (
        SpikeDetector(
            z_threshold=config.train.spike_z_threshold,
            warmup=50,
        )
        if config.train.spike_detection
        else None
    )

    # ── AdaGC: Per-Tensor Adaptive Gradient Clipping (ICML 2026) ──────────
    _adagc = (
        AdaGC(
            model,
            lambda_rel=config.train.adagc_lambda,
            beta=config.train.adagc_beta,
            warmup_steps=int(total_steps * config.train.warmup_ratio),
            global_max_norm=config.train.max_grad_norm,
        )
        if config.train.adagc
        else None
    )

    # Connect AdaGC to gradient release (if both active)
    if _grad_release is not None and _adagc is not None:
        _grad_release.adagc = _adagc
        logger.info("AdaGC connected to gradient release (per-tensor clipping in backward)")

    # ── EMA: Exponential Moving Average of Weights ────────────────────────
    # Updated every ema_every steps: the per-update decay keeps ema_decay's per-step window.
    _ema = ModelEMA(model, decay=config.train.ema_decay**config.train.ema_every) if config.train.ema else None

    if resume_path:
        _load_trainer_extras(resume_path, _ema, _hyperball, _mona, is_fsdp=is_fsdp)

    # ── Evaluation (fixed eval sets; every rank runs it: FSDP needs all ranks) ──
    has_eval = _pref_evaluator is not None or bool(eval_batches) or _multi_evaluator is not None

    eval_units: list = []  # of the last evaluation: (weight of the source, its batches' or pairs' losses)
    evaluations = runstats.Evaluations()

    def _evaluate(step: int) -> dict:
        """eval/* metrics on the configured eval set(s); {} if there is none (with Schedule-Free: of its averaged
        weights). With the standard error of the loss, and its change since the evaluation before on the same rows."""
        with _averaged_weights():
            found = _evaluate_now()
        if found:
            found.update({f"eval/loss_{k}": v for k, v in evaluations.add(step, list(eval_units)).items()})
        return found

    def _evaluate_now() -> dict:
        eval_units.clear()
        if _pref_evaluator is not None:
            found = _pref_evaluator.evaluate(
                model,
                model if _dpo_ref_lora is not None else ref_model,
                _get_hidden_states,
                _get_lm_head,
                device,
                compute_dtype,
                config.train.bf16,
                ref_ctx=_dpo_ref_mode if _dpo_ref_lora is not None else None,
            )
            eval_units.append((1.0, [(loss, 1) for loss in _pref_evaluator.pair_losses]))
            return found
        if eval_batches and pipe is not None:
            pipe.train(False)
            try:
                with torch.amp.autocast(
                    "cuda", dtype=compute_dtype, enabled=config.train.bf16 and device.type == "cuda"
                ):
                    total, count = pipe.evaluate(eval_batches, config.train.per_device_batch_size, device)
            finally:
                pipe.train(True)
            loss = total / max(count, 1)
            return {"eval/loss": loss, "eval/ppl": math.exp(min(loss, 20.0))}
        if eval_batches:
            units: list[tuple[float, int]] = []
            loss = _compute_eval_loss(
                model, eval_batches, device, compute_dtype, config.train.bf16, cp=cp, tp=tp, per_batch=units
            )
            eval_units.append((1.0, units))
            return {"eval/loss": loss, "eval/ppl": math.exp(min(loss, 20.0))}
        if _multi_evaluator is not None:
            me = _multi_evaluator.evaluate(model, dtype=compute_dtype)
            # Every source empty (e.g. missing files): the score would be a
            # meaningless 0.0, never logged nor saved as the best checkpoint.
            if not me.per_source:
                return {}
            eval_units.extend(me.units)
            # Composite (weighted) score → the headline eval loss; per-source
            # losses as e.g. eval/lm/loss, eval/mcqa/loss.
            out = {"eval/loss": me.score, "eval/ppl": math.exp(min(me.score, 20.0))}
            for _name, _loss in me.per_source.items():
                out[f"eval/{_name}/loss"] = _loss
                out[f"eval/{_name}/ppl"] = math.exp(min(_loss, 20.0))
            if me.regressions:
                out["eval/regressions"] = len(me.regressions)
            return out
        return {}

    # Initialise plugins (e.g. QAT calibration, step-0 strength, caches) before step-0 baseline eval so the
    # baseline measures the exact initial training state and compiled graphs do not recompile on step 1.
    plugin_ctx.step = start_step
    health.start()
    if plugin_mgr:
        plugin_mgr.on_train_start(model)

    # Measurements with a cost (palingenesis.probes): None, and the module not imported, unless one is on
    update_ratio = train_probe = row_scorer = None
    if (
        config.logging.update_ratio_every > 0
        or config.logging.train_probe_rows > 0
        or config.logging.source_loss_every > 0
    ):
        from palingenesis import probes

        if config.logging.update_ratio_every > 0:
            text = getattr(model.config, "text_config", None) or model.config
            layers = getattr(text, "num_hidden_layers", 0)
            update_ratio = probes.UpdateRatio(config.logging.update_ratio_every, layers=layers)
        if row_probes:

            def _row_loss(batches: list) -> list:
                units: list[tuple[float, int]] = []
                with probes.kept_modes(model):
                    _compute_eval_loss(model, batches, device, compute_dtype, config.train.bf16, per_batch=units)
                return units

            row_scorer = probes.RowScorer(
                _row_loss,
                tokenizer.pad_token_id or 0,
                probes.metric_names(config.data.sources),
                tokens=config.train.per_device_batch_size * config.data.max_seq_length,
            )
        if config.logging.train_probe_rows > 0:
            probe_path = Path(config.train.output_dir) / "train_probe.pt" if config.train.output_dir else None
            train_probe = probes.TrainProbe(
                config.logging.train_probe_rows,
                row_scorer,
                probe_path,
                resumed=start_step > 0,
            )
    source_every = config.logging.source_loss_every
    source_rows: list = []  # the documents of a step whose loss is split by source
    measured: dict[str, float] = {}  # what the probes found at this step

    def _probe_rows(step: int) -> None:
        """The probes that run the model, once the step's gradients are released: into `measured`."""
        if source_every and step % source_every == 0:
            with _phase(run, f"scoring step {step}'s rows by source", "progress", "evaluation"):
                measured.update(row_scorer.by_source(row_scorer.score(row_scorer.gather(source_rows)), "source"))
            source_rows.clear()
        if train_probe is not None and (step % config.data.eval_every == 0 or step == total_steps):
            with (
                _phase(run, f"scoring the probe's training rows at step {step}", "progress", "evaluation"),
                _averaged_weights(),
            ):
                measured.update(train_probe.evaluate(step))

    # The model before any update: the baseline every later eval compares against.
    last_eval: tuple[int, float] | None = None  # (step, eval loss)
    compiles = ", which compiles the layers" if config.model.compile else ""
    if has_eval and start_step == 0:
        with _phase(run, f"evaluating before training{compiles}"):
            baseline = _evaluate(0)
        if baseline:
            last_eval = (0, baseline["eval/loss"])
            tracker.log(baseline, step=0)
            logger.info(
                f"step=0 eval={baseline['eval/loss']:.4f}{_per_source_eval(baseline)} (before training)"
                f"{_eval_error(baseline)}"
            )

    # ── Training Loop ─────────────────────────────────────────────────────
    _effective_batch = config.train.per_device_batch_size * data_world * config.train.gradient_accumulation_steps
    _warmup_steps = int(total_steps * config.train.warmup_ratio)
    _steps_note = "" if config.train.max_steps > 0 else f" (~{config.train.epochs} epoch(s))"
    logger.info(
        f"Training started │ total_steps={total_steps}{_steps_note} │ "
        f"warmup={_warmup_steps} ({config.train.warmup_ratio:.0%}) │ "
        f"effective_batch={_effective_batch} "
        f"({config.train.per_device_batch_size}/gpu × {data_world} data-parallel × {config.train.gradient_accumulation_steps} ga)"
    )
    if start_step > 0:
        logger.info(f"Resuming from step {start_step} — {max(total_steps - start_step, 0)} steps remaining")
    every = [f"evaluation {config.data.eval_every} steps" if has_eval else "no evaluation"]
    if config.train.save_steps > 0:
        kept = f"the last {config.train.keep_checkpoints}" if config.train.keep_checkpoints > 0 else "all"
        every.append(f"checkpoint {config.train.save_steps} steps ({kept} kept)")
    else:
        every.append("no checkpoints")
    part = ", this rank's part" if tp is not None or pipe is not None else ""
    runlog.summary(
        logger,
        "run",
        [
            (
                "model",
                f"{config.model.name_or_path}, {_count(n_params)} parameters, {_count(n_trained)} trained "
                f"({n_trained / max(n_params, 1):.1%}){part}, {config.model.torch_dtype}",
            ),
            (
                "training",
                f"{_objective(config)}, {config.train.optimizer}, learning rate {config.train.learning_rate:.2e}, "
                + (f"{world_size} processes ({parallel_strategy})" if world_size > 1 else "one process"),
            ),
            ("schedule", _schedule_fact(config)),
            ("data", _data_fact(config, run.get("data"), manual=_manual_mode)),
            *([("held out", _eval_fact(eval_batches, _pref_evaluator, _multi_evaluator))] if has_eval else []),
            ("every", ", ".join(every)),
            *([("metrics", f"{tracker.file} (every metric of every logged step)")] if tracker.file else []),
            ("start", f"step {start_step:,}, from {resume_path}" if start_step > 0 else "fresh"),
        ],
    )
    if pipe is not None:
        pipe.train(True)
    input_replicas = (tp.size if tp is not None else 1) * (pipe.size if pipe is not None else 1)
    # gradients are summed over every rank FSDP shards over (data- and context-parallel)
    plugin_loss_scale = 1.0 / (
        plugin_ctx.dp_world_size * (cp.size if cp is not None else 1) * (tp.size if tp is not None else 1)
    )
    model.train()

    global_step = start_step
    accum_loss = 0.0
    accum_tokens = 0
    accum_trained = 0
    accum_steps = 0
    accum_ce = 0.0  # unweighted CE sum (chunked-DEFT side metric; free)
    accum_gate = 0.0  # weighted token-gate sum (DEFT, DFT, InfoSFT, CADFT)
    accum_ce_tokens = 0
    # unlikelihood terms (repeat, stop): summed p(target) at their targets, and their count
    accum_unlikely = [[0.0, 0], [0.0, 0]]
    tokens_total = 0  # cumulative input tokens, padding excluded (this process)
    trained_tokens_total = 0  # cumulative tokens with a loss (this process)
    # Whether train/loss IS a cross-entropy (ppl and eval/gap only make sense
    # against a CE; DEFT/DFT/CADFT/InfoSFT values are differently scaled)
    _objective_is_ce = not (
        config.plugins.deft
        or config.plugins.dft
        or config.plugins.cadft
        or config.plugins.info_sft
        or config.plugins.bv_sft
        or config.plugins.pre_rl
        or dpo is not None
        or distiller is not None  # train/loss is the distillation objective (train/gold_ce is the CE)
    )
    accum_dpo: dict[str, float] = {}  # DPO metrics weighted-summed over the accumulation window
    accum_dpo_pairs = 0
    accum_dpo_chosen = 0
    grad_accum = config.train.gradient_accumulation_steps
    # GA ramp: start small, increase to target over training (arxiv:2602.14208)
    ga_ramp_start = config.train.ga_ramp_start
    ga_ramp_enabled = ga_ramp_start > 0 and ga_ramp_start < grad_accum
    _cpu_replicas = max(1, world_size // data_world)

    def _ga_for_step(step: int) -> int:
        if not ga_ramp_enabled:
            return grad_accum
        progress = step / max(total_steps, 1)
        return max(ga_ramp_start, min(grad_accum, ga_ramp_start + int((grad_accum - ga_ramp_start) * progress)))

    # for the log: the time left, over enough steps to hold a few evaluations and checkpoints
    often = [n for n in (config.data.eval_every if has_eval else 0, config.train.save_steps) if n > 0]
    pace = runlog.Pace(total_steps, recent=min(max([runlog.RECENT, *(2 * n for n in often)]), 5000))
    course = runlog.Course("loss", ".4f")
    first_loss = last_loss = None
    since_eval = [0.0, 0]  # sum and count of the training CE since the last evaluation
    window = runstats.Window()  # the loss of the steps between two logged ones
    loss_ends = runstats.Ends()
    updates = runstats.Updates(config.train.max_grad_norm)
    spent = run["spent"] = runstats.Spent()
    skipped_in_a_row = 0
    loss_alarm = False
    peak_gb = None
    logger.info(
        f"startup: running the first step, which starts the data loader{' and compiles the layers' * bool(compiles)}"
    )
    run["phase"], run["step"], run["pace"] = "running the first step", start_step, pace

    t_start = time.perf_counter()
    t_step = time.perf_counter()
    t_progress = time.monotonic()

    # Ranks end an epoch together: each rank packs its own shard, so their micro-batch
    # counts can differ, and a rank stepping alone would wait in a collective forever. They
    # agree before every micro-batch on a CPU group (no GPU sync); extra batches are dropped.
    _lockstep_group = (
        dist.new_group(backend="gloo") if world_size > 1 and dist.is_available() and dist.is_initialized() else None
    )
    step_ctrl = run.get("step_control")
    orig_base_lrs = list(scheduler.base_lrs) if scheduler is not None else [g["lr"] for g in optimizer.param_groups]
    last_unscaled_lrs = list(orig_base_lrs)
    prev_lr_scale = 1.0
    stopped_by_user = False

    def _apply_lr_scale() -> None:
        nonlocal prev_lr_scale, last_unscaled_lrs
        if step_ctrl is None:
            return
        new_scale = step_ctrl.lr_scale
        if new_scale == prev_lr_scale:
            return
        # Track the unscaled per-group LR before any zeroing so setting lr_scale=0.0 then restoring
        # preserves both the LR schedule multiplier and per-group LR ratios (e.g. LoRA+ / QAT / Muon).
        if prev_lr_scale > 0.0:
            last_unscaled_lrs = [g["lr"] / prev_lr_scale for g in optimizer.param_groups]
        if scheduler is not None:
            scheduler.base_lrs = [b * new_scale for b in orig_base_lrs]
            # If the scheduler advanced while prev_lr_scale == 0.0, refresh unscaled LRs from the schedule itself.
            if prev_lr_scale == 0.0 and new_scale > 0.0 and hasattr(scheduler, "lr_lambdas"):
                scheduled = [b * fn(scheduler.last_epoch) for b, fn in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
                for group, lr_val in zip(optimizer.param_groups, scheduled):
                    group["lr"] = lr_val
                last_unscaled_lrs = [lr_val / new_scale for lr_val in scheduled]
                prev_lr_scale = new_scale
                return
        for group, unscaled in zip(optimizer.param_groups, last_unscaled_lrs):
            group["lr"] = unscaled * new_scale
        prev_lr_scale = new_scale

    if step_ctrl is not None:
        from palingenesis.sdk.run import Step as _Step
        from palingenesis.sdk.run import forward_backward_window, sample_model_completions

        def _sdk_save(name: str | None = None):
            if name:
                target = Path(config.train.output_dir) / name
                with _averaged_weights():
                    save_final(model, tokenizer, str(target), is_fsdp, export=_export_to(target))
                return target
            with _averaged_weights():
                save_checkpoint(
                    model,
                    tokenizer,
                    optimizer,
                    scheduler,
                    global_step,
                    config.train.output_dir,
                    is_fsdp,
                    epoch=start_epoch,
                    micro_step=0,
                    keep_latest_k=config.train.keep_checkpoints,
                    data_ranks=data_world,
                    layout=tp.layout() if tp is not None else None,
                )
            ckpt = Path(config.train.output_dir) / f"step-{global_step}"
            run["checkpoint"] = str(ckpt)
            return ckpt

        def _sdk_fb(window, *, loss_fn=None):
            refuse = ""
            if config.memory.gradient_release:
                refuse = "run.forward_backward() is not supported with memory.gradient_release=true."
            elif pipe is not None:
                refuse = "run.forward_backward() is not supported with pipeline parallelism."
            elif config.memory.seco and loss_fn is not None:
                refuse = "run.forward_backward(loss_fn=...) is not supported with memory.seco=true."
            out = forward_backward_window(
                model,
                window,
                device=device,
                compute_dtype=compute_dtype,
                bf16=config.train.bf16,
                loss_fn=loss_fn,
                refuse_reason=refuse,
            )
            nonlocal tokens_total, trained_tokens_total
            tok_n = int(out.get("tokens", 0))
            tokens_total += tok_n
            trained_tokens_total += tok_n
            return out

        def _sdk_optim_step():
            nonlocal global_step
            if config.memory.gradient_release:
                raise ConfigError("run.optim_step() is not supported with memory.gradient_release=true.")
            _apply_lr_scale()
            if plugin_mgr:
                plugin_mgr.on_before_optimizer_step(model, optimizer)
            if _adagc:
                gn = _adagc.clip(global_step)
            elif config.train.max_grad_norm > 0 and fold_clipping:
                gn = optimizer.clip_grad_norm_(config.train.max_grad_norm)
            elif tp is not None or pipe is not None:
                gn = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
            else:
                gn = clip_or_measure_grad_norm_(model.parameters(), config.train.max_grad_norm)
            gn_f = float(
                gn.full_tensor().item() if hasattr(gn, "full_tensor") else (gn.item() if torch.is_tensor(gn) else gn)
            )
            if _hyperball is not None:
                _hyperball.step()
            else:
                optimizer.step()
            if plugin_mgr:
                plugin_mgr.on_after_optimizer_step(model, optimizer)
            if scheduler is not None:
                scheduler.step()
                if _adamc is not None:
                    _adamc.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            plugin_ctx.step = global_step
            if _ema is not None and global_step % config.train.ema_every == 0:
                _ema.update()
            cur_lr = float(optimizer.param_groups[0]["lr"])
            return _Step(n=global_step, logged=False, metrics={"grad_norm": gn_f}, lr=cur_lr, grad_norm=gn_f)

        step_ctrl.evaluate_fn = lambda: _evaluate(global_step)
        step_ctrl.save_fn = _sdk_save
        step_ctrl.sample_fn = lambda prompts, **kw: sample_model_completions(
            model,
            tokenizer,
            prompts,
            device=device,
            is_parallel=(is_fsdp or tp is not None or pipe is not None or world_size > 1),
            chat_template_kwargs=kw.pop("chat_template_kwargs", config.data.chat_template_kwargs),
            **kw,
        )
        step_ctrl.forward_backward_fn = _sdk_fb
        step_ctrl.optim_step_fn = _sdk_optim_step
        if step_ctrl.manual:
            gc_ctrl.cleanup()
            yield _Step(n=global_step, logged=False, lr=float(optimizer.param_groups[0]["lr"]))
            stopped_by_user = True

    if stopped_by_user:
        epoch_range = range(0)
    elif config.train.max_steps > 0 and global_step >= config.train.max_steps:
        logger.warning(
            "Resumed at step %d, which already reaches train.max_steps=%d — 0 steps will run "
            "(raise train.max_steps or choose a new train.output_dir).",
            global_step,
            config.train.max_steps,
        )
        epoch_range = range(0)
    else:
        epoch_range = range(start_epoch, config.train.epochs)
    for epoch in epoch_range:
        logger.info(f"Epoch {epoch + 1}/{config.train.epochs}")
        if hasattr(dataloader.dataset, "set_epoch"):  # a new data order every epoch
            dataloader.dataset.set_epoch(epoch)

        # For resume: count micro-steps to skip already-processed ones
        skip_count = start_micro if epoch == start_epoch else 0
        if skip_count > 0:
            logger.info(f"  Skipping {skip_count} micro-steps for resume...")

        # Group micro-batches into exact accumulation windows on CPU (before H2D prefetch) so every
        # micro-batch normalizes by the window's exact global valid-token (or DPO pair/chosen) sum.
        windowed = _AccumWindowIter(
            _lockstep(dataloader, _lockstep_group),
            ga_for_step=_ga_for_step,
            start_step=global_step,
            max_steps=config.train.max_steps,
            skip_count=skip_count,
            lockstep_group=_lockstep_group,
            cpu_replicas=_cpu_replicas,
            dpo=dpo,
        )
        # Wrap windowed CPU stream with CUDA prefetcher for overlapped H2D transfer
        loader = (
            CUDAPrefetcher(
                windowed,
                device,
                keep_cpu=("labels", "attention_mask", "position_ids", *_unlikely_keys, *probe_keys),
                cpu_only=probe_only,
            )
            if device.type == "cuda"
            else _on_device(windowed, device)
        )
        if _grad_release is None:
            optimizer.zero_grad(set_to_none=True)
        accum_loss, accum_tokens, accum_trained, accum_steps = 0.0, 0, 0, 0
        accum_loss_tensors: list[torch.Tensor] = []
        accum_loss_scales: list[float] = []
        accum_ce, accum_gate, accum_ce_tokens = 0.0, 0.0, 0
        accum_dpo, accum_dpo_pairs, accum_dpo_chosen = {}, 0, 0
        accum_unlikely = [[0.0, 0], [0.0, 0]]

        epoch_saw_batch = False
        micro_step = -1
        for batch in spent.waits(loader, "waiting for data"):
            meta = windowed.meta_queue.popleft()
            micro_step = meta.micro_step
            epoch_saw_batch = True
            # batch is ALREADY on GPU (prefetched via CUDA stream)
            cpu_batch = getattr(loader, "last_cpu", None) or {}
            if train_probe is not None:
                train_probe.see(cpu_batch or batch)
            if source_every and (global_step + 1) % source_every == 0:
                if micro_step == 0:
                    source_rows.clear()  # of a step the last epoch did not finish
                source_rows += probes.documents(cpu_batch or batch)
            input_ids = batch["input_ids"]
            attention_mask = batch["attention_mask"]
            # Shift labels for next-token prediction: logits[t] predicts input_ids[t+1].
            # The data pipeline yields labels aligned with input_ids; without this
            # shift the model would be trained to copy the current token.
            # position_ids for packed sequences (document-aware masking)
            position_ids = batch.get("position_ids", None)
            labels = shift_labels(batch["labels"], position_ids)
            # Per-token loss weights (data.turn_scaling, the observation loss), aligned like the labels
            loss_weights = shift_weights(batch["loss_weights"]) if "loss_weights" in batch else None
            # data.include_observations: the observation targets, left out of the token count below
            observed = shift_weights(batch[OBSERVATION_FIELD].float()) if OBSERVATION_FIELD in batch else None
            raw_input_ids = input_ids
            kd_reshape = None  # per-token batch fields -> the layout the student sees
            if pipe is not None:  # whole rows of the pipeline's fixed length; each stage builds its own inputs
                input_ids, labels, position_ids, loss_weights, observed = pipe.pad_rows(
                    input_ids, labels, position_ids, loss_weights, observed, attention_mask
                )
                fwd_kwargs = {"input_ids": input_ids}
            elif position_ids is not None:
                if tp is not None:  # a multiple of tp tokens per row; the padding is a document of its own
                    input_ids, labels = tp.pad(input_ids), tp.pad(labels, IGNORE_INDEX)
                    position_ids = tp.pad_positions(position_ids)
                    loss_weights = tp.pad(loss_weights) if loss_weights is not None else None
                    observed = tp.pad(observed) if observed is not None else None
                # Packed: forward arguments that keep the documents apart (palingenesis.packing)
                packed = PackedBatch.build(
                    input_ids,
                    labels,
                    position_ids,
                    flatten_packed,
                    config.model.attn_implementation,
                    loss_weights,
                    cpu_position_ids=cpu_batch.get("position_ids") if tp is None else None,
                )
                input_ids, labels, loss_weights = packed.input_ids, packed.labels, packed.loss_weights
                fwd_kwargs = {"input_ids": input_ids, **packed.forward_kwargs}
                if flatten_packed:
                    kd_reshape = _flatten_rows
                if cp is not None:
                    sharded = cp.shard_packed(
                        input_ids,
                        labels,
                        packed.forward_kwargs["position_ids"],
                        packed.forward_kwargs["cu_seq_lens_q"],
                        seq_idx=packed.forward_kwargs.get("seq_idx"),
                        loss_weights=loss_weights,
                        observed=observed.reshape(labels.shape) if observed is not None else None,
                    )
                    input_ids, labels = sharded["input_ids"], sharded["labels"]
                    loss_weights, observed = sharded["loss_weights"], sharded["observed"]
                    if attention_mask is not None:
                        attention_mask = cp.shard(_flatten_rows(attention_mask), pad_value=0)
                    fwd_kwargs = sharded["forward_kwargs"]
                    kd_reshape = lambda t, _cp=cp: _cp.shard(_flatten_rows(t))  # noqa: E731
                    cp.activate(sharded["total_seq_len"], input_ids.device)
                if tp is not None:  # this rank's slice of the (flattened) rows: where its hidden states are
                    observed = tp.shard(observed.reshape(labels.shape)) if observed is not None else None
                    labels = tp.shard(labels, IGNORE_INDEX)
                    loss_weights = tp.shard(loss_weights) if loss_weights is not None else None
            else:
                # Right padding only (the collator's): no mask. Padding after a row's tokens cannot
                # reach them under causal attention (linear-attention layers included), and its
                # labels are ignored. Without a mask attention is plain causal, which runs as flash
                # attention; with one, transformers builds an explicit [L, L] mask and SDPA falls
                # back to a slower kernel (3x at 32k tokens) that may materialize it (31 GiB).
                mask_for_pad = cpu_batch.get("attention_mask", attention_mask)
                right_padded = mask_for_pad is not None and not bool((mask_for_pad[:, 1:] > mask_for_pad[:, :-1]).any())
                fwd_kwargs = {"input_ids": input_ids, "attention_mask": None if right_padded else attention_mask}
                # ── Context parallel: this rank's slice of every row (never packed: see Config.validate).
                # Labels were shifted on the whole rows above, so tokens predicting across a slice
                # boundary keep their targets; padding to the layout's multiple carries no label.
                if cp is not None:
                    if attention_mask is not None and not right_padded:
                        raise ContextParallelError(
                            "context parallel needs right-padded rows (causal attention keeps the padding inert); "
                            "this batch has padding before real tokens."
                        )
                    seq_len = input_ids.shape[1]
                    input_ids = cp.shard(input_ids, pad_value=0)
                    labels = cp.shard(labels, pad_value=IGNORE_INDEX)
                    attention_mask = cp.shard(attention_mask, pad_value=0) if attention_mask is not None else None
                    if loss_weights is not None:
                        loss_weights = cp.shard(loss_weights, pad_value=0)
                    if observed is not None:
                        observed = cp.shard(observed, pad_value=0)
                    kd_reshape = cp.shard
                    fwd_kwargs = {
                        "input_ids": input_ids,
                        "attention_mask": None,
                        "position_ids": cp.position_ids(seq_len, input_ids.shape[0], input_ids.device),
                    }
                    cp.activate(seq_len, input_ids.device)
                # ── Tensor parallel: the model gets the whole rows (padded to a multiple of tp tokens) and
                # returns this rank's slice of the final hidden states; the labels follow that slice.
                if tp is not None:
                    if attention_mask is not None and not right_padded:
                        raise TensorParallelError(
                            "tensor parallelism needs right-padded rows (causal attention keeps the padding inert); "
                            "this batch has padding before real tokens."
                        )
                    fwd_kwargs["input_ids"] = input_ids = tp.pad(input_ids)
                    fwd_kwargs["attention_mask"] = None
                    labels = tp.shard(labels, IGNORE_INDEX)
                    loss_weights = tp.shard(loss_weights) if loss_weights is not None else None
                    observed = tp.shard(observed) if observed is not None else None
            # images: pixels in row order and M-RoPE positions (per document under packing)
            fwd_kwargs = multimodal.forward_kwargs(batch, fwd_kwargs, position_ids is not None and flatten_packed)

            # ── Gradient sync control for accumulation ────────────────
            current_ga = meta.ga
            is_last_micro = meta.is_last
            if is_fsdp and pipe is None:  # a pipeline stage reduces at the end of every schedule step
                model.set_requires_gradient_sync(is_last_micro)
            elif is_ddp:
                model.require_backward_grad_sync = is_last_micro

            # ── Forward ───────────────────────────────────────────────
            # Exact window-level valid-token denominator (summed across all DP ranks and all
            # micro-batches in this accumulation window on CPU before H2D prefetch): every
            # supervised token in the optimizer step carries identical weight, matching GA=1
            # with a `current_ga`-times-larger batch — with zero per-microbatch GPU-CPU syncs.
            _local_valid_int = meta.local_valid if (cp is None and tp is None) else None
            local_valid = None
            loss_denom = meta.window_valid

            loss_val = None
            loss_tensor = None
            backward_done = False
            hidden = None
            logits = None
            kd_targets = None
            student_features = None
            if plugin_mgr:
                plugin_mgr.on_forward_start(model, batch)
            if router_balancer is not None:  # real tokens of this forward (under context parallel, of this slice)
                router_balancer.begin(
                    attention_mask
                    if cp is not None and attention_mask is not None
                    # tensor parallel: every rank routes the whole padded rows
                    else (tp.pad(batch["attention_mask"]) if tp is not None else batch["attention_mask"]),
                    grad_accum=current_ga,
                )
            # a flattened packed row: variable-length attention over its documents (seco.PACKED_VARLEN)
            _varlen = PACKED_VARLEN.set(position_ids is not None and flatten_packed)
            _offload = offloader.saving() if offloader is not None else contextlib.nullcontext()
            with (
                _offload,
                torch.amp.autocast("cuda", dtype=compute_dtype, enabled=config.train.bf16 and device.type == "cuda"),
            ):
                if distiller is not None:
                    teacher_inputs = (
                        _teacher_packed_inputs(distiller, raw_input_ids, position_ids, flatten_packed, config, batch)
                        if position_ids is not None
                        else None
                    )
                    kd_targets = distiller.targets(
                        batch,
                        input_ids,
                        labels,
                        fwd_kwargs,
                        loss_weights,
                        teacher_inputs=teacher_inputs,
                        reshape=kd_reshape,
                        compute_dtype=compute_dtype,
                        autocast=config.train.bf16,
                    )
                    if plugin_mgr:
                        kd_targets = plugin_mgr.transform_targets(kd_targets, batch)
                if pipe is not None:
                    # every pipeline micro-batch's forward and backward; the last stage's loss share
                    loss_val = pipe.step(input_ids, labels, position_ids, loss_weights, loss_denom)
                    backward_done = True
                elif seco and distiller is not None:
                    result = chunkwise_forward_backward(
                        model,
                        input_ids,
                        batch["labels"],
                        chunk_size=config.memory.seco_chunk_size,
                        budget=config.memory.spaco_budget or None,
                        loss_denom=loss_denom,
                        kv_offload=config.memory.seco_kv_offload,
                        loss_fn=distiller.seco_loss_fn(kd_targets, lm_head),
                        defer_sync=device.type == "cuda",
                    )
                    if result.loss_tensor is not None:
                        loss_tensor = result.loss_tensor
                    else:
                        loss_val = result.loss
                    backward_done = True
                elif distiller is not None:
                    with distiller.capturing():
                        hidden = _get_hidden_states(model, **fwd_kwargs)
                    student_features = distiller.student_feature_rows(kd_targets)
                    loss, _ = distiller.loss(
                        hidden, kd_targets, lm_head, loss_denom, student_features, plugin_ctx.progress
                    )
                elif seco:
                    # Forward AND backward, chunk by chunk (gradients accumulate in .grad).
                    _seco_bpl = 2 if (_compiled_loss and compute_dtype in (torch.bfloat16, torch.float16)) else 4
                    result = chunkwise_forward_backward(
                        model,
                        input_ids,
                        batch["labels"],
                        chunk_size=config.memory.seco_chunk_size,
                        budget=config.memory.spaco_budget or None,
                        loss_denom=loss_denom,
                        kv_offload=config.memory.seco_kv_offload,
                        weights=batch.get("loss_weights"),  # unshifted, like the labels
                        num_loss_chunks=lambda n: _dynamic_num_chunks(n, _loss_vocab_size, bytes_per_logit=_seco_bpl),
                        stable_softmax=config.train.stable_softmax,
                        compiled_loss=_compiled_loss,
                        position_ids=position_ids,  # packed rows: every document on its own
                        unlikely=[
                            (batch.get("repeat_targets"), config.data.repeat_unlikelihood),
                            (batch.get("stop_targets"), config.data.stop_unlikelihood),
                        ],
                        labels_cpu=cpu_batch.get("labels") if position_ids is None else None,
                        defer_sync=device.type == "cuda",
                    )
                    if result.loss_tensor is not None:
                        loss_tensor = result.loss_tensor
                    else:
                        loss_val = result.loss
                    for term, (p_sum, n) in enumerate(zip(result.unlikely_p, result.unlikely_n)):
                        accum_unlikely[term][0] += p_sum
                        accum_unlikely[term][1] += n
                    backward_done = True
                elif dpo is not None:
                    # Rows [0, P) are chosen answers, [P, 2P) the paired rejected ones.
                    num_pairs = input_ids.shape[0] // 2
                    raw_labels = batch["labels"]
                    _cpu_ids = cpu_batch.get("input_ids")
                    _cpu_mask = cpu_batch.get("attention_mask")
                    _cpu_lbl = cpu_batch.get("labels")
                    _cpu_shifted = shift_labels(_cpu_lbl) if _cpu_lbl is not None else None
                    packed_pairs = None
                    _dpo_rows = None
                    _dpo_all_valid = False
                    _dpo_bpl = 2 if (device.type == "cuda" and compute_dtype in (torch.bfloat16, torch.float16)) else 4
                    if dpo_packing is not None:
                        # one packed row: every pair's shared prefix once (tree), no padding; the loss chunks
                        # cover the scored terms only. Build from prefetched CPU tensors so zero GPU->CPU syncs occur.
                        if _cpu_ids is not None and _cpu_mask is not None and _cpu_lbl is not None:
                            packed_pairs = PackedPairs.build(
                                _cpu_ids, _cpu_mask, _cpu_lbl, share=dpo.packing == "tree", device=input_ids.device
                            )
                        else:
                            packed_pairs = PackedPairs.build(
                                input_ids, batch["attention_mask"], raw_labels, share=dpo.packing == "tree"
                            )
                        num_chunks = _dynamic_num_chunks(
                            packed_pairs.num_terms, _loss_vocab_size, bytes_per_logit=_dpo_bpl
                        )
                    else:
                        num_chunks = _dynamic_num_chunks(input_ids.numel(), _loss_vocab_size, bytes_per_logit=_dpo_bpl)
                        if _cpu_shifted is not None and _cpu_shifted.shape == raw_labels.shape:
                            _cpu_valid = _cpu_shifted.reshape(-1) != IGNORE_INDEX
                            if bool(_cpu_valid.all()):
                                _dpo_all_valid = True
                            else:
                                _dpo_rows = torch.nonzero(_cpu_valid).flatten().to(device, non_blocking=True)
                    # Exact window-level denominators (pairs and chosen SFT tokens summed over all DP
                    # ranks and all micro-batches in this accumulation window on CPU).
                    sft_pair_weight = batch.get("sft_pair_weight")
                    pair_margin = batch.get("pair_margin")
                    if pair_margin is not None:
                        pair_margin = pair_margin.to(device, non_blocking=True)
                    if packed_pairs is not None:
                        if _dpo_ref_lora is not None:
                            with _dpo_ref_mode():
                                ref_logps = packed_reference_logps(
                                    model, dpo_packing[0], packed_pairs, lm_head, num_chunks
                                )
                        elif ref_model is not None:
                            ref_logps = packed_reference_logps(
                                ref_model, dpo_packing[1], packed_pairs, _get_lm_head(ref_model), num_chunks
                            )
                        else:
                            ref_logps = None
                        hidden = forward_packed(model, dpo_packing[0], packed_pairs.row, input_ids.device)
                    else:
                        # Right-padded causal batches pass attention_mask=None (already verified on CPU
                        # in `fwd_kwargs`): avoids transformers' `padding_mask.all()` CUDA->CPU sync and
                        # enables SDPA's causal Flash Attention fast path.
                        dpo_mask = fwd_kwargs.get("attention_mask")
                        image_kwargs = multimodal.forward_kwargs(batch, {})
                        if _dpo_ref_lora is not None:
                            with _dpo_ref_mode():
                                ref_logps = reference_logps(
                                    model,
                                    _get_hidden_states,
                                    _get_lm_head,
                                    input_ids,
                                    dpo_mask,
                                    raw_labels,
                                    num_chunks,
                                    forward_kwargs=image_kwargs,
                                    rows=_dpo_rows,
                                    all_valid=_dpo_all_valid,
                                )
                        elif ref_model is not None:
                            ref_logps = reference_logps(
                                ref_model,
                                _get_hidden_states,
                                _get_lm_head,
                                input_ids,
                                dpo_mask,
                                raw_labels,
                                num_chunks,
                                forward_kwargs=image_kwargs,
                                rows=_dpo_rows,
                                all_valid=_dpo_all_valid,
                            )
                        else:
                            ref_logps = None
                        hidden = _get_hidden_states(model, input_ids, dpo_mask, **image_kwargs)
                    step_out = preference_step(
                        hidden,
                        raw_labels,
                        lm_head,
                        ref_logps,
                        num_pairs,
                        loss_type=dpo.loss_type,
                        beta=dpo.beta,
                        label_smoothing=dpo.label_smoothing,
                        ld_alpha=dpo.ld_alpha if dpo.ld_alpha < 1.0 else None,
                        sft_weight=dpo.sft_weight,
                        pair_denom=meta.window_pairs,
                        chosen_token_denom=meta.window_chosen,
                        num_chunks=num_chunks,
                        sft_scope=dpo.sft_scope,
                        sft_edit_window=dpo.sft_edit_window,
                        sft_pair_weight=sft_pair_weight,
                        pair_margin=pair_margin,
                        packed=packed_pairs,
                        length_norm=dpo.length_norm,
                        length_penalty=dpo.length_penalty,
                        rows=_dpo_rows,
                        all_valid=_dpo_all_valid,
                        shifted_labels_cpu=_cpu_shifted,
                        in_place_weight_grad=(
                            not is_ddp and not is_fsdp and _grad_release is None and tp is None and pipe is None
                        ),
                        defer_metrics=device.type == "cuda",
                    )
                    loss = step_out.loss
                    del ref_logps
                    accumulate_dpo_metrics(accum_dpo, step_out, meta.local_pairs, meta.local_chosen)
                    accum_dpo_pairs += meta.local_pairs
                    accum_dpo_chosen += meta.local_chosen
                elif use_cce:
                    hidden = _get_hidden_states(model, **fwd_kwargs)
                    loss = cut_cross_entropy_loss(
                        hidden,
                        labels,
                        lm_head,
                        global_valid_tokens=loss_denom,
                        weights=loss_weights,
                    )
                elif _chunked_objective:
                    hidden = _get_hidden_states(model, **fwd_kwargs)
                    _gate_stats: dict = {}
                    # Precompute valid-token indices on CPU (zero GPU sync) so per-token gated
                    # objectives skip projecting masked prompt/pad positions through lm_head.
                    _gated_rows = None
                    _gated_n_toks = input_ids.numel()
                    _cpu_lbl = cpu_batch.get("labels")
                    if _cpu_lbl is not None and tp is None and _chunked_objective != "cadft":
                        _cpu_pos = cpu_batch.get("position_ids") if position_ids is not None else None
                        if position_ids is None:
                            _cpu_shifted = shift_labels(_cpu_lbl)
                            if cp is not None:
                                _cpu_shifted = cp.shard(_cpu_shifted, pad_value=IGNORE_INDEX)
                        elif _cpu_pos is not None:
                            _cpu_shifted = shift_labels(_cpu_lbl, _cpu_pos)
                            if cp is not None:
                                _cpu_shifted = cp.shard(_flatten_rows(_cpu_shifted), pad_value=IGNORE_INDEX)
                        else:
                            _cpu_shifted = None
                        if _cpu_shifted is not None and _cpu_shifted.numel() == labels.numel():
                            _cpu_valid = _cpu_shifted.reshape(-1) != IGNORE_INDEX
                            if not bool(_cpu_valid.all()):
                                _idx = torch.nonzero(_cpu_valid).flatten()
                                if _idx.numel() > 0:
                                    _gated_rows = _idx.to(device, non_blocking=True)
                                    _gated_n_toks = int(_idx.numel())
                    loss = chunked_gated_loss(
                        hidden,
                        labels,
                        lm_head,
                        _chunked_objective,
                        num_chunks=_dynamic_num_chunks(_gated_n_toks, _loss_vocab_size),
                        global_valid_tokens=loss_denom,
                        stats=_gate_stats,
                        weights=loss_weights,
                        info_sft_pbar=config.plugins.info_sft_pbar,
                        cadft_beta=config.plugins.cadft_beta,
                        bv_sft_gamma=config.plugins.bv_sft_gamma,
                        rows=_gated_rows,
                    )
                    if _gate_stats.get("valid"):
                        accum_ce += _gate_stats["ce_sum"]
                        accum_gate += _gate_stats["gate_sum"]
                        accum_ce_tokens += _gate_stats["valid"]
                elif use_chunked_loss:
                    hidden = _get_hidden_states(model, **fwd_kwargs)
                    _ce_bpl = 2 if (_compiled_loss and compute_dtype in (torch.bfloat16, torch.float16)) else 4
                    # Compute trained row indices from the prefetched CPU labels when available:
                    # avoids a GPU-CPU nonzero() sync on every micro-batch. For full-sequence
                    # pretrain/CPT batches (all columns except the always-masked last column are
                    # valid), slice [:, :-1] directly with all_valid=True (zero scatter/gather).
                    _ce_hidden = hidden
                    _ce_labels = labels
                    _ce_weights = loss_weights
                    _ce_rows = None
                    _ce_all_valid = False
                    _cpu_lbl = cpu_batch.get("labels")
                    if _cpu_lbl is not None and tp is None:
                        _cpu_pos = cpu_batch.get("position_ids") if position_ids is not None else None
                        if position_ids is None:
                            _cpu_shifted = shift_labels(_cpu_lbl)
                            if cp is not None:
                                _cpu_shifted = cp.shard(_cpu_shifted, pad_value=IGNORE_INDEX)
                            if _cpu_shifted.shape == labels.shape:
                                if (
                                    cp is None
                                    and labels.shape[1] > 1
                                    and bool((_cpu_shifted[:, :-1] != IGNORE_INDEX).all())
                                ):
                                    _ce_hidden = hidden[:, :-1]
                                    _ce_labels = labels[:, :-1]
                                    _ce_weights = loss_weights[:, :-1] if loss_weights is not None else None
                                    _ce_all_valid = True
                                else:
                                    _cpu_valid = _cpu_shifted.reshape(-1) != IGNORE_INDEX
                                    if bool(_cpu_valid.all()):
                                        _ce_all_valid = True
                                    else:
                                        _ce_rows = torch.nonzero(_cpu_valid).flatten().to(device, non_blocking=True)
                        elif _cpu_pos is not None:
                            _cpu_shifted = shift_labels(_cpu_lbl, _cpu_pos)
                            if cp is not None:
                                _cpu_shifted = cp.shard(_flatten_rows(_cpu_shifted), pad_value=IGNORE_INDEX)
                            if _cpu_shifted.numel() == labels.numel():
                                _cpu_valid = _cpu_shifted.reshape(-1) != IGNORE_INDEX
                                if bool(_cpu_valid.all()):
                                    _ce_all_valid = True
                                else:
                                    _ce_rows = torch.nonzero(_cpu_valid).flatten().to(device, non_blocking=True)
                    loss = chunked_cross_entropy_loss(
                        _ce_hidden,
                        _ce_labels,
                        lm_head,
                        num_chunks=_dynamic_num_chunks(input_ids.numel(), _loss_vocab_size, bytes_per_logit=_ce_bpl),
                        global_valid_tokens=loss_denom,
                        weights=_ce_weights,
                        stable=config.train.stable_softmax,
                        compiled=_compiled_loss,
                        rows=_ce_rows,
                        all_valid=_ce_all_valid,
                        in_place_weight_grad=(
                            not is_ddp and not is_fsdp and _grad_release is None and tp is None and pipe is None
                        ),
                    )
                elif config.plugins.cadft:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = cadft_loss(logits, labels, beta=config.plugins.cadft_beta)
                    loss = loss / loss_denom
                elif config.plugins.deft:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = deft_loss(logits, labels)
                    loss = loss / loss_denom
                elif config.plugins.dft:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = dft_loss(logits, labels)
                    loss = loss / loss_denom
                elif config.plugins.info_sft:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = infosft_weighted_loss(logits, labels, p_bar=config.plugins.info_sft_pbar)
                    loss = loss / loss_denom
                elif config.plugins.bv_sft:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = bv_sft_loss(logits, labels, gamma=config.plugins.bv_sft_gamma)
                    loss = loss / loss_denom
                elif config.plugins.pre_rl:
                    # the KL anchor: the starting model's logits on this same micro-batch
                    with torch.no_grad(), _pre_rl_reference.active():
                        ref_outputs = model(**fwd_kwargs)
                        ref_logits = ref_outputs.logits if hasattr(ref_outputs, "logits") else ref_outputs[0]
                        del ref_outputs
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = pre_rl_loss(
                        logits,
                        labels,
                        ref_logits,
                        entropy_coeff=config.plugins.pre_rl_entropy_coeff,
                        kl_coeff=config.plugins.pre_rl_kl_coeff,
                    )
                    # pre_rl_loss returns a per-microbatch mean; weight by this rank's sharded token share
                    shard_valid = (
                        counted_tokens(labels, observed) if (cp is not None or tp is not None) else meta.local_valid
                    )
                    loss = loss * (shard_valid / loss_denom)
                else:
                    outputs = model(**fwd_kwargs)
                    logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                    loss = cross_entropy_loss(
                        logits,
                        labels,
                        loss_denom,
                        weights=loss_weights,
                        stable=config.train.stable_softmax,
                        compiled=_compiled_loss,
                    )

                # ── Repeat / stop unlikelihood (normal chunked & plain paths; SeCO applies it inside chunkwise) ──
                if _has_unlikelihood and not backward_done:
                    if use_cce:
                        raise ConfigError(
                            "data.repeat_unlikelihood / data.stop_unlikelihood are not supported with Cut Cross-Entropy."
                        )
                    # Keep logged loss equal to the primary objective alone (matching SeCO) so loss curves stay comparable.
                    if loss_val is None and loss_tensor is None:
                        loss_tensor = loss.detach().float()
                    _cpu_pos_u = cpu_batch.get("position_ids") if position_ids is not None else None
                    for term_idx, (tname, weight) in enumerate(
                        (
                            ("repeat_targets", config.data.repeat_unlikelihood),
                            ("stop_targets", config.data.stop_unlikelihood),
                        )
                    ):
                        if weight <= 0:
                            continue
                        raw_targets = batch.get(tname)
                        shifted_targets = shift_labels(raw_targets, position_ids) if raw_targets is not None else None
                        pos_idx = None
                        if raw_targets is not None:
                            cpu_raw = cpu_batch.get(tname)
                            if cpu_raw is not None:
                                cpu_shifted = shift_labels(cpu_raw, _cpu_pos_u)
                                pos_cpu = (cpu_shifted.reshape(-1) != IGNORE_INDEX).nonzero(as_tuple=False).flatten()
                                pos_idx = pos_cpu.to(device, non_blocking=True) if pos_cpu.numel() > 0 else pos_cpu
                        loss = loss + repeat_unlikelihood(
                            hidden,
                            shifted_targets,
                            lm_head,
                            weight / loss_denom,
                            accum_unlikely[term_idx],
                            logits=logits if hidden is None else None,
                            positions=pos_idx,
                            sync_head=is_fsdp,
                            defer_stats=True,
                        )

            PACKED_VARLEN.reset(_varlen)

            # ── Plugin loss terms (palingenesis.hooks: scaled by 1 / (GA x data-parallel ranks)) ──
            if plugin_mgr and not backward_done and plugin_mgr.implementing("loss"):
                inputs = LossInputs(
                    model=model,
                    batch=batch,
                    hidden=hidden,
                    labels=labels,
                    rows=kd_targets.rows
                    if kd_targets is not None
                    else torch.nonzero(labels.reshape(-1) != IGNORE_INDEX).flatten(),
                    loss_denom=loss_denom,
                    grad_accum=current_ga,
                    features=distiller.feature_pairs(kd_targets, student_features) if kd_targets is not None else {},
                    teacher=kd_targets,
                    head=lm_head,
                )
                extra, plugin_terms = plugin_mgr.loss(inputs)
                if extra is not None:
                    loss = loss + extra * (plugin_loss_scale / current_ga)
                    for k, v in plugin_terms.items():
                        plugin_ctx.log(k, v)
            if distiller is not None:
                distiller.release()

            # ── RL-readiness: record output entropy (once per logged step) ──
            if config.logging.rl_readiness and is_last_micro and (global_step + 1) % config.train.logging_steps == 0:
                if distiller is not None:
                    if hidden is not None:  # SeCO keeps no full-sequence hidden states
                        health.record_entropy_from_hidden(hidden.detach(), labels, lm_head)
                elif use_cce or _chunked_objective or use_chunked_loss:
                    health.record_entropy_from_hidden(hidden.detach(), labels, lm_head)
                else:
                    health.record_logit_entropy(logits.detach(), labels)

            # Release large activation/logit references before backward allocates gradients (saves ~0.5 GiB at 262k).
            hidden = None
            _ce_hidden = None
            logits = None
            outputs = None

            # ── Backward ──────────────────────────────────────────────
            # Each micro-loss is already normalized by the accumulation window's exact
            # global denominator, so summing micro-losses over the window equals the exact
            # token-weighted (or pair-weighted for DPO) step loss. Keep it as a detached GPU
            # scalar so we never stall the CPU between micro-batches.
            if loss_val is None and loss_tensor is None:
                loss_tensor = loss.detach().float()
            _health_scale = (
                (meta.window_pairs / max(meta.local_pairs, 1))
                if dpo is not None
                else (loss_denom / max(meta.local_valid, 1))
            )
            if router_balancer is not None:
                router_balancer.sync()  # the ranks' expert counts, before the routers' backward (SeCO: done inside)
            if not backward_done:
                loss.backward()
            if is_ddp:
                model.require_backward_grad_sync = True
            if cp is not None:
                cp.deactivate()

            # MONA: augment gradients with curvature-aware acceleration, once per optimizer step on the
            # accumulated gradient (per micro-batch it would difference and augment partial sums)
            if _mona is not None and is_last_micro:
                _mona.apply()

            if loss_tensor is not None:
                accum_loss_tensors.append(loss_tensor)
                accum_loss_scales.append(_health_scale)
            else:
                accum_loss += loss_val
            # this process's tokens (under context parallel, its slice of the rows — computed on CPU when
            # prefetched labels/mask exist so CP never stalls the GPU with a per-microbatch .tolist() sync)
            if _local_valid_int is not None and cp is None and "attention_mask" in cpu_batch:
                _n_valid = _local_valid_int
                _n_input = int(cpu_batch["attention_mask"].sum().item())
            elif (
                cp is not None
                and observed is None
                and "labels" in cpu_batch
                and "attention_mask" in cpu_batch
                and (position_ids is None or "position_ids" in cpu_batch)
            ):
                _cpu_pos = cpu_batch.get("position_ids") if position_ids is not None else None
                _cpu_lbl_s = (
                    shift_labels(cpu_batch["labels"], _cpu_pos)
                    if _cpu_pos is not None
                    else shift_labels(cpu_batch["labels"])
                )
                _cpu_mask = cpu_batch["attention_mask"]
                if position_ids is not None:
                    _cpu_lbl_s = _flatten_rows(_cpu_lbl_s)
                    _cpu_mask = _flatten_rows(_cpu_mask)
                _n_valid = int((cp.shard(_cpu_lbl_s, pad_value=IGNORE_INDEX) != IGNORE_INDEX).sum().item())
                _n_input = int(cp.shard(_cpu_mask, pad_value=0).sum().item())
            else:
                _input_mask = (
                    attention_mask if cp is not None and attention_mask is not None else batch["attention_mask"]
                )
                _lv = local_valid if local_valid is not None else counted_tokens(labels, observed)
                _n_valid, _n_input = torch.stack([_lv, _input_mask.sum()]).tolist()
            # ranks sharing the rows (tensor / pipeline parallel): this rank's share of their tokens
            _n_input /= input_replicas
            accum_tokens += _n_input
            accum_trained += _n_valid
            tokens_total += _n_input
            trained_tokens_total += _n_valid

            # Tier 1: record per-microstep (zero GPU sync overhead)
            health.record_microstep(
                (loss_val * _health_scale) if loss_val is not None else None,
                valid_tokens=int(_n_valid),
                total_tokens=labels.numel(),
            )

            # ── Optimizer Step ────────────────────────────────────────
            if is_last_micro:
                accum_steps += 1
                gn_val: float | None = None
                spike_detected = False

                # With gradient_release: optimizer already stepped during backward.
                # Spike detection is handled by AdaGC at per-tensor level inside backward.
                if _grad_release is not None:
                    grad_norm = 0.0
                    global_step += 1
                    if scheduler is not None:
                        scheduler.step()
                        if _adamc is not None:
                            _adamc.step()
                    if _ema is not None and global_step % config.train.ema_every == 0:
                        _ema.update()
                    if global_step % config.train.logging_steps == 0 or (
                        has_eval and (global_step % config.data.eval_every == 0 or global_step == total_steps)
                    ):
                        grad_norm = _grad_release.last_grad_norm
                        gn_val = float(grad_norm)
                else:
                    if plugin_mgr:
                        plugin_mgr.on_before_optimizer_step(model, optimizer)
                    # Standard mode: clip, detect spikes, step
                    if _adagc:
                        grad_norm = _adagc.clip(global_step)
                    elif config.train.max_grad_norm > 0 and fold_clipping:
                        # train.fused_optimizer: the norm in one launch per dtype, the clip factor applied inside
                        # the optimizer's kernel (no pass rescaling the gradients; .grad keeps unclipped values)
                        grad_norm = optimizer.clip_grad_norm_(config.train.max_grad_norm)
                    elif tp is not None or pipe is not None:  # several meshes / stages (distributed.clip_grad_norm_)
                        grad_norm = clip_grad_norm_(model.parameters(), config.train.max_grad_norm)
                    else:
                        grad_norm = clip_or_measure_grad_norm_(model.parameters(), config.train.max_grad_norm)

                    # Spike Detection (ZClip-inspired): only sync grad_norm before optimizer.step() when
                    # spike_detection is enabled; otherwise enqueue optimizer.step() immediately with zero stall.
                    gn_val: float | None = None
                    if _spike_detector is not None:
                        gn_val = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                        spike_detected = _spike_detector.check(gn_val)
                    else:
                        spike_detected = False

                    if spike_detected:
                        optimizer.zero_grad(set_to_none=True)
                        # The schedule follows global_step, skipped steps included.
                        if scheduler is not None:
                            scheduler.step()
                            if _adamc is not None:
                                _adamc.step()
                        global_step += 1
                        logger.log(  # the norm is the global one: every rank skips, one says it
                            logging.WARNING if is_main() else logging.DEBUG,
                            f"step={global_step} SPIKE SKIPPED (grad_norm={gn_val:.1f}, avg={_spike_detector.mean:.2f})",
                        )
                        skipped_in_a_row = 0 if math.isfinite(gn_val) else skipped_in_a_row + 1
                        if skipped_in_a_row == SKIPPED_IN_A_ROW and is_main():
                            logger.warning(
                                f"alarm at step {global_step}: the gradient norm was not finite in the last "
                                f"{SKIPPED_IN_A_ROW} steps, and their updates were skipped (train.spike_detection): "
                                "the model is not training. Find the cause with "
                                "`python -m palingenesis.agent_tooling.check_gradients --config <config>`."
                            )
                    else:
                        skipped_in_a_row = 0
                        measuring_update = update_ratio is not None and update_ratio.due(global_step + 1)
                        if measuring_update:
                            update_ratio.before((n, p) for n, p in model.named_parameters() if p.requires_grad)
                        if _hyperball is not None:
                            _hyperball.step()  # base step + Hyperball update on constrained matrices
                        else:
                            optimizer.step()
                        if plugin_mgr:
                            plugin_mgr.on_after_optimizer_step(model, optimizer)
                        if measuring_update:
                            measured.update(update_ratio.after())
                        if scheduler is not None:
                            scheduler.step()
                            if _adamc is not None:
                                _adamc.step()
                        global_step += 1
                        if _ema is not None and global_step % config.train.ema_every == 0:
                            _ema.update()

                # Compute whether this step logs / evaluates / inspects gradients in HealthMonitor.
                is_eval_step = has_eval and (global_step % config.data.eval_every == 0 or global_step == total_steps)
                is_log_step = global_step % config.train.logging_steps == 0 or is_eval_step
                _needs_grads_for_health = (
                    _grad_release is None
                    and is_log_step
                    and (
                        (health.tier2_every > 0 and global_step % health.tier2_every == 0)
                        or (health.tier3_every > 0 and global_step % health.tier3_every == 0 and global_step > 0)
                    )
                )
                # Eagerly release gradients right after optimizer.step() whenever HealthMonitor
                # does not inspect p.grad on this step (eliminates holding multi-GB grad buffers
                # across validation and non-health steps).
                if _grad_release is None and not _needs_grads_for_health:
                    optimizer.zero_grad(set_to_none=True)

                # Flush deferred per-microbatch GPU loss scalars (+ grad_norm) in ONE batched read
                # only on logging steps (or when buffer exceeds 64 tensors to bound tensor refs).
                if is_log_step or len(accum_loss_tensors) >= 64:
                    _sync_gn = is_log_step and gn_val is None and torch.is_tensor(grad_norm)
                    if accum_loss_tensors and _sync_gn:
                        _gn_t = grad_norm.detach()
                        if hasattr(_gn_t, "to_local"):
                            _gn_t = _gn_t.to_local()
                        _gn_t = _gn_t.to(device=accum_loss_tensors[0].device, dtype=accum_loss_tensors[0].dtype)
                        _vals = torch.stack([*accum_loss_tensors, _gn_t]).tolist()
                        _flushed, gn_val = _vals[:-1], float(_vals[-1])
                        accum_loss += sum(_flushed)
                        for _lv_f, _sc in zip(_flushed, accum_loss_scales):
                            health.record_microstep(_lv_f * _sc)
                        accum_loss_tensors.clear()
                        accum_loss_scales.clear()
                    elif accum_loss_tensors:
                        _flushed = torch.stack(accum_loss_tensors).tolist()
                        accum_loss += sum(_flushed)
                        for _lv_f, _sc in zip(_flushed, accum_loss_scales):
                            health.record_microstep(_lv_f * _sc)
                        accum_loss_tensors.clear()
                        accum_loss_scales.clear()
                    elif _sync_gn:
                        gn_val = float(grad_norm.item())

                dt = time.perf_counter() - t_step
                if gn_val is None and not torch.is_tensor(grad_norm):
                    gn_val = float(grad_norm)
                updates.add(gn_val, skipped=spike_detected)
                pace.step(global_step)
                run["step"] = global_step
                if global_step == start_step + 1:
                    run["phase"] = "training"
                    logger.info(f"startup: done in {duration(time.perf_counter() - t_start)}: the first step")
                plugin_ctx.step = global_step
                if router_balancer is not None:
                    router_balancer.step()

                # GC: run every 100 steps to prevent stalls
                gc_ctrl.step(global_step)

                # GNS: flush accumulated micro-batch data
                health.flush_gns()

                # ── Log (and evaluate) ────────────────────────────────
                # Evaluation runs every eval_every steps and at the last step,
                # whatever logging_steps is; its step is always logged.
                if is_log_step:
                    tok_s = accum_tokens / max(dt, 1e-6)
                    lr = scheduler.get_last_lr()[0] if scheduler is not None else config.train.learning_rate
                    if gn_val is not None:
                        gn = gn_val
                    else:
                        gn = grad_norm.item() if torch.is_tensor(grad_norm) else float(grad_norm)
                    # Exact token-weighted (or pair-weighted for DPO) loss of this optimizer step; loss_avg is the
                    # mean over the steps since the last logged one.
                    # NOTE: with DEFT/DFT-family objectives this is the gated loss, numerically
                    # much smaller than a CE. train/ce_loss carries the comparable cross-entropy.
                    step_loss = accum_loss / max(accum_steps, 1)
                    earlier_loss, earlier_steps = window.take()
                    loss_n = earlier_steps + 1
                    loss_avg = (earlier_loss + step_loss) / loss_n
                    ce_loss = accum_ce / accum_ce_tokens if accum_ce_tokens else None
                    token_gate = accum_gate / accum_ce_tokens if accum_ce_tokens else None
                    unlikely = [[float(sums[0]), sums[1]] for sums in accum_unlikely]
                    tok_s_all, read_all, trained_all = tok_s, tokens_total, trained_tokens_total
                    if is_distributed:
                        # Every rank's loss is already its share of the global window-normalized
                        # objective (sum over this rank's tokens/pairs divided by the global window
                        # count): the ranks' shares add up directly.
                        stats = torch.tensor(
                            [step_loss, accum_ce, accum_gate, float(accum_ce_tokens), loss_avg]
                            + [accum_tokens, tokens_total]
                            + [trained_tokens_total / (input_replicas if pipe is not None else 1)]
                            + [float(v) for sums in unlikely for v in sums],
                            device=device,
                            dtype=torch.float64,
                        )
                        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
                        step_loss, loss_avg = stats[0].item(), stats[4].item()
                        ce_loss = (stats[1].item() / stats[3].item()) if stats[3].item() > 0 else None
                        token_gate = (stats[2].item() / stats[3].item()) if stats[3].item() > 0 else None
                        read, read_all, trained_all, *sums = stats[5:].tolist()
                        tok_s_all = read / max(dt, 1e-6)
                        unlikely = [sums[:2], sums[2:]]

                    metrics = {
                        "train/loss": step_loss,
                        "train/loss_avg": loss_avg,  # over the steps since the last logged one
                        "train/lr": lr,
                        "train/tokens_per_sec": tok_s,
                        "train/tokens_per_sec_global": tok_s_all,
                        "train/trained_tokens_per_sec": accum_trained / max(dt, 1e-6),
                        "train/tokens_total": tokens_total,  # of this process, as the next one
                        "train/trained_tokens_total": trained_tokens_total,
                        "train/tokens_total_global": read_all,
                        "train/trained_tokens_total_global": trained_all,
                        "train/step_time_s": dt,
                        "train/grad_norm": gn,
                        "train/global_step": global_step,
                        "train/epoch": epoch + 1,
                    }
                    if offloader is not None:  # per micro-batch: what went to host memory, and the pinned arena
                        offload_stats = offloader.stats()
                        metrics["memory/offload_gb"] = offload_stats["gb"]
                        metrics["memory/offload_host_gb"] = offload_stats["host_reserved_gb"]
                    # ppl is only meaningful from a true cross-entropy
                    if ce_loss is not None:
                        metrics["train/ce_loss"] = ce_loss
                        metrics["train/ppl"] = math.exp(min(ce_loss, 20.0))
                        metrics["train/token_gate"] = token_gate
                    elif _objective_is_ce:
                        metrics["train/ppl"] = math.exp(min(step_loss, 20.0))
                    # the student's pull to keep repeating (repeat) / to call again (stop) where the gold stopped
                    for name, (p_sum, n) in zip(("repeat", "stop"), unlikely):
                        if n:
                            metrics[f"train/{name}_p"] = p_sum / n
                            metrics[f"train/{name}_targets"] = n

                    if accum_dpo_pairs:
                        metrics.update(
                            finalize_dpo_metrics(accum_dpo, accum_dpo_pairs, accum_dpo_chosen, device, is_distributed)
                        )

                    if distiller is not None:
                        metrics.update(distiller.pop_metrics(all_ranks=is_distributed))
                    if plugin_mgr:
                        metrics.update(plugin_mgr.metrics(model))
                    if router_balancer is not None:
                        metrics.update(router_balancer.metrics())
                    if _spike_detector is not None:
                        metrics["train/spikes_skipped"] = _spike_detector.spikes_detected
                    if _adagc is not None:
                        metrics["train/adagc_clips"] = _adagc.total_clips

                    # Health diagnostics (tiered — tier2 every 10, tier3 every 100)
                    health_metrics = health.on_step(global_step, model)
                    if health_metrics:
                        metrics.update(health_metrics)
                    # Free gradients BEFORE validation so _evaluate() never holds multi-GB grad buffers
                    if _needs_grads_for_health:
                        optimizer.zero_grad(set_to_none=True)

                    if row_scorer is not None:
                        _probe_rows(global_step)
                    if measured:
                        metrics.update(measured)

                    # The training CE since the last evaluation, for eval/gap: one step is far noisier than the gap
                    if ce_loss is not None or _objective_is_ce:
                        since_eval[0] += ce_loss if ce_loss is not None else loss_avg * loss_n
                        since_eval[1] += 1 if ce_loss is not None else loss_n

                    # ── Validation Loss ────────────────────────────────
                    if is_eval_step:
                        with _phase(run, f"evaluating at step {global_step}", "progress", "evaluation"):
                            eval_metrics = _evaluate(global_step)
                        metrics.update(eval_metrics)
                        eval_loss = eval_metrics.get("eval/loss")
                        if eval_loss is not None:
                            last_eval = (global_step, eval_loss)
                        # Generalization gap: eval CE - train CE (rising gap =
                        # overfitting). Must compare CE to CE — against a DEFT
                        # value the gap would be dominated by unit mismatch.
                        if eval_loss is not None and _pref_evaluator is None:
                            if since_eval[1]:
                                metrics["eval/gap"] = eval_loss - since_eval[0] / since_eval[1]
                            if "train_probe/loss" in metrics:
                                metrics["train_probe/gap"] = eval_loss - metrics["train_probe/loss"]
                            since_eval = [0.0, 0]
                        # Best model tracking: save if eval loss is new minimum
                        if eval_loss is not None and _best_tracker is not None:
                            improved = math.isfinite(eval_loss) and eval_loss < _best_tracker.best_loss
                            saving = _phase(
                                run, f"saving the best model, of step {global_step}", "progress", "checkpoints"
                            )
                            # the weights that were evaluated
                            with saving if improved else contextlib.nullcontext(), _averaged_weights():
                                _best_tracker.update(eval_loss, global_step, model, tokenizer, is_fsdp)

                    if _async_eval is not None and is_main():  # evaluations that arrived, at their own steps
                        for evaluated, results in _async_eval.poll(global_step):
                            tracker.log({f"eval/{k}": v for k, v in results.items()}, step=evaluated)
                        metrics.update(_async_eval.metrics())
                    tracker.log(metrics, step=global_step)
                    first_loss, last_loss = step_loss if first_loss is None else first_loss, step_loss
                    loss_ends.add(global_step, loss_avg)
                    if "health/cuda_peak_gb" in metrics:  # of the last steps only: the health monitor resets it
                        peak_gb = max(peak_gb or 0.0, metrics["health/cuda_peak_gb"])
                    if is_main():
                        if not loss_alarm and not math.isfinite(step_loss):
                            loss_alarm = True
                            logger.warning(
                                f"alarm at step {global_step}: the training loss is {step_loss}, for the first time in "
                                "this run. `pgs loss --log_file <this log>` shows the steps before it."
                            )
                        eval_str = (
                            f" eval={metrics.get('eval/loss', 0):.4f}{_per_source_eval(metrics)}"
                            if "eval/loss" in metrics
                            else ""
                        )
                        entropy_str = (
                            f" entropy={metrics['health/output_entropy']:.2f}"
                            if "health/output_entropy" in metrics
                            else ""
                        )
                        ce_str = f" ce={ce_loss:.4f}" if ce_loss is not None else ""
                        if "train/kd_loss" in metrics:
                            ce_str += (
                                f" kd={metrics['train/kd_loss']:.4f} gold_ce={metrics.get('train/gold_ce', 0.0):.4f}"
                            )
                        if "train/rewards/accuracies" in metrics:
                            ce_str += (
                                f" acc={metrics['train/rewards/accuracies']:.3f}"
                                f" margin={metrics['train/rewards/margins']:.3f}"
                            )
                        if eval_str and _best_tracker is not None and _best_tracker.best_step >= 0:
                            eval_str += f" best={_best_tracker.best_loss:.4f} best_step={_best_tracker.best_step}"
                        more = f" loss_avg={loss_avg:.4f} loss_n={loss_n}" if loss_n > 1 else ""
                        more += _eval_error(metrics)
                        if measured:
                            more += _probe_text(measured)
                        if world_size > 1:
                            more += f" ranks={world_size} tok/s_all={tok_s_all:.0f}"
                        left = pace.left()
                        left_str = f" left={approx}{duration(left).replace(' ', '')}" if left is not None else ""
                        logger.info(
                            f"step={global_step} loss={step_loss:.4f}{ce_str} lr={lr:.2e} "
                            f"tok/s={tok_s:.0f} grad_norm={gn:.3f} dt={dt:.2f}s{entropy_str}{RouterBalancer.summary(metrics)}{eval_str}"
                            f" total={total_steps}{left_str}{more}"
                        )
                        run["figures"] = f"{course.add(step_loss)}  {tok_s_all:,.0f} tok/s"
                        if time.monotonic() - t_progress >= PROGRESS_EVERY_S:
                            t_progress = time.monotonic()
                            said = [runlog.now(), pace.describe()]
                            if approx:
                                said.append("the number of steps is an estimate")
                            if world_size > 1:
                                said.append(f"{tok_s_all:,.0f} tok/s over all ranks")
                            if peak_gb is not None:
                                said.append(f"peak GPU memory {peak_gb:.1f} GB")
                            said.append(f"last checkpoint: {run['checkpoint'] or 'none'}")
                            if did := updates.since():
                                said.append(did)
                            if waited := spent.seconds.get("waiting for data", 0.0):
                                said.append(
                                    f"{waited / max(time.perf_counter() - t_start, 1e-6):.1%} of the time waiting for data"
                                )
                            logger.info(f"progress: {', '.join(said)}")

                # Gradients were already released right after optimizer.step() (or after health.on_step()).
                if _grad_release is None and _needs_grads_for_health:
                    optimizer.zero_grad(set_to_none=True)

                # eval_tasks async, push: a snapshot of this step's weights for the evaluator (every rank: it gathers)
                if (
                    _async_eval is not None
                    and global_step < total_steps
                    and _async_eval.wants_push(global_step, total_steps)
                ):
                    _async_eval.push(global_step, _served_weights())
                # eval_tasks: generation with the model itself, once the step's gradients are released
                if _task_eval is not None and _task_eval.due(global_step, total_steps):
                    with _phase(run, f"running the evaluation tasks at step {global_step}", "progress"):
                        task_metrics = _task_eval.run_on_model(model, global_step)
                    if task_metrics:
                        tracker.log({f"eval/{k}": v for k, v in task_metrics.items()}, step=global_step)
                        logger.info(
                            f"step={global_step} eval_tasks "
                            + " ".join(f"{k}={v:.4g}" for k, v in sorted(task_metrics.items()))
                        )

                if not is_log_step:
                    window.add(accum_loss, accum_loss_tensors)
                    if row_scorer is not None:
                        _probe_rows(global_step)
                    if measured:  # a step without a line of its own
                        tracker.log(dict(measured), step=global_step)
                        if is_main():
                            logger.info(f"progress: step {global_step}{_probe_text(measured)}")
                measured.clear()
                accum_loss, accum_tokens, accum_trained, accum_steps = 0.0, 0, 0, 0
                accum_loss_tensors.clear()
                accum_loss_scales.clear()
                accum_ce, accum_gate, accum_ce_tokens = 0.0, 0.0, 0
                accum_unlikely = [[0.0, 0], [0.0, 0]]
                accum_dpo, accum_dpo_pairs, accum_dpo_chosen = {}, 0, 0

                # ── Base Model Merge (SFA: anti-forgetting) ───────────
                # Applied BEFORE checkpointing at the same step so a resumed run matches an uninterrupted one.
                if _base_merge is not None and global_step % config.train.base_merge_every == 0:
                    _base_merge.merge_step()
                    if is_main():
                        logger.info(f"step={global_step} base_merge applied (ratio={config.train.base_merge_ratio})")

                # ── Checkpoint ────────────────────────────────────────
                if config.train.save_steps > 0 and global_step % config.train.save_steps == 0:
                    with _phase(run, f"saving the checkpoint of step {global_step}", "progress", "checkpoints"):
                        if plugin_mgr:
                            _save_plugin_state(plugin_mgr, config.train.output_dir, global_step)
                        _save_trainer_extras(
                            config.train.output_dir, global_step, _ema, _hyperball, _mona, is_fsdp=is_fsdp
                        )
                        with _averaged_weights():  # the model a checkpoint holds is the one to evaluate and serve
                            save_checkpoint(
                                model,
                                tokenizer,
                                optimizer,
                                scheduler,
                                global_step,
                                config.train.output_dir,
                                is_fsdp,
                                epoch=epoch,
                                micro_step=micro_step,
                                keep_latest_k=config.train.keep_checkpoints,
                                data_ranks=data_world,
                                layout=tp.layout() if tp is not None else None,
                            )
                    run["checkpoint"] = str(Path(config.train.output_dir) / f"step-{global_step}")
                    if _async_eval is not None:  # transport checkpoint: leased until the evaluator loaded it
                        _async_eval.saved(global_step, Path(config.train.output_dir) / f"step-{global_step}")

                t_step = time.perf_counter()  # after the checkpoint: its time is not the next step's
                if _profiler is not None:
                    _profiler.step()
                if step_ctrl is not None:
                    gc_ctrl.cleanup()
                    step_metrics = dict(tracker.latest)
                    step_lr = float(optimizer.param_groups[0]["lr"])
                    step_gn = float(gn_val) if _grad_release is None and gn_val is not None else None
                    yield _Step(
                        n=global_step,
                        logged=bool(is_log_step),
                        metrics=step_metrics,
                        skipped=bool(spike_detected) if _grad_release is None else False,
                        lr=step_lr,
                        grad_norm=step_gn,
                    )
                    _apply_lr_scale()
                    gc_ctrl.disable_auto_gc(quiet=True)
                    t_step = time.perf_counter()
                    # Unconditional lockstep all_reduce across ranks so calling run.stop() on rank 0
                    # stops every rank cleanly without deadlocking.
                    stop_now = bool(step_ctrl.stop_requested)
                    if _lockstep_group is not None:
                        flag = torch.tensor([int(stop_now)], dtype=torch.int64)
                        dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=_lockstep_group)
                        stop_now = bool(flag.item())
                    if stop_now:
                        stopped_by_user = True
                        break
                if config.train.max_steps > 0 and global_step >= config.train.max_steps:
                    break

        # An epoch that produced ZERO batches means the data pipeline is empty — fail
        # loudly instead of "finishing" instantly with 0 steps. Usual causes: every
        # source yielded 0 usable examples (wrong messages/text field, format, or
        # split), or — with packing — the whole stream was shorter than one packed
        # block. Check the per-source "yielded 0 usable examples" warnings above.
        epoch_saw_batch = epoch_saw_batch or windowed.saw_batch
        last_micro = max(micro_step, windowed.last_micro_step)
        if epoch_saw_batch:
            expected = total_steps // max(1, config.train.epochs) * grad_accum
            logger.info(
                f"Epoch {epoch + 1} ended after {last_micro + 1} micro-batch(es) per rank "
                f"(the LR schedule planned ~{expected})"
            )
        if not epoch_saw_batch and global_step == 0:
            raise RuntimeError(
                "Data pipeline produced 0 batches — nothing to train on. "
                "Check each data source's field/format/split (see any 'yielded 0 usable "
                "examples' warnings above). With data.packing=true, also confirm the total "
                "token count exceeds one packed block (data.max_seq_length)."
            )

        if stopped_by_user or (config.train.max_steps > 0 and global_step >= config.train.max_steps):
            break

    # ── Finish ────────────────────────────────────────────────────────────
    total_time = time.perf_counter() - t_start
    logger.info(f"Done. {global_step} steps in {total_time:.1f}s")
    run["phase"] = "finishing"
    # Every rank ends its loop at the same step (_lockstep), so each one gets here. Before the final save and
    # evaluation: they keep rank 0 longer than the others.
    tokens_all, trained_all = tokens_total, trained_tokens_total / (input_replicas if pipe is not None else 1)
    if world_size > 1 and dist.is_initialized():
        totals = torch.tensor([tokens_all, trained_all], device=device, dtype=torch.float64)
        dist.all_reduce(totals, op=dist.ReduceOp.SUM)
        tokens_all, trained_all = totals.tolist()

    gc_ctrl.cleanup()

    # Apply EMA weights before final save (if enabled)
    if _ema is not None:
        logger.info("Applying EMA weights for final save (better generalization)")
        _ema.apply_to_model()

    if plugin_mgr:
        plugin_mgr.on_train_end(model)
    if config.train.save_final:
        with _phase(run, "saving the final model", "progress"), _averaged_weights():
            save_final(
                model,
                tokenizer,
                config.train.output_dir,
                is_fsdp,
                export=_export_to(Path(config.train.output_dir) / "final"),
            )
    if _async_eval is not None:  # the final evaluation, waited for up to eval_tasks.final_timeout_s
        last = Path(config.train.output_dir) / f"step-{global_step}"
        final = (
            Path(config.train.output_dir) / "final" if config.train.save_final else (last if last.is_dir() else None)
        )
        named = _served_weights() if _async_eval.transport == "push" else None
        with _phase(run, "waiting for the evaluator", "progress"):
            finished = list(_async_eval.finish(global_step, str(final) if final else None, named))
        for evaluated, results in finished:
            tracker.log({f"eval/{k}": v for k, v in results.items()}, step=evaluated)
    tracker.log(
        {"train/total_steps": global_step, "train/total_time_s": total_time, "train/tokens_total": tokens_total},
        step=global_step,
    )
    steps = f"{global_step:,} of {approx}{total_steps:,}"
    if global_step < total_steps:
        steps += " (the data ended first)"
    if _spike_detector is not None:
        steps += f", {_spike_detector.spikes_detected:,} updates skipped by spike detection"
    since = f" since step {start_step:,}" if start_step > 0 else ""
    over = ", over all ranks" if world_size > 1 else ""
    out = Path(config.train.output_dir)
    ended = [
        (
            "finished",
            f"{runlog.now()}, {duration(time.monotonic() - run['started'])} in all, {duration(total_time)} training",
        ),
        ("steps", steps),
        ("tokens", f"{tokens_all:,.0f} read, {trained_all:,.0f} trained on{over}{since}"),
    ]
    if first_loss is not None:
        ended.append(("loss", f"{first_loss:.4f} (first logged{since}) -> {last_loss:.4f} (last logged)"))
        if ends := loss_ends.describe():
            ended.append(("mean loss", ends))
    if done := updates.total():
        ended.append(("gradients", done))
    if _best_tracker is not None and _best_tracker.best_step >= 0:
        best_step = _best_tracker.best_step
        ended.append(("best eval", f"{_best_tracker.best_loss:.4f} at step {best_step:,} -> {out / 'best' / 'model'}"))
    if last_eval is not None:
        gap = global_step - last_eval[0]
        note = f", {gap:,} steps before the end" if gap else ""
        ended.append(("last eval", f"{last_eval[1]:.4f} at step {last_eval[0]:,}{note}"))
        if against := evaluations.last_against_best():
            ended.append(("last eval", against))
    if peak_gb is not None and device.type == "cuda":
        ended.append(("memory", _memory_fact(peak_gb, device)))
    if where_time := spent.describe(total_time, "steps"):
        ended.append(("time", where_time))
    ended.append(("checkpoint", run["checkpoint"] or "none"))
    ended.append(
        ("final model", str(out / "final") if config.train.save_final else "not saved (train.save_final: false)")
    )
    if config.train.save_final:
        ended.append(("next", f"pgs eval --model {shlex.quote(str(out / 'final'))} --suite core"))
    runlog.summary(logger, "end", ended)
    return TrainResult(
        output_dir=config.train.output_dir,
        global_step=global_step,
        steps_this_run=max(0, global_step - start_step),
        total_time_s=total_time,
        tokens_total=int(tokens_total),
        metrics=dict(tracker.latest),
        best_eval_loss=_best_tracker.best_loss if _best_tracker is not None and _best_tracker.best_step >= 0 else None,
        best_step=_best_tracker.best_step if _best_tracker is not None and _best_tracker.best_step >= 0 else None,
    )


# ── Helpers ───────────────────────────────────────────────────────────────────


def _count(n: int) -> str:
    return f"{n / 1e9:.2f}B" if n >= 1e9 else f"{n / 1e6:.2f}M"


def _objective(config: Config) -> str:
    """What the run optimizes, for the log."""
    if config.dpo.enabled:
        return f"DPO ({config.dpo.loss_type})"
    if config.distill.enabled:
        return f"off-policy distillation ({config.distill.divergence})"
    if config.plugins.pre_rl:
        return "SFT (pre_rl)"
    if gated := next((o for o in GATED_OBJECTIVES if getattr(config.plugins, o)), None):
        return f"SFT ({gated})"
    return "SFT"


def _schedule_fact(config: Config) -> str:
    t = config.train
    clip = f"gradients clipped at {t.max_grad_norm:g}" if t.max_grad_norm > 0 else "no clipping"
    return f"{t.lr_scheduler}, warm-up {t.warmup_ratio:.0%} of the steps, weight decay {t.weight_decay:g}, {clip}, seed {t.seed}"


def _eval_fact(batches: list | None, pairs, sources) -> str:
    """How much the evaluation loss rests on; the rows are the same at every evaluation."""
    if pairs is not None:
        return f"{sum(b['input_ids'].size(0) // 2 for b in pairs.batches):,} pairs"
    named = [("", batches or [])] if sources is None else [(f"{s['name']} ", s["batches"]) for s in sources.sources]
    said = [
        f"{name}{sum(b['input_ids'].size(0) for b in rows):,} rows, "
        f"{sum(int((b['labels'] != IGNORE_INDEX).sum()) for b in rows):,} trained tokens"
        for name, rows in named
    ]
    return "; ".join(said) + "; eval_se is the standard error over the batches"


def _eval_error(metrics: dict) -> str:
    """At the end of a step line with an evaluation: its standard error, the change since the last one on the same
    rows with the error of that change, and what DPO is about."""
    names = {"eval/loss_se": "eval_se", "eval/loss_change": "eval_change", "eval/loss_change_se": "eval_change_se",
             "eval/rewards/accuracies": "eval_acc", "eval/rewards/margins": "eval_margin"}  # fmt: skip
    return "".join(f" {name}={metrics[key]:.4f}" for key, name in names.items() if key in metrics)


def _memory_fact(peak_gb: float, device: torch.device) -> str:
    peak_gb = max(peak_gb, torch.cuda.max_memory_allocated(device) / 1e9)
    total = torch.cuda.get_device_properties(device).total_memory / 1e9
    return f"peak {peak_gb:.1f} GB allocated of {total:.1f} ({1 - peak_gb / total:.0%} free), {torch.cuda.memory_reserved(device) / 1e9:.1f} GB reserved now"


def _data_fact(config: Config, in_memory_data=None, *, manual: bool = False) -> str:
    """Where the rows come from and what shape they get, for the log."""
    data = config.data
    if manual and in_memory_data is None:
        return "manual (caller-supplied batches)"
    if in_memory_data is not None:
        n = f" ({len(in_memory_data):,} rows)" if hasattr(in_memory_data, "__len__") else ""
        name = f"in-memory{n}"
    elif data.pretokenize:
        name = f"pre-tokenized in {data.pretokenize_path}"
    elif data.sources:
        names = [str(source.get("dataset", "?")) for source in data.sources]
        name = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")
    else:
        file = f"{data.dataset}{runstats.file_fact(data.dataset)}"
        name = f"prepared in {config.preprocess.output_dir}" if config.preprocess.enabled else file
    return f"{name}, up to {data.max_seq_length:,} tokens a sequence{', packed' * bool(data.packing)}"


def _enable_async_tp(tp) -> None:
    """parallel.async_tp: inductor splits each tensor-parallel all-gather / reduce-scatter and the matmul next to it
    into chunks over symmetric memory, so communication overlaps compute (torch's micro-pipelined TP, as
    torchtitan's enable_async_tensor_parallel). Takes effect in the compiled layers."""
    import torch._inductor.config as inductor_config

    inductor_config._micro_pipeline_tp = True
    try:
        from torch.distributed._symmetric_memory import enable_symm_mem_for_group

        enable_symm_mem_for_group(tp.group.group_name)
    except (ImportError, AttributeError):  # newer torch: symmetric memory needs no per-group opt-in
        pass
    logger.info("Async tensor parallel: micro-pipelined all-gather / reduce-scatter matmuls (compiled layers)")


def _ensure_pretokenized(cache_dir, fingerprint: str, materialize, wait_s: float = 60.0) -> None:
    """The pre-tokenized cache, valid and readable on every rank when this returns. Rank 0 builds it with
    `materialize(reason)` when it is missing or stale.

    Rank 0 alone decides, and every rank waits at the same barrier. Ranks reach this point at different
    times (model loading), so a rank checking for itself could arrive after rank 0 finished building,
    find a valid cache and skip the barrier the others are in: every later collective would then pair
    up one step out of line. The other ranks check after the barrier (retrying for `wait_s` seconds: a
    network filesystem can show a new file on another node late); a rank that still cannot read the
    cache means the path is not shared between the nodes, and every rank raises together."""
    main = is_main()
    if main:
        valid, reason = pretokenized_cache_valid(cache_dir, fingerprint)
        if valid:
            logger.info(f"  Pre-tokenized cache: reusing {cache_dir} (fingerprint match)")
        else:
            materialize(reason)
    barrier()
    readable = True
    if not main:
        deadline = time.monotonic() + wait_s
        while not (readable := pretokenized_cache_valid(cache_dir, fingerprint)[0]) and time.monotonic() < deadline:
            time.sleep(1.0)
    seen = rank_values(readable)
    if not all(seen):
        missing = [r for r, ok in enumerate(seen) if not ok]
        raise ConfigError(
            f"The pre-tokenized cache {cache_dir} written by rank 0 is not readable on rank(s) "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}: data.pretokenize_path must be on a filesystem "
            "shared by every node."
        )


def _resolve_resume(config: Config) -> str | None:
    """The checkpoint to resume from (train.resume_from; "auto": the latest complete one), the same on
    every rank: rank 0 picks it, and every rank must see what rank 0 sees. A rank that looked for itself and
    found another checkpoint, or none (an output directory that is not shared between the nodes), would
    start from another step and run other collectives than the rest."""
    resume_path = config.train.resume_from
    if resume_path == "auto" and is_main():
        resume_path = find_latest_checkpoint(config.train.output_dir)
        if resume_path:
            logger.info(
                f"Resuming from {resume_path} (train.resume_from: auto, the default; set it to null to start fresh)"
            )
        else:
            logger.info("train.resume_from: auto: no checkpoint in train.output_dir, starting fresh")
    resume_path = main_value(resume_path) or None
    if resume_path:
        seen = rank_values((Path(resume_path) / TRAINING_META_FILE).exists())
        if len(set(seen)) > 1:
            missing = [r for r, ok in enumerate(seen) if not ok]
            raise ConfigError(
                f"Checkpoint {resume_path} is not visible on rank(s) {missing[:8]}{' ...' if len(missing) > 8 else ''}: "
                "train.output_dir (and train.resume_from) must be on a filesystem shared by every node."
            )
    return resume_path


def _warn_stream_change(config: Config, meta: dict) -> bool:
    """Warn when a run with raw text resumes from a checkpoint written before raw-text documents got an
    end-of-document token and mix epochs counted every chunk: the saved position and the remaining
    schedule were counted on another stream. Returns whether it warned."""
    from palingenesis.checkpoint import DATA_STREAM_VERSION

    raw_text = any(isinstance(s, dict) and s.get("mode") == "pretrain" for s in config.data.sources)
    if not (raw_text or config.data.pretrain_replay_dataset) or meta.get("data_stream", 1) >= DATA_STREAM_VERSION:
        return False
    logger.warning(
        "This checkpoint was written by a version in which raw-text documents had no end-of-document token and "
        "an epoch counted one sequence per row. The stream differs now (append_eos, every chunk of a document, "
        "replay drawn alongside the target), so the position resumed in the epoch is not the one the run stopped "
        "at, and an epoch-sized schedule has another length. Set `append_eos: false` on the raw-text sources to "
        "keep the old tokens, and fix the run length with train.max_steps."
    )
    return True


def _rescale_resume_position(start_micro: int, saved_ranks: int | None, data_ranks: int) -> int:
    """The micro-batches to skip in the resumed epoch when the number of data-parallel ranks changed since
    the checkpoint: each rank now reads another share of the data, so the same position in the epoch is
    another count per rank."""
    if not saved_ranks or saved_ranks == data_ranks:
        return start_micro
    rescaled = round(start_micro * saved_ranks / data_ranks)
    logger.warning(
        f"The checkpoint was saved with {saved_ranks} data-parallel rank(s) and resumes on {data_ranks}: the "
        f"position in the epoch is rescaled ({start_micro} -> {rescaled} micro-batches per rank), the ranks read "
        "other shards than before (some rows repeat, some are skipped this epoch), and the effective batch size "
        "changes with the rank count unless train.gradient_accumulation_steps is adjusted."
    )
    return rescaled


def _log_prepared_meta(output_dir: str):
    """Log provenance of the prepared dataset (model/strategy/counts) if available."""
    import json
    from pathlib import Path

    from palingenesis.prepare import PREPARED_META

    meta_path = Path(output_dir) / PREPARED_META
    if not meta_path.exists():
        return
    try:
        meta = json.loads(meta_path.read_text())
        logger.info(
            f"  Prepared with model={meta.get('model')} strategy={meta.get('strategy')} "
            f"samples={meta.get('num_samples')} source={meta.get('source_dataset')}"
        )
    except Exception:
        pass


PLUGIN_STATE_FILE = "plugins.pt"


def _check_plugin_paths(config: Config, plugin_mgr: PluginManager) -> None:
    """Refuse plugin hooks the configured training path cannot run."""
    losses = [PluginManager._name(p) for p in plugin_mgr.implementing("loss")]
    if losses:
        unsupported = [
            name
            for name, on in (
                ("memory.seco", config.memory.seco),
                ("dpo.enabled", config.dpo.enabled),
                ("plugins.pre_rl", config.plugins.pre_rl),
                ("memory.gradient_release", config.memory.gradient_release),
            )
            if on
        ]
        if unsupported:
            raise PluginError(
                f"plugin(s) {losses} add loss terms, which {', '.join(unsupported)} cannot take: "
                "those paths run their own backward. Use on_before_optimizer_step for gradient-level terms."
            )
    steps = plugin_mgr.implementing("on_before_optimizer_step") + plugin_mgr.implementing("on_after_optimizer_step")
    if steps and config.memory.gradient_release:
        raise PluginError(
            "optimizer-step plugin hooks do not run under memory.gradient_release (steps inside backward)"
        )


def _dp_world_size(mesh) -> int:
    """Ranks that hold different data (FSDP's data-parallel dimension, including 3-D HSDP+CP)."""
    if mesh is None:
        return 1
    names = mesh.mesh_dim_names or ()
    if "dp_replicate" in names and "dp_shard" in names:
        return mesh["dp_replicate"].size() * mesh["dp_shard"].size()
    return mesh["dp"].size() if "dp" in names else mesh.size()


def _is_aux(name: str) -> bool:
    from palingenesis.distill.distiller import AUX_MODULE

    return name.startswith(AUX_MODULE + ".") or f".{AUX_MODULE}." in name


def _save_plugin_state(plugin_mgr: PluginManager, output_dir: str, step: int) -> None:
    from pathlib import Path

    state = plugin_mgr.state_dict()
    if not is_main() or not any(state.values()):
        return
    path = Path(output_dir) / f"step-{step}"
    path.mkdir(parents=True, exist_ok=True)
    torch.save(state, path / PLUGIN_STATE_FILE)


def _load_plugin_state(plugin_mgr: PluginManager, checkpoint_dir: str) -> None:
    from pathlib import Path

    path = Path(checkpoint_dir) / PLUGIN_STATE_FILE
    if path.exists():
        plugin_mgr.load_state_dict(torch.load(path, map_location="cpu", weights_only=False))
        logger.info(f"Plugin state restored from {path}")
    elif any(p.overrides("state_dict") for p in plugin_mgr):
        logger.warning(f"No plugin state in {checkpoint_dir}: plugins resume from their initial state")


TRAINER_EXTRAS_FILE = "trainer_extras.pt"


def _trainer_extras_path(checkpoint_dir: Path, is_fsdp: bool) -> Path:
    if is_fsdp and dist.is_initialized() and dist.get_world_size() > 1:
        return checkpoint_dir / f"trainer_extras_rank{dist.get_rank()}.pt"
    return checkpoint_dir / TRAINER_EXTRAS_FILE


def _save_trainer_extras(output_dir: str, step: int, ema, hyperball, mona, *, is_fsdp: bool = False) -> None:
    if ema is None and hyperball is None and mona is None:
        return
    if not (is_fsdp and dist.is_initialized() and dist.get_world_size() > 1) and not is_main():
        return
    state: dict = {}
    if ema is not None:
        state["ema"] = ema.state_dict()
    if hyperball is not None:
        state["hyperball"] = hyperball.wrapper_state_dict()
    if mona is not None:
        state["mona"] = mona.state_dict()
    if not state:
        return
    ckpt_dir = Path(output_dir) / f"step-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(state, _trainer_extras_path(ckpt_dir, is_fsdp))


def _load_trainer_extras(checkpoint_dir: str, ema, hyperball, mona, *, is_fsdp: bool = False) -> None:
    if ema is None and hyperball is None and mona is None:
        return
    path = _trainer_extras_path(Path(checkpoint_dir), is_fsdp)
    if not path.exists():
        return
    state = torch.load(path, map_location="cpu", weights_only=False)
    if ema is not None and "ema" in state:
        ema.load_state_dict(state["ema"])
    if hyperball is not None and "hyperball" in state:
        hyperball.load_wrapper_state_dict(state["hyperball"])
    if mona is not None and "mona" in state:
        mona.load_state_dict(state["mona"])
    logger.info(f"Trainer wrapper state restored from {path} ({', '.join(sorted(state))})")


def _prepare_dpo_packing(config: Config, model, ref_model, device, router_balancer, plugin_mgr):
    """dpo.packing varlen / tree: the policy and the reference model checked and their layers routed for packed
    rows (palingenesis.tree_packing.prepare_model; on a GPU the flash tree attention is checked against its exact
    reference once). Returns their PackingSupports; ConfigError for what packed rows cannot run exactly."""
    from palingenesis.tree_packing import PackingError, prepare_model

    mode = config.dpo.packing
    if router_balancer is not None:
        raise ConfigError(
            f"dpo.packing {mode} on an MoE model: the router balancing losses are not laid out on packed preference "
            "rows. Use dpo.packing padded."
        )
    if plugin_mgr and plugin_mgr.implementing("loss"):
        raise ConfigError(
            f"dpo.packing {mode} with a plugin loss term: plugins read padded [rows, tokens] hidden states, a packed "
            "row is [1, packed tokens]. Use dpo.packing padded."
        )
    try:
        supports = prepare_model(model, device), (prepare_model(ref_model, device) if ref_model is not None else None)
    except PackingError as error:
        raise ConfigError(f"dpo.packing {mode}: {error} Use dpo.packing padded.") from error
    if torch.device(device).type == "cuda" and not config.train.bf16:
        logger.warning(
            f"dpo.packing {mode} without train.bf16: packed attention has no flash kernel in fp32 and runs on an "
            "explicit [N, N] mask (a reference path: memory grows with the packed tokens squared)."
        )
    logger.info(
        f"DPO packing: {mode} (one packed row per micro-batch"
        + ("; every pair's shared prefix forwarded once, by the policy and the reference)" if mode == "tree" else ")")
    )
    return supports


def _on_device(dataloader, device):
    """Batches moved to `device` (no CUDA stream: the CPU path of the tests)."""
    for batch in dataloader:
        yield {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def _flatten_rows(t: torch.Tensor) -> torch.Tensor:
    """A per-token [B, T, ...] field in the layout of a flattened packed batch: [1, B*T, ...]."""
    return t.reshape(1, -1, *t.shape[2:])


def _teacher_packed_inputs(
    distiller, input_ids, position_ids, student_flatten: bool, config: Config, batch: dict | None = None
) -> dict:
    """Per online teacher whose packed layout differs from the student's (a flattened row for one, not
    the other): its own (input_ids, forward kwargs). Flattening keeps the token order, so the trained
    rows' flat indices are the same. `batch`: for its images (palingenesis.multimodal)."""
    out = {}
    for name, teacher in distiller.online.items():
        attn = teacher.spec.attn_implementation or config.model.attn_implementation
        flatten = accelerator.is_flash_varlen(attn) or has_linear_attention(teacher.model)
        if flatten != student_flatten:
            packed = PackedBatch.build(input_ids, torch.zeros_like(input_ids), position_ids, flatten, attn)
            out[name] = (packed.input_ids, multimodal.forward_kwargs(batch or {}, packed.forward_kwargs, flatten))
    return out


def _compile_layers(
    model: torch.nn.Module,
    backend: str = "inductor",
    mode: str = "default",
    dynamic: bool | None = None,
):
    """Compile each transformer layer individually (delegates to `palingenesis.kernels.compile_layers`)."""
    from palingenesis.kernels import compile_layers

    return compile_layers(model, backend=backend, mode=mode, dynamic=dynamic)


def _cce_supported(matmul_precision: str) -> bool:
    """Whether Cut Cross-Entropy's kernels compile on this GPU (AMD: see accelerator.cce_support);
    logs why when they do not."""
    ok, reason = accelerator.cce_support(matmul_precision)
    if not ok:
        logger.warning(reason)
    return ok


def _get_lm_head(model: torch.nn.Module):
    """The output head: lm_head plus the model's logit transform, if any
    (Cohere's logit_scale, Gemma's final soft-capping, ...; see palingenesis.logits)."""
    return output_head(model)


def _backbone(model: torch.nn.Module) -> torch.nn.Module:
    return backbone_of(model)


def _get_hidden_states(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs,
) -> torch.Tensor:
    """Hidden states from the model backbone (before lm_head). Extra keyword arguments
    (packed-sequence boundaries) go to the forward. FSDP-safe (see final_hidden_states)."""
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    return final_hidden_states(model, input_ids, attention_mask, **kwargs)


def _grad_norm(model: torch.nn.Module) -> float:
    norm = clip_or_measure_grad_norm_(model.parameters(), 0.0)
    if hasattr(norm, "full_tensor"):
        norm = norm.full_tensor()
    return float(norm.item())


def _chunked_ce_sum(
    logits: torch.Tensor,
    labels: torch.Tensor,
    chunk_tokens: int = 2048,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Summed cross-entropy over flattened tokens, computed in token chunks.

    A single full-batch `cross_entropy(logits.view(-1, V).float(), ...)` upcasts
    the entire [B·S, V] logits to fp32 AND materializes an equally large internal
    log-softmax — ~20GB of transient fp32 at seq 4096 / 150K vocab, which OOMs
    eval even though the (chunked) training step fits. Upcasting only a slice at
    a time bounds the peak to chunk_tokens×V. Returns a scalar tensor (the sum);
    identical to the one-shot result up to fp accumulation order.
    """
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_labels = labels.reshape(-1)
    n_tokens = flat_labels.size(0)

    total = flat_logits.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tokens, chunk_tokens):
        end = min(start + chunk_tokens, n_tokens)
        total = total + F.cross_entropy(
            flat_logits[start:end].float(),
            flat_labels[start:end],
            reduction="sum",
            ignore_index=ignore_index,
        )
    return total


@torch.no_grad()
def _compute_eval_loss(
    model: torch.nn.Module,
    eval_batches: list[dict[str, torch.Tensor]],
    device: torch.device,
    dtype: torch.dtype,
    bf16: bool,
    cp: ContextParallel | None = None,
    tp=None,
    per_batch: list[tuple[float, int]] | None = None,
) -> float:
    """Compute average CE loss over pre-collected eval batches. No gradient. per_batch: gets the summed loss and the
    tokens of every batch.

    Under context parallelism every rank of the group scores its slice of each row (as in
    training) and the group sums the slices."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for batch in eval_batches:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = shift_labels(batch["labels"].to(device))
        # images (never with context parallel: Config.validate)
        kwargs = {k: v.to(device) for k, v in multimodal.forward_kwargs(batch, {}).items()}
        right_padded = not bool((attention_mask[:, 1:] > attention_mask[:, :-1]).any())
        if cp is not None and right_padded:
            seq_len = input_ids.shape[1]
            kwargs["position_ids"] = cp.position_ids(seq_len, input_ids.shape[0], device)
            input_ids, labels = cp.shard(input_ids), cp.shard(labels, pad_value=IGNORE_INDEX)
            attention_mask = None
            cp.activate(seq_len, device)
        if tp is not None:  # the whole (padded) rows in, this rank's slice of the hidden states out
            if not right_padded:
                raise TensorParallelError("tensor parallelism needs right-padded evaluation rows")
            input_ids, labels, attention_mask = tp.pad(input_ids), tp.shard(labels, pad_value=IGNORE_INDEX), None
        try:
            # Logits only at scored positions, in slices (palingenesis.logits): the
            # model's own forward would materialise the full [B, S, V] logits.
            loss, valid = scored_ce_sum(
                model,
                input_ids,
                attention_mask,
                labels,
                dtype,
                autocast=bf16,
                forward_kwargs=kwargs,
                collective=tp is not None,
            )
        finally:
            if cp is not None:
                cp.deactivate()
        if cp is not None and right_padded:
            loss, valid = cp.all_reduce_sum([loss, valid], device)
        if tp is not None:
            loss, valid = tp.all_reduce_sum([loss, valid], device)
        total_loss += loss
        total_tokens += valid
        if per_batch is not None:
            per_batch.append((float(loss), int(valid)))

    model.train()
    return total_loss / max(total_tokens, 1)


# Submodule names of recurrent / linear-attention blocks, for architectures without
# `layer_types` in their config.
_RECURRENT_KEYWORDS = ("linear_attn", "mamba", "ssm", "delta_net", "deltanet", "recurrent")


def _freeze_non_attention_layers(model: torch.nn.Module):
    """Hybrid models: freeze the linear-attention / recurrent layers, train the rest.

    For hybrids (Qwen3.5, Qwen3-Next, Mamba hybrids) where adapting the recurrent
    backbone is reported to be destructive (arxiv:2604.22127), only the attention
    pathway is adapted. With `layer_types` in the config (Qwen3.5: "linear_attention"
    / "full_attention" per layer), every parameter of a linear-attention layer is frozen
    except its input/post-attention layer norms; full-attention layers, embeddings,
    the final norm and the head stay trainable. Without `layer_types`, parameters of
    submodules named like a recurrent block (linear_attn, mamba, ssm, ...) are frozen.
    It only freezes: a parameter frozen earlier (a plugin's frozen base weights) stays frozen.
    """
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    layer_types = list(getattr(config, "layer_types", None) or [])
    attention_types = {"full_attention", "sliding_attention", "chunked_attention", "attention"}

    frozen_count = trainable_count = matched = 0
    for name, param in model.named_parameters():
        match = re.search(r"layers\.(\d+)\.([^.]+)", name)
        if match and layer_types and int(match.group(1)) < len(layer_types):
            idx, submodule = int(match.group(1)), match.group(2)
            freeze = layer_types[idx] not in attention_types and not submodule.endswith("norm")
        else:
            freeze = any(k in name.lower() for k in _RECURRENT_KEYWORDS)
        if freeze:
            param.requires_grad = False
            frozen_count += param.numel()
            matched += 1
        elif param.requires_grad:
            trainable_count += param.numel()
        else:
            frozen_count += param.numel()

    total = frozen_count + trainable_count
    if matched == 0:
        logger.warning(
            "train.freeze_non_attention: this model has no linear-attention or recurrent layers; nothing was frozen."
        )
        return
    logger.info(
        f"Hybrid freeze: {trainable_count:,} trainable ({100 * trainable_count / total:.1f}%), "
        f"{frozen_count:,} frozen ({100 * frozen_count / total:.1f}%)"
    )


def _freeze_embeddings(model: torch.nn.Module):
    """Freeze input token embeddings and output LM head (both tied and untied).

    Uses ``is_vocab_param`` plus ``get_input_embeddings`` / ``get_output_embeddings`` when available so
    architecture-specific names are covered. Only freezes parameters; parameters frozen earlier stay frozen.
    """
    from palingenesis.merge import is_vocab_param

    vocab_param_ids: set[int] = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        fn = getattr(model, getter, None)
        mod = fn() if callable(fn) else None
        if mod is not None:
            for p in mod.parameters():
                vocab_param_ids.add(id(p))

    frozen_count = trainable_count = matched = 0
    seen: set[int] = set()
    for name, param in model.named_parameters():
        freeze = id(param) in vocab_param_ids or is_vocab_param(name)
        if freeze:
            param.requires_grad = False
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        if freeze:
            frozen_count += param.numel()
            matched += 1
        elif param.requires_grad:
            trainable_count += param.numel()
        else:
            frozen_count += param.numel()

    total = frozen_count + trainable_count
    if matched == 0:
        logger.warning("train.freeze_embeddings: no embedding or LM-head parameters found; nothing was frozen.")
        return
    logger.info(
        f"Embedding freeze: {trainable_count:,} trainable ({100 * trainable_count / total:.1f}%), "
        f"{frozen_count:,} frozen ({100 * frozen_count / total:.1f}%, {matched} vocab tensor(s))"
    )


def main():
    config = Config.from_cli(require_config=True)
    run = {"command": f"pgs train {shlex.join(sys.argv[1:])}"}
    if os.environ.get("RANK", "0") == "0":
        runlog.on_sigterm(logger, lambda: _where(run), lambda: run.get("checkpoint"))
    _run(config, run)


if __name__ == "__main__":  # torchrun
    from palingenesis import terminal
    from palingenesis._entry import ending

    sys.argv[1:] = terminal.take_plain_flag(sys.argv[1:])
    with ending("pgs train", sys.argv[1:]):
        main()
