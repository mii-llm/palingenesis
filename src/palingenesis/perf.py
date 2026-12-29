"""Performance utilities: GC control, prefetch, step timing, auto-tuning.

These are the low-level building blocks that make the training loop FAST.
Each is independently useful and composes with the rest of the system.
"""

import gc
import logging
import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. PREFETCH: Overlap H2D transfer with compute via CUDA streams
# ==============================================================================


class CUDAPrefetcher:
    """Prefetch next batch to GPU while current batch is in forward/backward.

    Uses a separate CUDA stream for H2D copies so PCIe transfer overlaps
    with compute. On long sequences this saves 1-3ms per step (PCIe is the
    bottleneck, not the copy itself).

    Usage:
        prefetcher = CUDAPrefetcher(dataloader, device)
        for batch in prefetcher:
            # batch is already on GPU, transfer was overlapped with previous step
            loss = model(**batch)
            ...
    """

    def __init__(
        self,
        dataloader: DataLoader,
        device: torch.device,
        *,
        keep_cpu: tuple[str, ...] = (),
        cpu_only: tuple[str, ...] = (),
    ):
        self._loader = dataloader
        self._device = device
        self._stream = torch.cuda.Stream(device=device)
        self._keep_cpu = keep_cpu
        self._cpu_only = cpu_only  # not sent to the GPU, nor in the batches given
        self.last_cpu: dict[str, torch.Tensor] = {}

    def __iter__(self):
        iterator = iter(self._loader)
        # Pre-load first batch synchronously
        try:
            raw = next(iterator)
        except StopIteration:
            return

        cpu_cur = {k: raw[k] for k in self._keep_cpu if k in raw} if self._keep_cpu else {}
        # Transfer first batch
        batch = self._to_device(raw)

        for next_raw in iterator:
            cpu_next = {k: next_raw[k] for k in self._keep_cpu if k in next_raw} if self._keep_cpu else {}
            # Start async transfer of next batch on the copy stream
            with torch.cuda.stream(self._stream):
                next_batch = self._to_device(next_raw)

            # Yield current batch (compute happens here on default stream)
            self.last_cpu = cpu_cur
            yield batch

            # Wait for next batch transfer to complete before using it, and tell
            # the allocator the compute stream uses its memory: without that, once
            # the batch is freed the block can be reused by the next copy on the
            # copy stream while queued compute kernels still read it.
            compute = torch.cuda.current_stream(self._device)
            compute.wait_stream(self._stream)
            for v in next_batch.values():
                v.record_stream(compute)
            batch = next_batch
            cpu_cur = cpu_next

        # Yield the last batch
        self.last_cpu = cpu_cur
        yield batch

    def _to_device(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {k: v.to(self._device, non_blocking=True) for k, v in batch.items() if k not in self._cpu_only}


# ==============================================================================
# 3. GARBAGE COLLECTION CONTROL
# ==============================================================================


class GCControl:
    """Explicit garbage collection management to prevent GC stalls.

    Python's GC can pause for 50-100ms at unpredictable intervals during
    training. This is especially bad for distributed training where one
    rank pausing causes all ranks to wait.

    Strategy: disable automatic GC, run manually every N steps on all ranks
    simultaneously (synchronized stall is better than random stalls).

    Usage:
        gc_ctrl = GCControl(gc_every=100)
        for step in training:
            ...
            gc_ctrl.step(step)  # runs GC every 100 steps
    """

    def __init__(self, gc_every: int = 100):
        self.gc_every = gc_every
        self._disabled = False
        self._was_enabled = True

    def disable_auto_gc(self, *, quiet: bool = False):
        """Disable Python's automatic garbage collector, remembering whether it was enabled."""
        if not self._disabled:
            self._was_enabled = gc.isenabled()
        gc.disable()
        self._disabled = True
        if not quiet:
            logger.info(f"Auto GC disabled, manual GC every {self.gc_every} steps")

    def step(self, global_step: int):
        """Run GC if it's time. Call this at the end of each optimizer step."""
        if self._disabled and global_step > 0 and global_step % self.gc_every == 0:
            gc.collect()

    def cleanup(self):
        """Restore Python's automatic GC to its state before `disable_auto_gc`."""
        if self._disabled:
            if self._was_enabled:
                gc.enable()
            self._disabled = False


# ==============================================================================
# 2. STEP TIMING BREAKDOWN
# ==============================================================================


@dataclass(slots=True)
class StepTiming:
    """Timing breakdown for a single optimizer step."""

    data_load_ms: float = 0.0
    h2d_transfer_ms: float = 0.0
    forward_ms: float = 0.0
    backward_ms: float = 0.0
    grad_clip_ms: float = 0.0
    optimizer_ms: float = 0.0
    total_ms: float = 0.0


class StepTimer:
    """Instruments the training step to find bottlenecks.

    Reports time spent in each phase. When enabled, adds ~0.1ms overhead
    per step due to CUDA synchronization for accurate timing.

    Usage:
        timer = StepTimer(enabled=True, log_every=50)

        timer.mark("data_load")
        batch = next(dataloader)
        timer.mark("h2d_transfer")
        batch = batch.to(device)
        timer.mark("forward")
        loss = model(**batch)
        timer.mark("backward")
        loss.backward()
        timer.mark("grad_clip")
        clip_grad_norm_(...)
        timer.mark("optimizer")
        optimizer.step()
        timer.end_step(global_step)
    """

    def __init__(self, enabled: bool = False, log_every: int = 50):
        self.enabled = enabled
        self.log_every = log_every
        self._marks: list[tuple[str, float]] = []
        self._history: deque[StepTiming] = deque(maxlen=log_every)

    def mark(self, phase: str):
        """Mark the START of a phase."""
        if not self.enabled:
            return
        torch.cuda.synchronize()  # Needed for accurate GPU timing
        self._marks.append((phase, time.perf_counter()))

    def end_step(self, global_step: int) -> StepTiming | None:
        """End the current step, compute timing breakdown."""
        if not self.enabled or len(self._marks) < 2:
            self._marks.clear()
            return None

        torch.cuda.synchronize()
        end_time = time.perf_counter()

        timing = StepTiming()
        for i in range(len(self._marks) - 1):
            phase = self._marks[i][0]
            duration_ms = (self._marks[i + 1][1] - self._marks[i][1]) * 1000
            setattr(timing, f"{phase}_ms", duration_ms)

        # Last phase to end
        last_phase = self._marks[-1][0]
        last_duration = (end_time - self._marks[-1][1]) * 1000
        setattr(timing, f"{last_phase}_ms", last_duration)

        timing.total_ms = (end_time - self._marks[0][1]) * 1000
        self._history.append(timing)
        self._marks.clear()

        # Log periodically
        if global_step % self.log_every == 0 and self._history:
            self._log_summary(global_step)

        return timing

    def _log_summary(self, step: int):
        """Log average timing breakdown."""
        n = len(self._history)
        avg = StepTiming()
        for t in self._history:
            avg.data_load_ms += t.data_load_ms / n
            avg.h2d_transfer_ms += t.h2d_transfer_ms / n
            avg.forward_ms += t.forward_ms / n
            avg.backward_ms += t.backward_ms / n
            avg.grad_clip_ms += t.grad_clip_ms / n
            avg.optimizer_ms += t.optimizer_ms / n
            avg.total_ms += t.total_ms / n

        logger.info(
            f"[step {step}] Timing (avg {n} steps): "
            f"data={avg.data_load_ms:.1f}ms "
            f"h2d={avg.h2d_transfer_ms:.1f}ms "
            f"fwd={avg.forward_ms:.1f}ms "
            f"bwd={avg.backward_ms:.1f}ms "
            f"clip={avg.grad_clip_ms:.1f}ms "
            f"optim={avg.optimizer_ms:.1f}ms "
            f"total={avg.total_ms:.1f}ms"
        )


# ==============================================================================
# 7. ADAPTIVE CHUNKED LOSS AUTO-TUNING
# ==============================================================================


def auto_num_chunks(
    seq_len: int,
    vocab_size: int,
    batch_size: int = 1,
    available_memory_gb: float | None = None,
    target_chunk_memory_gb: float = 1.0,
) -> int:
    """Automatically determine optimal num_chunks for chunked CE loss.

    Heuristic: each chunk's logit tensor should fit in `target_chunk_memory_gb`.
    Fewer chunks = faster (less loop overhead), more chunks = less peak memory.

    Args:
        seq_len: Maximum sequence length
        vocab_size: Model vocabulary size
        batch_size: Per-device batch size
        available_memory_gb: Available GPU memory (auto-detected if None)
        target_chunk_memory_gb: Target memory per chunk's logit tensor

    Returns:
        Optimal number of chunks (minimum 1, maximum 64)
    """
    # Logit tensor size for full sequence: B * S * V * 4 bytes (float32)
    full_logit_bytes = batch_size * seq_len * vocab_size * 4
    full_logit_gb = full_logit_bytes / 1e9

    # If full logits fit in target, no chunking needed
    if full_logit_gb <= target_chunk_memory_gb:
        return 1

    # Number of chunks to keep each chunk under target
    import math

    num_chunks = math.ceil(full_logit_gb / target_chunk_memory_gb)

    # Clamp to reasonable range
    num_chunks = max(1, min(64, num_chunks))

    # Round up to nearest power of 2 for even splitting
    num_chunks = 2 ** math.ceil(math.log2(num_chunks))

    return min(num_chunks, 64)


# ==============================================================================
# 5. DYNAMIC MAX-TOKENS BATCHING (token-budget collation)
# ==============================================================================


class MaxTokensBatcher:
    """Collate samples into batches by token budget instead of fixed count.

    Instead of always taking N samples per batch (wasting compute on padding),
    this fills batches up to a maximum token count. Short sequences get packed
    together, long sequences get their own batch.

    This maximizes GPU utilization for variable-length agentic data where
    sequences range from 100 to 8000+ tokens.

    Usage:
        batcher = MaxTokensBatcher(max_tokens=8192, pad_id=0)
        dataloader = DataLoader(dataset, batch_size=1, collate_fn=batcher)
        # Actually returns variable-size batches based on token budget
    """

    def __init__(self, max_tokens: int, pad_id: int = 0, max_batch_size: int = 32):
        self.max_tokens = max_tokens
        self.pad_id = pad_id
        self.max_batch_size = max_batch_size

    def __call__(self, samples: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        """Collate a list of pre-fetched samples into a token-budget batch.

        Note: This works best with batch_size=1 in the DataLoader (each
        sample is individually yielded), then this collator groups them.
        For simplicity with standard DataLoader, we pad normally but sort
        by length to minimize padding waste.
        """
        # Sort by length (longest first) to minimize padding
        samples = sorted(samples, key=lambda x: x["input_ids"].size(0), reverse=True)

        IGNORE_INDEX = -100
        max_len = samples[0]["input_ids"].size(0)  # Longest after sort

        ids, masks, labels = [], [], []
        for item in samples:
            seq_len = item["input_ids"].size(0)
            pad_len = max_len - seq_len
            ids.append(torch.cat([item["input_ids"], torch.full((pad_len,), self.pad_id, dtype=torch.long)]))
            masks.append(torch.cat([item["attention_mask"], torch.zeros(pad_len, dtype=torch.long)]))
            labels.append(torch.cat([item["labels"], torch.full((pad_len,), IGNORE_INDEX, dtype=torch.long)]))

        return {
            "input_ids": torch.stack(ids),
            "attention_mask": torch.stack(masks),
            "labels": torch.stack(labels),
        }


# ==============================================================================
# EMA: EXPONENTIAL MOVING AVERAGE OF WEIGHTS (TMLR 2024, arxiv:2411.18704)
# ==============================================================================


class ModelEMA:
    """Exponential Moving Average of model weights for better generalization.

    From TMLR 2024 (2411.18704): EMA models generalize better, are more robust
    to noisy data, and have better calibration.

    MEMORY-EFFICIENT: Shadow weights stored on CPU in fp16.
    Only loaded to GPU at the end for the final save.
    Per-step update cost: one CPU lerp per parameter (negligible).

    For an 8B model: ~16 GB CPU RAM, 0 GPU memory overhead.

    Usage:
        ema = ModelEMA(model, decay=0.999)
        for step in training:
            optimizer.step()
            ema.update()
        # At end: copy EMA weights to model before saving
        ema.apply_to_model()
        save_model(model)
    """

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.decay = decay
        self._model = model
        # Shadow parameters stored on CPU in fp32 — ALWAYS cloned to decouple from model
        self._shadow: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self._shadow[name] = p.data.detach().float().cpu().clone()
        self._step = 0
        size_mb = sum(t.numel() * 4 for t in self._shadow.values()) / 1e6
        logger.info(f"ModelEMA enabled (decay={decay}, {len(self._shadow)} params, {size_mb:.0f} MB on CPU)")

    @torch.no_grad()
    def update(self):
        """Update EMA shadow weights on CPU. Zero GPU memory cost."""
        self._step += 1
        decay = min(self.decay, 1 - 1 / (self._step + 1))

        for name, p in self._model.named_parameters():
            if name in self._shadow and p.requires_grad:
                # Move current weights to CPU, lerp with shadow, keep on CPU. Transfer first, upcast
                # there: .float() on the device would allocate an fp32 copy of a half-precision
                # weight on the GPU and send twice the bytes.
                current = p.data.cpu().float()
                self._shadow[name].lerp_(current, 1 - decay)

    @torch.no_grad()
    def apply_to_model(self):
        """Copy EMA weights into the model (for saving). Loads from CPU."""
        for name, p in self._model.named_parameters():
            if name in self._shadow:
                p.data.copy_(self._shadow[name].to(dtype=p.dtype, device=p.device))

    @property
    def num_params(self) -> int:
        return len(self._shadow)

    def state_dict(self) -> dict[str, Any]:
        """Serialize EMA step counter and CPU shadow weights for checkpoint resume."""
        return {
            "step": self._step,
            "shadow": {name: tensor.detach().cpu() for name, tensor in self._shadow.items()},
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore EMA step counter and shadow weights from a checkpoint."""
        self._step = int(state.get("step", 0))
        saved = state.get("shadow", {})
        for name, tensor in saved.items():
            if name in self._shadow:
                self._shadow[name].copy_(tensor.to(dtype=self._shadow[name].dtype, device=self._shadow[name].device))


def _slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    """Spherical linear interpolation between two tensors (flattened).

    Preserves the norm of the result (unlike lerp which shrinks it).
    Falls back to lerp when vectors are nearly parallel (cos > 0.9999).
    """
    a_flat = a.flatten().float()
    b_flat = b.flatten().float()

    a_norm = a_flat.norm()
    b_norm = b_flat.norm()
    if a_norm < 1e-8 or b_norm < 1e-8:
        return a.lerp(b, t)

    cos_omega = (a_flat @ b_flat) / (a_norm * b_norm)
    cos_omega = cos_omega.clamp(-1.0, 1.0)

    if cos_omega.abs() > 0.9999:
        # Nearly parallel: lerp is fine (and avoids division by sin(0))
        return a.lerp(b, t)

    omega = torch.acos(cos_omega)
    sin_omega = torch.sin(omega)
    coeff_a = torch.sin((1 - t) * omega) / sin_omega
    coeff_b = torch.sin(t * omega) / sin_omega

    result = (coeff_a * a_flat + coeff_b * b_flat).view_as(a)
    return result.to(a.dtype)


class BaseModelMerge:
    """Periodic merge-back with base model to prevent forgetting.

    From "Soup to Go: Mitigating Forgetting with Model Averaging" (2501.05559):
    Periodically interpolating the training model back toward the base pretrained
    model prevents catastrophic forgetting without needing a data buffer.

    Supports two methods:
      - lerp: linear interpolation (fast, slightly shrinks norms)
      - slerp: spherical interpolation (preserves weight matrix norms)

    SLERP matters when the angle between current and base is large (late training
    or aggressive LR). For small merge_ratio (0.1) the difference is minimal.

    MEMORY-EFFICIENT: Base weights stored on CPU in fp16.
    """

    def __init__(self, model: torch.nn.Module, merge_ratio: float = 0.1, method: str = "lerp"):
        self.merge_ratio = merge_ratio
        self.method = method
        self._model = model
        # Store base weights on CPU in fp16 (half memory of fp32)
        self._base_weights: dict[str, torch.Tensor] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self._base_weights[name] = p.data.half().cpu()
        size_mb = sum(t.numel() * 2 for t in self._base_weights.values()) / 1e6
        logger.info(
            f"BaseModelMerge enabled (ratio={merge_ratio}, method={method}, "
            f"{len(self._base_weights)} params, {size_mb:.0f} MB on CPU)"
        )

    @torch.no_grad()
    def merge_step(self):
        """Merge current model toward base. Loads from CPU per-param (zero GPU overhead)."""
        r = self.merge_ratio
        for name, p in self._model.named_parameters():
            if name in self._base_weights and p.requires_grad:
                base = self._base_weights[name].to(dtype=p.dtype, device=p.device)
                if self.method == "slerp" and p.ndim >= 2:
                    # SLERP: spherical interpolation (preserves weight matrix norms)
                    p.data.copy_(_slerp(p.data, base, r))
                else:
                    # LERP: linear interpolation (standard, slightly shrinks norms)
                    p.data.lerp_(base, r)
                del base


# ==============================================================================
# ADAGC: ADAPTIVE PER-TENSOR GRADIENT CLIPPING (ICML 2026, arxiv:2502.11034)
# ==============================================================================


class AdaGC:
    """Adaptive per-tensor gradient clipping with EMA-based thresholds.

    From ICML 2026 "AdaGC: Enhancing LLM Pretraining Stability via Adaptive
    Gradient Clipping" (2502.11034). Proven to reduce spike scores to ZERO on
    Llama-2 7B, Mixtral 8x1B, ERNIE 10B while improving downstream accuracy.

    Key insight: Global gradient clipping (the standard) has two fundamental
    mismatches:
      1. Temporal: optimal threshold changes over training (decreasing norms)
      2. Spatial: gradient statistics vary hugely across tensors (embeddings vs QKV)

    AdaGC fixes both by maintaining a per-tensor EMA of gradient norms and
    clipping each tensor relative to its own history.

    Algorithm:
      - Warmup phase (t < T_start): use global clipping, initialize per-tensor EMAs
      - After warmup: for each tensor i:
          clip_factor = min(λ_rel * γ_{t-1,i} / ||g_i||, 1.0)
          g_clipped = clip_factor * g_i
          γ_{t,i} = β * γ_{t-1,i} + (1-β) * ||g_clipped||

    Hyperparameters (paper defaults, validated on 7B+ models):
      - β = 0.95 (EMA decay for norm tracking)
      - λ_rel = 1.5 (relative threshold: clip if > 1.5x the EMA)
      - T_start = 1000 (warmup steps using global clip)

    Memory: one float per tensor (negligible — e.g., 400 tensors = 1.6KB).
    Compute: one norm per tensor per step (already computed by global clip).

    Usage:
        adagc = AdaGC(model, lambda_rel=1.5, beta=0.95, warmup_steps=1000)
        for step in training_loop:
            loss.backward()
            adagc.clip(step)  # replaces clip_grad_norm_
            optimizer.step()
    """

    def __init__(
        self,
        model: torch.nn.Module,
        lambda_rel: float = 1.5,
        beta: float = 0.95,
        warmup_steps: int = 1000,
        global_max_norm: float = 1.0,
    ):
        self.lambda_rel = lambda_rel
        self.beta = beta
        self.warmup_steps = warmup_steps
        self.global_max_norm = global_max_norm

        # Per-tensor EMA of clipped gradient norms
        self._ema: dict[str, float] = {}
        # Track named parameters (skip those without grad)
        self._param_names: dict[int, str] = {}
        for name, p in model.named_parameters():
            if p.requires_grad:
                self._param_names[id(p)] = name

        self._step = 0
        self._model = model
        self._total_clips = 0

    def clip(self, step: int | None = None) -> float:
        """Apply AdaGC clipping to all parameter gradients.

        Args:
            step: Current training step. If None, uses internal counter.

        Returns:
            The global gradient norm (before clipping).
        """
        if step is not None:
            self._step = step
        else:
            self._step += 1

        t = self._step
        params = [(n, p) for n, p in self._model.named_parameters() if p.requires_grad and p.grad is not None]

        if not params:
            return 0.0

        # Every tensor's raw (pre-clip) norm, accumulated in fp32, read with ONE host sync: a
        # .float().norm().item() per tensor was an fp32 copy of each gradient and a sync each.
        norms_t = torch.stack([torch.linalg.vector_norm(p.grad, dtype=torch.float32) for _, p in params])
        if hasattr(norms_t, "full_tensor"):  # FSDP2: gradients are DTensors
            norms_t = norms_t.full_tensor()
        norms = norms_t.tolist()
        global_norm = math.sqrt(sum(n * n for n in norms))

        if t < self.warmup_steps:
            # Warmup: use global clip + initialize EMAs from RAW norms (pre-clip)
            for (name, _), grad_norm in zip(params, norms):
                if name not in self._ema:
                    self._ema[name] = grad_norm
                else:
                    # Use max during warmup: gives a conservative (high) baseline
                    # so post-warmup the threshold isn't artificially low
                    self._ema[name] = max(self._ema[name], grad_norm)

            # Now apply global clip (after EMA init from raw norms)
            if self.global_max_norm > 0:
                torch.nn.utils.clip_grad_norm_([p for _, p in params], self.global_max_norm)
        else:
            # Main phase: per-tensor adaptive clipping (no global clip)
            for (name, p), grad_norm in zip(params, norms):
                grad = p.grad.data

                if grad_norm < 1e-12:
                    continue

                ema = self._ema.get(name, grad_norm)
                threshold = self.lambda_rel * ema

                if grad_norm > threshold:
                    # Clip: scale gradient down to threshold
                    scale = threshold / grad_norm
                    grad.mul_(scale)
                    clipped_norm = threshold
                    self._total_clips += 1
                else:
                    clipped_norm = grad_norm

                # Update EMA with clipped norm
                self._ema[name] = self.beta * ema + (1 - self.beta) * clipped_norm

        return global_norm

    @property
    def total_clips(self) -> int:
        """Total number of per-tensor clips applied since init."""
        return self._total_clips


# ==============================================================================
# SPIKE DETECTION (ZClip-inspired adaptive gradient spike detection)
# ==============================================================================


class SpikeDetector:
    """Z-score based gradient spike detection (inspired by ZClip, arxiv:2504.02507).

    Maintains a running mean/variance of gradient norms. When the current norm
    exceeds `z_threshold` standard deviations above the mean, flags it as a spike.

    When a spike is detected, the training loop should SKIP the optimizer update
    (zero gradients and move on). This prevents anomalous batches from corrupting
    model weights.

    Properties:
        - No hyperparameters beyond z_threshold (default 5.0)
        - Adapts automatically to the model's gradient scale
        - First `warmup` steps are never flagged (building statistics)
        - Exponential moving average for fast adaptation

    Usage:
        detector = SpikeDetector(z_threshold=5.0, warmup=50)
        for step in training:
            grad_norm = clip_grad_norm_(...)
            if detector.check(grad_norm):
                optimizer.zero_grad()  # skip this update
                continue
            optimizer.step()
    """

    def __init__(self, z_threshold: float = 5.0, warmup: int = 50, ema_decay: float = 0.99, max_consecutive: int = 10):
        self.z_threshold = z_threshold
        self.warmup = warmup
        self.ema_decay = ema_decay
        # A spike is transient; `max_consecutive` flagged steps in a row mean the gradient
        # scale itself changed. The statistics (updated only with non-spike steps) would
        # then flag every remaining step and silently stop training, so they restart.
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.mean = 0.0
        self.var = 0.0
        self.count = 0
        self.spikes_detected = 0
        self.regime_changes = 0

    def check(self, grad_norm: float) -> bool:
        """Check if grad_norm is a spike. Updates running statistics.

        Returns True if spike detected (caller should skip update).
        """
        # NaN compares False with every threshold and would pass as "not a spike" (the step then
        # writes NaN into the weights); NaN or inf in the running statistics would stay there.
        # Flagged without touching the statistics or the regime-change counter.
        if not math.isfinite(grad_norm):
            self.spikes_detected += 1
            return True

        self.count += 1

        # During warmup: just accumulate statistics, never flag
        if self.count <= self.warmup:
            # Simple running mean/var for warmup
            if self.count == 1:
                self.mean = grad_norm
                self.var = 0.0
            else:
                old_mean = self.mean
                self.mean += (grad_norm - self.mean) / self.count
                self.var += (grad_norm - old_mean) * (grad_norm - self.mean)
            return False

        # After warmup: use EMA for adaptive tracking
        if self.count == self.warmup + 1:
            # Transition: finalize warmup variance into EMA-compatible form
            self.var = self.var / max(self.count - 1, 1)

        std = self.var**0.5
        if std < 1e-8:
            std = abs(self.mean) * 0.1  # fallback if variance is tiny

        z_score = (grad_norm - self.mean) / std

        # Update EMA (only with non-spike values to prevent drift)
        if z_score < self.z_threshold:
            self.mean = self.ema_decay * self.mean + (1 - self.ema_decay) * grad_norm
            # Update variance estimate
            diff = grad_norm - self.mean
            self.var = self.ema_decay * self.var + (1 - self.ema_decay) * diff * diff

        if z_score > self.z_threshold:
            self.consecutive += 1
            if self.consecutive > self.max_consecutive:
                logger.warning(
                    f"Gradient norm has stayed at ~{grad_norm:.1f} (running mean {self.mean:.2f}) for "
                    f"{self.consecutive} steps: treating it as the new scale and restarting spike statistics. "
                    "A sudden permanent change of gradient scale often means training is diverging; check the loss."
                )
                self.regime_changes += 1
                self.consecutive = 0
                self.count, self.mean, self.var = 1, grad_norm, 0.0
                return False
            self.spikes_detected += 1
            return True

        self.consecutive = 0
        return False


class StepProfiler:
    """Opt-in profile of training steps: PALINGENESIS_PROFILE=start:count profiles optimizer
    steps [start, start + count) and logs the GPU-busy share of their wall time and the top
    operators (by GPU time and by CPU time). A launch-bound run shows GPU-busy well under
    wall time with the CPU total close to it; a GPU-bound one shows them equal."""

    def __init__(self, spec: str):
        start, count = (int(x) for x in spec.split(":"))
        self.start, self.count, self.step_index = start, count, 0
        self.prof = None
        self.t0 = None

    @classmethod
    def from_env(cls):
        import os

        spec = os.environ.get("PALINGENESIS_PROFILE")
        return cls(spec) if spec else None

    def step(self) -> None:
        """Call once per optimizer step (after it)."""
        import time

        self.step_index += 1
        if self.step_index == self.start:
            from torch.profiler import ProfilerActivity, profile

            torch.cuda.synchronize()
            self.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
            self.prof.__enter__()
            self.t0 = time.perf_counter()
        elif self.prof is not None and self.step_index == self.start + self.count:
            torch.cuda.synchronize()
            wall = time.perf_counter() - self.t0
            self.prof.__exit__(None, None, None)
            events = self.prof.key_averages()
            gpu = sum(e.self_device_time_total for e in events) / 1e6
            cpu = sum(e.self_cpu_time_total for e in events) / 1e6
            logger.info(
                "profile: %d steps, wall %.2fs, GPU busy %.2fs (%.0f%%), CPU %.2fs",
                self.count,
                wall,
                gpu,
                100 * gpu / max(wall, 1e-9),
                cpu,
            )
            logger.info(
                "profile, top GPU time:\n%s",
                events.table(sort_by="self_device_time_total", row_limit=25, max_name_column_width=60),
            )
            logger.info(
                "profile, top CPU time:\n%s",
                events.table(sort_by="self_cpu_time_total", row_limit=15, max_name_column_width=60),
            )
            self.prof = None
