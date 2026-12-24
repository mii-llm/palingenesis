"""Online drift, sharpening, and mismatch health sentinel for RL training.

Surfaces the silent post-training failure modes observed in practice:
  1. Large-vocabulary `embed_head` drift domination (`drift/embed_energy > 0.40` under global `adam_eps=1e-15`):
     periodically measures exact L2^2 drift in `embed_head` vs transformer trunk against the starting weights
     and warns once recommending `train.embed_eps: 1e-8`.
  2. Policy sharpening collapse (`pass@1` rising while `pass@G` drops over a rolling window): warns once
     recommending `loss.pass_k: 2`.
  3. Sampler/trainer divergence (`policy/mismatch_k3 > threshold`): automatically steps down an LR multiplier
     (bounded below by `min_scale`) so unstable runs recover cleanly instead of diverging.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import Any

import torch

from palingenesis.merge import is_vocab_param

logger = logging.getLogger(__name__)


class DriftSentinel:
    """Lightweight online health monitor attached to an RLTrainer."""

    def __init__(
        self,
        model: torch.nn.Module | None = None,
        *,
        drift_every: int = 0,
        embed_energy_warn: float = 0.40,
        sharpening_window: int = 8,
        sharpening_delta: float = 0.03,
        mismatch_threshold: float = 0.0,
        backoff_factor: float = 0.5,
        min_lr_scale: float = 0.05,
    ) -> None:
        self.drift_every = int(drift_every)
        self.embed_energy_warn = float(embed_energy_warn)
        self.sharpening_window = max(4, int(sharpening_window))
        self.sharpening_delta = float(sharpening_delta)
        self.mismatch_threshold = float(mismatch_threshold)
        self.backoff_factor = float(backoff_factor)
        self.min_lr_scale = float(min_lr_scale)

        self.lr_scale: float = 1.0
        self.lr_backoffs: int = 0
        self._warned_embed = False
        self._warned_sharpening = False
        self._p1_hist: deque[float] = deque(maxlen=self.sharpening_window)
        self._pg_hist: deque[float] = deque(maxlen=self.sharpening_window)
        self._ref: dict[str, torch.Tensor] = {}
        if model is not None and self.drift_every > 0:
            self.snapshot(model)

    def snapshot(self, model: torch.nn.Module) -> None:
        """Capture lightweight CPU float32 reference copies of trainable parameters."""
        self._ref = {}
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            data = param.detach()
            if hasattr(data, "to_local"):
                data = data.to_local()
            self._ref[name] = data.to(device="cpu", dtype=torch.float32, copy=True)

    @torch.no_grad()
    def measure_drift(self, model: torch.nn.Module) -> dict[str, float]:
        """Compute exact float64 embed_head vs trunk L2 drift norms and energy share."""
        if not self._ref:
            return {}
        embed_sq = 0.0
        trunk_sq = 0.0
        for name, param in model.named_parameters():
            ref = self._ref.get(name)
            if ref is None:
                continue
            data = param.detach()
            if hasattr(data, "to_local"):
                data = data.to_local()
            cur = data.to(device="cpu", dtype=torch.float32)
            if cur.shape != ref.shape:
                continue
            diff = cur - ref
            sq = float(torch.dot(diff.reshape(-1).double(), diff.reshape(-1).double()).item())
            if is_vocab_param(name):
                embed_sq += sq
            else:
                trunk_sq += sq
        total_sq = embed_sq + trunk_sq
        embed_l2 = math.sqrt(embed_sq)
        trunk_l2 = math.sqrt(trunk_sq)
        energy = embed_sq / total_sq if total_sq > 0.0 else 0.0
        out = {
            "drift/embed_l2": embed_l2,
            "drift/trunk_l2": trunk_l2,
            "drift/embed_energy": energy,
        }
        if energy > self.embed_energy_warn and total_sq > 1e-8 and not self._warned_embed:
            self._warned_embed = True
            logger.warning(
                "DriftSentinel: embed_head accounts for %.1f%% of total L2^2 drift "
                "(embed_l2=%.4f, trunk_l2=%.4f). Consider setting train.embed_eps: 1e-8.",
                100.0 * energy,
                embed_l2,
                trunk_l2,
            )
        return out

    def observe_step(
        self,
        step: int,
        metrics: dict[str, Any],
        model: torch.nn.Module | None = None,
    ) -> dict[str, float]:
        """Inspect a training step's metrics and model weights; return sentinel telemetry."""
        out: dict[str, float] = {}

        # 1. Periodic embed_head vs trunk drift measurement
        if model is not None and self.drift_every > 0 and step > 0 and step % self.drift_every == 0:
            if not self._ref:
                self.snapshot(model)
            else:
                out.update(self.measure_drift(model))

        # 2. Sharpening detection: pass@1 rising while pass@G falls over rolling window
        # Pipeline writes outcome/pass@1 and outcome/pass@<G>; fall back to bare pass@* for direct callers.
        p1 = metrics.get("outcome/pass@1")
        if not isinstance(p1, (int, float)):
            p1 = metrics.get("pass@1")
        pg_candidates: list[tuple[int, float]] = []
        for prefix in ("outcome/pass@", "pass@"):
            for k, v in metrics.items():
                if k.startswith(prefix) and isinstance(v, (int, float)):
                    suffix = k[len(prefix) :]
                    if suffix.isdigit() and int(suffix) > 1:
                        pg_candidates.append((int(suffix), float(v)))
            if pg_candidates:
                break
        pg = max(pg_candidates, key=lambda x: x[0])[1] if pg_candidates else None
        if isinstance(p1, (int, float)) and isinstance(pg, (int, float)):
            self._p1_hist.append(float(p1))
            self._pg_hist.append(float(pg))
            if len(self._p1_hist) >= self.sharpening_window:
                half = self.sharpening_window // 2
                p1_early = sum(list(self._p1_hist)[:half]) / half
                p1_late = sum(list(self._p1_hist)[half:]) / (len(self._p1_hist) - half)
                pg_early = sum(list(self._pg_hist)[:half]) / half
                pg_late = sum(list(self._pg_hist)[half:]) / (len(self._pg_hist) - half)
                if (p1_late - p1_early) >= self.sharpening_delta and (pg_early - pg_late) >= self.sharpening_delta:
                    out["sentinel/sharpening_alert"] = 1.0
                    if not self._warned_sharpening:
                        self._warned_sharpening = True
                        logger.warning(
                            "DriftSentinel: sharpening detected (pass@1 %.3f -> %.3f while pass@G %.3f -> %.3f). "
                            "Consider loss.pass_k: 2 to preserve exploration.",
                            p1_early,
                            p1_late,
                            pg_early,
                            pg_late,
                        )

        # 3. Automatic LR backoff on sampler/trainer mismatch_k3 spike
        k3 = metrics.get("policy/mismatch_k3")
        if self.mismatch_threshold > 0.0 and isinstance(k3, (int, float)) and float(k3) > self.mismatch_threshold:
            new_scale = max(self.min_lr_scale, self.lr_scale * self.backoff_factor)
            if new_scale < self.lr_scale:
                self.lr_scale = new_scale
                self.lr_backoffs += 1
                logger.warning(
                    "DriftSentinel: policy/mismatch_k3=%.5f exceeded threshold %.5f at step %d; "
                    "backing off LR scale to %.4f (backoff #%d).",
                    float(k3),
                    self.mismatch_threshold,
                    step,
                    self.lr_scale,
                    self.lr_backoffs,
                )
        if self.mismatch_threshold > 0.0 or self.lr_backoffs > 0:
            out["sentinel/lr_scale"] = self.lr_scale
            out["sentinel/lr_backoffs"] = float(self.lr_backoffs)

        return out

    def state_dict(self) -> dict[str, Any]:
        """Serialize sentinel counters and rolling history for checkpoint resume."""
        return {
            "lr_scale": self.lr_scale,
            "lr_backoffs": self.lr_backoffs,
            "p1_hist": list(self._p1_hist),
            "pg_hist": list(self._pg_hist),
            "warned_embed": self._warned_embed,
            "warned_sharpening": self._warned_sharpening,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore sentinel counters and rolling history from a checkpoint."""
        self.lr_scale = float(state.get("lr_scale", 1.0))
        self.lr_backoffs = int(state.get("lr_backoffs", 0))
        self._p1_hist.clear()
        self._p1_hist.extend(float(x) for x in state.get("p1_hist", ()))
        self._pg_hist.clear()
        self._pg_hist.extend(float(x) for x in state.get("pg_hist", ()))
        self._warned_embed = bool(state.get("warned_embed", False))
        self._warned_sharpening = bool(state.get("warned_sharpening", False))
