"""Low-rank adaptation (LoRA) as a trainer plugin: the base weights stay frozen, a low-rank delta trains.

    plugins:
      custom:
        - class: palingenesis.lora:LoRA       # or the entry point name: lora
          args:
            rank: 16
            alpha: 32                         # scaling alpha / rank (rslora: alpha / sqrt(rank))
            rslora: false
            dropout: 0.0                      # on the adapter's input only
            dora: false                       # weight-decomposed LoRA (magnitude per output row)
            lr_ratio: 1.0                     # LoRA+: B learns at lr_ratio x train.learning_rate
            targets: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj,
                      in_proj_qkv, in_proj_z, in_proj_qkvz, out_proj]
            exclude: []
            save_adapter: true                # also <export>/adapter/ in the PEFT layout

Each targeted nn.Linear (W [out, in], frozen, in its storage dtype) becomes

    y = x W^T + b + scaling * dropout(x) A^T B^T          A [rank, in] Kaiming-uniform, B [out, rank] zero
    DoRA: y = m / ||W + scaling B A||_row * (x W^T + scaling * dropout(x) A^T B^T) + b,   m = ||W||_row at start

(LoRA arXiv:2106.09685, rsLoRA arXiv:2312.03732, DoRA arXiv:2402.09353 with its detached norm, LoRA+
arXiv:2402.12354). B = 0 makes the adapted model equal to the base at the start. A, B and m are float32
Parameters on the wrapper next to the base `weight` / `bias` (the same Parameters under the same names), so
resume checkpoints carry them like any weight; A is seeded from (train.seed, module name), the same on every
rank. Every base parameter is frozen, so the optimizer holds state for the adapters only.

Export (final/, best/model/): every adapter is folded into its base weight in float32, W' = W + scaling B A
(DoRA: rows rescaled to m), and rounded to nearest in the weight's dtype: a plain model of the original
architecture. Exact for a float32 base. For a bf16 base, the elements of the delta below half an ulp of
their weight are lost (training added the delta in full); the share of the delta the saved weights keep is
logged (precision.edit_survival's projection). Stochastic rounding would keep the delta in expectation, but
its noise exceeds a sub-ulp delta in any single forward, so it reproduces the adapted model worse. To serve
exactly what was trained, load the adapter (`save_adapter`: <export>/adapter/, PEFT layout) on the base.

The RL trainer (`pgs rl`) uses the same plugin through its `lora:` section (palingenesis.rl.adapters): the
rollout engine receives the folded weights (`fold_weight`) after every step, a KL reference at the starting
policy is the model with its adapters switched off (`disabled`), and a checkpoint is resumed from its adapter
(`load_adapter`).

Memory: LoRA removes the base weights' gradients and optimizer state. It does not shrink activations
(each adapted layer still saves its input for the backward): long sequences still need activation
checkpointing, memory.seco or `pgs fit`.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

from palingenesis.hooks import PluginContext, PluginError, TrainerPlugin
from palingenesis.precision import SurvivalMeter, tensor_seed

logger = logging.getLogger(__name__)

# Attention and MLP projections of Llama / Qwen / Mistral-style models, and the Gated DeltaNet projections of
# Qwen3.5 (in_proj_qkv, in_proj_z) and Qwen3-Next (in_proj_qkvz). The per-head gate projections (in_proj_a,
# in_proj_b, in_proj_ba) have a few rows each: a rank-16 adapter on them adds nothing.
DEFAULT_TARGETS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_qkvz",
    "out_proj",
)
ADAPTER_KEYS = ("lora_A", "lora_B", "lora_magnitude")
# DoRA divides by each row's norm: an all-zero row of the base (unused outputs exist in released weights)
# has magnitude 0 and norm 0, and 0 / 0 made the whole forward NaN.
ROW_NORM_FLOOR = 1e-12


# ─────────────────────────────────────────────────────────────── the adapted layer


def fold_weight(
    weight: Tensor, lora_A: Tensor, lora_B: Tensor, scaling: float, magnitude: Tensor | None = None
) -> Tensor:
    """The adapted weight in float32: W + scaling B A, with DoRA's rows rescaled to the magnitude m."""
    w = weight.float() + scaling * (lora_B.float() @ lora_A.float())
    if magnitude is not None:
        w = w * (magnitude.float() / torch.linalg.vector_norm(w, dim=1).clamp_min(ROW_NORM_FLOOR)).unsqueeze(1)
    return w


# The named adapter a forward uses: "" is the layer's own lora_A / lora_B. Two levels. use_adapter sets a context
# variable: threads and asyncio tasks each see their own value, so a rollout thread generating with one role's
# adapter and a training forward of another's cannot change each other's. set_adapter sets the process's adapter,
# which every thread without a use_adapter block computes with: the trainer selects a micro-batch's adapter with
# it, because autograd recomputes checkpointed segments during backward on its own threads (one per CUDA device),
# which do not see the context variables of the thread that called backward.
_ACTIVE: contextvars.ContextVar[str | None] = contextvars.ContextVar("palingenesis_lora_adapter", default=None)
_PROCESS = [""]
_USE_ADAPTER_DEPTH = 0  # > 0 while any thread/task is inside use_adapter(); avoids ContextVar graph breaks in compile
BASE = "base"  # use_adapter(BASE): no adapter at all, the frozen base (a reserved adapter name)


def active_adapter() -> str:
    """The adapter a forward on this thread computes with."""
    if _USE_ADAPTER_DEPTH == 0:
        return _PROCESS[0]
    name = _ACTIVE.get()
    return _PROCESS[0] if name is None else name


def set_adapter(name: str) -> None:
    """Select the adapter of every forward that is not inside a use_adapter block, on any thread (a training
    forward, and its recomputation during backward under gradient checkpointing)."""
    _PROCESS[0] = name or ""


@contextlib.contextmanager
def use_adapter(name: str):
    """Forwards inside the block (in this thread or task) compute with the adapter called `name` in every
    adapted layer that has one (LoRALinear.add_adapter); "" is the default adapter."""
    global _USE_ADAPTER_DEPTH
    _USE_ADAPTER_DEPTH += 1
    token = _ACTIVE.set(name or "")
    try:
        yield
    finally:
        _ACTIVE.reset(token)
        _USE_ADAPTER_DEPTH -= 1


class Factors(nn.Module):
    """One named adapter of a layer: its own A [rank, in], B [out, rank], scaling, and optional DoRA scale."""

    def __init__(
        self,
        a: Tensor,
        b: Tensor,
        scaling: float | None = None,
        magnitude: Tensor | None = None,
        dora_scale_cached: Tensor | None = None,
        frozen: bool = False,
    ):
        super().__init__()
        self.lora_A = nn.Parameter(a, requires_grad=not frozen)
        self.lora_B = nn.Parameter(b, requires_grad=not frozen)
        self.scaling = None if scaling is None else float(scaling)
        self.frozen = bool(frozen)
        if magnitude is not None:
            self.lora_magnitude = nn.Parameter(magnitude, requires_grad=not frozen)
        else:
            self.register_parameter("lora_magnitude", None)
        self.register_buffer("dora_scale_cached", dora_scale_cached, persistent=False)


@torch.library.custom_op("palingenesis::lora_linear_fwd", mutates_args=())
def _lora_linear_fwd(x: Tensor, w: Tensor, bias: Tensor | None, h_a: Tensor, b: Tensor, scaling: float) -> Tensor:
    """Compute `F.linear(x, w, bias) + scaling * (h_a @ b^T)` in-place on the freshly allocated base
    output, eliminating the second `[B, S, out_features]` transient buffer while remaining purely functional
    to autograd, selective activation checkpointing (one saveable op per linear, zero mutation of cached
    tensors), and `torch.compile(fullgraph=True)`."""
    out = F.linear(x, w, bias)
    out_f = w.shape[0]
    rank = b.shape[1]
    if out.is_contiguous():
        out.view(-1, out_f).addmm_(h_a.reshape(-1, rank), b.t(), alpha=scaling)
    else:
        out = torch.addmm(out.reshape(-1, out_f), h_a.reshape(-1, rank), b.t(), alpha=scaling).reshape(out.shape)
    return out


@_lora_linear_fwd.register_fake
def _lora_linear_fwd_fake(x: Tensor, w: Tensor, bias: Tensor | None, h_a: Tensor, b: Tensor, scaling: float) -> Tensor:
    return x.new_empty((*x.shape[:-1], w.shape[0]))


class _LoRAInPlaceLinearFunction(torch.autograd.Function):
    """Fused in-place LoRA epilogue for standard (non-DoRA, non-dropout) LoRALinear layers.

    Forward allocates one `[*, out]` output tensor and accumulates `scaling * (x @ A^T) @ B^T` in-place
    inside `palingenesis::lora_linear_fwd`. Backward accumulates `dx = g @ W + scaling * (g @ B) @ A`
    in-place into one `[*, in]` buffer, skips `dw`/`dbias` when base parameters are frozen, and only
    saves the tensors actually needed by `ctx.needs_input_grad`.
    """

    @staticmethod
    def forward(
        ctx,
        x: Tensor,
        w: Tensor,
        bias: Tensor | None,
        a: Tensor,
        b: Tensor,
        scaling: float,
    ) -> Tensor:
        h_a = F.linear(x, a)
        out = torch.ops.palingenesis.lora_linear_fwd(x, w, bias, h_a, b, scaling)
        need_x, need_w, _, need_a, need_b, _ = ctx.needs_input_grad
        ctx.save_for_backward(
            x if (need_w or need_a) else None,
            h_a if need_b else None,
            w if need_x else None,
            a if need_x else None,
            b if (need_x or need_a) else None,
        )
        ctx.x_shape = x.shape
        ctx.compute_dtype = x.dtype
        ctx.scaling = scaling
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        x, h_a, w, a, b = ctx.saved_tensors
        if grad_output.dtype != ctx.compute_dtype:
            grad_output = grad_output.to(ctx.compute_dtype)
        s = ctx.scaling
        g2 = grad_output.reshape(-1, grad_output.shape[-1])
        need_x, need_w, need_bias, need_a, need_b, _ = ctx.needs_input_grad
        gb = torch.mm(g2, b) if (need_x or need_a) else None
        dx = dw = dbias = da = db = None
        if need_x:
            dx2 = torch.mm(g2, w)
            dx2.addmm_(gb, a, alpha=s)
            dx = dx2.view(ctx.x_shape)
        if need_w or need_a:
            x2 = x.reshape(-1, x.shape[-1])
            if need_w:
                dw = torch.mm(g2.t(), x2)
            if need_a:
                da = torch.mm(gb.t(), x2)
                if s != 1.0:
                    da.mul_(s)
        if ctx.has_bias and need_bias:
            dbias = g2.sum(dim=0)
        if need_b:
            db = torch.mm(g2.t(), h_a.reshape(-1, h_a.shape[-1]))
            if s != 1.0:
                db.mul_(s)
        return dx, dw, dbias, da, db, None


class LoRALinear(nn.Module):
    """nn.Linear with a frozen weight and a trainable (or named frozen) low-rank delta (optionally DoRA)."""

    def __init__(
        self,
        linear: nn.Linear,
        rank: int = 0,
        alpha: float = 1.0,
        rslora: bool = False,
        dropout: float = 0.0,
        dora: bool = False,
        generator: torch.Generator | None = None,
        has_default: bool = True,
    ):
        super().__init__()
        self.in_features, self.out_features = linear.in_features, linear.out_features
        self.weight = linear.weight  # the same Parameter: names and checkpoints carry over
        self.bias = linear.bias
        self.weight.requires_grad_(False)
        if self.bias is not None:
            self.bias.requires_grad_(False)
        self.has_default = bool(has_default)
        if has_default:
            self.rank = rank
            self.scaling = alpha / (math.sqrt(rank) if rslora else rank)
            device = self.weight.device
            a = torch.empty(rank, self.in_features, dtype=torch.float32)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)  # nn.Linear's (and PEFT's) init
            self.lora_A = nn.Parameter(a.to(device))
            self.lora_B = nn.Parameter(torch.zeros(self.out_features, rank, dtype=torch.float32, device=device))
            if dora:
                norm = torch.linalg.vector_norm(self.weight.detach().float(), dim=1)
                self.lora_magnitude = nn.Parameter(norm)
            else:
                self.register_parameter("lora_magnitude", None)
        else:
            self.rank = 0
            self.scaling = 0.0
            self.register_parameter("lora_A", None)
            self.register_parameter("lora_B", None)
            self.register_parameter("lora_magnitude", None)
        self._has_dropout = dropout > 0
        self.lora_dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.enabled = True  # False: the frozen base alone (LoRA.disabled: a reference policy without a copy)
        self.roles: nn.ModuleDict | None = None  # further adapters by name (add_adapter / add_frozen_adapter)

    def add_adapter(self, name: str, generator: torch.Generator | None = None) -> Factors:
        """A second (third, ...) adapter on this layer, the same rank and scaling, B zero: several policies on
        one frozen base. Not with DoRA (a magnitude per adapter is not implemented)."""
        if self.lora_magnitude is not None:
            raise ValueError("named adapters are not supported with DoRA")
        if self.roles is None:
            self.roles = nn.ModuleDict()
        a = torch.empty(self.rank, self.in_features, dtype=torch.float32)
        nn.init.kaiming_uniform_(a, a=math.sqrt(5), generator=generator)
        device = self.weight.device
        factors = Factors(
            a.to(device),
            torch.zeros(self.out_features, self.rank, dtype=torch.float32, device=device),
            scaling=self.scaling,
        )
        self.roles[name] = factors
        return factors

    @torch.no_grad()
    def add_frozen_adapter(
        self,
        name: str,
        a: Tensor,
        b: Tensor,
        scaling: float,
        *,
        magnitude: Tensor | None = None,
        dtype: torch.dtype | None = None,
    ) -> Factors:
        """Attach a frozen named adapter with its own rank, scaling, and optional DoRA magnitude.

        Pre-folds `scaling` into the smaller factor in float32 before casting to `dtype` (default: base weight
        dtype) and precomputes the constant 1-D DoRA row scale once at load time, eliminating per-forward casts,
        scaling multiplies, and norm recomputation during inference/teacher scoring.
        """
        if self.roles is None:
            self.roles = nn.ModuleDict()
        device = self.weight.device
        target_dtype = dtype or (self.weight.dtype if self.weight.is_floating_point() else torch.float32)
        a_f = a.detach().to(device=device, dtype=torch.float32)
        b_f = b.detach().to(device=device, dtype=torch.float32)
        dora_scale_cached = None
        if magnitude is not None:
            mag_f = magnitude.detach().to(device=device, dtype=torch.float32)
            # Exact O(out * r) row norm of W + scaling * B @ A (zero [out, in] fp32 copy).
            w_norm_sq = self._row_norm_sq()
            w_at = F.linear(self.weight, a_f.to(self.weight.dtype)).float()
            cross = (b_f * w_at).sum(dim=1)
            quad = (b_f * (b_f @ (a_f @ a_f.T))).sum(dim=1)
            s = float(scaling)
            norm = (w_norm_sq + 2.0 * s * cross + (s * s) * quad).clamp_min(ROW_NORM_FLOOR**2).sqrt()
            dora_scale_cached = (mag_f / norm).to(device=device, dtype=target_dtype)
        # Fold scaling into the smaller factor in float32 before casting to target_dtype.
        if scaling != 1.0:
            if a_f.numel() <= b_f.numel():
                a_f = a_f * float(scaling)
            else:
                b_f = b_f * float(scaling)
        factors = Factors(
            a_f.to(device=device, dtype=target_dtype).contiguous(),
            b_f.to(device=device, dtype=target_dtype).contiguous(),
            scaling=1.0,
            dora_scale_cached=dora_scale_cached,
            frozen=True,
        )
        self.roles[name] = factors
        return factors

    def _row_norm_sq(self) -> Tensor:
        """Cached ||W_i||^2 computed in row chunks (zero [out, in] fp32 copy)."""
        w_ptr = self.weight.data_ptr()
        w_ver = self.weight._version
        if (
            getattr(self, "_dora_w_norm_sq", None) is None
            or self._dora_w_norm_sq.device != self.weight.device
            or getattr(self, "_dora_w_key", None) != (w_ptr, w_ver)
        ):
            out_f = self.weight.shape[0]
            chunk = max(256, min(out_f, 4096))
            parts = [self.weight[i : i + chunk].float().square().sum(dim=1) for i in range(0, out_f, chunk)]
            self._dora_w_norm_sq = torch.cat(parts, dim=0)
            self._dora_w_key = (w_ptr, w_ver)
        return self._dora_w_norm_sq

    def _resolve(self, name: str | None = None) -> tuple[Tensor, Tensor, float, Tensor | None, Tensor | None] | None:
        """Return (A, B, scaling, magnitude, dora_scale_cached) for `name`, or None for plain base."""
        name = active_adapter() if name is None else name
        if name == BASE:
            return None
        if name:
            if self.roles is not None and name in self.roles:
                role = self.roles[name]
                scale = self.scaling if role.scaling is None else role.scaling
                return role.lora_A, role.lora_B, scale, role.lora_magnitude, role.dora_scale_cached
            return None
        if self.lora_A is None or self.lora_B is None:
            return None
        return self.lora_A, self.lora_B, self.scaling, self.lora_magnitude, None

    def factors(self, name: str | None = None) -> tuple[Tensor, Tensor]:
        """(A, B) of the adapter `name` (default: the one use_adapter selected; "" or a name this layer does not
        have: the layer's own)."""
        name = active_adapter() if name is None else name
        if name and self.roles is not None and name in self.roles:
            return self.roles[name].lora_A, self.roles[name].lora_B
        return self.lora_A, self.lora_B

    def delta(self, x: Tensor, adapter: str | None = None) -> Tensor:
        """scaling * dropout(x) A^T B^T, computed in the activation's dtype (casting the tiny low-rank
        adapters instead of copying the full [B, S, D] activation tensor to float32)."""
        resolved = self._resolve(adapter)
        if resolved is None:
            return x.new_zeros((*x.shape[:-1], self.out_features))
        a, b, scaling, _, _ = resolved
        h = self.lora_dropout(x) if self._has_dropout else x
        if scaling != 1.0:
            # Fold scaling into the smaller low-rank factor in fp32 (before bf16 cast) to avoid
            # allocating a scaled [B, S, rank] activation and avoid double bf16 rounding.
            if a.numel() <= b.numel():
                a = a * scaling
            else:
                b = b * scaling
        if not torch.is_autocast_enabled(h.device.type) and h.dtype != a.dtype:
            a, b = a.to(h.dtype), b.to(h.dtype)
        return F.linear(F.linear(h, a), b)

    def dora_scale(self) -> Tensor:
        """m / ||W + scaling B A||_row in O(out * r) memory (zero [out, in] fp32 copy), detached (DoRA, section 4.3)."""
        with torch.no_grad(), torch.autocast(self.weight.device.type, enabled=False):
            w_norm_sq = self._row_norm_sq()
            a = self.lora_A.float()  # [r, in]
            b = self.lora_B.float()  # [out, r]
            s = float(self.scaling)
            # Exact identity in fp32 (chunked along out_features so peak scratch is <= 16 MB, avoiding bf16
            # truncation error in cross that could cancel w_norm_sq):
            # ||W_i + s B_i A||^2 = ||W_i||^2 + 2s (B_i · (W A^T)_i) + s^2 (B_i · (B (A A^T))_i)
            out_f = self.weight.shape[0]
            if self.weight.dtype == torch.float32:
                w_at = F.linear(self.weight, a)
            else:
                chunk = 1024
                w_at = torch.empty((out_f, a.shape[0]), device=self.weight.device, dtype=torch.float32)
                for start in range(0, out_f, chunk):
                    end = min(start + chunk, out_f)
                    w_at[start:end] = F.linear(self.weight[start:end].float(), a)
            cross = (b * w_at).sum(dim=1)
            quad = (b * (b @ (a @ a.T))).sum(dim=1)
            norm = (w_norm_sq + 2.0 * s * cross + (s * s) * quad).clamp_min(ROW_NORM_FLOOR**2).sqrt()
        return self.lora_magnitude / norm

    def forward(self, x: Tensor) -> Tensor:
        if not self.enabled:
            return F.linear(x, self.weight, self.bias)
        resolved = self._resolve()
        if resolved is None:
            return F.linear(x, self.weight, self.bias)
        a, b, scaling, magnitude, dora_scale_cached = resolved
        if x.numel() == 0:
            return F.linear(x, self.weight, self.bias)
        rank = a.shape[0]
        # Fast frozen DoRA inference path: in-place addmm + precomputed 1-D row scale.
        if dora_scale_cached is not None:
            w = self.weight
            if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
                dtype = torch.get_autocast_dtype(x.device.type)
                if x.dtype != dtype:
                    x = x.to(dtype)
                if w.dtype != dtype:
                    w = w.to(dtype)
            else:
                dtype = w.dtype if x.is_floating_point() else x.dtype
                if x.is_floating_point() and x.dtype != dtype:
                    x = x.to(dtype)
            if a.dtype != dtype:
                a = a.to(dtype)
            if b.dtype != dtype:
                b = b.to(dtype)
            h_a = F.linear(x, a)
            out = F.linear(x, w)
            if out.is_contiguous():
                out.view(-1, self.out_features).addmm_(h_a.reshape(-1, rank), b.t(), alpha=float(scaling))
            else:
                out = torch.addmm(
                    out.reshape(-1, self.out_features), h_a.reshape(-1, rank), b.t(), alpha=float(scaling)
                ).reshape(out.shape)
            scale_vec = dora_scale_cached if dora_scale_cached.dtype == out.dtype else dora_scale_cached.to(out.dtype)
            out.mul_(scale_vec)
            if self.bias is not None:
                bias = self.bias if self.bias.dtype == out.dtype else self.bias.to(out.dtype)
                out.add_(bias)
            return out
        if magnitude is None:
            w, bias = self.weight, self.bias
            if not self._has_dropout and not any(
                hasattr(t, "_local_tensor") for t in (x, w, bias, a, b) if t is not None
            ):
                if x.is_floating_point() and torch.is_autocast_enabled(x.device.type):
                    dtype = torch.get_autocast_dtype(x.device.type)
                    if x.dtype != dtype:
                        x = x.to(dtype)
                    if w.dtype != dtype:
                        w = w.to(dtype)
                    if bias is not None and bias.dtype != dtype:
                        bias = bias.to(dtype)
                else:
                    dtype = w.dtype if x.is_floating_point() else x.dtype
                    if x.is_floating_point() and x.dtype != dtype:
                        x = x.to(dtype)
                    if bias is not None and bias.dtype != dtype:
                        bias = bias.to(dtype)
                if a.dtype != dtype:
                    a = a.to(dtype)
                if b.dtype != dtype:
                    b = b.to(dtype)
                # Direct in-place epilogue when no grad is needed (frozen teacher scoring / eval): skips autograd ctx.
                if not torch.is_grad_enabled():
                    h_a = F.linear(x, a)
                    out = F.linear(x, w, bias)
                    if out.is_contiguous():
                        out.view(-1, self.out_features).addmm_(h_a.reshape(-1, rank), b.t(), alpha=float(scaling))
                        return out
                    return torch.addmm(
                        out.reshape(-1, self.out_features), h_a.reshape(-1, rank), b.t(), alpha=float(scaling)
                    ).reshape(out.shape)
                return _LoRAInPlaceLinearFunction.apply(x, w, bias, a, b, float(scaling))
            out = F.linear(x, w, bias)
            h = self.lora_dropout(x) if self._has_dropout else x
            dtype = out.dtype
            if h.dtype != dtype:
                h = h.to(dtype)
            if a.dtype != dtype:
                a = a.to(dtype)
            if b.dtype != dtype:
                b = b.to(dtype)
            h_a = F.linear(h, a)
            return torch.addmm(
                out.reshape(-1, self.out_features),
                h_a.reshape(-1, rank),
                b.t(),
                alpha=scaling,
            ).reshape(out.shape)
        out = F.linear(x, self.weight)
        d = self.delta(x)
        scale = self.dora_scale()
        y = (out + (d if d.dtype == out.dtype else d.to(out.dtype))) * (
            scale if scale.dtype == out.dtype else scale.to(out.dtype)
        )
        return y if self.bias is None else y + self.bias

    @torch.no_grad()
    def merged_weight(self) -> Tensor:
        """The adapted weight, in float32."""
        return fold_weight(self.weight, self.lora_A, self.lora_B, self.scaling, self.lora_magnitude)

    def extra_repr(self) -> str:
        dora = ", dora" if self.lora_magnitude is not None else ""
        return f"in={self.in_features}, out={self.out_features}, rank={self.rank}, scaling={self.scaling:g}{dora}"


# ─────────────────────────────────────────────────────────────── helpers


def _local(t: Tensor) -> Tensor:
    """The local shard of an FSDP2 (DTensor) parameter, else the tensor."""
    return t.to_local() if hasattr(t, "to_local") else t


def _full(t: Tensor) -> Tensor:
    """The whole tensor of an FSDP2 parameter (a collective: every rank must call it), else the tensor."""
    return t.full_tensor() if hasattr(t, "full_tensor") else t


def _gb(n_bytes: float) -> str:
    return f"{n_bytes / 1e9:.2f} GB" if n_bytes >= 1e8 else f"{n_bytes / 1e6:.1f} MB"


# ─────────────────────────────────────────────────────────────── the plugin


class LoRA(TrainerPlugin):
    """Wrap the targeted linears with low-rank adapters, train only those, fold them in on export."""

    name = "lora"

    def __init__(
        self,
        rank: int = 16,
        alpha: float = 32.0,
        rslora: bool = False,
        dropout: float = 0.0,
        dora: bool = False,
        lr_ratio: float = 1.0,
        targets: list[str] | None = None,
        exclude: list[str] | None = None,
        save_adapter: bool = True,
        metrics_every: int = 50,
    ):
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 1:
            raise ValueError(f"lora: rank must be a positive integer (got {rank!r})")
        if not alpha > 0:
            raise ValueError(f"lora: alpha must be > 0 (got {alpha!r})")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"lora: dropout must be in [0, 1) (got {dropout!r})")
        if not lr_ratio > 0:
            raise ValueError(f"lora: lr_ratio must be > 0 (got {lr_ratio!r}; 1 = plain LoRA)")
        targets = list(DEFAULT_TARGETS if targets is None else targets)
        if not targets or not all(isinstance(t, str) and t for t in targets):
            raise ValueError(f"lora: targets must be a non-empty list of module name patterns (got {targets!r})")
        try:
            # a pattern matches a whole trailing part of the module name: "q_proj", "self_attn\.q_proj",
            # "layers\.(1|2)\.mlp\..*"
            self.targets = [re.compile(rf"(^|\.)(?:{t})$") for t in targets]
            self.exclude = [re.compile(p) for p in (exclude or [])]
        except re.error as e:
            raise ValueError(f"lora: invalid pattern in targets / exclude: {e}") from None
        self.rank, self.alpha, self.rslora, self.dropout, self.dora = rank, float(alpha), rslora, dropout, dora
        self.lr_ratio = float(lr_ratio)
        self._save_adapter = bool(save_adapter)
        self.metrics_every = max(1, metrics_every)
        self.modules: dict[str, LoRALinear] = {}
        self._base_ids: set[int] = set()
        self._base_sq = 0.0  # sum of ||W||_F^2 over the adapted weights (for the relative delta)
        self._magnitude0: dict[str, Tensor] = {}
        self._last: dict[str, float] = {}

    @property
    def scaling(self) -> float:
        return self.alpha / (math.sqrt(self.rank) if self.rslora else self.rank)

    # -- config

    def setup(self, ctx: PluginContext) -> None:
        train = getattr(ctx.config, "train", None)
        if train is None:
            return
        memory = getattr(ctx.config, "memory", None)
        refused = {
            "train.optimizer: muon": getattr(train, "optimizer", "") == "muon",
            "train.hyperball": getattr(train, "hyperball", False),
            "train.mona": getattr(train, "mona", False),
            "train.base_merge": getattr(train, "base_merge", False),
            "memory.float8_training": getattr(memory, "float8_training", False),
        }
        on = [k for k, v in refused.items() if v]
        if on:
            raise PluginError(
                f"lora does not support {', '.join(on)}: these act on the full weight matrices (orthogonalised "
                "or norm-constrained updates, merges toward the base, float8 nn.Linear swaps) and are not defined "
                "for a frozen base with low-rank factors. Turn them off with the LoRA plugin."
            )
        if self.lr_ratio != 1.0 and getattr(train, "llrd_decay", 1.0) < 1.0:
            raise PluginError(
                "lora: lr_ratio (LoRA+) sets one learning rate for every B matrix, which would override "
                "train.llrd_decay's per-layer rates: use one of them"
            )

    # -- model

    def _is_target(self, name: str) -> bool:
        return any(p.search(name) for p in self.targets) and not any(p.search(name) for p in self.exclude)

    def transform_model(self, model: nn.Module, ctx: PluginContext):
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
        embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
        seed = int(getattr(getattr(ctx.config, "train", None), "seed", 0) or 0)
        chosen, linears = [], []
        for name, module in model.named_modules():
            if type(module) is not nn.Linear:
                continue
            linears.append(name)
            # The output head and a tied embedding are never adapted: the chunked and cut cross-entropy
            # losses read lm_head.weight directly, so an adapter there would be skipped by the loss.
            if module is head or module is embed:
                continue
            if self._is_target(name):
                chosen.append((name, module))
        if not chosen:
            leaves = sorted({n.rpartition(".")[2] for n in linears})
            raise ValueError(
                f"lora: no nn.Linear matched targets / exclude; the model's linear layers are named {leaves}"
            )
        model.requires_grad_(False)
        self._base_ids = {id(p) for p in model.parameters()}
        small = []
        for name, linear in chosen:
            if self.rank >= min(linear.in_features, linear.out_features):
                small.append(name)
            g = torch.Generator().manual_seed(tensor_seed(seed, name))
            new = LoRALinear(linear, self.rank, self.alpha, self.rslora, self.dropout, self.dora, generator=g)
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, new)
            self.modules[name] = new
        if small:
            logger.warning(
                f"lora: rank {self.rank} is not below the smaller dimension of {len(small)} module(s) "
                f"({small[:3]}{' ...' if len(small) > 3 else ''}): their adapter can express any update, at "
                "more parameters than the weight itself"
            )
        leaves = sorted({n.rpartition(".")[2] for n in self.modules})
        logger.info(
            f"lora: {len(self.modules)} linear modules adapted ({', '.join(leaves)}), rank {self.rank}, "
            f"alpha {self.alpha:g}, scaling {self.scaling:g}{', rsLoRA' if self.rslora else ''}"
            f"{', DoRA' if self.dora else ''}"
        )
        return model

    def param_groups(self, model: nn.Module, ctx: PluginContext) -> list[dict]:
        """Refuse a base weight made trainable after transform_model; LoRA+: B at lr_ratio x the rate."""
        thawed = [n for n, p in model.named_parameters() if id(p) in self._base_ids and p.requires_grad]
        if thawed:
            raise PluginError(
                f"lora: {len(thawed)} base parameter(s) were made trainable after the adapters were added "
                f"({thawed[:3]}): something in the run unfreezes weights, which LoRA keeps frozen"
            )
        if self.lr_ratio == 1.0:
            return []
        b = [m.lora_B for m in self.modules.values() if m.lora_B.requires_grad]
        if not b:
            return []
        return [{"params": b, "lr": ctx.config.train.learning_rate * self.lr_ratio}]

    # -- training

    def _counts(self, model: nn.Module) -> tuple[int, int, int]:
        """(trainable, adapter, total) parameter counts (global numel under FSDP)."""
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        adapter = sum(
            p.numel() for m in self.modules.values() for p in (m.lora_A, m.lora_B, m.lora_magnitude) if p is not None
        )
        total = sum(p.numel() for p in model.parameters())
        return trainable, adapter, total

    @torch.no_grad()
    def on_train_start(self, model: nn.Module, ctx: PluginContext) -> None:
        sq = torch.stack([_local(m.weight).float().pow(2).sum() for m in self.modules.values()]).sum()
        if ctx.is_fsdp and dist.is_available() and dist.is_initialized():
            if ctx.device is not None:  # CPU-offloaded shards: the collective runs on the rank's device
                sq = sq.to(ctx.device)
            dist.all_reduce(sq)
        self._base_sq = float(sq)
        if self.dora:
            # the starting magnitude is the frozen base's row norm: the same after a resume
            self._magnitude0 = {
                n: torch.linalg.vector_norm(_local(m.weight).float(), dim=1) for n, m in self.modules.items()
            }
        trainable, adapter, total = self._counts(model)
        frozen_adapters = adapter - sum(
            p.numel()
            for m in self.modules.values()
            for p in (m.lora_A, m.lora_B, m.lora_magnitude)
            if p is not None and p.requires_grad
        )
        self._last = {"trainable_params": float(trainable), "trainable_share": trainable / max(total, 1)}
        if ctx.rank != 0:
            return
        base = [p for p in model.parameters() if id(p) in self._base_ids]
        base_bytes = sum(p.numel() * p.element_size() for p in base)
        dtypes = sorted({str(p.dtype).replace("torch.", "") for p in base})
        # AdamW (or any two-moment optimizer) on the trainable adapters: weight + gradient + two moments, fp32
        adapter_bytes = trainable * 4
        full_ft = sum(p.numel() * p.element_size() * 3 for p in base)  # gradient + two moments in the weights' dtype
        logger.info(
            f"lora: {trainable:,} trainable parameters of {total:,} ({100 * trainable / max(total, 1):.2f}%)"
            + (
                f"; {frozen_adapters:,} adapter parameters frozen by train.freeze_non_attention"
                if frozen_adapters
                else ""
            )
        )
        logger.info(
            f"lora memory: frozen base {_gb(base_bytes)} ({'/'.join(dtypes)}, no gradient, no optimizer state); "
            f"adapters {_gb(adapter_bytes)} + gradients {_gb(adapter_bytes)} + AdamW moments {_gb(2 * adapter_bytes)} "
            f"(float32). Full fine-tuning would add ~{_gb(full_ft)} of gradients and AdamW moments. Activations "
            "are the same as full fine-tuning: long sequences still need activation checkpointing"
            + (", memory.seco or `pgs fit`." if hasattr(ctx.config, "memory") else " (model.gradient_checkpointing).")
        )

    @torch.no_grad()
    def metrics(self, model: nn.Module, ctx: PluginContext) -> dict[str, float]:
        if ctx.step % self.metrics_every and ctx.step != ctx.total_steps and "delta_rel" in self._last:
            return dict(self._last)
        # ||B A||_F^2 = tr((A A^T)(B^T B)): rank x rank products, never the full delta
        delta_sq: Tensor | None = None
        for m in self.modules.values():
            a, b = _full(m.lora_A).double(), _full(m.lora_B).double()
            term = (m.scaling**2) * torch.trace((a @ a.T) @ (b.T @ b))
            delta_sq = term if delta_sq is None else delta_sq + term.to(delta_sq.device)
        out = dict(self._last)
        out["delta_rel"] = (
            math.sqrt(float(delta_sq) / self._base_sq) if delta_sq is not None and self._base_sq > 0 else 0.0
        )
        if self.dora and self._magnitude0:
            change_t: Tensor | None = None
            total_t: Tensor | None = None
            for n, m in self.modules.items():
                mag = _local(m.lora_magnitude).float()
                m0 = self._magnitude0[n].to(mag.device)
                c = (mag - m0).abs().sum().double()
                t = m0.abs().sum().double()
                change_t = c if change_t is None else change_t + c.to(change_t.device)
                total_t = t if total_t is None else total_t + t.to(total_t.device)
            if change_t is not None and total_t is not None:
                sums = torch.stack([change_t, total_t])
                if ctx.is_fsdp and dist.is_available() and dist.is_initialized():
                    sums = sums.to(ctx.device)
                    dist.all_reduce(sums)
                c_val, t_val = sums.cpu().tolist()
                out["magnitude_change"] = float(c_val / max(t_val, 1e-12))
            else:
                out["magnitude_change"] = 0.0
        self._last = out
        return dict(out)

    # -- the base alone, and adapters from a file

    @contextlib.contextmanager
    def disabled(self):
        """The model computes its frozen base inside the block: every adapter is skipped (not removed)."""
        before = [m.enabled for m in self.modules.values()]
        for m in self.modules.values():
            m.enabled = False
        try:
            yield
        finally:
            for m, enabled in zip(self.modules.values(), before):
                m.enabled = enabled

    def add_adapter(self, name: str, seed: int = 0) -> None:
        """A further adapter called `name` on every adapted layer (after transform_model), A seeded from
        (seed, module name, adapter name): the same on every rank and in a resumed run."""
        if not name or not re.fullmatch(r"[A-Za-z0-9_]+", name):
            raise ValueError(f"lora: adapter names are letters, digits and underscores (got {name!r})")
        for module_name, m in self.modules.items():
            g = torch.Generator().manual_seed(tensor_seed(seed, f"{module_name}#{name}"))
            m.add_adapter(name, g)
        self.names = [*getattr(self, "names", []), name]

    def adapter_tensors(self, adapter: str = "") -> dict[str, dict[str, Tensor]]:
        """{module name: {"lora_A": ..., "lora_B": ...[, "lora_magnitude": ...]}} of one adapter ("": the default)."""
        out = {}
        for name, m in self.modules.items():
            a, b = m.factors(adapter)
            out[name] = {"lora_A": a, "lora_B": b}
            if not adapter and m.lora_magnitude is not None:
                out[name]["lora_magnitude"] = m.lora_magnitude
        return out

    def save_adapter(self, path: str | Path, ctx: PluginContext, adapter: str = "") -> None:
        """Write one adapter to `path` in the PEFT layout (float32), as export does for the default adapter."""
        self._write_peft_adapter(Path(path), self.adapter_tensors(adapter), ctx)

    @torch.no_grad()
    def load_adapter(self, path: str | Path, adapter: str = "") -> None:
        """Copy the adapters saved at `path` (a directory in the PEFT layout, as export writes it) into the model's,
        after transform_model and before the model is sharded. The file must hold exactly this run's adapters:
        the same modules, shapes and DoRA setting (a file from other lora settings is refused, not partly loaded).
        `adapter`: the named adapter to load into (add_adapter) instead of the default one."""
        from safetensors.torch import load_file

        file = Path(path) / "adapter_model.safetensors"
        if not file.exists():
            raise PluginError(f"lora: no adapter at {file}")
        saved = load_file(str(file))
        wanted: dict[str, nn.Parameter] = {}
        for name, parts in self.adapter_tensors(adapter).items():
            prefix = f"base_model.model.{name}"
            wanted[f"{prefix}.lora_A.weight"] = parts["lora_A"]
            wanted[f"{prefix}.lora_B.weight"] = parts["lora_B"]
            if "lora_magnitude" in parts:
                wanted[f"{prefix}.lora_magnitude_vector"] = parts["lora_magnitude"]
        missing, extra = sorted(wanted.keys() - saved.keys()), sorted(saved.keys() - wanted.keys())
        if missing or extra:
            raise PluginError(
                f"lora: the adapter at {path} does not match this run's (missing {missing[:3]}, unexpected "
                f"{extra[:3]}): it was saved with other targets, exclude or dora settings"
            )
        for key, param in wanted.items():
            if saved[key].shape != param.shape:
                raise PluginError(
                    f"lora: {key} at {path} has shape {tuple(saved[key].shape)}, this run's is {tuple(param.shape)} "
                    "(another rank?)"
                )
            param.copy_(saved[key].to(device=param.device, dtype=param.dtype))
        logger.info(f"lora: {len(self.modules)} adapters loaded from {path}")

    # -- export

    def fold_state(
        self, state: dict[str, Tensor], meter: SurvivalMeter | None = None
    ) -> tuple[dict[str, Tensor], dict[str, dict[str, Tensor]]]:
        """(`state` with every adapter folded into its base weight and the adapter tensors removed, the adapters
        per module). `state` is keyed like the model's state dict (wrapper prefixes removed) and is not modified:
        a folded weight is a new tensor in its base weight's dtype (computed in float32, rounded to nearest), and
        the other tensors pass through. `meter` accumulates how much of the delta that rounding keeps."""
        out = {k: v for k, v in state.items() if not any(k.endswith(f".{a}") for a in ADAPTER_KEYS)}
        adapters: dict[str, dict[str, Tensor]] = {}
        for name, m in self.modules.items():
            key = f"{name}.weight"
            if key not in state:
                continue
            parts = {a: state.get(f"{name}.{a}") for a in ADAPTER_KEYS}
            if parts["lora_A"] is None or parts["lora_B"] is None or (self.dora and parts["lora_magnitude"] is None):
                raise PluginError(f"lora: the state has {key} but not its adapter")
            w = state[key]
            folded = fold_weight(w, parts["lora_A"], parts["lora_B"], m.scaling, parts["lora_magnitude"])
            cast = folded.to(w.dtype)
            if meter is not None:
                meter.update(w, folded, cast)
            out[key] = cast
            adapters[name] = {a: t for a, t in parts.items() if t is not None}
        return out, adapters

    def export_state_dict(self, state: dict, model: nn.Module, ctx: PluginContext) -> dict:
        meter = SurvivalMeter()
        out, adapters = self.fold_state(state, meter)
        if adapters:
            s = meter.result()
            logger.info(
                f"lora: {len(adapters)} adapters folded into the base weights: the saved weights keep "
                f"{s['projection']:.3f} of the delta (projection; 1 = all of it), "
                f"{100 * s['changed_frac']:.1f}% of the elements changed"
            )
            if s["projection"] < 0.9:
                logger.warning(
                    "lora: the base weights' dtype cannot hold much of the adapters' delta (most of it is below "
                    "half an ulp of its weight): the exported model differs from the trained one. Serve the base "
                    "with the adapter (save_adapter), or train with model.torch_dtype: float32"
                )
        if self._save_adapter and adapters and ctx.export_dir:
            self._write_peft_adapter(Path(ctx.export_dir) / "adapter", adapters, ctx)
        return out

    def _write_peft_adapter(self, path: Path, adapters: dict[str, dict[str, Tensor]], ctx: PluginContext) -> None:
        """adapter_model.safetensors + adapter_config.json, loadable with peft.PeftModel.from_pretrained on the
        causal-LM model the run trained (module names as the trainer loads it)."""
        from safetensors.torch import save_file

        path.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, parts in adapters.items():
            prefix = f"base_model.model.{name}"
            tensors[f"{prefix}.lora_A.weight"] = parts["lora_A"]
            tensors[f"{prefix}.lora_B.weight"] = parts["lora_B"]
            if "lora_magnitude" in parts:
                tensors[f"{prefix}.lora_magnitude_vector"] = parts["lora_magnitude"]
        tensors = {k: v.detach().float().cpu().contiguous() for k, v in tensors.items()}
        save_file(tensors, str(path / "adapter_model.safetensors"), metadata={"format": "pt"})
        model_cfg = getattr(ctx.config, "model", None)
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            # the SFT config names the base model.name_or_path, the RL config model.policy, the OPD config model.student
            "base_model_name_or_path": (
                getattr(model_cfg, "name_or_path", None)
                or getattr(model_cfg, "policy", None)
                or getattr(model_cfg, "student", None)
            ),
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": self.dropout,
            "use_rslora": self.rslora,
            "use_dora": self.dora,
            "target_modules": sorted(adapters),
            "bias": "none",
            "fan_in_fan_out": False,
            "init_lora_weights": True,
            "inference_mode": True,
            "modules_to_save": None,
        }
        (path / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
        logger.info(f"lora: adapter saved (PEFT layout) -> {path}")


# ─────────────────────────────────────────────────────────────── PEFT adapter inspection & frozen attachment

_PEFT_KEY_RE = re.compile(
    r"^(?:base_model\.model\.|base_model\.)?(.+?)\."
    r"(lora_A|lora_B|lora_magnitude_vector)(?:\.[^.]+)?(?:\.weight)?$"
)


@dataclass(frozen=True)
class PEFTAdapterInfo:
    """Validated metadata read from a PEFT LoRA adapter's `adapter_config.json`."""

    path: Path
    rank: int
    alpha: float
    rslora: bool
    dora: bool
    bias: str
    fan_in_fan_out: bool
    base_model: str
    target_modules: tuple[str, ...]
    modules_to_save: tuple[str, ...]
    peft_type: str
    rank_pattern: dict[str, int]
    alpha_pattern: dict[str, float]

    @property
    def max_rank(self) -> int:
        return max([self.rank, *(int(v) for v in self.rank_pattern.values())])


def _resolve_adapter_dir(path: str | Path) -> Path:
    """Resolve a local PEFT adapter directory or download a Hugging Face Hub adapter repo."""
    p = Path(path)
    if p.is_dir():
        return p.resolve()
    try:
        from huggingface_hub import snapshot_download

        local = snapshot_download(
            repo_id=str(path),
            allow_patterns=["adapter_config.json", "adapter_model.safetensors", "adapter_model.bin"],
        )
        return Path(local).resolve()
    except Exception as e:
        raise ValueError(
            f"lora: adapter {path!r} is neither a local directory nor a downloadable Hub repo ({e})"
        ) from e


def inspect_peft_adapter(path: str | Path) -> PEFTAdapterInfo:
    """Read and validate `adapter_config.json` from a local PEFT directory or Hub repo."""
    root = _resolve_adapter_dir(path)
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise ValueError(f"lora: {root} has no adapter_config.json (expected a PEFT LoRA adapter directory)")
    raw = json.loads(cfg_path.read_text())
    peft_type = str(raw.get("peft_type", "LORA")).upper()
    if peft_type != "LORA":
        raise ValueError(f"lora: {root} has peft_type={peft_type!r}; only LORA adapters are supported")
    rank = int(raw.get("r", 0))
    alpha = float(raw.get("lora_alpha", 0.0))
    if rank < 1 or alpha <= 0:
        raise ValueError(f"lora: {root} has invalid r={rank}, lora_alpha={alpha}")
    bias = str(raw.get("bias", "none") or "none").lower()
    if bias != "none":
        raise ValueError(f"lora: {root} uses bias={bias!r}; only bias='none' adapters are supported")
    modules_to_save = tuple(raw.get("modules_to_save") or ())
    if modules_to_save:
        raise ValueError(
            f"lora: {root} has modules_to_save={list(modules_to_save)}; shared-base adapters cannot modify "
            "saved full modules (e.g. lm_head or embeddings)"
        )
    targets = raw.get("target_modules") or ()
    if isinstance(targets, str):
        targets = (targets,)
    return PEFTAdapterInfo(
        path=root,
        rank=rank,
        alpha=alpha,
        rslora=bool(raw.get("use_rslora", False)),
        dora=bool(raw.get("use_dora", False)),
        bias=bias,
        fan_in_fan_out=bool(raw.get("fan_in_fan_out", False)),
        base_model=str(raw.get("base_model_name_or_path") or ""),
        target_modules=tuple(str(t) for t in targets),
        modules_to_save=modules_to_save,
        peft_type=peft_type,
        rank_pattern={str(k): int(v) for k, v in (raw.get("rank_pattern") or {}).items()},
        alpha_pattern={str(k): float(v) for k, v in (raw.get("alpha_pattern") or {}).items()},
    )


def _load_peft_tensors(root: Path) -> dict[str, Tensor]:
    st_file = root / "adapter_model.safetensors"
    if st_file.is_file():
        from safetensors.torch import load_file

        return load_file(str(st_file))
    bin_file = root / "adapter_model.bin"
    if bin_file.is_file():
        return torch.load(str(bin_file), map_location="cpu", weights_only=True)
    raise ValueError(f"lora: {root} has neither adapter_model.safetensors nor adapter_model.bin")


def _pattern_value(module_name: str, patterns: dict, default):
    for pat, val in patterns.items():
        if module_name == pat or module_name.endswith(f".{pat}") or re.search(pat, module_name):
            return val
    return default


@torch.no_grad()
def attach_frozen_adapter(
    model: nn.Module,
    name: str,
    path: str | Path,
    *,
    dtype: torch.dtype | None = None,
) -> PEFTAdapterInfo:
    """Attach a frozen PEFT LoRA/DoRA adapter onto `model` under named role `name` (zero base weight copies).

    Plain `nn.Linear` targets are wrapped in `LoRALinear(..., has_default=False)` so existing default forwards
    stay untouched; already-wrapped `LoRALinear` layers (e.g. a LoRA student) simply gain a new frozen entry
    in `roles[name]`. Activates via `use_adapter(name)` with zero swap overhead.
    """
    if not name or name == BASE or not re.fullmatch(r"[A-Za-z0-9_]+", name):
        raise ValueError(
            f"lora: frozen adapter name must be non-empty alphanumeric/underscore and not {BASE!r}: {name!r}"
        )
    info = inspect_peft_adapter(path)
    saved = _load_peft_tensors(info.path)
    if not saved:
        raise ValueError(f"lora: {info.path} contains no adapter tensors")

    grouped: dict[str, dict[str, Tensor]] = {}
    unknown_keys: list[str] = []
    for key, tensor in saved.items():
        m = _PEFT_KEY_RE.match(key)
        if m is None:
            unknown_keys.append(key)
            continue
        mod_name, kind = m.group(1), m.group(2)
        grouped.setdefault(mod_name, {})[kind] = tensor
    if unknown_keys:
        raise ValueError(
            f"lora: {info.path} contains unrecognized/unsupported adapter keys {unknown_keys[:3]} "
            "(only LoRA/DoRA A, B, and magnitude tensors are supported)"
        )

    head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    embed = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    named_mods = dict(model.named_modules())

    # Validate every module before mutating `model` so failures leave the model clean.
    resolved_mods: list[tuple[str, nn.Module, dict[str, Tensor]]] = []
    for mod_name, parts in grouped.items():
        if "lora_A" not in parts or "lora_B" not in parts:
            raise ValueError(f"lora: {info.path}: module {mod_name!r} is missing lora_A or lora_B")
        if info.dora and "lora_magnitude_vector" not in parts:
            raise ValueError(f"lora: {info.path}: DoRA adapter module {mod_name!r} is missing lora_magnitude_vector")
        mod = named_mods.get(mod_name)
        if mod is None:
            raise ValueError(
                f"lora: {info.path}: target module {mod_name!r} was not found in {type(model).__name__} "
                "(was this adapter trained on a different base architecture?)"
            )
        if mod is head or mod is embed:
            raise ValueError(
                f"lora: {info.path}: module {mod_name!r} is the output head or input embedding; shared-base "
                "adapters cannot adapt lm_head or embed_tokens"
            )
        if not isinstance(mod, (nn.Linear, LoRALinear)):
            raise ValueError(
                f"lora: {info.path}: module {mod_name!r} is {type(mod).__name__}, expected nn.Linear or LoRALinear"
            )
        a, b = parts["lora_A"], parts["lora_B"]
        if info.fan_in_fan_out:
            a, b = a.T, b.T
        if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
            raise ValueError(
                f"lora: {info.path}: invalid LoRA shapes on {mod_name!r}: A={tuple(a.shape)}, B={tuple(b.shape)}"
            )
        if a.shape[1] != mod.in_features or b.shape[0] != mod.out_features:
            raise ValueError(
                f"lora: {info.path}: shape mismatch on {mod_name!r}: adapter expects ({b.shape[0]}, {a.shape[1]}), "
                f"base weight has ({mod.out_features}, {mod.in_features})"
            )
        if "lora_magnitude_vector" in parts and parts["lora_magnitude_vector"].shape != (mod.out_features,):
            raise ValueError(
                f"lora: {info.path}: DoRA magnitude mismatch on {mod_name!r}: "
                f"got {tuple(parts['lora_magnitude_vector'].shape)}, expected ({mod.out_features},)"
            )
        resolved_mods.append((mod_name, mod, parts))

    for mod_name, mod, parts in resolved_mods:
        if type(mod) is nn.Linear:
            wrapped = LoRALinear(mod, has_default=False)
            parent_name, _, child = mod_name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            setattr(parent, child, wrapped)
            mod = wrapped
        a, b = parts["lora_A"], parts["lora_B"]
        if info.fan_in_fan_out:
            a, b = a.T, b.T
        r = a.shape[0]
        alpha = float(_pattern_value(mod_name, info.alpha_pattern, info.alpha))
        scaling = alpha / (math.sqrt(r) if info.rslora else r)
        mod.add_frozen_adapter(
            name,
            a,
            b,
            scaling,
            magnitude=parts.get("lora_magnitude_vector"),
            dtype=dtype,
        )

    logger.info(
        "lora: attached frozen adapter %r from %s (%d modules, r=%d, alpha=%g%s%s)",
        name,
        info.path,
        len(resolved_mods),
        info.rank,
        info.alpha,
        ", rsLoRA" if info.rslora else "",
        ", DoRA" if info.dora else "",
    )
    return info
