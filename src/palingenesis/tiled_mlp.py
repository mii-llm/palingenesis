"""Architecture-general sequence-tiled MLP for ultra-long contexts (262k-1M tokens).

At 262k-524k tokens on 3B-8B+ models, a single decoder layer's gated MLP materializes
`[B, S, intermediate_size]` x 3 tensors (10-22 GiB in bf16) inside forward and checkpoint
recomputation. Tiling the MLP along the sequence dimension bounds peak MLP activation memory
to ~256 MiB regardless of sequence length, with zero overhead on short sequences (`B * S <= tile`).

Implementation uses a custom `_TiledMLPFunction(torch.autograd.Function)` rather than nested
per-tile `torch.utils.checkpoint.checkpoint`:
- Pre-allocates the output buffer once and fills slices in-place (eliminating `list` + `torch.cat`
  2x output peak).
- Under full activation checkpointing on verified pure pre-norm residual decoder layers (Llama,
  Qwen2/3/3.5, Mistral, SmolLM3, Gemma 1, DeepSeek-V3, etc.), skips the redundant MLP forward
  during checkpoint recomputation (`_in_backward() == True`) so MLP runs 2x total (forward +
  tiled backward) instead of 3x. Layers with post-MLP nonlinearities or norms (Gemma 2/3
  `post_feedforward_layernorm`, Olmo2, MoE `shared_expert` gates) conservatively compute the
  output during recompute for 100% exact gradients.
- Collects trainable parameters dynamically on each call so FSDP2, LoRA, Float8, QAT, and TP
  work transparently.
"""

from __future__ import annotations

import contextlib
import functools
import logging

import torch
import torch.nn as nn

from palingenesis.activation_offload import (
    _capture_autocast,
    _capture_rng,
    _in_backward,
    _restore_autocast,
    _restore_rng,
)

logger = logging.getLogger(__name__)

DEFAULT_TILE_TARGET_BYTES = 256 * (1 << 20)  # 256 MiB peak MLP intermediate per tile

# Verified pure pre-norm residual decoder layers where `mlp(norm(x))` is added linearly to
# `residual` and returned immediately with no post-MLP norm, scale, gate, or active dropout.
_PURE_PRENORM_DECODER_LAYERS = frozenset(
    {
        "LlamaDecoderLayer",
        "Qwen2DecoderLayer",
        "Qwen3DecoderLayer",
        "Qwen3_5DecoderLayer",
        "Qwen3MoeDecoderLayer",
        "Qwen3_5MoeDecoderLayer",
        "Qwen3NextDecoderLayer",
        "MistralDecoderLayer",
        "SmolLM3DecoderLayer",
        "GemmaDecoderLayer",
        "DeepseekV3DecoderLayer",
        "Phi3DecoderLayer",
    }
)

_DISQUALIFYING_PARENT_ATTRS = (
    "post_feedforward_layernorm",
    "post_mlp_layernorm",
    "mlp_layernorm",
    "shared_expert_gate",
    "mlp_layer_scale",
    "layer_scale_2",
)


def _intermediate_size(mlp: nn.Module) -> int:
    for attr in ("gate_proj", "up_proj", "gate_up_proj", "fc1", "w1", "wi"):
        proj = getattr(mlp, attr, None)
        if isinstance(proj, nn.Module) and hasattr(proj, "out_features"):
            out = int(proj.out_features)
            return out // 2 if attr == "gate_up_proj" else out
    return 0


def _is_standard_mlp(mod: nn.Module) -> bool:
    if hasattr(mod, "experts") or hasattr(mod, "gate") and not hasattr(mod, "gate_proj"):
        # Routed MoE block: do not tile the router/dispatch wrapper (shared_expert is handled separately)
        return False
    has_gated = (hasattr(mod, "gate_proj") and hasattr(mod, "up_proj") and hasattr(mod, "down_proj")) or (
        hasattr(mod, "gate_up_proj") and hasattr(mod, "down_proj")
    )
    has_plain = hasattr(mod, "fc1") and hasattr(mod, "fc2")
    return has_gated or has_plain


def _has_active_dropout(mod: nn.Module) -> bool:
    for child in mod.modules():
        if isinstance(
            child, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
        ):
            if float(getattr(child, "p", 0.0) or 0.0) > 0.0:
                return True
    return False


def _can_skip_recompute_out(parent: nn.Module | None, leaf: str) -> bool:
    """Whether `mlp_out` is consumed only by a linear residual addition at the end of a decoder layer.

    Only True for whitelisted pure pre-norm decoder layers without post-MLP layernorms, gates,
    layer scales, or active residual dropout. Never True for `shared_expert` (gated by sigmoid).
    """
    if leaf not in ("mlp", "feed_forward") or parent is None:
        return False
    if any(hasattr(parent, attr) for attr in _DISQUALIFYING_PARENT_ATTRS):
        return False
    for child in parent.children():
        if isinstance(
            child, (nn.Dropout, nn.Dropout1d, nn.Dropout2d, nn.Dropout3d, nn.AlphaDropout, nn.FeatureAlphaDropout)
        ):
            if float(getattr(child, "p", 0.0) or 0.0) > 0.0:
                return False
    return type(parent).__name__ in _PURE_PRENORM_DECODER_LAYERS


def _slice_along(t: torch.Tensor, dim: int, lo: int, hi: int) -> torch.Tensor:
    return t[lo:hi] if dim == 0 else t[:, lo:hi]


def _write_along(dst: torch.Tensor, dim: int, lo: int, hi: int, val: torch.Tensor) -> None:
    if dim == 0:
        dst[lo:hi] = val
    else:
        dst[:, lo:hi] = val


def _effective_out_dtype(x: torch.Tensor) -> torch.dtype:
    dev_type = x.device.type
    if dev_type in ("cuda", "cpu") and torch.is_autocast_enabled(dev_type):
        return torch.get_autocast_dtype(dev_type)
    return x.dtype


def _run_tiled_nograd(
    orig_forward,
    x: torch.Tensor,
    eff_tile: int,
    tile_dim: int,
    mod: nn.Module,
) -> torch.Tensor:
    length = x.shape[tile_dim]
    hi0 = min(eff_tile, length)
    y0 = orig_forward(_slice_along(x, tile_dim, 0, hi0))
    mod._pgs_tiled_out_meta = (y0.shape[-1], y0.dtype)
    out = y0.new_empty((*x.shape[:-1], y0.shape[-1]))
    _write_along(out, tile_dim, 0, hi0, y0)
    for lo in range(hi0, length, eff_tile):
        hi = min(lo + eff_tile, length)
        _write_along(out, tile_dim, lo, hi, orig_forward(_slice_along(x, tile_dim, lo, hi)))
    return out


class _TiledMLPFunction(torch.autograd.Function):
    """Sequence-tiled MLP autograd function with optional recompute-output elision under full GC."""

    @staticmethod
    def forward(
        ctx,
        mod: nn.Module,
        orig_forward,
        eff_tile: int,
        tile_dim: int,
        skip_recompute_out: bool,
        param_indices: tuple[int, ...],
        x: torch.Tensor,
        *req_params: torch.Tensor,
    ) -> torch.Tensor:
        ctx.mod = mod
        ctx.orig_forward = orig_forward
        ctx.eff_tile = eff_tile
        ctx.tile_dim = tile_dim
        ctx.param_indices = param_indices
        ctx.autocast_state = _capture_autocast(x.device)
        ctx.preserve_rng = _has_active_dropout(mod)
        ctx.rng_state = _capture_rng(x.device) if ctx.preserve_rng else None
        # Save only `x` (not `*req_params`) so FSDP2 unsharded weights are never pinned across layers.
        ctx.save_for_backward(x)

        if skip_recompute_out and _in_backward():
            meta = getattr(mod, "_pgs_tiled_out_meta", None)
            if meta is not None:
                out_dim, out_dtype = meta
            else:
                out_dim, out_dtype = x.shape[-1], _effective_out_dtype(x)
            return torch.empty((*x.shape[:-1], out_dim), dtype=out_dtype, device=x.device)

        with torch.no_grad():
            return _run_tiled_nograd(orig_forward, x, eff_tile, tile_dim, mod)

    @staticmethod
    def backward(ctx, dout: torch.Tensor):
        (x,) = ctx.saved_tensors
        need_x_grad = ctx.needs_input_grad[6]
        need_param_grads = ctx.needs_input_grad[7:]

        all_params = tuple(ctx.mod.parameters())
        active_slots = [
            (slot, all_params[pidx])
            for slot, (pidx, need) in enumerate(zip(ctx.param_indices, need_param_grads))
            if need
        ]
        active_params = tuple(p for _, p in active_slots)
        d_params: list[torch.Tensor | None] = [None] * len(ctx.param_indices)
        dx: torch.Tensor | None = None

        length = x.shape[ctx.tile_dim]
        multi_tile = length > ctx.eff_tile
        rng_ctx = _restore_rng(x.device, ctx.rng_state) if ctx.preserve_rng else contextlib.nullcontext()

        with torch.enable_grad(), rng_ctx, _restore_autocast(x.device, ctx.autocast_state):
            for lo in range(0, length, ctx.eff_tile):
                hi = min(lo + ctx.eff_tile, length)
                x_slice = _slice_along(x, ctx.tile_dim, lo, hi)
                x_tile = x_slice.detach().requires_grad_(True) if need_x_grad else x_slice.detach()
                dout_tile = _slice_along(dout, ctx.tile_dim, lo, hi)
                y_tile = ctx.orig_forward(x_tile)
                if dout_tile.dtype != y_tile.dtype:
                    dout_tile = dout_tile.to(y_tile.dtype)

                grad_inputs = (x_tile, *active_params) if need_x_grad else active_params
                if not grad_inputs:
                    continue
                grads = torch.autograd.grad(y_tile, grad_inputs, dout_tile, allow_unused=True)

                if need_x_grad:
                    dx_tile = grads[0]
                    if dx_tile is not None:
                        if dx is None:
                            dx = torch.empty_like(x)
                        _write_along(dx, ctx.tile_dim, lo, hi, dx_tile)
                    p_grads = grads[1:]
                else:
                    p_grads = grads

                for (slot, _), g in zip(active_slots, p_grads):
                    if g is None:
                        continue
                    if d_params[slot] is None:
                        d_params[slot] = g.clone() if multi_tile else g
                    else:
                        d_params[slot].add_(g)
                del y_tile, grads

        return (None, None, None, None, None, None, dx, *d_params)


def auto_tile_tokens(intermediate_size: int, elem_bytes: int = 2, target_bytes: int = DEFAULT_TILE_TARGET_BYTES) -> int:
    """Choose a sequence tile size bounding 3x intermediate activations to `target_bytes`."""
    if intermediate_size <= 0:
        return 4096
    raw = target_bytes // max(3 * intermediate_size * elem_bytes, 1)
    # Round to a multiple of 128, clamped to [1024, 32768]
    return max(1024, min(32768, (raw // 128) * 128 or 1024))


def apply_tiled_mlp(model: nn.Module, tile_tokens: int = -1) -> int:
    """Wrap standard MLP submodules with sequence-dimension tiling.

    Args:
        model: Transformer model (call BEFORE FSDP2 / torch.compile, AFTER LoRA / QAT).
        tile_tokens: > 0 uses that exact tile length; -1 chooses automatically per MLP
            (~256 MiB peak intermediate); 0 disables tiling.

    Returns:
        Number of MLP submodules wrapped.
    """
    if tile_tokens == 0:
        return 0
    modules_by_name = dict(model.named_modules())
    wrapped = 0
    skipped_recompute_count = 0
    for name, mod in modules_by_name.items():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("mlp", "feed_forward", "shared_expert"):
            continue
        if not _is_standard_mlp(mod) or getattr(mod, "_pgs_tiled_mlp", False):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = modules_by_name.get(parent_name) if parent_name else model
        skip_recompute = _can_skip_recompute_out(parent, leaf)

        inter = _intermediate_size(mod)
        tile = auto_tile_tokens(inter) if tile_tokens < 0 else int(tile_tokens)
        orig_forward = mod.forward

        @functools.wraps(orig_forward)
        def tiled_forward(
            x: torch.Tensor,
            _orig=orig_forward,
            _tile=tile,
            _mod=mod,
            _skip_recompute=skip_recompute,
        ) -> torch.Tensor:
            if x.ndim == 3:
                b, s, h = x.shape
                if b * s <= _tile:
                    return _orig(x)
                if b <= _tile:
                    eff_tile = _tile // b
                    tile_dim = 1
                    work_x = x
                    unflatten = False
                else:
                    eff_tile = _tile
                    tile_dim = 1
                    work_x = x.reshape(1, b * s, h)
                    unflatten = True
            elif x.ndim == 2:
                if x.shape[0] <= _tile:
                    return _orig(x)
                eff_tile = _tile
                tile_dim = 0
                work_x = x
                unflatten = False
            else:
                return _orig(x)

            if torch.is_grad_enabled():
                all_params = tuple(_mod.parameters())
                param_indices = tuple(i for i, p in enumerate(all_params) if p.requires_grad)
                req_params = tuple(all_params[i] for i in param_indices)
                if work_x.requires_grad or req_params:
                    out = _TiledMLPFunction.apply(
                        _mod, _orig, eff_tile, tile_dim, _skip_recompute, param_indices, work_x, *req_params
                    )
                else:
                    with torch.no_grad():
                        out = _run_tiled_nograd(_orig, work_x, eff_tile, tile_dim, _mod)
            else:
                out = _run_tiled_nograd(_orig, work_x, eff_tile, tile_dim, _mod)

            return out.reshape(b, s, -1) if unflatten else out

        mod.forward = tiled_forward
        mod._pgs_tiled_mlp = True
        mod._pgs_tiled_mlp_tokens = tile
        mod._pgs_tiled_mlp_skip_recompute = skip_recompute
        wrapped += 1
        if skip_recompute:
            skipped_recompute_count += 1

    if wrapped:
        mode = "auto (~256 MiB/tile)" if tile_tokens < 0 else f"{tile_tokens} tokens/tile"
        recomp_note = f", {skipped_recompute_count} with recompute-output elision" if skipped_recompute_count else ""
        logger.info(f"Tiled MLP enabled on {wrapped} modules ({mode}{recomp_note})")
    return wrapped
