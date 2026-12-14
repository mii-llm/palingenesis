"""Architecture-general sequence-tiled MLP for ultra-long contexts (262k-1M tokens).

At 262k-524k tokens on 3B-8B+ models, a single decoder layer's gated MLP materializes
`[B, S, intermediate_size]` x 3 tensors (10-22 GiB in bf16) inside forward and checkpoint
recomputation. Tiling the MLP along the sequence dimension bounds peak MLP activation memory
to ~256 MiB regardless of sequence length, with zero overhead on short sequences (S <= tile).

Because tiling wraps each MLP module's own forward via non-reentrant checkpointing per tile,
it works transparently across Llama, Qwen2/3/3.5, SmolLM3, Mistral, Gemma, Phi, MoE shared
experts, LoRA, Float8, QAT, FSDP2, and Tensor Parallelism.
"""

from __future__ import annotations

import functools
import logging

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

DEFAULT_TILE_TARGET_BYTES = 256 * (1 << 20)  # 256 MiB peak MLP intermediate per tile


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
    wrapped = 0
    for name, mod in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in ("mlp", "feed_forward", "shared_expert"):
            continue
        if not _is_standard_mlp(mod) or getattr(mod, "_pgs_tiled_mlp", False):
            continue
        inter = _intermediate_size(mod)
        tile = auto_tile_tokens(inter) if tile_tokens < 0 else int(tile_tokens)
        orig_forward = mod.forward

        @functools.wraps(orig_forward)
        def tiled_forward(x: torch.Tensor, _orig=orig_forward, _tile=tile) -> torch.Tensor:
            if x.ndim != 3 or x.shape[1] <= _tile:
                return _orig(x)
            chunks = x.split(_tile, dim=1)
            if torch.is_grad_enabled() and x.requires_grad:
                outs = [checkpoint(_orig, c, use_reentrant=False) for c in chunks]
            else:
                outs = [_orig(c) for c in chunks]
            return torch.cat(outs, dim=1)

        mod.forward = tiled_forward
        mod._pgs_tiled_mlp = True
        mod._pgs_tiled_mlp_tokens = tile
        wrapped += 1

    if wrapped:
        mode = "auto (~256 MiB/tile)" if tile_tokens < 0 else f"{tile_tokens} tokens/tile"
        logger.info(f"Tiled MLP enabled on {wrapped} modules ({mode})")
    return wrapped
