"""Float8 & Blackwell MXFP8 training via torchao — 1.2-1.5x+ speedup on H100/B200/RTX 5090.

Converts eligible nn.Linear layers to Float8Linear (rowwise/tensorwise) or MXLinear (Blackwell
MXFP8 1x32 microscaling) which compute forward/backward in float8 while maintaining bf16 master
weights.

Requirements:
    - torchao >= 0.9.0 (MXFP8 requires torchao with `torchao.prototype.mx_formats`)
    - CUDA compute capability >= 8.9 (H100, L40S, B200, RTX 5090); MXFP8 needs SM100+ (Blackwell)
    - torch.compile enabled (needed for optimal float8 kernel fusion)

Usage:
    Set `memory.float8_training: true` (and optionally `memory.float8_recipe: auto|rowwise|tensorwise|mxfp8`).
    Applied AFTER model load, BEFORE FSDP (so FSDP sees converted params).
"""

from __future__ import annotations

import logging

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

FLOAT8_RECIPES = ("auto", "rowwise", "tensorwise", "mxfp8")


def _is_blackwell_cuda() -> bool:
    """True on NVIDIA Blackwell GPUs (SM100+ / SM120+: B200, B300, RTX 5090)."""
    from palingenesis.accelerator import is_rocm

    if not torch.cuda.is_available() or is_rocm():
        return False
    return tuple(torch.cuda.get_device_capability()) >= (10, 0)


def _load_mxfp8():
    """Return `(mx_config, quantize_fn)` if the installed torchao supports MXFP8 training, else None."""
    try:
        try:
            from torchao.prototype.mx_formats import MXLinearConfig
        except ImportError:
            from torchao.prototype.mx_formats.config import MXLinearConfig
        from torchao.quantization import quantize_
    except ImportError:
        return None

    for recipe_name in ("mxfp8_cublas", "mxfp8"):
        try:
            return MXLinearConfig.from_recipe_name(recipe_name), quantize_
        except (AttributeError, ValueError, KeyError):
            continue
    return None


def resolve_float8_recipe(recipe: str = "auto") -> str:
    """Resolve `recipe` (`'auto' | 'rowwise' | 'tensorwise' | 'mxfp8'`) to a concrete recipe name.

    `'auto'` selects `'mxfp8'` on NVIDIA Blackwell (SM >= 100) when TorchAO exposes MXFP8 linear
    training, and `'rowwise'` otherwise.
    """
    if recipe not in FLOAT8_RECIPES:
        raise ValueError(f"float8 recipe must be one of {FLOAT8_RECIPES}, got {recipe!r}")
    if recipe == "auto":
        if _is_blackwell_cuda() and _load_mxfp8() is not None:
            return "mxfp8"
        return "rowwise"
    return recipe


def apply_float8_training(model: nn.Module, recipe: str = "auto") -> bool:
    """Convert eligible nn.Linear layers for float8 / MXFP8 training.

    Alignment requirements:
      - `rowwise` / `tensorwise`: both dimensions divisible by 16
      - `mxfp8` (1x32 microscaling): both dimensions divisible by 32

    Returns True if conversion was applied.
    """
    if recipe not in FLOAT8_RECIPES:
        raise ValueError(f"float8 recipe must be one of {FLOAT8_RECIPES}, got {recipe!r}")

    # Check hardware: by architecture, not get_device_capability(), whose numbers on AMD
    # are gfx-derived (MI250's gfx90a reports (9, 0) and has no FP8).
    from palingenesis.accelerator import fp8_support

    status, reason = fp8_support()
    if status == "unsupported":
        logger.warning(f"Float8 training needs NVIDIA SM89+ or AMD MI300/MI350: {reason}. Skipping (bf16).")
        return False
    if status == "unvalidated":
        logger.warning(f"Float8 training on {reason}: watch the loss against a bf16 run.")

    chosen = resolve_float8_recipe(recipe)

    if chosen == "mxfp8":
        if not _is_blackwell_cuda():
            logger.warning("MXFP8 training requires NVIDIA Blackwell (SM100+); skipping (bf16).")
            return False
        mx = _load_mxfp8()
        if mx is None:
            logger.warning(
                "torchao MXFP8 support (torchao.prototype.mx_formats.MXLinearConfig) is not available. "
                "Upgrade torchao or set memory.float8_recipe: rowwise. Skipping (bf16)."
            )
            return False
        mx_config, quantize_fn = mx

        def mx_filter_fn(module: nn.Module, fqn: str) -> bool:
            if not isinstance(module, nn.Linear):
                return False
            if module.in_features % 32 != 0 or module.out_features % 32 != 0:
                return False
            if "embed" in fqn.lower():
                return False
            return True

        try:
            quantize_fn(model, config=mx_config, filter_fn=mx_filter_fn)
            logger.info("Float8 training enabled (mxfp8 recipe)")
            return True
        except Exception as e:
            logger.warning(f"MXFP8 conversion failed: {e}. Continuing with bf16.")
            return False

    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training
    except ImportError:
        logger.warning(
            "torchao not installed or too old for float8 training. Install torchao >= 0.9.0: pip install torchao"
        )
        return False

    try:
        config = Float8LinearConfig.from_recipe_name(chosen)
    except AttributeError:
        # Older torchao version
        config = Float8LinearConfig()

    def filter_fn(module: nn.Module, fqn: str) -> bool:
        """Only convert Linear layers with dimensions divisible by 16."""
        if not isinstance(module, nn.Linear):
            return False
        if module.in_features % 16 != 0 or module.out_features % 16 != 0:
            return False
        # Skip embedding-tied layers (lm_head often shares with embed)
        if "embed" in fqn.lower():
            return False
        return True

    try:
        convert_to_float8_training(model, config=config, module_filter_fn=filter_fn)
        # Enable inductor precision cast emulation for rowwise float8
        if chosen == "rowwise":
            torch._inductor.config.emulate_precision_casts = True
        logger.info(f"Float8 training enabled ({chosen} recipe)")
        return True
    except Exception as e:
        logger.warning(f"Float8 conversion failed: {e}. Continuing with bf16.")
        return False
