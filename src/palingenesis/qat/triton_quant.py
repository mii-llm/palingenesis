"""Fused Triton fake-quantisation kernels for FP4, FP8 and ternary QAT.

Each kernel performs scale computation, rounding (ties-to-even), dequantisation and dtype cast in a single
HBM pass, writing directly into a caller-provided destination buffer (zero intermediate float32 weight
allocations). Pure IEEE-754 float32 + integer bit math is used for E2M1, E4M3FN and E8M0 so the kernels run
identically across all CUDA architectures (SM 7.0 through Blackwell) without relying on native FP4/FP8
hardware instructions, and agree bit-for-bit with `palingenesis.qat.formats`.

Falls back transparently to `palingenesis.qat.formats` on CPU or when Triton is not installed.
"""

from __future__ import annotations

import torch
from torch import Tensor

from palingenesis.qat.formats import (
    E2M1_MAX,
    E4M3_MAX,
    E4M3_SCALE_MIN,
    MX_ROUNDING,
    FormatSpec,
    global_scale_from_amax,
    quantize,
)

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    libdevice = None  # type: ignore[assignment]
    HAS_TRITON = False

_MX_MODE_ID = {"floor": 0, "even": 1, "ceil": 2}


def triton_available(tensor: Tensor) -> bool:
    return HAS_TRITON and tensor.is_cuda


if HAS_TRITON:

    @triton.jit
    def _round_e2m1_tl(x):
        """Bit-exact round-to-nearest-even to E2M1 {+-(0, 0.5, 1, 1.5, 2, 3, 4, 6)}; NaN and -0.0 preserved."""
        is_nan = x != x
        neg = (x.to(tl.int32, bitcast=True) & (-2147483648)) != 0
        a = tl.minimum(tl.abs(x), 6.0)
        step = tl.where(a < 2.0, 0.5, tl.where(a < 4.0, 1.0, 2.0))
        q = libdevice.rint(tl.div_rn(a, step)) * step
        q = tl.where(neg, -q, q)
        return tl.where(is_nan, x, q)

    @triton.jit
    def _round_e4m3fn_tl(x):
        """Bit-exact round-to-nearest-even to E4M3FN (saturating +-448, subnormals down to 2^-9); NaN preserved."""
        is_nan = x != x
        x_bits = x.to(tl.int32, bitcast=True)
        sign_bits = x_bits & (-2147483648)
        a = tl.minimum(tl.abs(x), 448.0)
        # Normal range (a >= 2^-6 = 0.015625): round off lower 20 fp32 mantissa bits with ties-to-even.
        # Because a <= 448.0 and 448.0 is exact in E4M3FN, rounding never overflows past 448.0.
        a_bits = a.to(tl.int32, bitcast=True)
        lsb = (a_bits >> 20) & 1
        norm_bits = (a_bits + 0x7FFFF + lsb) & (-0x100000)
        norm_q = norm_bits.to(tl.float32, bitcast=True)
        # Subnormal range (a < 2^-6): multiples of 2^-9 = 1/512; 7.5/512 rounds cleanly to 8/512 = 2^-6.
        sub_q = libdevice.rint(a * 512.0) * (1.0 / 512.0)
        q_mag = tl.where(a >= 0.015625, norm_q, sub_q)
        q = (q_mag.to(tl.int32, bitcast=True) | sign_bits).to(tl.float32, bitcast=True)
        return tl.where(is_nan, x, q)

    @triton.jit
    def _e8m0_scale_tl(amax, ROUNDING: tl.constexpr):
        """Bit-exact E8M0 power-of-two scale (matches formats.e8m0_to_float(e8m0_exponent(amax, rounding)))."""
        finite = (amax == amax) & (amax < float("inf"))
        if ROUNDING == 2:  # ceil
            bits = (amax * (1.0 / 6.0)).to(tl.int32, bitcast=True)
            e = ((bits >> 23) & 0xFF) - 127 + tl.where((bits & 0x7FFFFF) != 0, 1, 0)
        else:
            bits = amax.to(tl.int32, bitcast=True)
            if ROUNDING == 1:  # even
                bits = bits + (1 << 21)
            e = ((bits >> 23) & 0xFF) - 127 - 2
        e = tl.minimum(tl.maximum(e, -127), 127)
        e = tl.where(finite, e, 128)
        s_bits = tl.where(e > 127, 0x7FC00000, tl.where(e >= -126, (e + 127) << 23, 1 << 22))
        return s_bits.to(tl.float32, bitcast=True)

    @triton.jit
    def _nvfp4_fake_quant_kernel(
        x_ptr,
        out_ptr,
        gs_ptr,
        clip_ptr,
        frozen_ptr,
        n_blocks,
        blocks_per_row,
        clip_scalar,
        BLOCKS_PER_PID: tl.constexpr,
        HAS_CLIP_TENSOR: tl.constexpr,
        HAS_CLIP_SCALAR: tl.constexpr,
        HAS_FROZEN: tl.constexpr,
        PER_ROW_GS: tl.constexpr,
    ):
        """Fused NVFP4 (block-16 E2M1 + E4M3 block scale + fp32 global scale) fake-quantisation."""
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid * BLOCKS_PER_PID + tl.arange(0, BLOCKS_PER_PID)
        b_mask = b_idx < n_blocks
        cols = tl.arange(0, 16)
        offs = b_idx[:, None] * 16 + cols[None, :]
        mask_2d = b_mask[:, None]

        x = tl.load(x_ptr + offs, mask=mask_2d, other=0.0).to(tl.float32)

        row_idx = b_idx // blocks_per_row
        if PER_ROW_GS:
            gs = tl.load(gs_ptr + row_idx, mask=b_mask, other=1.0).to(tl.float32)
        else:
            gs = tl.load(gs_ptr).to(tl.float32)

        if HAS_FROZEN:
            scale = tl.load(frozen_ptr + b_idx, mask=b_mask, other=1.0).to(tl.float32)
        else:
            ax = tl.abs(x)
            # Propagate NaN/Inf across the block identically to torch.amax.
            bad = tl.max(tl.where((x != x) | (ax == float("inf")), 1, 0), axis=1) != 0
            amax = tl.where(bad, float("nan"), tl.max(ax, axis=1))
            if HAS_CLIP_TENSOR:
                c = tl.load(clip_ptr + row_idx, mask=b_mask, other=1.0).to(tl.float32)
                amax = amax * c
            elif HAS_CLIP_SCALAR:
                amax = amax * clip_scalar
            raw = (amax * (1.0 / 6.0)) * gs
            raw_finite = (raw == raw) & (tl.abs(raw) < float("inf"))
            scale = tl.where(raw_finite, _round_e4m3fn_tl(tl.maximum(raw, 0.015625)), raw)

        inv_gs = tl.div_rn(1.0, gs)
        eff = scale * inv_gs
        scaled = tl.div_rn(x, eff[:, None])
        q = _round_e2m1_tl(scaled)
        # Exact same float32 multiplication order as formats.Quantized.dequantize() / vLLM Marlin.
        deq = (q * scale[:, None]) * (inv_gs[:, None] if PER_ROW_GS else inv_gs)
        tl.store(out_ptr + offs, deq.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _mxfp4_fake_quant_kernel(
        x_ptr,
        out_ptr,
        clip_ptr,
        frozen_ptr,
        n_blocks,
        blocks_per_row,
        clip_scalar,
        BLOCKS_PER_PID: tl.constexpr,
        ROUNDING: tl.constexpr,
        HAS_CLIP_TENSOR: tl.constexpr,
        HAS_CLIP_SCALAR: tl.constexpr,
        HAS_FROZEN: tl.constexpr,
    ):
        """Fused MXFP4 (block-32 E2M1 + E8M0 scale) fake-quantisation."""
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid * BLOCKS_PER_PID + tl.arange(0, BLOCKS_PER_PID)
        b_mask = b_idx < n_blocks
        cols = tl.arange(0, 32)
        offs = b_idx[:, None] * 32 + cols[None, :]
        mask_2d = b_mask[:, None]

        x = tl.load(x_ptr + offs, mask=mask_2d, other=0.0).to(tl.float32)

        if HAS_FROZEN:
            scale = tl.load(frozen_ptr + b_idx, mask=b_mask, other=1.0).to(tl.float32)
        else:
            ax = tl.abs(x)
            bad = tl.max(tl.where((x != x) | (ax == float("inf")), 1, 0), axis=1) != 0
            amax = tl.where(bad, float("nan"), tl.max(ax, axis=1))
            if HAS_CLIP_TENSOR:
                row_idx = b_idx // blocks_per_row
                c = tl.load(clip_ptr + row_idx, mask=b_mask, other=1.0).to(tl.float32)
                amax = amax * c
            elif HAS_CLIP_SCALAR:
                amax = amax * clip_scalar
            scale = _e8m0_scale_tl(amax, ROUNDING)

        scaled = tl.div_rn(x, scale[:, None])
        q = _round_e2m1_tl(scaled)
        deq = q * scale[:, None]
        tl.store(out_ptr + offs, deq.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _fp8_group128_fake_quant_kernel(
        x_ptr,
        out_ptr,
        clip_ptr,
        frozen_ptr,
        n_blocks,
        blocks_per_row,
        clip_scalar,
        BLOCKS_PER_PID: tl.constexpr,
        HAS_CLIP_TENSOR: tl.constexpr,
        HAS_CLIP_SCALAR: tl.constexpr,
        HAS_FROZEN: tl.constexpr,
    ):
        """Fused FP8 1x128 group fake-quantisation (fp8_group activations)."""
        pid = tl.program_id(0).to(tl.int64)
        b_idx = pid * BLOCKS_PER_PID + tl.arange(0, BLOCKS_PER_PID)
        b_mask = b_idx < n_blocks
        cols = tl.arange(0, 128)
        offs = b_idx[:, None] * 128 + cols[None, :]
        mask_2d = b_mask[:, None]

        x = tl.load(x_ptr + offs, mask=mask_2d, other=0.0).to(tl.float32)

        if HAS_FROZEN:
            scale = tl.load(frozen_ptr + b_idx, mask=b_mask, other=1.0).to(tl.float32)
        else:
            ax = tl.abs(x)
            bad = tl.max(tl.where((x != x) | (ax == float("inf")), 1, 0), axis=1) != 0
            amax = tl.where(bad, float("nan"), tl.max(ax, axis=1))
            if HAS_CLIP_TENSOR:
                row_idx = b_idx // blocks_per_row
                c = tl.load(clip_ptr + row_idx, mask=b_mask, other=1.0).to(tl.float32)
                amax = amax * c
            elif HAS_CLIP_SCALAR:
                amax = amax * clip_scalar
            s = amax * (1.0 / 448.0)
            scale = tl.where((s > 0.0) | (s != s), s, 1.0)

        q = _round_e4m3fn_tl(tl.div_rn(x, scale[:, None])) * scale[:, None]
        tl.store(out_ptr + offs, q.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _fp8_row_fake_quant_kernel(
        x_ptr,
        out_ptr,
        clip_ptr,
        frozen_ptr,
        cols,
        clip_scalar,
        BLOCK_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
        HAS_CLIP_TENSOR: tl.constexpr,
        HAS_CLIP_SCALAR: tl.constexpr,
        HAS_FROZEN: tl.constexpr,
    ):
        """Fused per-row / per-token FP8 fake-quantisation (1 pass when cols <= BLOCK_C, 2 passes otherwise)."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * cols

        if SINGLE_PASS:
            c = tl.arange(0, BLOCK_C)
            mask = c < cols
            x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
            if HAS_FROZEN:
                scale = tl.load(frozen_ptr + row).to(tl.float32)
            else:
                ax = tl.abs(x)
                bad = tl.max(tl.where(mask & ((x != x) | (ax == float("inf"))), 1, 0), axis=0) != 0
                amax = tl.where(bad, float("nan"), tl.max(tl.where(mask, ax, 0.0), axis=0))
                if HAS_CLIP_TENSOR:
                    amax = amax * tl.load(clip_ptr + row).to(tl.float32)
                elif HAS_CLIP_SCALAR:
                    amax = amax * clip_scalar
                s = amax * (1.0 / 448.0)
                scale = tl.where((s > 0.0) | (s != s), s, 1.0)
            q = _round_e4m3fn_tl(tl.div_rn(x, scale)) * scale
            tl.store(out_ptr + row_base + c, q.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            if HAS_FROZEN:
                scale = tl.load(frozen_ptr + row).to(tl.float32)
            else:
                amax = 0.0
                bad = 0
                for start in range(0, cols, BLOCK_C):
                    c = start + tl.arange(0, BLOCK_C)
                    mask = c < cols
                    x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
                    ax = tl.abs(x)
                    bad = tl.maximum(bad, tl.max(tl.where(mask & ((x != x) | (ax == float("inf"))), 1, 0), axis=0))
                    amax = tl.maximum(amax, tl.max(tl.where(mask, ax, 0.0), axis=0))
                amax = tl.where(bad != 0, float("nan"), amax)
                if HAS_CLIP_TENSOR:
                    amax = amax * tl.load(clip_ptr + row).to(tl.float32)
                elif HAS_CLIP_SCALAR:
                    amax = amax * clip_scalar
                s = amax * (1.0 / 448.0)
                scale = tl.where((s > 0.0) | (s != s), s, 1.0)
            for start in range(0, cols, BLOCK_C):
                c = start + tl.arange(0, BLOCK_C)
                mask = c < cols
                x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
                q = _round_e4m3fn_tl(tl.div_rn(x, scale)) * scale
                tl.store(out_ptr + row_base + c, q.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _fp8_block128_fake_quant_kernel(
        x_ptr,
        out_ptr,
        clip_ptr,
        frozen_ptr,
        cols,
        grid_c,
        clip_scalar,
        HAS_CLIP_TENSOR: tl.constexpr,
        HAS_CLIP_SCALAR: tl.constexpr,
        HAS_FROZEN: tl.constexpr,
    ):
        """Fused FP8 128x128 tile fake-quantisation (DeepSeek-V3 block scheme, zero intermediate allocations)."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        row_start = tr * 128
        col_start = tc * 128
        c = tl.arange(0, 128)

        if HAS_FROZEN:
            scale = tl.load(frozen_ptr + tr * grid_c + tc).to(tl.float32)
        else:
            amax = 0.0
            bad = 0
            for r_off in range(0, 128, 16):
                r = row_start + r_off + tl.arange(0, 16)
                offs = r[:, None] * cols + (col_start + c[None, :])
                x = tl.load(x_ptr + offs).to(tl.float32)
                ax = tl.abs(x)
                bad = tl.maximum(bad, tl.max(tl.where((x != x) | (ax == float("inf")), 1, 0)))
                amax = tl.maximum(amax, tl.max(ax))
            amax = tl.where(bad != 0, float("nan"), amax)
            if HAS_CLIP_TENSOR:
                amax = amax * tl.load(clip_ptr + tr).to(tl.float32)
            elif HAS_CLIP_SCALAR:
                amax = amax * clip_scalar
            s = amax * (1.0 / 448.0)
            scale = tl.where((s > 0.0) | (s != s), s, 1.0)

        for r_off in range(0, 128, 16):
            r = row_start + r_off + tl.arange(0, 16)
            offs = r[:, None] * cols + (col_start + c[None, :])
            x = tl.load(x_ptr + offs).to(tl.float32)
            q = _round_e4m3fn_tl(tl.div_rn(x, scale)) * scale
            tl.store(out_ptr + offs, q.to(out_ptr.dtype.element_ty))

    @triton.jit
    def _ternary_absmean_kernel(
        w_ptr,
        out_ptr,
        n_groups,
        eps,
        GROUP_SIZE: tl.constexpr,
        GROUPS_PER_PID: tl.constexpr,
    ):
        """Fused 1-pass BitNet b1.58 absmean ternary weight quantisation: s = max(mean(|w|), eps),
        q = clamp(rint(w / s), -1, 1) * s."""
        pid = tl.program_id(0).to(tl.int64)
        g_idx = pid * GROUPS_PER_PID + tl.arange(0, GROUPS_PER_PID)
        g_mask = g_idx < n_groups
        cols = tl.arange(0, GROUP_SIZE)
        offs = g_idx[:, None] * GROUP_SIZE + cols[None, :]
        mask_2d = g_mask[:, None]

        w_raw = tl.load(w_ptr + offs, mask=mask_2d, other=0.0)
        w = w_raw.to(tl.float32)
        scale = tl.maximum(tl.div_rn(tl.sum(tl.abs(w), axis=1), float(GROUP_SIZE)), eps)
        # Match eager ternary() division/rounding dtype so cached _wq agrees with absmean_scale to 0 ULP.
        scale_q = scale.to(w_ptr.dtype.element_ty).to(tl.float32)
        ratio = tl.div_rn(w, scale_q[:, None]).to(w_ptr.dtype.element_ty).to(tl.float32)
        codes = tl.minimum(tl.maximum(libdevice.rint(ratio), -1.0), 1.0)
        out = codes * scale_q[:, None]
        tl.store(out_ptr + offs, out.to(out_ptr.dtype.element_ty), mask=mask_2d)

    @triton.jit
    def _int8_act_fake_quant_kernel(
        x_ptr,
        out_ptr,
        cols,
        qmax,
        qmin,
        BLOCK_C: tl.constexpr,
        SINGLE_PASS: tl.constexpr,
    ):
        """Fused per-token symmetric absmax int8 activation fake-quantisation."""
        row = tl.program_id(0).to(tl.int64)
        row_base = row * cols
        if SINGLE_PASS:
            c = tl.arange(0, BLOCK_C)
            mask = c < cols
            x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
            amax = tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0)
            scale = tl.maximum(amax, 1e-5) * (1.0 / qmax)
            q = tl.minimum(tl.maximum(libdevice.rint(tl.div_rn(x, scale)), qmin), qmax) * scale
            tl.store(out_ptr + row_base + c, q.to(out_ptr.dtype.element_ty), mask=mask)
        else:
            amax = 0.0
            for start in range(0, cols, BLOCK_C):
                c = start + tl.arange(0, BLOCK_C)
                mask = c < cols
                x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.where(mask, tl.abs(x), 0.0), axis=0))
            scale = tl.maximum(amax, 1e-5) * (1.0 / qmax)
            for start in range(0, cols, BLOCK_C):
                c = start + tl.arange(0, BLOCK_C)
                mask = c < cols
                x = tl.load(x_ptr + row_base + c, mask=mask, other=0.0).to(tl.float32)
                q = tl.minimum(tl.maximum(libdevice.rint(tl.div_rn(x, scale)), qmin), qmax) * scale
                tl.store(out_ptr + row_base + c, q.to(out_ptr.dtype.element_ty), mask=mask)


# ─────────────────────────────────────────────────────────────── Python dispatchers


def fake_quantize_into(
    x: Tensor,
    spec: FormatSpec,
    *,
    out: Tensor | None = None,
    clip: Tensor | float | None = None,
    global_amax: Tensor | None = None,
    scale: Tensor | None = None,
    global_scale: Tensor | None = None,
    mx_rounding: str = "even",
) -> Tensor:
    """Fake-quantise a 2D matrix `x [rows, cols]` directly into `out` (in `out.dtype`, or `x.dtype` if None).

    Uses fused single-pass Triton kernels on CUDA for all supported formats (nvfp4, mxfp4, fp8, fp8_group,
    fp8_block), falling back to `formats.quantize(...).dequantize()` on CPU or unsupported layouts.
    """
    rows, cols = x.shape
    problem = spec.check_shape(rows, cols)
    if problem:
        raise ValueError(f"{spec.name}: a [{rows}, {cols}] matrix: {problem}")
    if mx_rounding not in MX_ROUNDING:
        raise ValueError(f"mx_rounding must be one of {MX_ROUNDING}, got {mx_rounding!r}")

    dst = torch.empty_like(x) if out is None else out
    if (
        not HAS_TRITON
        or not x.is_cuda
        or not dst.is_cuda
        or dst.shape != x.shape
        or not dst.is_contiguous()
        or x.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or dst.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        q = quantize(
            x,
            spec,
            clip=clip,
            global_amax=global_amax,
            scale=scale,
            global_scale=global_scale,
            mx_rounding=mx_rounding,
            track_saturation=False,
        )
        res = q.dequantize().to(dst.dtype)
        if out is not None:
            dst.copy_(res)
            return dst
        return res

    xc = x.contiguous()
    has_frozen = scale is not None
    frozen_t = scale.contiguous() if has_frozen else xc
    has_clip_tensor = isinstance(clip, Tensor)
    has_clip_scalar = isinstance(clip, (int, float))
    clip_t = clip.reshape(-1).contiguous() if has_clip_tensor else xc
    clip_s = float(clip) if has_clip_scalar else 1.0

    if spec.name == "nvfp4":
        if global_scale is not None:
            gs = global_scale.to(device=xc.device, dtype=torch.float32)
        else:
            ga = (
                torch.linalg.vector_norm(xc, ord=float("inf"))
                if global_amax is None
                else global_amax.to(device=xc.device)
            )
            gs = global_scale_from_amax(ga)
        per_row_gs = gs.dim() > 0
        gs_c = gs.reshape(-1).contiguous() if per_row_gs else gs.reshape(()).contiguous()
        blocks_per_row = cols // 16
        n_blocks = rows * blocks_per_row
        blocks_per_pid = 64
        grid = (triton.cdiv(n_blocks, blocks_per_pid),)
        _nvfp4_fake_quant_kernel[grid](
            xc,
            dst,
            gs_c,
            clip_t,
            frozen_t,
            n_blocks,
            blocks_per_row,
            clip_s,
            BLOCKS_PER_PID=blocks_per_pid,
            HAS_CLIP_TENSOR=has_clip_tensor,
            HAS_CLIP_SCALAR=has_clip_scalar,
            HAS_FROZEN=has_frozen,
            PER_ROW_GS=per_row_gs,
            num_warps=4,
        )
        return dst

    if spec.name == "mxfp4":
        blocks_per_row = cols // 32
        n_blocks = rows * blocks_per_row
        blocks_per_pid = 32
        grid = (triton.cdiv(n_blocks, blocks_per_pid),)
        _mxfp4_fake_quant_kernel[grid](
            xc,
            dst,
            clip_t,
            frozen_t,
            n_blocks,
            blocks_per_row,
            clip_s,
            BLOCKS_PER_PID=blocks_per_pid,
            ROUNDING=_MX_MODE_ID[mx_rounding],
            HAS_CLIP_TENSOR=has_clip_tensor,
            HAS_CLIP_SCALAR=has_clip_scalar,
            HAS_FROZEN=has_frozen,
            num_warps=4,
        )
        return dst

    if spec.name == "fp8_group":
        blocks_per_row = cols // 128
        n_blocks = rows * blocks_per_row
        blocks_per_pid = 8
        grid = (triton.cdiv(n_blocks, blocks_per_pid),)
        _fp8_group128_fake_quant_kernel[grid](
            xc,
            dst,
            clip_t,
            frozen_t,
            n_blocks,
            blocks_per_row,
            clip_s,
            BLOCKS_PER_PID=blocks_per_pid,
            HAS_CLIP_TENSOR=has_clip_tensor,
            HAS_CLIP_SCALAR=has_clip_scalar,
            HAS_FROZEN=has_frozen,
            num_warps=4,
        )
        return dst

    if spec.name == "fp8":
        single_pass = cols <= 4096
        block_c = triton.next_power_of_2(cols) if single_pass else 2048
        block_c = max(128, block_c)
        num_warps = 4 if block_c <= 1024 else 8
        _fp8_row_fake_quant_kernel[(rows,)](
            xc,
            dst,
            clip_t,
            frozen_t,
            cols,
            clip_s,
            BLOCK_C=block_c,
            SINGLE_PASS=single_pass,
            HAS_CLIP_TENSOR=has_clip_tensor,
            HAS_CLIP_SCALAR=has_clip_scalar,
            HAS_FROZEN=has_frozen,
            num_warps=num_warps,
        )
        return dst

    if spec.name == "fp8_block":
        grid_r, grid_c = rows // 128, cols // 128
        _fp8_block128_fake_quant_kernel[(grid_r, grid_c)](
            xc,
            dst,
            clip_t,
            frozen_t,
            cols,
            grid_c,
            clip_s,
            HAS_CLIP_TENSOR=has_clip_tensor,
            HAS_CLIP_SCALAR=has_clip_scalar,
            HAS_FROZEN=has_frozen,
            num_warps=4,
        )
        return dst

    # Any future custom FormatSpec falls back cleanly to the reference implementation.
    q = quantize(
        xc,
        spec,
        clip=clip,
        global_amax=global_amax,
        scale=scale,
        global_scale=global_scale,
        mx_rounding=mx_rounding,
        track_saturation=False,
    )
    dst.copy_(q.dequantize().to(dst.dtype))
    return dst


def fake_quantize_activation_fast(
    x: Tensor,
    spec: FormatSpec,
    global_amax: Tensor | None = None,
    mx_rounding: str = "even",
) -> Tensor:
    """Dynamic per-token activation fake-quantisation returning `x.dtype` directly (no fp32 materialisation)."""
    with torch.no_grad():
        flat = x.reshape(-1, x.shape[-1])
        ga = global_amax
        if spec.has_global_scale and ga is None:
            ga = torch.linalg.vector_norm(flat, ord=float("inf"), dim=1, keepdim=True)
        out = fake_quantize_into(flat, spec, global_amax=ga, mx_rounding=mx_rounding)
        return out.reshape(x.shape)


def ternary_absmean_into(w: Tensor, group_size: int, out: Tensor | None = None) -> Tensor:
    """BitNet b1.58 absmean ternary weight quantisation directly into `out` (in `w.dtype`)."""
    from palingenesis.qat.ternary import _eps

    dst = torch.empty_like(w) if out is None else out
    rows, cols = w.shape
    is_pow2 = group_size > 0 and (group_size & (group_size - 1)) == 0 and group_size <= 1024 and cols % group_size == 0
    if (
        not HAS_TRITON
        or not w.is_cuda
        or not dst.is_cuda
        or not is_pow2
        or dst.shape != w.shape
        or not dst.is_contiguous()
        or w.dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or dst.dtype not in (torch.float32, torch.bfloat16, torch.float16)
    ):
        from palingenesis.qat import quantize_weight

        res = quantize_weight(w, group_size).to(dst.dtype)
        if out is not None:
            dst.copy_(res)
            return dst
        return res

    wc = w.contiguous()
    n_groups = rows * (cols // group_size)
    groups_per_pid = max(1, 1024 // group_size)
    eps = _eps(wc.dtype)
    _ternary_absmean_kernel[(triton.cdiv(n_groups, groups_per_pid),)](
        wc,
        dst,
        n_groups,
        eps,
        GROUP_SIZE=group_size,
        GROUPS_PER_PID=groups_per_pid,
        num_warps=4,
    )
    return dst


def int8_activation_fake_quant_fast(x: Tensor, bits: int = 8) -> Tensor:
    """Fused per-token symmetric absmax int8 activation fake-quantisation (detached, same dtype/shape as `x`)."""
    qmax = float(2 ** (bits - 1) - 1)
    qmin = float(-(2 ** (bits - 1)))
    if not HAS_TRITON or not x.is_cuda or x.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        with torch.no_grad():
            scale = x.detach().abs().amax(-1, keepdim=True).clamp(min=1e-5) / qmax
            return ((x.detach() / scale).round().clamp(qmin, qmax) * scale).to(x.dtype)
    with torch.no_grad():
        flat = x.detach().reshape(-1, x.shape[-1]).contiguous()
        rows, cols = flat.shape
        dst = torch.empty_like(flat)
        single_pass = cols <= 4096
        block_c = max(128, triton.next_power_of_2(cols) if single_pass else 2048)
        num_warps = 4 if block_c <= 1024 else 8
        _int8_act_fake_quant_kernel[(rows,)](
            flat,
            dst,
            cols,
            qmax,
            qmin,
            BLOCK_C=block_c,
            SINGLE_PASS=single_pass,
            num_warps=num_warps,
        )
        return dst.reshape(x.shape)


# ─────────────────────────────────────────────────────────────── torch.compile custom_op registration

if hasattr(torch, "library") and hasattr(torch.library, "custom_op"):
    from palingenesis.qat.formats import ACTIVATION_FORMATS

    @torch.library.custom_op("palingenesis::qat_fake_quant_act", mutates_args=())
    def _qat_fake_quant_act_op(
        x: Tensor,
        spec_name: str,
        global_amax: Tensor | None,
        mx_rounding: str,
    ) -> Tensor:
        spec = ACTIVATION_FORMATS[spec_name]
        return fake_quantize_activation_fast(x, spec, global_amax=global_amax, mx_rounding=mx_rounding)

    @_qat_fake_quant_act_op.register_fake
    def _qat_fake_quant_act_fake(
        x: Tensor,
        spec_name: str,
        global_amax: Tensor | None,
        mx_rounding: str,
    ) -> Tensor:
        return torch.empty_like(x)

    @torch.library.custom_op("palingenesis::qat_int8_act_fake_quant", mutates_args=())
    def _qat_int8_act_op(x: Tensor, bits: int) -> Tensor:
        return int8_activation_fake_quant_fast(x, bits)

    @_qat_int8_act_op.register_fake
    def _qat_int8_act_fake(x: Tensor, bits: int) -> Tensor:
        return torch.empty_like(x)

    def compiled_activation_fake_quant(
        x: Tensor,
        spec: FormatSpec,
        global_amax: Tensor | None = None,
        mx_rounding: str = "even",
    ) -> Tensor:
        return _qat_fake_quant_act_op(x.detach(), spec.name, global_amax, mx_rounding)

    def compiled_int8_act_fake_quant(x: Tensor, bits: int = 8) -> Tensor:
        return _qat_int8_act_op(x.detach(), bits)
else:
    compiled_activation_fake_quant = fake_quantize_activation_fast
    compiled_int8_act_fake_quant = int8_activation_fake_quant_fast


__all__ = [
    "HAS_TRITON",
    "E2M1_MAX",
    "E4M3_MAX",
    "E4M3_SCALE_MIN",
    "compiled_activation_fake_quant",
    "compiled_int8_act_fake_quant",
    "fake_quantize_activation_fast",
    "fake_quantize_into",
    "int8_activation_fake_quant_fast",
    "ternary_absmean_into",
    "triton_available",
]
