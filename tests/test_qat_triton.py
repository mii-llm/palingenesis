"""Parity and edge-case tests for fused Triton QAT kernels (`palingenesis.qat.triton_quant`).

Verifies bit-exact agreement with `palingenesis.qat.formats` and `palingenesis.qat` on CUDA when available,
and transparent CPU fallback otherwise.
"""

from __future__ import annotations

import pytest
import torch

from palingenesis.qat import quantize_activations, quantize_weight
from palingenesis.qat.formats import ACTIVATION_FORMATS, FORMATS, MX_ROUNDING, quantize, quantize_activation
from palingenesis.qat.triton_quant import (
    HAS_TRITON,
    compiled_activation_fake_quant,
    fake_quantize_activation_fast,
    fake_quantize_into,
    int8_activation_fake_quant_fast,
    ternary_absmean_into,
)

CUDA = pytest.mark.skipif(not (torch.cuda.is_available() and HAS_TRITON), reason="needs CUDA + Triton")


def _ref_fake_quant(x, spec, **kwargs):
    return quantize(x, spec, track_saturation=False, **kwargs).dequantize().to(x.dtype)


@CUDA
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "fp8", "fp8_block"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_triton_weight_formats_exact_parity(fmt, dtype):
    torch.manual_seed(42)
    spec = FORMATS[fmt]
    x = torch.randn(256, 512, device="cuda", dtype=dtype) * 0.7
    # Inject zeros, tiny subnormals, and large outliers
    x[0, :32] = 0.0
    x[1, :16] = 1e-5
    x[2, 0] = 35.0

    ref = _ref_fake_quant(x, spec)
    got = fake_quantize_into(x, spec)
    assert got.dtype == dtype
    assert torch.equal(got, ref), f"max diff={(got.float() - ref.float()).abs().max().item()}"

    # Also test writing in-place into a preallocated buffer
    buf = torch.full_like(x, -999.0)
    out = fake_quantize_into(x, spec, out=buf)
    assert out is buf
    assert torch.equal(buf, ref)


@CUDA
@pytest.mark.parametrize("mx_rounding", MX_ROUNDING)
def test_triton_mxfp4_all_roundings_exact_parity(mx_rounding):
    torch.manual_seed(7)
    spec = FORMATS["mxfp4"]
    x = torch.randn(128, 384, device="cuda", dtype=torch.bfloat16) * 2.5
    # Test tie boundaries around 1.75 * 2^k
    x[0, 0] = 1.75
    x[1, 0] = 0.0
    ref = _ref_fake_quant(x, spec, mx_rounding=mx_rounding)
    got = fake_quantize_into(x, spec, mx_rounding=mx_rounding)
    assert torch.equal(got, ref)


@CUDA
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "fp8", "fp8_block"])
def test_triton_clip_and_frozen_scales_exact_parity(fmt):
    torch.manual_seed(11)
    spec = FORMATS[fmt]
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    clip_row = torch.linspace(0.55, 0.98, 256 // spec.block_rows, device="cuda", dtype=torch.float32).unsqueeze(1)

    # Tensor clip
    ref_clip = _ref_fake_quant(x, spec, clip=clip_row)
    got_clip = fake_quantize_into(x, spec, clip=clip_row)
    assert torch.equal(got_clip, ref_clip)

    # Scalar clip
    ref_sclip = _ref_fake_quant(x, spec, clip=0.8)
    got_sclip = fake_quantize_into(x, spec, clip=0.8)
    assert torch.equal(got_sclip, ref_sclip)

    # Frozen scales
    q0 = quantize(x, spec, track_saturation=False)
    x_moved = x + 0.05 * torch.randn_like(x)
    ref_frz = _ref_fake_quant(x_moved, spec, scale=q0.scale, global_scale=q0.global_scale)
    got_frz = fake_quantize_into(x_moved, spec, scale=q0.scale, global_scale=q0.global_scale)
    assert torch.equal(got_frz, ref_frz)


@CUDA
def test_triton_fp8_wide_row_two_pass_parity():
    """Rows wider than 4096 trigger the 2-pass streaming path in _fp8_row_fake_quant_kernel."""
    torch.manual_seed(99)
    spec = FORMATS["fp8"]
    x = torch.randn(64, 6144, device="cuda", dtype=torch.bfloat16)
    ref = _ref_fake_quant(x, spec)
    got = fake_quantize_into(x, spec)
    assert torch.equal(got, ref)


@CUDA
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "fp8", "fp8_group"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_activation_formats_exact_parity(fmt, dtype):
    torch.manual_seed(17)
    spec = ACTIVATION_FORMATS[fmt]
    x = torch.randn(2, 37, 256, device="cuda", dtype=dtype)
    ref = quantize_activation(x, spec).to(dtype)
    got = fake_quantize_activation_fast(x, spec)
    assert torch.equal(got, ref)

    # Also test custom_op wrapper
    got_op = compiled_activation_fake_quant(x, spec)
    assert torch.equal(got_op, ref)

    # Static global_amax for nvfp4
    if fmt == "nvfp4":
        ga = x.abs().amax().float()
        ref_s = quantize_activation(x, spec, global_amax=ga).to(dtype)
        got_s = fake_quantize_activation_fast(x, spec, global_amax=ga)
        assert torch.equal(got_s, ref_s)


@CUDA
@pytest.mark.parametrize("fmt", ["nvfp4", "mxfp4", "fp8", "fp8_block"])
def test_triton_nan_and_inf_propagation(fmt):
    """Non-finite weights must propagate NaN just like formats.quantize (never silently quantised away)."""
    spec = FORMATS[fmt]
    for bad in (float("nan"), float("inf")):
        x = torch.randn(128, 128, device="cuda", dtype=torch.float32)
        x[0, 0] = bad
        ref = _ref_fake_quant(x, spec)
        got = fake_quantize_into(x, spec)
        assert torch.equal(torch.isnan(got), torch.isnan(ref))


@CUDA
@pytest.mark.parametrize("group_size", [32, 64, 128, 256])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_triton_ternary_absmean_and_int8_act_parity(group_size, dtype):
    torch.manual_seed(23)
    w = torch.randn(128, 512, device="cuda", dtype=dtype)
    ref = quantize_weight(w, group_size)
    got = ternary_absmean_into(w, group_size)
    torch.testing.assert_close(got, ref, rtol=1e-3 if dtype == torch.bfloat16 else 1e-6, atol=1e-4)

    x = torch.randn(4, 32, 512, device="cuda", dtype=dtype, requires_grad=True)
    y_fast = quantize_activations(x, 8)
    y_fast.sum().backward()
    assert x.grad is not None and torch.allclose(x.grad, torch.ones_like(x))
    # Compare values against fp32 reference formula
    qmax = 127.0
    xf = x.detach().float()
    scale = xf.abs().amax(-1, keepdim=True).clamp(min=1e-5) / qmax
    ref_act = ((xf / scale).round().clamp(-128, 127) * scale).to(dtype)
    got_act = int8_activation_fake_quant_fast(x, 8)
    assert torch.equal(got_act, ref_act)


def test_cpu_fallback_parity():
    torch.manual_seed(5)
    for fmt, spec in FORMATS.items():
        x = torch.randn(128, 128, dtype=torch.bfloat16)
        ref = _ref_fake_quant(x, spec)
        got = fake_quantize_into(x, spec)
        assert torch.equal(got, ref), fmt
    w = torch.randn(64, 128, dtype=torch.float32)
    assert torch.equal(ternary_absmean_into(w, 64), quantize_weight(w, 64))
