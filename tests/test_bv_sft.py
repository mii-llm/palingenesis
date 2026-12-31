"""Tests for Bernoulli-Variance SFT (plugins.bv_sft) and chunked gated loss row gathering."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis import plugins  # noqa: E402
from palingenesis.config import Config  # noqa: E402
from palingenesis.logits import PostProcessedHead  # noqa: E402


def _reference_bv_sft(logits: torch.Tensor, labels: torch.Tensor, gamma: float = 0.5) -> torch.Tensor:
    """Explicit textbook implementation: mean-1 normalized (4 * p_t * (1 - p_t))^gamma * CE."""
    probs = torch.softmax(logits.float(), dim=-1)
    valid = labels != -100
    p_t = probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1).detach()
    raw = torch.where(valid, (4.0 * p_t * (1.0 - p_t)).clamp(min=0.0).pow(gamma), torch.zeros_like(p_t))
    mean_w = raw.sum() / valid.sum().clamp(min=1)
    gate = raw / mean_w.clamp(min=1e-8)
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(),
        labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).view_as(labels)
    return torch.where(valid, ce * gate, torch.zeros_like(ce)).sum()


@pytest.mark.parametrize("gamma", [0.25, 0.5, 1.0, 1.5])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_bv_sft_matches_textbook_reference(gamma, dtype):
    torch.manual_seed(42)
    B, S, V = 3, 12, 64
    logits = torch.randn(B, S, V, dtype=dtype, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[:, :4] = -100
    labels[1, :9] = -100

    ref = _reference_bv_sft(logits, labels, gamma=gamma)
    ref.backward()
    ref_grad = logits.grad.clone()
    logits.grad = None

    got = plugins._bv_sft_loss_fused(logits, labels, gamma=gamma)
    got.backward()

    torch.testing.assert_close(got.float(), ref.float(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits.grad.float(), ref_grad.float(), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("gamma", [0.5, 1.0])
@pytest.mark.parametrize("num_chunks", [1, 3, 7])
def test_chunked_bv_sft_matches_full_and_rows_gather(gamma, num_chunks):
    torch.manual_seed(7)
    B, S, D, V = 3, 13, 16, 48
    head = torch.nn.Linear(D, V, bias=False).double()
    hidden = torch.randn(B, S, D, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[:, :5] = -100
    labels[2, 9:] = -100
    weights = torch.rand(B, S, dtype=torch.float64) + 0.5
    denom = 11.0

    # Unchunked reference (with weights)
    logits = head(hidden)
    probs = torch.softmax(logits.float(), dim=-1)
    valid = labels != -100
    p_t = probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1).detach()
    raw = torch.where(valid, (4.0 * p_t * (1.0 - p_t)).clamp(min=0.0).pow(gamma), torch.zeros_like(p_t))
    gate = (raw / (raw.sum() / valid.sum().clamp(min=1)).clamp(min=1e-8)).to(logits.dtype)
    ce = torch.nn.functional.cross_entropy(
        logits.reshape(-1, V), labels.reshape(-1), reduction="none", ignore_index=-100
    ).view(B, S)
    ref = torch.where(valid, ce * gate * weights, torch.zeros_like(ce)).sum() / denom
    ref.backward()
    ref_h, ref_w = hidden.grad.clone(), head.weight.grad.clone()
    hidden.grad, head.weight.grad = None, None

    # Chunked without rows
    stats_full: dict = {}
    got = plugins.chunked_gated_loss(
        hidden,
        labels,
        head,
        "bv_sft",
        num_chunks=num_chunks,
        global_valid_tokens=denom,
        stats=stats_full,
        weights=weights,
        bv_sft_gamma=gamma,
    )
    got.backward()
    torch.testing.assert_close(got, ref.float(), rtol=1e-5, atol=1e-6, check_dtype=False)
    torch.testing.assert_close(hidden.grad, ref_h, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(head.weight.grad, ref_w, rtol=1e-5, atol=1e-7)
    assert stats_full["valid"] == int(valid.sum())
    assert abs(stats_full["gate_sum"] / stats_full["valid"] - 1.0) < 1e-4

    # Chunked with precomputed valid `rows`
    hidden.grad, head.weight.grad = None, None
    rows = torch.nonzero(valid.reshape(-1)).flatten()
    stats_rows: dict = {}
    got_rows = plugins.chunked_gated_loss(
        hidden,
        labels,
        head,
        "bv_sft",
        num_chunks=num_chunks,
        global_valid_tokens=denom,
        stats=stats_rows,
        weights=weights,
        bv_sft_gamma=gamma,
        rows=rows,
    )
    got_rows.backward()
    torch.testing.assert_close(got_rows, ref.float(), rtol=1e-5, atol=1e-6, check_dtype=False)
    torch.testing.assert_close(hidden.grad, ref_h, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(head.weight.grad, ref_w, rtol=1e-5, atol=1e-7)
    assert stats_rows["valid"] == stats_full["valid"]
    assert abs(stats_rows["ce_sum"] - stats_full["ce_sum"]) < 1e-4
    assert abs(stats_rows["gate_sum"] - stats_full["gate_sum"]) < 1e-4


@pytest.mark.parametrize("objective", ("deft", "dft", "info_sft", "bv_sft"))
def test_chunked_gated_rows_gather_matches_dense_all_objectives(objective):
    torch.manual_seed(11)
    B, S, D, V = 2, 10, 12, 32
    head = PostProcessedHead(torch.nn.Linear(D, V, bias=False).double(), multiplier=0.7, softcap=20.0)
    hidden = torch.randn(B, S, D, dtype=torch.float64, requires_grad=True)
    labels = torch.randint(0, V, (B, S))
    labels[:, :4] = -100
    rows = torch.nonzero((labels != -100).reshape(-1)).flatten()

    loss_dense = plugins.chunked_gated_loss(hidden, labels, head, objective, num_chunks=3, global_valid_tokens=12.0)
    loss_dense.backward()
    h_dense, w_dense = hidden.grad.clone(), head.weight.grad.clone()
    hidden.grad, head.weight.grad = None, None

    loss_rows = plugins.chunked_gated_loss(
        hidden, labels, head, objective, num_chunks=3, global_valid_tokens=12.0, rows=rows
    )
    loss_rows.backward()

    torch.testing.assert_close(loss_rows, loss_dense, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(hidden.grad, h_dense, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(head.weight.grad, w_dense, rtol=1e-5, atol=1e-7)


def test_bv_sft_all_masked_and_extreme_probs_are_finite():
    B, S, D, V = 2, 6, 8, 16
    head = torch.nn.Linear(D, V, bias=False)
    hidden = torch.randn(B, S, D, requires_grad=True)
    all_masked = torch.full((B, S), -100, dtype=torch.long)

    loss = plugins.chunked_gated_loss(hidden, all_masked, head, "bv_sft", num_chunks=2, global_valid_tokens=1.0)
    loss.backward()
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert torch.isfinite(hidden.grad).all()
    assert torch.all(hidden.grad == 0)

    # Extreme logits (p_t -> 1.0 and p_t -> 0.0) must stay finite (no NaN from 0**0.5 or 0/0)
    extreme = torch.zeros(1, 2, V, requires_grad=True)
    with torch.no_grad():
        extreme[0, 0, 3] = 50.0  # p_t == 1.0
        extreme[0, 1, 5] = 50.0  # target 0 has p_t == 0.0
    lbl = torch.tensor([[3, 0]], dtype=torch.long)
    out = plugins._bv_sft_loss_fused(extreme, lbl, gamma=0.5)
    out.backward()
    assert torch.isfinite(out)
    assert torch.isfinite(extreme.grad).all()


def test_bv_sft_frontier_peak_behavior():
    """Verify gate peaks at p_t = 0.5 and decays symmetrically toward 0 and 1."""
    probs = torch.tensor([0.05, 0.25, 0.50, 0.75, 0.95], dtype=torch.float32)
    # Construct logits [1, 5, 2] where softmax[..., 0] == probs
    logits = torch.stack([torch.log(probs), torch.log(1.0 - probs)], dim=-1).unsqueeze(0)
    labels = torch.zeros(1, 5, dtype=torch.long)
    p_t = torch.softmax(logits, dim=-1)[..., 0]
    raw = (4.0 * p_t * (1.0 - p_t)).sqrt()[0]
    # Peak at index 2 (p=0.5), symmetric around 0.5
    assert raw[2].item() == pytest.approx(1.0, abs=1e-6)
    assert raw[1].item() == pytest.approx(raw[3].item(), abs=1e-6)
    assert raw[0].item() == pytest.approx(raw[4].item(), abs=1e-6)
    assert raw[2] > raw[1] > raw[0] > 0.0
    assert torch.isfinite(plugins._bv_sft_loss_fused(logits, labels, gamma=0.5))


def test_bv_sft_config_validation():
    cfg = Config()
    cfg.plugins.bv_sft = True
    cfg.validate()  # valid on its own

    # Invalid gamma
    cfg_bad_gamma = Config()
    cfg_bad_gamma.plugins.bv_sft = True
    cfg_bad_gamma.plugins.bv_sft_gamma = 0.0
    with pytest.raises(Exception, match="bv_sft_gamma"):
        cfg_bad_gamma.validate()

    # Exclusive with dft / info_sft / pre_rl
    for other in ("dft", "deft", "cadft", "info_sft", "pre_rl"):
        c = Config()
        c.plugins.bv_sft = True
        setattr(c.plugins, other, True)
        with pytest.raises(Exception, match="Only one training objective"):
            c.validate()

    # Incompatible with DPO, SeCO, distill; composable with repeat_unlikelihood & stop_unlikelihood
    c_dpo = Config()
    c_dpo.dpo.enabled = True
    c_dpo.plugins.bv_sft = True
    with pytest.raises(Exception, match="bv_sft"):
        c_dpo.validate()

    c_seco = Config()
    c_seco.memory.seco = True
    c_seco.plugins.bv_sft = True
    with pytest.raises(Exception, match="bv_sft"):
        c_seco.validate()

    c_rep = Config()
    c_rep.plugins.bv_sft = True
    c_rep.data.repeat_unlikelihood = 5.0
    c_rep.data.stop_unlikelihood = 2.5
    c_rep.validate()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_bv_sft_cuda_bf16_parity():
    torch.manual_seed(0)
    B, S, D, V = 2, 16, 64, 512
    head = torch.nn.Linear(D, V, bias=False, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(B, S, D, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    labels = torch.randint(0, V, (B, S), device="cuda")
    labels[:, :6] = -100
    rows = torch.nonzero((labels != -100).reshape(-1)).flatten()

    ref = plugins._bv_sft_loss_fused(head(hidden), labels, gamma=0.5) / 20.0
    ref.backward()
    ref_h, ref_w = hidden.grad.clone(), head.weight.grad.clone()
    hidden.grad, head.weight.grad = None, None

    got = plugins.chunked_gated_loss(hidden, labels, head, "bv_sft", num_chunks=3, global_valid_tokens=20.0, rows=rows)
    got.backward()
    torch.testing.assert_close(got.float(), ref.float(), rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(hidden.grad.float(), ref_h.float(), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(head.weight.grad.float(), ref_w.float(), rtol=2e-2, atol=2e-2)
