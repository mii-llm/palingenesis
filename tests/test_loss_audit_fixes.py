"""Regression tests for RL score centering + is_floor, SharedVocab many-to-one projection, and stale_masked metrics."""

from __future__ import annotations

import torch

from palingenesis.opd.losses import SharedVocab
from palingenesis.rl.config import RLLossConfig
from palingenesis.rl.losses import (
    SampledLogProbs,
    SamplerCandidates,
    decoupled_metrics,
    policy_loss,
)


def test_cispo_is_floor_score_centering_zero_expected_gradient():
    """With cispo + is_floor + score_centering, the expected centered gradient over the full support is zero."""
    torch.manual_seed(0)
    V = 6
    logits = torch.tensor([1.2, -0.4, 0.3, -1.5, 0.8, -0.9], dtype=torch.float64, requires_grad=True)
    # Sampler distribution μ differing from π so some tokens fall below is_floor=0.8 and some above is_cap=2.0
    mu_logits = torch.tensor([0.1, 0.9, -0.8, 1.4, -0.2, 0.5], dtype=torch.float64)
    mu_lp = torch.log_softmax(mu_logits, dim=-1)
    mu_p = mu_lp.exp()

    cfg = RLLossConfig(type="cispo", is_cap=2.0, is_floor=0.8, score_centering="all", score_centering_k=V)
    cand_ids = torch.arange(V, dtype=torch.long).unsqueeze(0)
    cand_lp_mu = mu_lp.unsqueeze(0)

    expected_grad = torch.zeros_like(logits)
    for y in range(V):
        if logits.grad is not None:
            logits.grad.zero_()
        pi_lp = torch.log_softmax(logits, dim=-1)
        sampler = SamplerCandidates(
            ids=cand_ids,
            logprobs=cand_lp_mu,
            present=torch.tensor([True]),
            complete=torch.tensor([True]),
            support=False,
        )
        sampled = SampledLogProbs(
            lp=pi_lp[y : y + 1],
            entropy=None,
            candidate_lp=pi_lp.unsqueeze(0),
            valid=torch.tensor([True]),
            sampler=sampler,
        )
        loss, _ = policy_loss(
            lp=sampled.lp,
            behaviour=mu_lp[y : y + 1],
            advantage=torch.tensor([-1.5], dtype=torch.float64),
            weight=torch.tensor([1.0], dtype=torch.float64),
            seq=torch.tensor([0], dtype=torch.long),
            n_seq=1,
            seq_len=torch.tensor([1.0], dtype=torch.float64),
            config=cfg,
            sampled=sampled,
        )
        loss.backward()
        expected_grad += mu_p[y] * logits.grad.detach()

    assert expected_grad.abs().max().item() < 1e-6, f"Centered gradient did not average to zero: {expected_grad}"


def test_shared_vocab_project_many_to_one_preserves_mass_and_gradients():
    """Mapping multiple student tokens to the same teacher token preserves total probability 1.0 and all gradients."""
    logits = torch.tensor([[0.5, -0.2, 0.1, 0.4, -0.7, 0.9, 1.1, -0.3]], dtype=torch.float64, requires_grad=True)
    logp = torch.log_softmax(logits, dim=-1)
    # Two student-only tokens (5, 6) -> teacher token 2; plus a 1-to-1 mapping (7 -> 3)
    vocab = SharedVocab(size=5, swap={5: 2, 6: 2, 7: 3})
    proj = vocab.project(logp)

    probs = proj.exp()
    assert torch.allclose(probs.sum(dim=-1), torch.ones(1, dtype=torch.float64), atol=1e-7)

    raw_p = logp.detach().exp()
    assert torch.allclose(probs[0, 2], raw_p[0, 2] + raw_p[0, 5] + raw_p[0, 6], atol=1e-7)
    assert torch.allclose(probs[0, 3], raw_p[0, 3] + raw_p[0, 7], atol=1e-7)

    # Gradients must flow to ALL merged source tokens (both 5 and 6, plus target 2)
    proj[0, 2].backward()
    assert logits.grad[0, 2].item() > 0.0
    assert logits.grad[0, 5].item() > 0.0
    assert logits.grad[0, 6].item() > 0.0


def test_policy_loss_keeps_stale_masked_with_support_candidates():
    """policy/stale_masked must not be overwritten when rollout.stale=mask is used with top_p/top_k support."""
    N, K = 4, 3
    lp = torch.tensor([-0.5, -0.7, -0.4, -0.9], requires_grad=True)
    beh = torch.tensor([-0.5, -0.7, -0.4, -0.9])
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    weight = torch.ones(N)
    seq = torch.zeros(N, dtype=torch.long)
    seq_len = torch.tensor([float(N)])
    fresh = torch.tensor([True, False, True, False])

    sampler = SamplerCandidates(
        ids=torch.zeros((N, K), dtype=torch.long),
        logprobs=torch.full((N, K), -1.0),
        present=torch.ones(N, dtype=torch.bool),
        complete=torch.ones(N, dtype=torch.bool),
        support=True,
    )
    sampled = SampledLogProbs(
        lp=lp,
        entropy=None,
        candidate_lp=torch.full((N, K), -1.0),
        valid=torch.ones(N, dtype=torch.bool),
        sampler=sampler,
    )
    cfg = RLLossConfig(type="cispo")
    _, stats = policy_loss(lp, beh, adv, weight, seq, 1, seq_len, cfg, sampled=sampled, fresh=fresh)

    assert "stale_masked" in stats
    assert "support_tokens" in stats
    assert stats["stale_masked"].item() == 2.0
    metrics = decoupled_metrics({k: float(v.item()) for k, v in stats.items()})
    assert metrics["policy/stale_masked"] == 0.5
