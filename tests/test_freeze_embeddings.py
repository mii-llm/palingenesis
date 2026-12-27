"""Tests for train.freeze_embeddings (Config validation + SFT / chunked CE / KD / DPO backward)."""

from __future__ import annotations

import torch
import torch.nn as nn

from palingenesis.config import Config
from palingenesis.distill.chunked import chunked_rows_loss
from palingenesis.distill.losses import divergence
from palingenesis.dpo import preference_step, token_logps
from palingenesis.loss import chunked_cross_entropy_loss
from palingenesis.train import _freeze_embeddings


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 64, dim: int = 16, tied: bool = True):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, dim)
        self.block = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        if tied:
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_output_embeddings(self):
        return self.lm_head

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.block(self.embed_tokens(input_ids))


def test_freeze_embeddings_config_validation():
    cfg = Config()
    assert cfg.train.freeze_embeddings is False
    cfg.train.freeze_embeddings = True
    cfg.model.init = "random"
    errs = cfg._init_errors()
    assert any("freeze_embeddings" in e for e in errs)


def test_freeze_embeddings_tied_and_untied():
    for tied in (True, False):
        m = _TinyLM(tied=tied)
        _freeze_embeddings(m)
        assert not m.embed_tokens.weight.requires_grad
        assert not m.lm_head.weight.requires_grad
        assert all(p.requires_grad for p in m.block.parameters())


def test_freeze_embeddings_chunked_ce_kd_and_dpo_backward():
    torch.manual_seed(0)
    for tied in (True, False):
        m = _TinyLM(vocab=64, dim=16, tied=tied)
        _freeze_embeddings(m)
        w_emb_before = m.embed_tokens.weight.detach().clone()
        w_head_before = m.lm_head.weight.detach().clone()

        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
        ids = torch.randint(0, 64, (4, 8))
        labels = ids.clone()
        labels[:, :2] = -100

        # 1) Fused chunked CE backward with frozen lm_head
        opt.zero_grad()
        h = m.forward_hidden(ids)
        loss = chunked_cross_entropy_loss(h[:, :-1], labels[:, 1:], m.lm_head, num_chunks=2, global_valid_tokens=24.0)
        loss.backward()
        assert m.embed_tokens.weight.grad is None
        assert m.lm_head.weight.grad is None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.block.parameters())
        opt.step()

        # 2) Chunked reverse-KL KD backward with frozen lm_head
        opt.zero_grad()
        h = m.forward_hidden(ids)[:, :-1]
        valid_rows = torch.nonzero(labels[:, 1:].reshape(-1) != -100).flatten()
        teacher_lp = torch.log_softmax(torch.randn(valid_rows.numel(), 64), dim=-1)
        kd = chunked_rows_loss(
            h,
            valid_rows,
            m.lm_head,
            lambda s_logits, a, b: (
                divergence(teacher_lp[a:b], torch.log_softmax(s_logits, dim=-1), None, "reverse_kl").sum(),
                {},
            ),
            denom=float(valid_rows.numel()),
            slice_rows=6,
        )
        kd.backward()
        assert m.embed_tokens.weight.grad is None
        assert m.lm_head.weight.grad is None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.block.parameters())
        opt.step()

        # 3) DPO preference_step (hits _frozen_linear_head fast path!)
        opt.zero_grad()
        h = m.forward_hidden(ids)
        with torch.no_grad():
            ref_lp = token_logps(h.detach(), labels, m.lm_head, num_chunks=2)
        step = preference_step(
            h,
            labels,
            m.lm_head,
            ref_lp,
            num_pairs=2,
            beta=0.1,
            sft_weight=0.2,
            length_norm=True,
            num_chunks=2,
        )
        step.loss.backward()
        assert m.embed_tokens.weight.grad is None
        assert m.lm_head.weight.grad is None
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.block.parameters())
        opt.step()

        assert torch.equal(m.embed_tokens.weight, w_emb_before)
        assert torch.equal(m.lm_head.weight, w_head_before)
