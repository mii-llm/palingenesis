"""Tests for train.embed_eps (split-epsilon RL optimizer damping unseen vocabulary rows)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from palingenesis.merge import is_vocab_param
from palingenesis.rl.config import (
    RewardConfig,
    RLConfig,
    RLConfigError,
    RLDataConfig,
    RLLoRAConfig,
    RLModelConfig,
    RLTrainConfig,
)
from palingenesis.rl.trainer import _optimizer


class _TinyLM(nn.Module):
    def __init__(self, vocab=32, dim=64):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(vocab, dim)
        self.model.layers = nn.ModuleList([nn.Linear(dim, dim, bias=False)])
        self.model.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)


def _train_cfg(optimizer="adamw", adam_eps=0.0, embed_eps=1e-8, lr=1e-5):
    return SimpleNamespace(
        optimizer=optimizer,
        adam_eps=adam_eps,
        embed_eps=embed_eps,
        learning_rate=lr,
        adam_beta1=0.9,
        adam_beta2=0.95,
        weight_decay=0.0,
        cpu_offload=False,
        seed=0,
        bf16_rounding="kahan",
        muon_options=lambda: {
            "ns_method": "gram",
            "scale": "moonlight",
            "momentum": 0.95,
            "min_dim": 32,
            "backend": "torch",
            "compile": False,
        },
    )


def test_is_vocab_param_architecture_agnostic():
    for name in (
        "model.embed_tokens.weight",
        "lm_head.weight",
        "transformer.wte.weight",
        "transformer.wpe.weight",
        "gpt_neox.embed_in.weight",
        "embed_out.weight",
        "bert.embeddings.word_embeddings.weight",
        "tok_embeddings.weight",
        "shared.weight",
        "model.shared.weight",
        "output.weight",
    ):
        assert is_vocab_param(name), name
    for name in (
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.layers.0.mlp.down_proj.weight",
        "model.norm.weight",
        "model.visual.patch_embed.proj.weight",
        "model.vision_tower.embeddings.patch_embedding.weight",
    ):
        assert not is_vocab_param(name), name


@pytest.mark.parametrize("optimizer", ["adamw", "adamw_bf16", "muon"])
def test_split_vocab_eps_groups(optimizer):
    m = _TinyLM()
    named = list(m.named_parameters())
    names = [n for n, _ in named]
    params = [p for _, p in named]
    opt = _optimizer(params, _train_cfg(optimizer=optimizer, embed_eps=1e-8), "cpu", names=names)
    eps_by_id = {id(p): g["eps"] for g in opt.param_groups for p in g["params"]}
    assert eps_by_id[id(m.model.embed_tokens.weight)] == pytest.approx(1e-8)
    assert eps_by_id[id(m.lm_head.weight)] == pytest.approx(1e-8)
    assert eps_by_id[id(m.model.norm.weight)] == pytest.approx(1e-15)
    if optimizer != "muon":
        assert eps_by_id[id(m.model.layers[0].weight)] == pytest.approx(1e-15)


def test_embed_eps_damps_softmax_tail_drift_while_preserving_trunk_step():
    """Core numerical mechanism: unseen vocabulary rows get tiny ~1e-10 softmax-tail gradients.
    Under global eps=1e-15, AdamW normalises them to full +-lr; under embed_eps=1e-8 they are
    damped by ~100x while trunk gradients (~1e-6) continue stepping at full lr."""
    lr = 1e-5
    trunk_grad = 1e-6
    unseen_vocab_grad = 1e-10
    seen_vocab_grad = 1e-5

    def run_one(embed_eps: float):
        torch.manual_seed(0)
        m = _TinyLM(vocab=16, dim=8)
        w_embed0 = m.model.embed_tokens.weight.detach().clone()
        w_trunk0 = m.model.layers[0].weight.detach().clone()
        named = list(m.named_parameters())
        opt = _optimizer(
            [p for _, p in named],
            _train_cfg(optimizer="adamw", adam_eps=1e-15, embed_eps=embed_eps, lr=lr),
            "cpu",
            names=[n for n, _ in named],
        )
        m.model.embed_tokens.weight.grad = torch.full_like(w_embed0, unseen_vocab_grad)
        m.model.embed_tokens.weight.grad[0].fill_(seen_vocab_grad)
        m.model.layers[0].weight.grad = torch.full_like(w_trunk0, trunk_grad)
        m.model.norm.weight.grad = torch.zeros_like(m.model.norm.weight)
        m.model.norm.bias.grad = torch.zeros_like(m.model.norm.bias)
        m.lm_head.weight.grad = torch.full_like(m.lm_head.weight, unseen_vocab_grad)
        opt.step()
        unseen_move = (m.model.embed_tokens.weight[1:] - w_embed0[1:]).abs().mean().item()
        seen_move = (m.model.embed_tokens.weight[0] - w_embed0[0]).abs().mean().item()
        trunk_move = (m.model.layers[0].weight - w_trunk0).abs().mean().item()
        return unseen_move, seen_move, trunk_move

    u_flat, s_flat, t_flat = run_one(0.0)
    u_split, s_split, t_split = run_one(1e-8)

    # Under global 1e-15, even 1e-10 unseen tail gradients move by full lr!
    assert u_flat == pytest.approx(lr, rel=1e-2)
    # Under embed_eps=1e-8, unseen tail rows are damped by ~100x while active vocab & trunk stay near lr
    assert u_split < 0.02 * u_flat
    assert s_split > 0.99 * lr
    assert t_split == pytest.approx(t_flat, rel=1e-5)
    assert t_split == pytest.approx(lr, rel=1e-2)


def test_embed_eps_config_validation():
    def make_cfg(**kwargs):
        return RLConfig(
            model=RLModelConfig(policy="toy"),
            data=RLDataConfig(dataset="toy.jsonl"),
            rewards={"r": RewardConfig(fn="exact")},
            **kwargs,
        )

    make_cfg(train=RLTrainConfig(embed_eps=1e-8)).validate()

    with pytest.raises(RLConfigError, match="embed_eps"):
        make_cfg(train=RLTrainConfig(embed_eps=-1e-8)).validate()

    with pytest.raises(RLConfigError, match="lora.rank"):
        make_cfg(train=RLTrainConfig(embed_eps=1e-8), lora=RLLoRAConfig(rank=8)).validate()

    with pytest.raises(RLConfigError, match="8-bit"):
        make_cfg(train=RLTrainConfig(optimizer="adamw8bit", embed_eps=1e-12)).validate()
