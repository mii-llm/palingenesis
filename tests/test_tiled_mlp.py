"""Unit tests for `palingenesis.tiled_mlp`:
- 3x -> 2x MLP recompute-output elision under full GC on pure pre-norm decoder layers
- Safe fallback (no elision) on Gemma 2/3 (`post_feedforward_layernorm`) and MoE `shared_expert`
- Batch-size-aware token tiling (`B * S > tile`, `B > tile`, 2D inputs)
- LoRA mixed `requires_grad` (frozen base weights, frozen `x`, unused trainable params)
- Composition with `OffloadedCheckpointWrapper` / `BoundaryOffloadManager`
"""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Gemma2Config, Gemma2ForCausalLM, LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from palingenesis.activation_offload import BoundaryOffloadManager, OffloadOptions
from palingenesis.distributed import _find_transformer_layers
from palingenesis.kernels import apply_activation_checkpointing
from palingenesis.tiled_mlp import apply_tiled_mlp


def _tiny_qwen3(dtype=torch.float64):
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_cache=False,
    )
    return Qwen3ForCausalLM(cfg).to(dtype).train()


def _tiny_llama(dtype=torch.float64):
    torch.manual_seed(1)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        attention_dropout=0.0,
        use_cache=False,
    )
    return LlamaForCausalLM(cfg).to(dtype).train()


def _tiny_gemma2(dtype=torch.float64):
    torch.manual_seed(2)
    cfg = Gemma2Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        sliding_window=16,
        attention_dropout=0.0,
        use_cache=False,
    )
    return Gemma2ForCausalLM(cfg).to(dtype).train()


@pytest.mark.parametrize("builder", [_tiny_qwen3, _tiny_llama])
@pytest.mark.parametrize("use_boundary_offload", [False, True])
def test_tiled_mlp_full_gc_elides_recompute_on_prenorm_decoder_layer(builder, use_boundary_offload):
    """Pure pre-norm decoder layers skip recomputing MLP output during full-GC backward recompute
    (2x MLP executions total per step instead of 3x) with exact fp64 gradients."""
    ref = builder(dtype=torch.float64)
    tiled = copy.deepcopy(ref)

    apply_activation_checkpointing(ref, mode="full")

    assert apply_tiled_mlp(tiled, tile_tokens=8) == 2
    for layer in _find_transformer_layers(tiled):
        assert layer.mlp._pgs_tiled_mlp_skip_recompute is True

    mgr = None
    if use_boundary_offload:
        mgr = BoundaryOffloadManager(len(_find_transformer_layers(tiled)), "cpu", OffloadOptions(min_bytes=0))
    apply_activation_checkpointing(tiled, mode="full", offload_manager=mgr)

    # Count gate_proj calls on layer 0: B=2, S=12 -> eff_tile=4 -> 3 tiles per MLP pass.
    # Without elision full GC would run 3 passes (9 calls); with elision it runs 2 passes (6 calls).
    calls = []
    inner0 = _find_transformer_layers(tiled)[0]._checkpoint_wrapped_module
    hook = inner0.mlp.gate_proj.register_forward_hook(lambda _m, inp, _out: calls.append(inp[0].shape))

    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(7))
    ref_loss = ref(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()

    if mgr is not None:
        with mgr.saving():
            tiled_loss = tiled(input_ids=ids, labels=ids, use_cache=False).loss
    else:
        tiled_loss = tiled(input_ids=ids, labels=ids, use_cache=False).loss
    tiled_loss.backward()
    hook.remove()
    if mgr is not None:
        mgr.close()

    assert len(calls) == 6, f"Expected 2 passes x 3 tiles = 6 calls, got {len(calls)}"
    assert all(shape[0] * shape[1] <= 8 for shape in calls)
    assert torch.allclose(tiled_loss, ref_loss, rtol=1e-12, atol=1e-12)
    for (nr, pr), (_, pt) in zip(ref.named_parameters(), tiled.named_parameters()):
        assert torch.allclose(pt.grad, pr.grad, rtol=1e-10, atol=1e-10), nr


def test_tiled_mlp_full_gc_preserves_recompute_on_gemma2_post_feedforward_layernorm():
    """Gemma 2/3 has `post_feedforward_layernorm` after `mlp`, so `skip_recompute_out` must stay False
    and produce 100% exact gradients under full GC."""
    ref = _tiny_gemma2(dtype=torch.float64)
    tiled = copy.deepcopy(ref)

    apply_activation_checkpointing(ref, mode="full")
    assert apply_tiled_mlp(tiled, tile_tokens=8) == 2
    for layer in _find_transformer_layers(tiled):
        assert layer.mlp._pgs_tiled_mlp_skip_recompute is False
    apply_activation_checkpointing(tiled, mode="full")

    calls = []
    inner0 = _find_transformer_layers(tiled)[0]._checkpoint_wrapped_module
    hook = inner0.mlp.gate_proj.register_forward_hook(lambda _m, inp, _out: calls.append(inp[0].shape))

    ids = torch.randint(0, 64, (2, 12), generator=torch.Generator().manual_seed(9))
    ref_loss = ref(input_ids=ids, labels=ids, use_cache=False).loss
    ref_loss.backward()

    tiled_loss = tiled(input_ids=ids, labels=ids, use_cache=False).loss
    tiled_loss.backward()
    hook.remove()

    # Gemma2 runs forward (3 tiles) + recompute (3 tiles) + tiled backward (3 tiles) = 9 calls.
    assert len(calls) == 9
    assert torch.allclose(tiled_loss, ref_loss, rtol=1e-12, atol=1e-12)
    for (nr, pr), (_, pt) in zip(ref.named_parameters(), tiled.named_parameters()):
        assert torch.allclose(pt.grad, pr.grad, rtol=1e-10, atol=1e-10), nr


def test_tiled_mlp_shared_expert_never_elides_recompute():
    """MoE `shared_expert` is multiplied by `sigmoid(shared_expert_gate(x))`, so its forward value
    is required by the gate's backward during checkpoint recomputation."""

    class _SwiGLU(nn.Module):
        def __init__(self, d=16, inter=32):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float64)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _GatedSharedMoE(nn.Module):
        def __init__(self, d=16):
            super().__init__()
            self.shared_expert = _SwiGLU(d=d)
            self.shared_expert_gate = nn.Linear(d, 1, bias=False, dtype=torch.float64)

        def forward(self, x):
            return x + torch.sigmoid(self.shared_expert_gate(x)) * self.shared_expert(x)

    torch.manual_seed(3)
    ref = _GatedSharedMoE()
    tiled = copy.deepcopy(ref)
    assert apply_tiled_mlp(tiled, tile_tokens=6) == 1
    assert tiled.shared_expert._pgs_tiled_mlp_skip_recompute is False

    x_ref = torch.randn(2, 10, 16, dtype=torch.float64, requires_grad=True)
    x_tiled = x_ref.detach().clone().requires_grad_(True)

    y_ref = torch.utils.checkpoint.checkpoint(ref, x_ref, use_reentrant=False)
    y_tiled = torch.utils.checkpoint.checkpoint(tiled, x_tiled, use_reentrant=False)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_tiled.backward(g)

    assert torch.allclose(y_tiled, y_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(x_tiled.grad, x_ref.grad, rtol=1e-10, atol=1e-10)
    for (nr, pr), (_, pt) in zip(ref.named_parameters(), tiled.named_parameters()):
        assert torch.allclose(pt.grad, pr.grad, rtol=1e-10, atol=1e-10), nr


@pytest.mark.parametrize(
    "shape,tile_tokens",
    [
        ((2, 10, 16), 12),  # S <= tile < B * S (previously bypassed tiling!)
        ((10, 4, 16), 6),  # B > tile (flattens [B, S, H] -> [1, B*S, H])
        ((25, 16), 8),  # 2D flattened packed input
    ],
)
def test_tiled_mlp_batch_size_bounds_tokens_per_tile(shape, tile_tokens):
    class _SwiGLU(nn.Module):
        def __init__(self, d=16, inter=32):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float64)

        def forward(self, x):
            return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _SwiGLU()

        def forward(self, x):
            return self.mlp(x)

    torch.manual_seed(4)
    ref = _Wrap()
    tiled = copy.deepcopy(ref)
    assert apply_tiled_mlp(tiled, tile_tokens=tile_tokens) == 1

    seen_tokens = []
    hook = tiled.mlp.gate_proj.register_forward_hook(
        lambda _m, inp, _out: seen_tokens.append(inp[0].numel() // inp[0].shape[-1])
    )

    x_ref = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    x_tiled = x_ref.detach().clone().requires_grad_(True)
    y_ref = ref(x_ref)
    y_tiled = tiled(x_tiled)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_tiled.backward(g)
    hook.remove()

    assert seen_tokens and all(n <= tile_tokens for n in seen_tokens)
    assert torch.allclose(y_tiled, y_ref, rtol=1e-12, atol=1e-12)
    assert torch.allclose(x_tiled.grad, x_ref.grad, rtol=1e-10, atol=1e-10)
    for (nr, pr), (_, pt) in zip(ref.named_parameters(), tiled.named_parameters()):
        assert torch.allclose(pt.grad, pr.grad, rtol=1e-10, atol=1e-10), nr


def test_tiled_mlp_lora_mixed_requires_grad_and_frozen_input():
    """Handles frozen base weights, frozen input `x` (`requires_grad=False`), and unused trainable params."""

    class _LoRAMLP(nn.Module):
        def __init__(self, d=16, inter=32, rank=4):
            super().__init__()
            self.gate_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.up_proj = nn.Linear(d, inter, bias=False, dtype=torch.float64)
            self.down_proj = nn.Linear(inter, d, bias=False, dtype=torch.float64)
            for p in (self.gate_proj.weight, self.up_proj.weight, self.down_proj.weight):
                p.requires_grad_(False)
            self.lora_a = nn.Parameter(torch.randn(rank, d, dtype=torch.float64) * 0.1)
            self.lora_b = nn.Parameter(torch.randn(inter, rank, dtype=torch.float64) * 0.1)
            self.unused_adapter = nn.Parameter(torch.randn(rank, d, dtype=torch.float64))

        def forward(self, x):
            gate = self.gate_proj(x) + F.linear(F.linear(x, self.lora_a), self.lora_b)
            return self.down_proj(F.silu(gate) * self.up_proj(x))

    class _Wrap(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _LoRAMLP()

        def forward(self, x):
            return self.mlp(x)

    torch.manual_seed(5)
    ref = _Wrap()
    tiled = copy.deepcopy(ref)
    assert apply_tiled_mlp(tiled, tile_tokens=6) == 1

    x = torch.randn(2, 11, 16, dtype=torch.float64, requires_grad=False)
    y_ref = ref(x)
    y_tiled = tiled(x)
    g = torch.randn_like(y_ref)
    y_ref.backward(g)
    y_tiled.backward(g)

    assert torch.allclose(y_tiled, y_ref, rtol=1e-12, atol=1e-12)
    assert tiled.mlp.gate_proj.weight.grad is None
    assert tiled.mlp.unused_adapter.grad is None
    assert torch.allclose(tiled.mlp.lora_a.grad, ref.mlp.lora_a.grad, rtol=1e-10, atol=1e-10)
    assert torch.allclose(tiled.mlp.lora_b.grad, ref.mlp.lora_b.grad, rtol=1e-10, atol=1e-10)
