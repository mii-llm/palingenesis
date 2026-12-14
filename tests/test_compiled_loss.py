"""The compiled cross-entropy (loss.precise_cross_entropy) computes the same loss and gradient as the eager float32
one, and layers wrapped for activation checkpointing are compiled inside their wrapper."""

import sys
import warnings
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import palingenesis.loss as L  # noqa: E402
from palingenesis.loss import IGNORE_INDEX, chunked_cross_entropy_loss, cross_entropy_loss  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _compiles() -> bool:
    try:
        torch.compile(lambda x: x + 1)(torch.ones(2, device=DEVICE))
        return True
    except Exception:  # noqa: BLE001
        return False


needs_compile = pytest.mark.skipif(not _compiles(), reason="torch.compile does not run here")


@pytest.fixture(autouse=True)
def _fresh_compile_state():
    L._compiled_cross_entropy, L._compile_failed = None, False
    yield
    L._compiled_cross_entropy, L._compile_failed = None, False


def _logits_and_targets(n=37, vocab=1000, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = (torch.randn(n, vocab, generator=g) * 4).to(DEVICE, torch.bfloat16)
    targets = torch.randint(0, vocab, (n,), generator=g).to(DEVICE)
    targets[::5] = IGNORE_INDEX
    return logits, targets


@needs_compile
@pytest.mark.parametrize("reduction", ["sum", "none"])
def test_compiled_matches_eager_float32(reduction):
    logits, targets = _logits_and_targets()
    results = []
    for compiled in (False, True):
        x = logits.clone().requires_grad_(True)
        loss = L.precise_cross_entropy(x, targets, reduction=reduction, compiled=compiled)
        assert loss.dtype == torch.float32
        loss.sum().backward()
        results.append((loss.detach(), x.grad.float()))
    (eager, eager_grad), (fused, fused_grad) = results
    torch.testing.assert_close(fused, eager, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(fused_grad, eager_grad, rtol=0, atol=2e-3)  # bf16 gradients: one ulp near 0.25
    assert L._compiled_cross_entropy is not None and not L._compile_failed


@needs_compile
def test_loss_functions_pass_compiled_through():
    torch.manual_seed(0)
    hidden = torch.randn(2, 9, 16, device=DEVICE, dtype=torch.bfloat16)
    head = torch.nn.Linear(16, 50, bias=False).to(DEVICE, torch.bfloat16)
    labels = torch.randint(0, 50, (2, 9), device=DEVICE)
    labels[:, :3] = IGNORE_INDEX
    weights = torch.rand(2, 9, device=DEVICE)
    for w in (None, weights):
        full = [cross_entropy_loss(head(hidden), labels, 12.0, weights=w, compiled=c) for c in (False, True)]
        torch.testing.assert_close(full[1], full[0], rtol=1e-5, atol=1e-5)
        chunked = []
        for c in (False, True):
            h = hidden.clone().requires_grad_(True)
            head.zero_grad()
            loss = chunked_cross_entropy_loss(h, labels, head, num_chunks=3, global_valid_tokens=12.0, weights=w,
                                              compiled=c)  # fmt: skip
            loss.backward()
            chunked.append((loss.detach(), h.grad.float(), head.weight.grad.float().clone()))
        torch.testing.assert_close(chunked[1][0], chunked[0][0], rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(chunked[1][1], chunked[0][1], rtol=0, atol=2e-3)
        torch.testing.assert_close(chunked[1][2], chunked[0][2], rtol=0, atol=2e-2)
        torch.testing.assert_close(chunked[0][0], full[0], rtol=1e-4, atol=1e-4)


def test_a_compile_failure_falls_back_to_eager_once(monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("no compiler here")

    monkeypatch.setattr(torch, "compile", broken)
    logits, targets = _logits_and_targets()
    eager = L.precise_cross_entropy(logits, targets)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = L.precise_cross_entropy(logits, targets, compiled=True)
        second = L.precise_cross_entropy(logits, targets, compiled=True)
    assert L._compile_failed
    torch.testing.assert_close(first, eager)
    torch.testing.assert_close(second, eager)


def test_checkpointed_layers_compile_outer_for_dense_and_inner_for_hybrid(monkeypatch):
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    from palingenesis.kernels import apply_activation_checkpointing
    from palingenesis.train import _compile_layers

    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                         num_attention_heads=2, num_key_value_heads=2)  # fmt: skip
    compiled = []
    monkeypatch.setattr(torch.nn.Module, "compile", lambda self, **kw: compiled.append(self))
    for mode in ("full", "selective", "none"):
        compiled.clear()
        model = LlamaForCausalLM(config)
        # Mark layer 1 as a hybrid recurrent layer (custom-op graph break -> must compile inner)
        model.model.layers[1].linear_attn = torch.nn.Identity()
        apply_activation_checkpointing(model, mode=mode)
        _compile_layers(model)
        layers = list(model.model.layers)
        inner = [getattr(layer, "_checkpoint_wrapped_module", layer) for layer in layers]
        assert compiled[0] is layers[0], mode  # graph-clean dense layer: outer wrapper compiled so SAC sees GEMMs
        assert compiled[1] is inner[1], mode  # hybrid/MoE layer: inner module compiled outside checkpoint wrapper


def test_precomputed_rows_give_the_same_loss_and_gradients():
    torch.manual_seed(0)
    hidden = torch.randn(2, 9, 16, device=DEVICE)
    head = torch.nn.Linear(16, 50, bias=False).to(DEVICE)
    labels = torch.randint(0, 50, (2, 9), device=DEVICE)
    labels[:, :4] = IGNORE_INDEX
    rows = torch.nonzero(labels.reshape(-1) != IGNORE_INDEX).flatten()
    results = []
    for given in (None, rows):
        h = hidden.clone().requires_grad_(True)
        head.zero_grad()
        loss = chunked_cross_entropy_loss(h, labels, head, num_chunks=3, global_valid_tokens=10.0, rows=given)
        loss.backward()
        results.append((loss.detach(), h.grad.clone(), head.weight.grad.clone()))
    for a, b in zip(*results):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
