"""palingenesis.fast_gated_deltanet: the copy of transformers' Gated DeltaNet forward that continues a cached chunk
without torch.cat-ing the conv context. It must give transformers' outputs, gradients and cache, and it must only ever
replace the exact source it was copied from: a transformers upgrade that changes that source fails
test_installed_source_is_the_copied_one, which is the signal to re-copy the forward and re-run the GPU test."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

pytest.importorskip("transformers")

from palingenesis import fast_gated_deltanet as fgd  # noqa: E402


def _model(device="cpu", dtype=torch.float32):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        layer_types=["linear_attention", "full_attention", "linear_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, max_position_embeddings=256, attention_dropout=0.0,
    )  # fmt: skip
    model = Qwen3_5ForCausalLM(cfg).to(device, dtype).train()
    with torch.no_grad():  # a recurrence that carries information across the chunks
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                p.uniform_(-1.0, 1.0)
    return model


def test_installed_source_is_the_copied_one():
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5GatedDeltaNet
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeGatedDeltaNet

    for cls in (Qwen3_5GatedDeltaNet, Qwen3_5MoeGatedDeltaNet):
        assert fgd.source_sha256(cls) == fgd.SOURCE_SHA256, (
            f"{cls.__name__}.forward changed in this transformers: palingenesis.fast_gated_deltanet does not patch it "
            "(training stays correct, without the speed-up). Copy the new forward into fast_gated_deltanet.forward, "
            "keep the marked branch, update SOURCE_SHA256, and run test_cached_chunks_match_transformers on a GPU."
        )


def test_only_matching_layers_are_patched_and_restored():
    model = _model()
    layers = [m for m in model.modules() if type(m).__name__ in fgd.CLASS_NAMES]
    assert len(layers) == 2
    if any(layer.causal_conv1d_fn is None for layer in layers):  # without causal-conv1d: nothing to patch
        with fgd.patched(model) as n:
            assert n == 0
        layers[0].causal_conv1d_fn = lambda *a, **k: None  # pretend the kernel is there, for the bookkeeping
    with fgd.patched(model) as n:
        patched = [layer for layer in layers if "forward" in vars(layer)]
        assert n == len(patched) >= 1
    assert not any("forward" in vars(layer) for layer in layers)  # the class's forward again


needs_kernels = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not all(__import__("importlib").util.find_spec(m) for m in ("causal_conv1d", "fla")),
    reason="needs a GPU with causal-conv1d and flash-linear-attention",
)


@needs_kernels
@pytest.mark.parametrize("chunk", [16, 3], ids=["chunks longer than the kernel", "chunks shorter than the kernel"])
def test_seco_with_the_patch_matches_without_it_and_full_backprop(chunk, monkeypatch):
    """SeCO is the training path that continues cached chunks (the branch the patch changes; the states are leaves,
    so the gradient also flows through the cached conv state into earlier chunks). With the patch, SeCO's loss and
    every parameter's gradient are those without it, and both are those of full backpropagation. Chunks of 3 tokens
    are shorter than the conv kernel (4) and end on a one-token chunk (the decode branch, not patched)."""
    from transformers import Qwen3_5ForCausalLM

    from palingenesis.loss import IGNORE_INDEX, shift_labels
    from palingenesis.seco import chunkwise_forward_backward

    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM._from_config(_model().config, attn_implementation="sdpa").cuda().train()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("A_log", "dt_bias")):
                p.uniform_(-1.0, 1.0)
    gen = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 97, (2, 40), generator=gen).cuda()
    labels = ids.clone()
    labels[:, :5] = IGNORE_INDEX

    def grads():
        return {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    calls = []
    original = fgd.forward

    def counting(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(fgd, "forward", counting)
    model.zero_grad(set_to_none=True)
    patched_loss = chunkwise_forward_backward(model, ids, labels, chunk_size=chunk).loss
    patched = grads()
    assert calls, "the patched forward never ran"

    monkeypatch.setattr(fgd, "SOURCE_SHA256", "another transformers")  # as on a release whose source differs
    calls.clear()
    model.zero_grad(set_to_none=True)
    plain_loss = chunkwise_forward_backward(model, ids, labels, chunk_size=chunk).loss
    plain = grads()
    assert not calls

    model.zero_grad(set_to_none=True)
    shifted = shift_labels(labels)
    logits = model(input_ids=ids).logits
    full_loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), shifted.reshape(-1), ignore_index=IGNORE_INDEX
    )
    full_loss.backward()
    full = grads()

    assert patched_loss == pytest.approx(plain_loss, rel=1e-6)
    assert patched_loss == pytest.approx(float(full_loss), rel=1e-4)
    assert patched.keys() == plain.keys() == full.keys()

    def rel(a, b):
        return float((a - b).norm() / b.norm().clamp(min=1e-30))

    for k in plain:
        torch.testing.assert_close(patched[k], plain[k], rtol=1e-4, atol=1e-6, msg=k)
        # SeCO against full backprop in float32 GPU kernels: the patch must not move it (the gap itself is the
        # kernels' rounding, the same with and without the patch)
        assert rel(patched[k], full[k]) <= rel(plain[k], full[k]) * 1.01 + 1e-6, k
        assert rel(plain[k], full[k]) < 2e-2, k
