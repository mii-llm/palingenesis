"""Gated DeltaNet layers (Qwen3.5, Qwen3.5-MoE) that continue a cached sequence without copying it.

transformers' Qwen3_5GatedDeltaNet.forward, when it continues a sequence from its cache with several tokens (SeCO's
chunks after the first), puts the cached convolution context in front of the chunk with torch.cat, convolves the
joined sequence and slices the context off again: a copy of the whole chunk's projections in the forward and its
mirror (SliceBackward) in the backward. Measured with `pgs bench` on SeCO (Qwen3.5-0.8B, 4 x 32k tokens, A100): about
0.4 s of a 10.9 s step. causal-conv1d takes that context as its kernel's `initial_states` (and returns its gradient),
so the copy is not needed: the outputs, the gradients (of the inputs, the weights and the cached state) and the cache
are the same.

`patched(model)` replaces the forward of the model's Gated DeltaNet layers with `forward` below while it is active, and
only for layers whose class's forward is exactly the source this copy was made from (SOURCE_SHA256: transformers
5.12.1). On another source, a transformers release that changed it, nothing is replaced and a line in the log says
so: the layers run transformers' own code. tests/test_fast_gated_deltanet.py checks the equivalence on a GPU and fails
when the installed source is not the one recorded here, so a transformers upgrade re-validates this copy.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import logging
import sys
import textwrap

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

# sha256 of textwrap.dedent(inspect.getsource(<class>.forward)) the copy below was made from: transformers 5.12.1's
# Qwen3_5GatedDeltaNet.forward (Qwen3_5MoeGatedDeltaNet.forward is the same source)
SOURCE_SHA256 = "e870fce55f85f0d08c50eb678858d14274004b0c25158a2e09e6bfee2add3c7d"
CLASS_NAMES = ("Qwen3_5GatedDeltaNet", "Qwen3_5MoeGatedDeltaNet")


@functools.lru_cache(maxsize=64)
def source_sha256(cls) -> str | None:
    try:
        return hashlib.sha256(textwrap.dedent(inspect.getsource(cls.forward)).encode()).hexdigest()
    except (OSError, TypeError):
        return None


def _deltanet_gates(a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
    beta = b.sigmoid()
    # If the model is loaded in fp16, without the .float() here, A might be -inf
    g = -a_log.float().exp() * F.softplus(a.float() + dt_bias)
    return beta, g


_compiled_deltanet_gates = None
_gates_compile_failed = False


def _compute_gates(a: torch.Tensor, b: torch.Tensor, a_log: torch.Tensor, dt_bias: torch.Tensor):
    global _compiled_deltanet_gates, _gates_compile_failed
    if a.is_cuda and not _gates_compile_failed:
        try:
            if _compiled_deltanet_gates is None:
                _compiled_deltanet_gates = torch.compile(_deltanet_gates, dynamic=True)
            return _compiled_deltanet_gates(a, b, a_log, dt_bias)
        except Exception:  # noqa: BLE001 — eager computation is identical
            _gates_compile_failed = True
    return _deltanet_gates(a, b, a_log, dt_bias)


def _tail_conv_state(x: torch.Tensor, width: int) -> torch.Tensor:
    """Last `width` columns of `x`, left-zero-padded when `x` is shorter.

    Uses slicing instead of negative `F.pad` when `x.shape[-1] >= width` so autograd
    avoids `ConstantPadNdBackward0` over the full chunk length during SeCO backward.
    """
    n = x.shape[-1]
    if n >= width:
        return x[..., -width:]
    return F.pad(x, (width - n, 0))


def forward(self, hidden_states, cache_params=None, attention_mask=None, **kwargs):
    """transformers 5.12.1's Qwen3_5GatedDeltaNet.forward, except where marked: the cached multi-token convolution."""
    apply_mask_to_padding_states = sys.modules[type(self).__module__].apply_mask_to_padding_states
    hidden_states = apply_mask_to_padding_states(hidden_states, attention_mask)

    # Set up dimensions for reshapes later
    batch_size, seq_len, _ = hidden_states.shape

    use_precomputed_states = cache_params is not None and cache_params.has_previous_state(self.layer_idx)

    # getting projected states from cache if it exists
    if use_precomputed_states:
        conv_state = cache_params.layers[self.layer_idx].conv_states
        recurrent_state = cache_params.layers[self.layer_idx].recurrent_states

    mixed_qkv = self.in_proj_qkv(hidden_states)
    mixed_qkv = mixed_qkv.transpose(1, 2)

    z = self.in_proj_z(hidden_states)
    z = z.reshape(batch_size, seq_len, -1, self.head_v_dim)

    b = self.in_proj_b(hidden_states)
    a = self.in_proj_a(hidden_states)

    if use_precomputed_states and seq_len == 1:
        # Single-token cached decode: the fused per-step kernel updates the conv state in-place.
        mixed_qkv = self.causal_conv1d_update(
            mixed_qkv,
            conv_state,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            self.activation,
        )
    elif use_precomputed_states and self.causal_conv1d_fn is not None and kwargs.get("seq_idx") is None:
        # ── palingenesis: the cached context goes in as the kernel's initial state, not torch.cat'ed in front ──
        width = self.conv_kernel_size
        if cache_params is not None:
            # the new conv state: the last `width` input columns (through the old state when the chunk is shorter),
            # the values transformers stores
            joined = mixed_qkv if seq_len >= width else torch.cat([conv_state, mixed_qkv], dim=-1)
            cache_params.update_conv_state(_tail_conv_state(joined, width), self.layer_idx)
        # the outputs read the last width - 1 cached columns; the kernel takes them channel-last, like x
        initial_states = conv_state[:, :, -(width - 1) :].transpose(1, 2).contiguous().transpose(1, 2)
        mixed_qkv = self.causal_conv1d_fn(
            x=mixed_qkv,
            weight=self.conv1d.weight.squeeze(1),
            bias=self.conv1d.bias,
            activation=self.activation,
            initial_states=initial_states,
        )
    else:
        # Multi-token forward (prefill, or chunked-tokens decode when the cache has prior state).
        if use_precomputed_states:
            mixed_qkv = torch.cat([conv_state, mixed_qkv], dim=-1)
        if cache_params is not None:
            new_conv_state = _tail_conv_state(mixed_qkv, self.conv_kernel_size)
            cache_params.update_conv_state(new_conv_state, self.layer_idx)
        if self.causal_conv1d_fn is not None:
            mixed_qkv = self.causal_conv1d_fn(
                x=mixed_qkv,
                weight=self.conv1d.weight.squeeze(1),
                bias=self.conv1d.bias,
                activation=self.activation,
                seq_idx=kwargs.get("seq_idx"),
            )
        else:
            mixed_qkv = F.silu(self.conv1d(mixed_qkv)[:, :, : mixed_qkv.shape[-1]])
        if use_precomputed_states:
            mixed_qkv = mixed_qkv[:, :, -seq_len:]

    mixed_qkv = mixed_qkv.transpose(1, 2)
    query, key, value = torch.split(
        mixed_qkv,
        [
            self.key_dim,
            self.key_dim,
            self.value_dim,
        ],
        dim=-1,
    )

    query = query.reshape(batch_size, seq_len, -1, self.head_k_dim)
    key = key.reshape(batch_size, seq_len, -1, self.head_k_dim)
    value = value.reshape(batch_size, seq_len, -1, self.head_v_dim)

    beta, g = _compute_gates(a, b, self.A_log, self.dt_bias)
    if self.num_v_heads // self.num_k_heads > 1:
        query = query.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)
        key = key.repeat_interleave(self.num_v_heads // self.num_k_heads, dim=2)

    if use_precomputed_states and seq_len == 1:
        core_attn_out, last_recurrent_state = self.recurrent_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state,
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
        )
    else:
        core_attn_out, last_recurrent_state = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=recurrent_state if use_precomputed_states else None,
            output_final_state=cache_params is not None,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.get("cu_seq_lens_q"),
        )

    # Update cache
    if cache_params is not None:
        cache_params.update_recurrent_state(last_recurrent_state, self.layer_idx)

    # reshape input data into 2D tensor
    core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
    z = z.reshape(-1, self.head_v_dim)
    core_attn_out = self.norm(core_attn_out, z)
    core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)

    output = self.out_proj(core_attn_out)
    return output


def matching_layers(model: torch.nn.Module) -> tuple[list[torch.nn.Module], list[str]]:
    """(the Gated DeltaNet layers whose forward this copy replaces exactly, the class names that differ)."""
    layers, differ = [], set()
    for module in model.modules():
        cls = type(module)
        if cls.__name__ not in CLASS_NAMES:
            continue
        sha = source_sha256(cls)
        if sha == SOURCE_SHA256 and getattr(module, "causal_conv1d_fn", None) is not None:
            layers.append(module)
        elif sha != SOURCE_SHA256:
            differ.add(cls.__name__)
    return layers, sorted(differ)


_warned: set[str] = set()


@contextlib.contextmanager
def patched(model: torch.nn.Module):
    """The model's Gated DeltaNet layers run `forward` (above) inside the block, their own forward after it. Layers
    whose class source differs from SOURCE_SHA256 (another transformers) or that run without causal-conv1d keep
    their forward."""
    layers, differ = matching_layers(model)
    for name in differ:
        if name not in _warned:
            _warned.add(name)
            logger.info(
                f"{name}.forward is not the source palingenesis.fast_gated_deltanet was made from (another "
                "transformers release): its cached chunks run transformers' own code (correct, with a copy per chunk)"
            )
    for layer in layers:
        layer.forward = forward.__get__(layer)
    try:
        yield len(layers)
    finally:
        for layer in layers:
            del layer.forward  # the instance attribute: the class's forward again
