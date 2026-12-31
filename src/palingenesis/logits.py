"""The model's output head, including its logit post-processing.

Memory-efficient losses (chunked CE, DPO, SeCO) project hidden states to logits
themselves, chunk by chunk, instead of calling the model's forward. Several
architectures transform the `lm_head` output inside that forward, and a loss
that skips the transform trains on the wrong logits:

    Cohere / Cohere2          logits * logit_scale
    Granite family            logits / logits_scaling
    HyperCLOVA X              logits * logits_scaling
    Falcon-H1                 logits * lm_head_multiplier
    Gemma 2/3/3n/4, VaultGemma, NanoChat
                              cap * tanh(logits / cap)   (final_logit_softcapping)

`output_head(model)` returns the head with that transform applied, and
`verify_output_head` checks it against the model's own forward, so an unknown
transform is caught instead of silently mis-training.
"""

import torch
import torch.nn as nn


class PostProcessedHead(nn.Module):
    """`lm_head` followed by the model's logit transform. `.weight` is the
    underlying projection's (for code that reads it)."""

    def __init__(self, head: nn.Module, multiplier: float = 1.0, softcap: float | None = None):
        super().__init__()
        self.head = head
        self.multiplier = multiplier
        self.softcap = softcap

    @property
    def weight(self) -> torch.Tensor:
        return self.head.weight

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        logits = self.head(hidden)
        if self.multiplier != 1.0:
            logits = logits * self.multiplier
        if self.softcap is not None:
            logits = torch.tanh(logits / self.softcap) * self.softcap
        return logits

    def extra_repr(self) -> str:
        return f"multiplier={self.multiplier}, softcap={self.softcap}"


def _transform(model: nn.Module) -> tuple[float, float | None]:
    config = model.config.get_text_config() if hasattr(model.config, "get_text_config") else model.config
    model_type = (getattr(model.config, "model_type", "") or "").lower()
    multiplier = 1.0
    if getattr(config, "logit_scale", None) is not None:  # Cohere
        multiplier *= float(config.logit_scale)
    if getattr(config, "logits_scaling", None) is not None:
        if model_type.startswith("hyperclovax"):
            multiplier *= float(config.logits_scaling)
        else:  # Granite family
            multiplier /= float(config.logits_scaling)
    if getattr(config, "lm_head_multiplier", None) is not None:  # Falcon-H1
        multiplier *= float(config.lm_head_multiplier)
    softcap = getattr(config, "final_logit_softcapping", None)
    return multiplier, (float(softcap) if softcap else None)


def _unwrap_ddp(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, nn.parallel.DistributedDataParallel) else model


def output_head(model: nn.Module) -> nn.Module | None:
    """The module mapping final hidden states to the logits the model's forward
    returns: the raw `lm_head` when the model applies no transform."""
    raw = _unwrap_ddp(model)
    head = raw.get_output_embeddings() if hasattr(raw, "get_output_embeddings") else getattr(raw, "lm_head", None)
    if head is None:
        return None
    multiplier, softcap = _transform(raw)
    if multiplier == 1.0 and softcap is None:
        return head
    return PostProcessedHead(head, multiplier, softcap)


@torch.no_grad()
def verify_output_head(
    model: nn.Module,
    head: nn.Module,
    backbone: nn.Module | None = None,
    tokens: int = 32,
    device: torch.device | str | None = None,
) -> float:
    """Raise if head(backbone(x)) differs from model(x).logits. Random tokens,
    eval mode (restored afterwards). Returns the relative max difference. `device` is
    where the inputs go (default: the parameters'; FSDP with CPU offload needs the GPU).

    fp32 weights with flash attention (flash_attention_2, Hub flash kernels) run the check
    under bf16 autocast, as training does: transformers otherwise hands the fp32 q/k/v to
    the kernel, which accepts only fp16 / bf16."""
    from palingenesis.accelerator import is_flash_varlen

    device = device or next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    attn = getattr(getattr(model, "config", None), "_attn_implementation", None) or ""
    flash_fp32 = dtype in (torch.float32, torch.float64) and is_flash_varlen(attn)
    vocab = head.weight.shape[0]
    ids = torch.randint(0, vocab, (1, tokens), generator=torch.Generator().manual_seed(0)).to(device)
    was_training = model.training
    model.eval()
    matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")  # compare implementations, not TF32 noise
    try:
        with torch.amp.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=flash_fp32):
            reference = model(input_ids=ids).logits.float()
            hidden = final_hidden_states(model, ids) if backbone is None else _last_hidden(backbone(input_ids=ids))
            ours = head(hidden).float()
    finally:
        model.train(was_training)
        torch.set_float32_matmul_precision(matmul_precision)
    diff = float((ours - reference).abs().max() / reference.abs().max().clamp(min=1e-30))
    tolerance = 1e-4 if dtype in (torch.float32, torch.float64) and not flash_fp32 else 2e-2
    if diff > tolerance:
        raise NotImplementedError(
            f"The model's forward transforms the lm_head output in a way palingenesis does not replicate "
            f"(relative difference {diff:.1e}). Chunked losses would train on the wrong logits; disable "
            "memory.chunked_loss (and DPO/SeCO, which need it) for this model."
        )
    return diff


def is_right_padded(attention_mask: torch.Tensor | None) -> bool:
    """Whether a 2D mask has padding only at the right end of each row (no 0 before a 1).

    Under causal attention (including sliding-window and causal linear-attention layers),
    right-padding tokens never affect earlier real tokens. Dropping a right-padded 2D mask
    (`attention_mask=None`) avoids transformers' `padding_mask.all()` CUDA->CPU sync inside
    SDPA mask creation and lets SDPA take the causal Flash Attention fast path.

    Callers should pass a CPU mask to avoid introducing a host sync on CUDA tensors.
    """
    if attention_mask is None or attention_mask.ndim != 2:
        return False
    if attention_mask.shape[1] <= 1:
        return True
    return not bool((attention_mask[:, 1:] > attention_mask[:, :-1]).any())


def _last_hidden(outputs):
    if hasattr(outputs, "last_hidden_state"):
        return outputs.last_hidden_state
    return outputs[0] if isinstance(outputs, tuple) else outputs


def final_hidden_states(
    model: nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs
) -> torch.Tensor:
    """The backbone's output: the hidden states the output head projects.

    Normally the backbone is called directly. Under FSDP2 the call goes through the
    root module's forward instead, which is what gathers the parameters the root owns
    (embeddings, final norm, head) and runs FSDP's root setup; calling the backbone on
    its own would fail. The backbone's output is captured by a hook and the head is
    only applied to the last position (logits_to_keep=1), so its cost is negligible.
    """
    from torch.distributed.fsdp import FSDPModule

    # Drop a right-padded 2D CPU mask on causal models (no KV cache) without touching CUDA tensors:
    # avoids transformers' `padding_mask.all()` sync and enables SDPA's causal fast path.
    if (
        attention_mask is not None
        and attention_mask.device.type == "cpu"
        and attention_mask.ndim == 2
        and kwargs.get("past_key_values") is None
    ):
        cfg = getattr(_unwrap_ddp(model), "config", None)
        if cfg is not None and getattr(cfg, "is_causal", True) and is_right_padded(attention_mask):
            attention_mask = None

    backbone = backbone_of(model)
    if not isinstance(model, (FSDPModule, nn.parallel.DistributedDataParallel)):
        return _last_hidden(backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs))
    captured = {}

    def hook(module, args, output):
        captured["hidden"] = _last_hidden(output)

    handle = backbone.register_forward_hook(hook)
    try:
        try:
            model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=1, **kwargs)
        except TypeError:  # a model without logits_to_keep
            model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
    finally:
        handle.remove()
    return captured["hidden"]


def backbone_of(model: nn.Module) -> nn.Module:
    """The model minus its output head (what produces the final hidden states)."""
    raw = _unwrap_ddp(model)
    backbone = getattr(raw, "model", None) or getattr(raw, "transformer", None)
    if backbone is None:
        base = getattr(raw, "base_model", None)
        backbone = base if base is not raw else None
    if backbone is None:
        raise RuntimeError("Cannot find the model backbone (model.model / model.transformer / model.base_model).")
    return backbone


@torch.no_grad()
def scored_ce_sum(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    shifted_labels: torch.Tensor,
    dtype: torch.dtype,
    autocast: bool = True,
    ignore_index: int = -100,
    chunk_bytes: float = 1e9,
    position_ids: torch.Tensor | None = None,
    forward_kwargs: dict | None = None,
    collective: bool = False,
) -> tuple[float, int]:
    """Summed cross-entropy over the scored positions, and their count, for evaluation.

    Equivalent to cross_entropy(model(...).logits, labels, reduction="sum") but the
    logits are only ever built for the SCORED positions, a slice of ~chunk_bytes
    of fp32 at a time. The model's forward would materialise [B, S, V] logits
    (8 GB in bf16 for 4 x 4096 tokens at a 248k vocabulary, twice that once
    upcast), which dominated the trainer's peak memory at evaluation time.
    `position_ids` (optional) go to the forward (a context-parallel slice of the rows), as do
    `forward_kwargs` (a multimodal batch's pixels and positions). `collective`: the forward runs collectives
    (tensor parallelism), so it runs even when this rank's slice has nothing to score.
    """
    kwargs = dict(forward_kwargs or {})
    if position_ids is not None:
        kwargs["position_ids"] = position_ids
    valid = shifted_labels != ignore_index
    count = int(valid.sum())
    if count == 0 and position_ids is None and not collective:  # a split sequence still runs: the group needs it
        return 0.0, 0
    head = output_head(model)
    try:
        separable = head is not None and backbone_of(model) is not None
    except RuntimeError:
        separable = False
    targets = shifted_labels[valid]
    with torch.amp.autocast("cuda", dtype=dtype, enabled=autocast and input_ids.is_cuda):
        if not separable:  # no separable head: score the model's own logits
            out = model(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
            rows = (out.logits if hasattr(out, "logits") else out[0])[valid]
            project = None
        else:
            rows = final_hidden_states(model, input_ids, attention_mask, **kwargs)[valid]
            project = head
        vocab = head.weight.shape[0] if project is not None else rows.shape[-1]
        step = max(1, int(chunk_bytes // (vocab * 4)))
        total = torch.zeros((), dtype=torch.float64, device=rows.device)
        for start in range(0, rows.shape[0], step):
            logits = rows[start : start + step] if project is None else project(rows[start : start + step])
            logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
            total += torch.nn.functional.cross_entropy(logits, targets[start : start + step], reduction="sum").double()
    return float(total), count
