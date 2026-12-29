"""pgs gradients: what the report says, on a tiny random model on CPU (nothing downloaded)."""

import io
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from palingenesis import terminal  # noqa: E402
from palingenesis.agent_tooling import check_gradients as tool  # noqa: E402
from palingenesis.config import Config  # noqa: E402

SAMPLES = [
    {
        "input_ids": torch.arange(1, n + 1),
        "attention_mask": torch.ones(n, dtype=torch.long),
        "labels": torch.tensor([-100, -100, *range(3, n + 1)]),
    }
    for n in (8, 12)
]


def _model(layers):
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=64,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=layers,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    )


@pytest.fixture
def run(monkeypatch):
    """The result of the check on a model of `layers` layers; hook(name, gradient) replaces gradients."""

    def go(layers=2, hook=None, samples=SAMPLES, console=None, edit=None):
        model = _model(layers)
        for name, param in model.named_parameters():
            if hook is not None:
                param.register_hook(lambda grad, name=name: hook(name, grad))
        monkeypatch.setattr(tool, "load_tokenizer", lambda config: SimpleNamespace(pad_token_id=0))
        monkeypatch.setattr(tool, "training_samples", lambda config, tokenizer: iter(samples))
        monkeypatch.setattr(tool.AutoModelForCausalLM, "from_pretrained", lambda *a, **k: model)
        config = Config()
        config.model.torch_dtype = "float32"
        config.train.bf16 = False
        if edit:
            edit(config)
        return tool.check_gradients(config, console)

    return go


def _report(result):
    return terminal.rendered(lambda console: tool.print_report(result, console))


def test_layer_norms_add_up_to_the_total(run):
    result = run(layers=3)
    layers = result["layer_norms"]["model.layers"]
    assert [i for i, _ in layers] == [0, 1, 2]
    assert 0 < sum(norm**2 for _, norm in layers) < result["total_grad_norm"] ** 2  # the embeddings are outside
    assert (result["batch_rows"], result["batch_tokens"], result["trained_tokens"]) == (2, 20, 16)
    text = _report(result)
    assert "2 rows, 20 tokens, 16 trained" in text and "train.max_grad_norm 1)" in text
    assert "Gradient norm by depth, layers" in text and "OK: Gradient health looks good." in text


def test_a_nan_tensor_is_named_and_the_total_is_not_finite(run):
    broken = "model.layers.1.mlp.up_proj.weight"
    result = run(hook=lambda name, grad: grad * math.nan if name == broken else grad)
    assert math.isfinite(result["total_grad_norm"])  # as before: the JSON of pgs diagnose holds it
    assert [name for name, _ in result["nan_tensors"]] == [broken]
    text = _report(result)
    assert "nan in total" in text and "NaN in the gradient (1 tensor)" in text and broken in text
    assert "NaN left out" in text and "CRITICAL: NaN in gradients" in text


def test_zero_tensors_below_the_warning_are_in_the_verdict(run):
    result = run(hook=lambda name, grad: grad * 0 if name.endswith("0.mlp.up_proj.weight") else grad)
    assert result["dead_layers"] == ["model.layers.0.mlp.up_proj.weight"]
    assert result["issues"] == ["OK: Gradient health looks good."]
    verdict = _report(result).splitlines()[-1]
    assert "OK: " in verdict and f"1 of {result['num_layers']} tensors has a zero gradient" in verdict


def test_long_lists_say_how_many_and_give_the_norms(run):
    result = run(layers=6, hook=lambda name, grad: grad * 1e-12 if "layers" in name else grad)
    small = result["vanishing_tensors"]
    assert len(small) == 6 * 9 and len(result["tiny_grad_layers"]) == 5
    text = _report(result)
    assert "(54 tensors, 5 shown)" in text and f"{small[0][1]:.2e}  {small[0][0]}" in text
    assert "WARNING: 54 tensors have vanishing gradients (<1e-7)." in text
    assert "WARNING: 54 layers have vanishing gradients (<1e-7)." in result["issues"]  # read by pgs diagnose


def test_the_depth_warning_names_both_ends_and_survives_a_zero(run):
    result = run(layers=6, hook=lambda name, grad: grad * 0 if "4.self_attn.q_proj" in name else grad)
    (low, norm), (high, _) = result["depth_extremes"]
    assert low == "model.layers.4.self_attn.q_proj.weight" and norm == 0
    warning = next(line for line in _report(result).splitlines() if "ratio across" in line)
    assert "unbounded, one is zero" in warning and low in warning and high in warning


def test_a_deep_stack_is_shown_as_ranges(run):
    result = run(layers=2)
    result["layer_norms"] = {
        "model.layers": [(i, 1.0 + i) for i in range(80)],
        "model.visual.blocks": [(0, 1.0), (1, math.nan)],
    }
    text = _report(result)
    rows = [line.split() for line in text.splitlines()]
    low, high = (next(row for row in rows if row[:1] == [layers]) for layers in ("0-6", "77-79"))
    assert low[:3] == ["0-6", "1.00e+00", "7.00e+00"] and high[:3] == ["77-79", "7.80e+01", "8.00e+01"]
    assert len(low[3]) < len(high[3]) and "bars: log scale, 1e+00 to 1e+02, of the highest" in text
    assert "Gradient norm by depth, visual.blocks" in text


def test_stacks_of_other_architectures_are_found():
    names = [
        "model.language_model.layers.3.mlp.experts.5.w1",
        "visual.blocks.2.attn.qkv",
        "transformer.h.7.ln_1",
        "x.1",
    ]
    found = tool._norms_by_layer({name: {"norm": 2.0} for name in names})
    assert found == {
        "model.language_model.layers": [(3, 2.0)],
        "visual.blocks": [(2, 2.0)],
        "transformer.h": [(7, 2.0)],
    }


def test_no_samples_is_known_before_the_model_loads(run, monkeypatch):
    console = terminal.make_console(io.StringIO())
    result = run(samples=[], console=console)
    assert "the model" not in console.file.getvalue()
    assert _report(result).strip() == "CRITICAL: No samples processed from dataset."
    assert set(result) == set(run())  # every key, for the callers


def test_progress_goes_to_stderr_unless_a_console_is_given(run, capsys):
    run()
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "running: loading the model" in captured.err and "running: forward and backward pass" in captured.err


def test_command_in_a_log(run, tmp_path, monkeypatch, capsys):
    run()  # leaves the made-up model and data in place
    data = tmp_path / "rows.jsonl"
    data.write_text(json.dumps({"messages": []}) + "\n")
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "model": {"name_or_path": "tiny", "torch_dtype": "float32"},
                "data": {"dataset": str(data)},
                "train": {"bf16": False, "freeze_embeddings": True},
            }
        )
    )
    capsys.readouterr()
    with pytest.raises(SystemExit) as end:
        tool.main([str(path)])
    out = capsys.readouterr().out
    assert end.value.code == 0
    assert "Not applied  train.freeze_embeddings (" in out and "Started" in out and "\x1b" not in out
