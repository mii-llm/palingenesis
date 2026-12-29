"""The report of pgs validate: what the data pipeline dropped or cut, which samples are the extremes, what to do next."""

import io
import json
import re

import pytest
import torch

from palingenesis import terminal
from palingenesis.agent_tooling import validate_masking
from palingenesis.config import Config
from palingenesis.data import ChatDataset, PackedDataset
from palingenesis.dpo import PreferenceDataset


class _Tokenizer:
    """One token per character; the template marks what the assistant says."""

    is_fast = False
    pad_token_id = eos_token_id = 0
    chat_template = "{% generation %}"

    def apply_chat_template(self, messages, tokenize=True, return_assistant_tokens_mask=False, **kwargs):
        text, mask = "", []
        for m in messages:
            text += f"<{m['role'][0]}>{m['content']}\n"
            mask += [0] * 3 + [int(m["role"] == "assistant")] * (len(m["content"]) + 1)
        if not tokenize:
            return text
        return {"input_ids": [ord(c) for c in text], "attention_mask": [1] * len(text), "assistant_masks": mask}

    def __call__(self, text, return_tensors=None, **kwargs):
        ids = [ord(c) for c in text][: kwargs.get("max_length") or None]
        if return_tensors:
            return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones(1, len(ids), dtype=torch.long)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


def _turns(*contents):
    return [{"role": "assistant" if i % 2 else "user", "content": c} for i, c in enumerate(contents)]


GOOD = {"messages": _turns("q", "answer")}
QUESTION = {"messages": _turns("only a question")}
HUGE = {"messages": _turns("q" * 5000, "answer")}
CUT = {"messages": _turns("q", "answer", "q" * 5000, "answer")}


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    """pgs validate on rows, without a model: (exit code, output)."""

    def _run(rows, *argv, stage=None, config=""):
        path = tmp_path / "c.yaml"
        path.write_text("data:\n  dataset: rows.jsonl\n  max_seq_length: 100\n" + config)
        stage = stage or (lambda rows: ChatDataset(rows, _Tokenizer(), 100))
        monkeypatch.setattr(validate_masking, "load_tokenizer", lambda config: _Tokenizer())
        monkeypatch.setattr(validate_masking, "training_dataset", lambda config, tokenizer: stage(rows))
        with pytest.raises(SystemExit) as e:
            validate_masking.main([str(path), *argv])
        return e.value.code, capsys.readouterr().out

    return _run


def _line(out, label):
    return next(line for line in out.splitlines() if line.strip().startswith(label)).split(label, 1)[1].strip()


def test_dropped_and_cut_rows_are_reported(run):
    code, out = run([GOOD, QUESTION, HUGE, CUT, GOOD])
    assert code == 0
    assert _line(out, "Samples") == "3 (all that can be used; 100 asked for), in file order"
    assert _line(out, "Rows read") == "5: 3 kept, 2 dropped"
    assert re.search(r"dropped +1  nothing to train on", out)
    assert re.search(r"dropped +1  no trained assistant turn fits data.max_seq_length", out)
    assert _line(out, "Cut to max length") == "1 row"
    assert "OK: Masking looks healthy." in out and "WARNING: 2 of 5 rows read were dropped" in out


def test_only_the_rows_of_the_report_are_counted(run):
    code, out = run([GOOD] * 5 + [QUESTION], "--num_samples", "3")
    assert _line(out, "Samples") == "3, in file order" and _line(out, "Rows read") == "3: 3 kept, 0 dropped"
    assert "WARNING" not in out and "Least trained" not in out  # all alike


def test_the_extreme_samples_are_named(run):
    code, out = run([GOOD, {"messages": _turns("a longer question", "a")}, {"messages": _turns("q", "answer" * 12)}])
    assert _line(out, "Least trained") == "sample 2: 2 of 26 tokens"
    assert _line(out, "Length spread").endswith("longest: sample 3, 81% of max")


@pytest.mark.parametrize(
    "rows, dropped, hint",
    [
        ([], None, "no row was read"),
        ([QUESTION] * 2, "nothing to train on", "data.messages_field names (messages)"),
        ([HUGE], "no trained assistant turn fits", "rows were dropped as too long"),
    ],
)
def test_no_samples(run, rows, dropped, hint):
    code, out = run(rows)
    assert code == 1 and "CRITICAL: No samples were processed. Dataset may be empty or all filtered." in out
    assert "0 of 0 (0.0%)" in out and hint in out and "pgs fit" not in out
    assert dropped is None or f"{len(rows)}  {dropped}" in out


def test_a_warning_leads_to_pgs_inspect(run):
    code, out = run([{"messages": _turns("a question " * 7, "a")}] * 2 + [{"messages": _turns("a question " * 8, "")}])
    assert code == 0 and "WARNING: Very low train ratio" in out
    assert out.index("pgs inspect ") < out.index("pgs fit ")
    code, out = run([GOOD])
    assert "pgs inspect" not in out and "pgs fit" in out


def test_packed_blocks_are_not_called_samples(run):
    stage = lambda rows: PackedDataset(ChatDataset(rows, _Tokenizer(), 100), 100)  # noqa: E731
    code, out = run([GOOD] * 20, "--num_samples", "2", stage=stage, config="  packing: true\n")
    assert _line(out, "Samples") == "2, packed blocks of whole conversations"
    assert _line(out, "Rows read") == "20: 20 kept, 0 dropped" and _line(out, "Anomalies").startswith("none: 0 blocks with")


def test_preference_pairs(run):
    pair = {"prompt": _turns("q"), "chosen": "good", "rejected": "very bad"}
    rows = [pair, {**pair, "rejected": "good"}, {**pair, "rejected": "bad" * 50}, {**pair, "chosen": "g" * 200}, {}]
    stage = lambda rows: PreferenceDataset(rows, _Tokenizer(), 100)  # noqa: E731
    code, out = run(rows, stage=stage, config="dpo:\n  enabled: true\n")
    assert _line(out, "Samples").endswith("chosen and rejected of each pair, in file order")
    assert _line(out, "Rows read") == "5: 2 kept, 3 dropped" and _line(out, "Cut to max length") == "1 rejected answer"
    for why in ("chosen and rejected are the same", "the chosen answer does not fit", "no prompt, chosen or rejected"):
        assert f"1  {why}" in out
    assert "longest: sample 4 (rejected), 100% of max" in out


def test_the_warning_of_the_pipeline_is_in_the_report():
    """It logs it at the end of the data only, which a report on the first samples does not reach."""
    results = _results(rows={"kept": 2}, offset_masker_failed=1)
    assert "failed on 1 row: no repeat / stop targets and no reasoning loop recovery" in _report(results)
    assert "Loop recovery" not in _report(results)
    text = _report(_results(rows={"kept": 2, "loop_recovery_skipped": 1, "loop_recovery_untrained_turn": 2}))
    assert "1 row left unaugmented" in text and "2 turns without loss" in text


def test_a_log_says_what_runs_and_has_one_line_per_fact(run):
    code, out = run([GOOD, QUESTION])
    stages = ["running: loading the tokenizer", "running: opening the data", "running: reading samples"]
    assert [line.split("  ")[2] for line in out.splitlines() if "running: " in line] == stages
    assert "\x1b" not in out and "\r" not in out


def test_the_callbacks_are_optional(monkeypatch):
    monkeypatch.setattr(validate_masking, "load_tokenizer", lambda config: _Tokenizer())
    monkeypatch.setattr(
        validate_masking, "training_dataset", lambda config, tokenizer: ChatDataset([GOOD, QUESTION], tokenizer, 100)
    )
    done = []
    results = validate_masking.validate(Config(), 5)
    assert results["total_samples"] == 1 and results["skipped_samples"] == 1
    assert results["issues"] == ["OK: Masking looks healthy."]
    validate_masking.validate(Config(), 5, done.append)
    assert done == [0, 1]
    json.dumps(results)


def _results(**changes):
    base = {
        "total_samples": 2, "total_tokens": 300, "total_trained": 150, "samples_all_masked": 0,
        "samples_all_trained": 0, "pad_tokens_trained": 0, "seq_lengths": [100, 200], "train_ratios": [0.3, 0.6],
        "issues": ["OK: Masking looks healthy."],
    }  # fmt: skip
    return {**base, **changes}


def _report(results):
    out = io.StringIO()
    validate_masking.print_report(results, terminal.make_console(out))
    return out.getvalue()
