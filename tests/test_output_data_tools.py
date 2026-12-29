"""What the data and quantisation commands print: prepare, prepare-multi, distill-cache, distill-score, distill-self,
quantize, s0-tune, autopilot. Tiny made-up data on the CPU, no network."""

import io
import json
import logging
import math
import sys

import distill_helpers as H
import pytest

from palingenesis import prepare, terminal


@pytest.fixture(autouse=True)
def _logging_goes_to_caplog():
    """The commands configure the root logger themselves; leave it as it was."""
    root = logging.getLogger()
    handlers, level = root.handlers[:], root.level
    yield
    root.handlers[:] = handlers
    root.setLevel(level)


@pytest.fixture
def tok_dir(tmp_path):
    H.tokenizer().save_pretrained(tmp_path / "model")
    return str(tmp_path / "model")


def _line(text: str, start: str) -> str:
    return next(line.strip() for line in text.splitlines() if line.strip().startswith(start))


def _row(question, answer="yes"):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def _rows(n):
    return [_row(f"question {i}") for i in range(n)] + [_row("question 0")] + [{"messages": []}]


def _pgs(monkeypatch, main, *argv):
    monkeypatch.setattr(sys, "argv", ["pgs", *map(str, argv)])
    return main()


def test_prepare_counts_add_up_and_name_the_next_command(tmp_path, tok_dir, monkeypatch, capsys):
    data = H.write_rows(tmp_path / "rows.jsonl", _rows(20))
    out = tmp_path / "out"
    argv = ("--model", tok_dir, "--data", data, "--output", out, "--budget", 10, "--eval_holdout", 3)
    _pgs(monkeypatch, prepare.main, *argv)
    text = capsys.readouterr().out
    assert _line(text, "read").split() == ["read", "22"]
    assert _line(text, "duplicate").split() == ["duplicate", "1", "4.5%"]
    assert _line(text, "held out").endswith("3  13.6%") and _line(text, "written").endswith("10  45.5%")
    table = text[text.index("Rows") : text.index("written")].splitlines()[3:-1]
    assert sum(int(line.split()[-2]) for line in table) == 22 - 10
    assert f"--data.dataset {out} --data.eval_dataset {out / 'eval_data.parquet'}" in text
    assert "\x1b" not in text


def test_prepare_config_help_prints_the_usage_and_does_nothing(monkeypatch, capsys):
    monkeypatch.setattr(prepare, "prepare_from_config", lambda config: pytest.fail("it prepared"))
    for flag in ("--help", "-h"):
        with pytest.raises(SystemExit) as stop:
            _pgs(monkeypatch, prepare.main, "--config", "missing.yaml", flag)
        assert stop.value.code == 0 and "pgs prepare --config train.yaml" in capsys.readouterr().out


def test_prepare_config_repeats_the_overrides_and_warns_about_chat_sources(
    tmp_path, tok_dir, monkeypatch, capsys, caplog
):
    data = H.write_rows(tmp_path / "rows.jsonl", _rows(5))
    config = tmp_path / "c.yaml"
    base = (
        f"model: {{name_or_path: {tok_dir}}}\npreprocess: {{output_dir: {tmp_path / 'o'}}}\ndata:\n  dataset: {data}\n"
    )
    config.write_text(base)
    _pgs(monkeypatch, prepare.main, "--config", config, "--preprocess.max_samples", 6)
    assert (
        f"pgs train --config {config} --preprocess.max_samples 6 --preprocess.enabled true" in capsys.readouterr().out
    )
    config.write_text(base + "  sources:\n    - {dataset: chat.jsonl}\n")
    _pgs(monkeypatch, prepare.main, "--config", config)
    assert "is not prepared here: this prepares data.dataset" in caplog.text
    assert "Next:" not in capsys.readouterr().out  # training refuses preprocess.enabled with data.sources


def test_prepare_names_the_first_row_that_cannot_be_rendered(tmp_path, tok_dir, monkeypatch, caplog):
    from palingenesis import data_clean

    real = data_clean._tokenize_one
    broken = lambda chat, s, keep: (  # noqa: E731
        ("drop", "unrenderable", {"error": "TemplateError('x')"}) if s["_row"] == 2 else real(chat, s, keep)
    )
    monkeypatch.setattr(data_clean, "_tokenize_one", broken)
    data = H.write_rows(tmp_path / "rows.jsonl", _rows(5))
    with caplog.at_level("INFO"):
        prepare.prepare_data(tok_dir, str(data), str(tmp_path / "o"))
    assert "1 row(s) cannot be rendered; the first is row 2: TemplateError('x')" in caplog.text


def test_prepare_multi_reports_every_source_and_where_it_stopped(tmp_path, tok_dir, capsys, caplog):
    texts = [{"text": f"document number {i} about something"} for i in range(4)]
    sources = [
        {"name": "chat", "dataset": str(H.write_rows(tmp_path / "a.jsonl", _rows(6))), "budget": 4},
        {"name": "raw", "mode": "pretrain", "dataset": str(H.write_rows(tmp_path / "b.jsonl", texts))},
    ]
    with caplog.at_level("INFO"):
        prepare.prepare_multi_source(tok_dir, sources, str(tmp_path / "o"), decontaminate=[sources[0]["dataset"]])
    out = capsys.readouterr().out
    assert _line(out, "chat").split()[:4] == ["chat", "8", "25.0%", "4"]
    entries = [json.loads(line.strip()[2:]) for line in out.splitlines() if line.strip().startswith("- {")]
    assert [e["dataset"] for e in entries] == [str(tmp_path / "o" / n) for n in ("chat", "raw")]
    assert "budget" not in entries[0] and entries[1]["mode"] == "pretrain"
    assert "[2/2]" in caplog.text and "Decontamination: " in caplog.text

    empty = {"name": "none", "dataset": str(H.write_rows(tmp_path / "e.jsonl", [{"messages": []}]))}
    with pytest.raises(ValueError, match="0 samples"):
        prepare.prepare_multi_source(tok_dir, [sources[0], empty], str(tmp_path / "p"))
    assert "Source none failed: manifest.json is not written (sources finished before it: chat)" in caplog.text
    prepare.prepare_multi_source(tok_dir, [], str(tmp_path / "q"))
    assert "source list is empty" in caplog.text


def test_distill_cache_summary_goes_to_stderr(tmp_path, capsys):
    from palingenesis.distill.build import _pace, build_cache

    tok = H.tokenizer()
    H.save_model(tmp_path / "student", tok, seed=0)
    config = H.cpu_config(tmp_path, tmp_path / "student", H.write_rows(tmp_path / "rows.jsonl"))
    config.distill.teachers = {"big": {"model": "teacher", "cache": str(tmp_path / "cache"), "top_k": 5000}}
    kwargs = {"teacher_model": H.tiny_llama(len(tok), hidden=48, seed=3), "teacher_tokenizer": tok}
    stats = build_cache(config, "big", student_tokenizer=tok, **kwargs)
    captured = capsys.readouterr()
    n = stats["documents"]
    assert set(stats) == {"documents", "skipped", "rows", "seconds"} and captured.out == ""
    assert f"{n} (0 from before, {n} new)" in captured.err
    assert 0.05 < float(_line(captured.err, "Top-k mass").split()[2]) <= 1
    build_cache(config, "big", student_tokenizer=tok, **kwargs)
    err = capsys.readouterr().err
    assert f"{n} ({n} from before, 0 new)" in err and "Top-k mass" not in err
    assert _pace(10, 40, 5.0) == "2.0 documents/s, 5s elapsed, at most 15s left" and "left" not in _pace(10, 0, 5.0)


def test_distill_score_accuracy_next_to_chance(capsys):
    from palingenesis.opd.score_pool import report_accuracy

    report_accuracy(terminal.make_console(), {"law": [4, 2, 1.0], "math": [6, 6, 3.0]})
    out = capsys.readouterr().out
    assert _line(out, "law").split() == ["law", "4", "2", "50.0%", "25.0%"]
    assert _line(out, "all").split() == ["all", "10", "8", "80.0%", "40.0%"]
    report_accuracy(terminal.make_console(), {})
    assert _line(capsys.readouterr().out, "all").split()[1] == "0"


def test_distill_self_says_where_the_rows_went(tmp_path, capsys):
    from palingenesis.opd.self_distill import main

    good = {"prompt": "q", "response": "<think>because</think>a", "reward": 1.0}
    rows = [good, good, {**good, "reward": 0.0}, {**good, "response": "a"}, {"prompt": "q"}]
    out = tmp_path / "kd.jsonl"
    assert main([str(H.write_rows(tmp_path / "in.jsonl", rows)), "-o", str(out)]) == 0
    text = capsys.readouterr().out
    table = [line.rsplit(maxsplit=2) for line in text[text.index("  read") :].splitlines()[1:6]]
    assert {why.strip(): int(rows) for why, rows, _ in table} == {
        "no score, prompt or answer": 1,
        "score below 0.5": 1,
        "no reasoning": 1,
        "another row of the prompt is better": 1,
        "written, one per prompt": 1,
    }
    assert _line(text, "read").split() == ["read", "5"] and "not accounted for" not in text

    assert main([str(H.write_rows(tmp_path / "bad.jsonl", rows[2:3])), "-o", str(out)]) == 1
    assert "CRITICAL: No row kept" in (text := capsys.readouterr().out) and "--min-reward" in text
    assert main([str(H.write_rows(tmp_path / "none.jsonl", [])), "-o", str(out)]) == 1
    assert "the input has no rows" in capsys.readouterr().out


def test_quantize_keeps_stdout_for_the_json(tmp_path, capsys):
    from palingenesis.qat.compressed import main

    H.save_model(tmp_path / "model", H.tokenizer(), seed=0, hidden=64)
    (tmp_path / "lines.txt").write_text("hello\nworld\n")
    argv = ["--model", str(tmp_path / "model"), "--format", "nvfp4", "--activations", "nvfp4", "--device", "cpu"]
    argv += ["--calibration", str(tmp_path / "lines.txt"), "--out", str(tmp_path / "packed")]
    assert main(argv) == 0
    captured = capsys.readouterr()
    summary = json.loads(captured.out)
    assert set(summary) == {
        "out", "format", "activations", "layers", "relative_error_mean", "relative_error_max",
    }  # fmt: skip
    assert _line(captured.err, "Layers").split()[1] == str(summary["layers"])
    assert "running: calibrate" in captured.err and "vllm serve" in captured.err


class _Template:
    """A tokenizer whose template marks `trained` of 4 tokens as the assistant's, or fails on "bad"."""

    def __init__(self, trained):
        self.trained = trained

    def apply_chat_template(self, messages, **_):
        if messages == "bad":
            raise ValueError("no such role")
        return {"input_ids": [1, 2, 3, 4], "assistant_masks": [0] * (4 - self.trained) + [1] * self.trained}


def test_s0_rows_and_epochs(caplog):
    from palingenesis.s0_tuning import chat_batches, train_epochs

    class Trainer:
        loss = 3.0

        def step(self, batch):
            self.loss -= 0.5
            return self.loss

    with caplog.at_level("INFO"):
        batches = chat_batches([{"messages": "ok"}, {}, {"messages": "bad"}], _Template(2))
        assert batches[0]["labels"].tolist() == [[-100, -100, 3, 4]]
        assert train_epochs(Trainer(), batches, 3) == [2.5, 2.0, 1.5]
    assert "3 read, 1 used, dropped: 1 no 'messages', 1 cannot be rendered" in caplog.text
    assert "no such role" in caplog.text and "end: loss 2.5000 (epoch 1) -> 1.5000 (epoch 3)" in caplog.text
    with pytest.raises(ValueError, match="no usable row of 1"):
        chat_batches([{"messages": "bad"}], _Template(2))
    with pytest.raises(ValueError, match="no trained token in 1 rows"):
        chat_batches([{"messages": "ok"}], _Template(0))


def test_s0_tune_stops_when_the_template_marks_no_assistant_token(tmp_path, monkeypatch):
    from palingenesis import cli, s0_tuning

    H.save_model(tmp_path / "model", H.tokenizer(), seed=0)
    data, out = H.write_rows(tmp_path / "rows.jsonl", _rows(3)), tmp_path / "s0.pt"
    monkeypatch.setattr(s0_tuning, "S0Trainer", lambda *args, **kwargs: None)
    with pytest.raises(SystemExit, match="no trained token in 4 rows"):
        _pgs(monkeypatch, cli._run_s0_tune, "--model", tmp_path / "model", "--data", data, "--output", out)
    assert not out.exists()


def test_autopilot_sweep_prints_no_loss_it_did_not_measure(caplog):
    from palingenesis.autopilot.adaptive_sweep import TrialResult, adaptive_lr_sweep

    def trial(lr, steps, initial=math.nan):
        return TrialResult(lr=lr, final_loss=2.0 + abs(math.log10(lr) + 4.5), initial_loss=initial)

    with caplog.at_level("INFO"):
        best, _ = adaptive_lr_sweep(trial, 4.0, 100_000, 10, 100)
    assert "loss: n/a -> " in caplog.text and "reduction=n/a" in caplog.text and "nan" not in caplog.text
    assert "1 of at most 8 trials done" in caplog.text
    measured, _ = adaptive_lr_sweep(lambda lr, steps: trial(lr, steps, 5.0), 4.0, 100_000, 10, 100)
    assert measured == best  # the initial loss is only printed


def test_autopilot_report(tmp_path):
    from palingenesis.autopilot.run import _plan, _print_report

    def result(lr, loss):
        return {"lr": lr, "final_loss": loss, "score": loss, "diverged": math.isinf(loss)}

    report = {
        "model": "org/model",
        "sweep_results": [result(1e-3, math.inf), result(2e-5, 1.2), result(1e-5, 1.3)],
        "ablation_results": [{"name": "base", "val_loss": 1.1, "val_accuracy": 0.5, "weight_drift": 0.01}],
        "recommended_config": {"train.per_device_batch_size": 2, "train.gradient_accumulation_steps": 8},
        "best_lr": 1.5e-5,
        "max_steps": 5000,
    }
    text = terminal.rendered(lambda console: _print_report(console, report, tmp_path))
    assert "best" in _line(text, "2.00e-05") and _line(text, "1.00e-03").endswith("-  diverged or failed")
    assert "learning rate 1.50e-05, batch 2 x 8" in text and "autopilot_report.json" in text
    assert (
        _plan([], 100, False, 5000) == "at most 8 learning rate trials x 100 steps, then full training of 5,000 steps"
    )
    assert "nothing left" in _plan(["lr_sweep", "training"], 100, False, 5000)


def test_autopilot_says_when_validation_falls_back_to_the_training_split(monkeypatch, caplog):
    from palingenesis.autopilot import run

    def load(name, split, streaming):
        if split != "train":
            raise ValueError("no such split")
        return []

    monkeypatch.setattr(run, "_load_dataset_source", load)
    run._build_val_dataloader("org/data", "test", H.tokenizer(), 32, 1)
    assert "Validation split 'test' of org/data cannot be read" in caplog.text


def test_tables_fit_a_log_and_long_names_stay_on_one_line():
    name = "a-very-long-source-name-" * 6
    prepared = {
        "name": name, "num_samples": 1, "weight": 1.0, "normalized_weight": 1.0, "token_share": 1.0,
        "cleaning": {"loaded": 3000, "dropped": {"duplicate": 1}}, "output_path": f"out/{name}/scored_data.jsonl",
    }  # fmt: skip
    out = io.StringIO()
    prepare._print_sources(terminal.make_console(out), [{"dataset": "d", "split": "train"}], [prepared])
    row = _line(out.getvalue(), name)
    assert row.split()[1:] == ["3,000", "<0.1%", "1", "100.0%", "100.0%", "1"]
