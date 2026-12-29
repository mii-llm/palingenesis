"""What `pgs inspect` prints: no token of the start of a sample hidden, and what is hidden counted."""

import io
import json
import re

import pytest
import torch

from palingenesis import terminal
from palingenesis.agent_tooling import inspect_batch
from palingenesis.config import Config
from palingenesis.data import IGNORE_INDEX

END, IMAGE = 1, 2


class Words:
    """A tokenizer whose token n reads `wn `, with an end-of-turn token and an image placeholder."""

    all_special_ids = [END, IMAGE]

    def get_added_vocab(self):
        return {}

    def decode(self, ids, skip_special_tokens=False):
        return "".join({END: "<end>", IMAGE: "<image>"}.get(i, f"w{i} ") for i in ids)


def _sample(runs, **fields):
    """A sample of (number of tokens, trained) runs; the last token of a trained run ends the turn."""
    ids, labels = [], []
    for n, trained in runs:
        run = list(range(10 + len(ids), 10 + len(ids) + n - trained)) + [END] * trained
        ids += run
        labels += run if trained else [IGNORE_INDEX] * n
    return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels), **fields}


@pytest.fixture
def show(monkeypatch):
    def run(samples, num_samples=None, config=None, **options):
        monkeypatch.setattr(inspect_batch, "load_tokenizer", lambda config: Words())
        monkeypatch.setattr(inspect_batch, "training_dataset", lambda config, tokenizer: samples)
        monkeypatch.setattr(inspect_batch, "iterate", lambda config, dataset: iter(dataset))
        out = io.StringIO()
        console = terminal.make_console(out)
        n = len(samples) if num_samples is None else num_samples
        issues = inspect_batch.inspect(config or Config(), n, console, **options)
        return out.getvalue(), issues

    return run


def test_every_run_that_starts_in_the_first_500_tokens_is_shown(show):
    out, _ = show([_sample([(5, False), (5, True)] * 60)])  # 120 runs, 100 of them below token 500
    rows = re.findall(r"^ +(\d+)-(\d+)  (?:masked|trained)", out, re.M)
    assert [int(start) for start, _ in rows] == [*range(0, 500, 5), *range(570, 600, 5)]
    assert "... 14 more segments: 70 tokens, 35 trained (--full shows all)" in out
    assert {f"w{10 + i}" for i in range(500) if i % 10 != 9} <= set(re.findall(r"w\d+", out))  # as whole as they were


def test_long_samples_say_what_is_cut_and_full_shows_all(show):
    sample = _sample([(2000, False), (2000, True)] * 30)
    out, _ = show([sample])
    assert "... 33 more segments: 66,000 tokens, 34,000 trained (--full shows all)" in out
    assert re.search(r"\[[\d,]+ characters cut\]", out) and "w509 " in out and "118,000-119,999" in out
    assert "End with      <end> (30)" in out
    full, _ = show([sample], full=True)
    assert "more segments" not in full and "characters cut" not in full and "w3000 " in full


def test_weights_and_tool_output_are_runs_of_their_own(show):
    sample = _sample([(2, False), (4, True), (2, True)])
    sample["loss_weights"] = torch.tensor([0, 0, 1, 1, 0.5, 0.5, 0.05, 0.05])
    sample["observation_mask"] = torch.tensor([False] * 6 + [True] * 2)
    out, _ = show([sample])
    assert re.search(r"2-3  trained +w", out) and "4-5  trained x0.5" in out and "6-7  tool x0.05" in out
    assert "Tool output" in out and "Loss weights" in out


def test_images_and_packed_documents_are_counted(show):
    sample = _sample([(1200, False), (3, True)], image_grid_thw=torch.ones(2, 3))
    sample["input_ids"][5:1195] = IMAGE
    sample["position_ids"] = torch.cat([torch.arange(600), torch.arange(603)])
    out, _ = show([sample])
    assert "<image> x1,190 " in out and "Images        2" in out and "2 documents" in out


def test_an_untrained_end_of_turn_shows_in_the_ends(show):
    sample = _sample([(3, False), (3, True), (3, False)])
    sample["labels"][5] = IGNORE_INDEX
    out, _ = show([sample])
    assert "End with      w14  (1)" in out


def test_nothing_asked_for_is_not_blamed_on_the_data(show):
    out, issues = show([], num_samples=0)
    assert "No samples were asked for" in out and "gave no samples" not in out
    assert any("CRITICAL" in issue for issue in issues)


def _files(tmp_path, rows, dpo=False):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    tokenizer.chat_template = (
        "{% for m in messages %}<|{{ m['role'] }}|>{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}"
        "<|end|>{% endgeneration %}{% else %}{{ m['content'] }}<|end|>{% endif %}{% endfor %}"
    )
    tokenizer.save_pretrained(tmp_path / "model")
    (tmp_path / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    config = Config()
    config.model.name_or_path, config.data.dataset = str(tmp_path / "model"), str(tmp_path / "rows.jsonl")
    config.data.streaming, config.data.max_seq_length, config.dpo.enabled = False, 256, dpo
    return config


def test_dropped_rows_are_counted_with_the_reason(tmp_path):
    user, answer = {"role": "user", "content": "question"}, {"role": "assistant", "content": "an answer"}
    out = io.StringIO()
    config = _files(tmp_path, [{"messages": [user]}, {"messages": [user, answer]}, {"messages": [user]}])
    inspect_batch.inspect(config, 3, terminal.make_console(out))
    assert "1 (the data gave no more; 3 asked for)" in out.getvalue()
    assert "3: 1 kept, 2 dropped (nothing to train on)" in out.getvalue()


def test_pairs_are_numbered_and_half_a_pair_is_said(tmp_path):
    rows = [{"prompt": f"question {i}", "chosen": "yes it is", "rejected": "no"} for i in range(3)]
    out = io.StringIO()
    inspect_batch.inspect(_files(tmp_path, rows, dpo=True), 3, terminal.make_console(out))
    text = out.getvalue()
    assert "Sample 2 (rejected, pair 1)" in text and "Sample 3 (chosen, pair 2)" in text
    assert re.search(r"Same as chosen +the first \d+ tokens", text) and "without its rejected side" in text
    assert "Pairs read" in text and "2: 2 kept" in text
