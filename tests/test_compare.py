"""pgs compare: result files, per-file intervals, paired tests and the --require exit code."""

import json
import random

import pytest

from palingenesis.agent_tooling.compare import load_results, main
from palingenesis.evalstats import bootstrap_ci, paired_bootstrap


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return str(path)


def test_load_results_formats_and_errors(tmp_path):
    path = _write(
        tmp_path / "a.jsonl",
        [
            {"id": 1, "scores": [1, 0, True]},
            {"id": "x", "correct": False, "cluster": "c"},
            {"id": "y", "reward": 0.25},
        ],
    )
    items = load_results(path)
    assert items["1"]["scores"] == [1.0, 0.0, 1.0] and items["x"] == {"scores": [0.0], "cluster": "c"}
    assert items["y"]["scores"] == [0.25]
    for bad, message in [
        ({"scores": [1]}, "no 'id'"),
        ({"id": 1}, "no score"),
        ({"id": 1, "scores": []}, "empty"),
        ({"id": 1, "score": "yes"}, "finite number"),
        ({"id": 1, "score": float("nan")}, "finite number"),
    ]:
        with pytest.raises(ValueError, match=message):
            load_results(_write(tmp_path / "bad.jsonl", [bad]))
    with pytest.raises(ValueError, match="twice"):
        load_results(_write(tmp_path / "dup.jsonl", [{"id": 1, "score": 1}, {"id": 1, "score": 0}]))


def test_single_file_pass_at_k(tmp_path, capsys):
    rows = [{"id": i, "scores": [1, 0, 0, 0]} for i in range(10)] + [
        {"id": 10 + i, "scores": [0] * 4} for i in range(10)
    ]
    assert main([_write(tmp_path / "a.jsonl", rows), "--json", "--resamples", "500"]) == 0
    report = json.loads(capsys.readouterr().out)["a"]
    assert report["items"] == 20 and report["samples_min"] == 4
    assert report["pass@1"]["estimate"] == pytest.approx(0.125)
    assert report["pass@2"]["estimate"] == pytest.approx(0.25)  # half the items at 1 - C(3,2)/C(4,2) = 1/2
    assert report["pass@4"]["estimate"] == pytest.approx(0.5)
    assert "pass@8" not in report  # beyond the samples
    assert report["mean_score"]["lo"] < 0.125 < report["mean_score"]["hi"]


def test_paired_comparison_and_require(tmp_path, capsys):
    a = [{"id": i, "correct": i < 50} for i in range(100)]
    b = [{"id": i, "correct": i < 70} for i in range(100)] + [{"id": "extra", "correct": True}]
    pa, pb = _write(tmp_path / "a.jsonl", a), _write(tmp_path / "b.jsonl", b)
    assert main([pa, pb, "--json", "--resamples", "1000", "--require", "better"]) == 0
    report = json.loads(capsys.readouterr().out)
    c = report["comparison"]
    assert c["paired_items"] == 100 and c["only_b"] == 1 and c["only_a"] == 0
    assert c["mean_score"]["diff"] == pytest.approx(0.2) and c["mean_score"]["lo"] > 0
    assert c["mcnemar"] == {"b_only": 20.0, "a_only": 0.0, "p": pytest.approx(2 / 2**20)}
    assert c["mean_score"]["p_permutation"] < 0.001
    assert report["requirement"]["met"]
    # the other way round: B worse -> not better, and not "not worse" either
    assert main([pb, pa, "--resamples", "1000", "--require", "better"]) == 1
    assert main([pb, pa, "--resamples", "1000", "--require", "not_worse", "--margin", "0.05"]) == 1
    assert main([pa, pa, "--resamples", "200", "--require", "not_worse"]) == 0
    capsys.readouterr()
    assert main([pa, pb, "--strict"]) == 1  # an item only in B
    assert "--strict" in capsys.readouterr().err
    assert main([pa, "--require", "better"]) == 1


def test_paired_comparison_uses_the_clusters_of_either_file():
    """Clusters named only in the candidate's file still widen the paired interval (items of a cluster move
    together): the comparison must not fall back to independent items because the baseline has no labels."""
    from palingenesis.agent_tooling.compare import compare

    n = 40
    a = {str(i): {"scores": [0.0], "cluster": None} for i in range(n)}
    b = {str(i): {"scores": [1.0 if i < n // 2 else 0.0], "cluster": i < n // 2} for i in range(n)}
    labelled_a = {k: {**v, "cluster": b[k]["cluster"]} for k, v in a.items()}
    want = compare(labelled_a, b, [1], 0.5, 2000, 0.95, 0)["mean_score"]
    got = compare(a, b, [1], 0.5, 2000, 0.95, 0)["mean_score"]
    assert (got["lo"], got["hi"]) == (want["lo"], want["hi"]) == (0.0, 1.0)  # two clusters: all or nothing


def _paired_bootstrap_two_passes(a, b, resamples, confidence, seed, clusters):
    """The first implementation of paired_bootstrap: the interval and the p-value each drew the resamples."""
    diffs = [float(y) - float(x) for x, y in zip(a, b)]
    out = bootstrap_ci(diffs, resamples, confidence, seed, clusters)
    estimate = out["estimate"]
    rng = random.Random(seed)
    groups: dict = {}
    for i in range(len(diffs)):
        groups.setdefault(clusters[i] if clusters else i, []).append(i)
    groups = list(groups.values())
    other_side = 0
    for _ in range(resamples):
        sample = [diffs[i] for _ in groups for i in groups[rng.randrange(len(groups))]]
        mean = sum(sample) / len(sample)
        if (estimate >= 0 and mean <= 0) or (estimate <= 0 and mean >= 0):
            other_side += 1
    p = min(1.0, 2 * max(other_side, 1) / resamples)
    return {"diff": estimate, "lo": out["lo"], "hi": out["hi"], "p": p, "n": out["n"]}


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("shift", [-0.4, -0.05, 0.0, 0.05, 0.4])
def test_paired_bootstrap_is_bit_identical_to_two_passes(shift, clustered):
    rng = random.Random(7)
    a = [rng.random() for _ in range(37)]
    b = [x + rng.gauss(shift, 0.3) for x in a] if shift else list(a)
    clusters = [i // 3 for i in range(37)] if clustered else None
    for seed in (0, 5):
        want = _paired_bootstrap_two_passes(a, b, 500, 0.9, seed, clusters)
        assert paired_bootstrap(a, b, 500, 0.9, seed, clusters) == want


def test_bootstrap_values_are_pinned():
    """Published intervals must be reproducible: these come from the first release's bootstrap_ci."""
    values = [0.0, 0.25, 0.5, 1.0, 1.0, 0.75, 0.0, 0.5]
    assert bootstrap_ci(values, 200, 0.95, 3) == {
        "estimate": 0.5,
        "lo": 0.24921875000000013,
        "hi": 0.7507812500000002,
        "n": 8.0,
    }


def test_report_says_who_scores_higher(tmp_path, capsys):
    low = _write(tmp_path / "low.jsonl", [{"id": i, "correct": i < 50} for i in range(100)])
    high = _write(tmp_path / "high.jsonl", [{"id": i, "correct": i < 90} for i in range(101)])
    assert main([low, high, "--resamples", "300"]) == 0
    out = capsys.readouterr().out
    assert "B scores higher than A: mean_score, pass@1" in out and "scores lower" not in out
    assert "left out: 0 items only in A, 1 only in B" in out and "each its own cluster" in out
    assert "smallest value 300 resamples can give: p_boot 0.0067, p_perm 0.0033" in out
    assert "OK: B scores higher than A: mean score 0.5000 -> 0.9000" in out
    assert "running: intervals and p-values  8 steps" in out and "\x1b" not in out
    assert main([high, low, "--resamples", "300", "--require", "better"]) == 1
    out = capsys.readouterr().out
    assert "B scores lower than A: mean_score, pass@1" in out and "inconclusive" not in out
    assert "CRITICAL: --require better: NOT met (lower end -" in out and "must be above 0)" in out
    assert main([low, low, "--resamples", "300"]) == 0
    out = capsys.readouterr().out
    assert "No clear difference: mean_score, pass@1 (the interval contains 0" in out and "smallest value" not in out


def test_requirement_the_data_cannot_decide_is_inconclusive(tmp_path, capsys):
    a = _write(tmp_path / "a.jsonl", [{"id": i, "correct": i % 2 == 0} for i in range(20)])
    b = _write(tmp_path / "b.jsonl", [{"id": i, "correct": i % 3 == 0} for i in range(20)])
    assert main([a, b, "--resamples", "300", "--require", "not_worse"]) == 1
    assert "must be above -0.01; inconclusive, the upper end +" in capsys.readouterr().out


def test_different_sample_counts_and_eval_sample_lists(tmp_path, capsys):
    a = [{"id": i, "scores": [1, 0], "finish": ["stop", "length"], "tokens": [10, 30], "loop": [False, True]}
         for i in range(4)]  # fmt: skip
    pa = _write(tmp_path / "a.jsonl", a)
    pb = _write(tmp_path / "b.jsonl", [{"id": i, "score": 1} for i in range(4)])
    assert main([pa, pb, "--resamples", "50"]) == 0
    out = capsys.readouterr().out
    assert "samples: 50.0% cut by the token limit, 50.0% with loops, 20 tokens on average" in out
    assert out.count("samples:") == 1  # B's file does not say how its samples ended
    assert next(line for line in out.splitlines() if "pass@2" in line).split()[-2:] == ["-", "-"]
    assert main([pa, "--resamples", "50", "--json"]) == 0
    captured = capsys.readouterr()
    assert set(json.loads(captured.out)["a"]) == {
        "items", "samples_min", "samples_max", "clusters", "mean_score", "pass@1", "pass@2"
    }  # fmt: skip
    assert "running: intervals  3 steps" in captured.err


def test_progress_counts_every_step(tmp_path):
    from palingenesis.agent_tooling.compare import _steps, compare, summarize

    a = {str(i): {"scores": [1.0, 0.0] if i else [1.0], "cluster": None} for i in range(5)}
    b = {str(i): {"scores": [1.0, 0.0], "cluster": None} for i in range(1, 5)}
    calls = []
    options = ([1, 2, 4], 0.5, 20, 0.95, 0, lambda: calls.append(1))
    summarize(a, *options), summarize(b, *options), compare(a, b, *options)
    assert len(calls) == _steps(a, b, [1, 2, 4]) == 2 + 3 + 2 * 3
