"""`pgs internals`: read a model's internals from the command line.

pgs internals run --config internals.yaml [--set layers=12-20]
pgs internals capture --model M --data rows.jsonl --out acts/m_train [--position last_prompt] [--layers all]
pgs internals probe --acts acts/m_train --out probes/m [--test it=acts/m_it] [--kind logistic]
pgs internals compare --a acts/base_train --b acts/sft_train
pgs internals lens --model M --data chats.jsonl [--position assistant_all] [--decision "<tool_call>"] [--tuned lens.st]
pgs internals tuned-lens --model M --data chats.jsonl --out lens.safetensors [--steps 250]
pgs internals causal --model M --probe probes/m/best.safetensors --data rows.jsonl --decision "I" [--alphas -2,-1,0,1,2]
pgs internals patch --model M --twins twins.jsonl --decision "<tool_call>" [--offsets -1,-2,-3] [--mode denoise]
pgs internals steer --model M --probe P --prompt "..." [--alpha 1,2] [--positions all]
pgs internals score --probe P --data rows.jsonl --out scored.jsonl [--column known] [--gate fpr_0.05]
"""

from __future__ import annotations

import json
import math
import re
import shlex
import sys
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch
from rich.console import Console
from rich.text import Text

from palingenesis import _foreign, terminal
from palingenesis._help import Parser


def _kwargs(text: str | None) -> dict:
    if not text:
        return {}
    value = json.loads(text)
    if not isinstance(value, dict):
        raise ValueError("--chat-template-kwargs must be a JSON object")
    return value


def _floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def _ints(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


_LIST_FLAGS = ("--alphas", "--alpha", "--offsets", "--layers")


def _join_negative_lists(argv: list[str]) -> list[str]:
    """`--alphas -2,-1,0,1,2` as `--alphas=-2,-1,0,1,2`: argparse reads a value that starts with "-" and is not a
    plain number as an unknown option."""
    out: list[str] = []
    i = 0
    while i < len(argv):
        value = argv[i + 1] if i + 1 < len(argv) else ""
        if argv[i] in _LIST_FLAGS and re.fullmatch(r"-[0-9.][0-9eE.,+\-]*", value):
            out.append(f"{argv[i]}={value}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def _fmt(v, width: int = 6) -> str:
    return f"{v:{width}.3f}" if isinstance(v, (int, float)) and v == v else " " * (width - 3) + "nan"


def _num(entry: dict, key: str) -> str:
    """The value of `key`: "nan" if it is undefined, "-" if it was not computed."""
    return _fmt(entry[key]).strip() if key in entry else "-"


def _done(text: str, *steps: tuple[str, str], level: str = "OK") -> None:
    """The answer of a command that writes a file, and what to do with the file."""
    console = terminal.make_console()
    terminal.result(console, [f"{level}: {text}"])
    terminal.next_steps(console, steps)


def _dropped(n: int) -> str:
    return f" ({n} dropped: longer than --max-tokens)" if n else ""


@contextmanager
def _steps(console: Console) -> Iterator[Callable[[str, str], Callable[[int, int], None]]]:
    """step(what, unit) gives the on_progress(done, total) of one piece of work. Its bar goes when the work is done:
    what the library logs next must not land on a live line."""
    with ExitStack() as shown:

        def step(what: str, unit: str) -> Callable[[int, int], None]:
            update = None

            def on_progress(done: int, total: int) -> None:
                nonlocal update
                if update is None:
                    update = shown.enter_context(terminal.progress(console, what, total, unit))
                update(done)
                if done >= total:
                    shown.close()

            return on_progress

        yield step


def print_sweep(report: dict, saved: str | Path | None = None) -> None:
    """The report of `sweep`; saved: the directory its probes were written to."""
    console = terminal.make_console()
    layers, best = report["layers"], report["best_layer"]
    first = next(iter(layers.values()))
    tests = [k for k, v in first.items() if isinstance(v, dict) and k != "test"]  # the extra test sets
    if "split" in report:
        split, test = report["split"], first["test"]
        rows = f"{report['n']}: train {split['train']}, validation {split['val']}, test {split['test']}"
        if split["test"]:
            rows += f" ({test['positives']} positive, {test['groups']} groups)"
        kind = f"{report['kind']} at {report['position']}, {report['positive_rate']:.1%} of the rows positive"
        terminal.facts(console, [("Probe", kind), ("Rows", rows)])

    def auroc(e: dict) -> str:
        lo, hi = _num(e, "lo"), _num(e, "hi")
        return _num(e, "auroc") + (" [-]" if "nan" in (lo, hi) else f" [{lo}, {hi}]")

    selected = any(_num(e, "val_auroc") != "nan" for e in layers.values())
    rows = []
    for r, e in layers.items():
        mark = Text(f"* {r}", terminal.GOOD) if selected and str(r) == str(best) else str(r)
        controls = [_num(e, k) for k in ("diffmean_test_auroc", "control_test_auroc", "selectivity")]
        sets = [_num(e[name], "auroc") for name in tests]
        rows.append([mark, str(e.get("mixer") or ""), _num(e, "val_auroc"), auroc(e["test"]), *controls, *sets])
    names = ("val", "test [95% CI]", "dmean", "control", "test-ctrl", *tests)
    terminal.table(console, [("layer", "right"), ("mixer", "left"), *((name, "right") for name in names)], rows)
    for legend in (
        "all columns: AUROC; -: not computed; nan: undefined (one class)",
        "dmean: difference-of-means probe; control: probe on random labels, should be near 0.5",
        "test-ctrl: selectivity",
    ):
        terminal.note(console, legend)
    if selected:
        terminal.note(console, f"* the best layer on the validation split. {report.get('best_layer_note', '')}".strip())
    console.print()
    lengths = ", ".join(f"{k} {_fmt(v).strip()}" for k, v in report.get("length_auroc", {}).items())
    facts = [("Length only", f"AUROC {lengths or '-'}: what the length of the prompt alone predicts")]
    excluded = {k: v for k, v in report.get("excluded_seen_groups", {}).items() if v}
    if excluded:
        counts = ", ".join(f"{k} {v}" for k, v in excluded.items())
        why = "rows of a group in the probe's train / validation split"
        facts.append(("Left out", f"of the test sets, {why}: {counts}"))
    if saved:
        facts.append(("Saved", f"{saved}/best.safetensors (layer {best}), layer_<r>.safetensors, sweep.json"))
    terminal.facts(console, facts)
    if selected:
        e = next(e for r, e in layers.items() if str(r) == str(best))
        control = _num(e, "control_test_auroc")
        found = f"OK: best layer (validation): {best}, test {auroc(e['test'])}, control {control}"
    else:
        found = "WARNING: no best layer: the validation split has no AUROC (no rows, or one class); "
        found += f"layer {best} stands in for it"
    terminal.result(console, [found])


def main(argv: list[str] | None = None) -> int:
    ap = Parser(prog="pgs internals", description="read a model's internals (palingenesis.internals)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def model_opts(p, data=True):
        p.add_argument("--model", required=True)
        p.add_argument(
            "--dtype",
            choices=("bfloat16", "float16", "float32"),
            default=None,
            help="default: bf16 on CUDA, fp32 on CPU",
        )
        p.add_argument("--device", default=None)
        p.add_argument("--chat-template-kwargs", default=None, help="JSON, e.g. '{\"enable_thinking\": false}'")
        if data:
            p.add_argument("--batch-size", type=int, default=16)
            p.add_argument("--max-tokens", type=int, default=None, help="drop rows longer than this")
            p.add_argument("--limit", type=int, default=None, help="use the first N rows")

    p = sub.add_parser("run", help="capture + probe sweeps + comparisons from a YAML config")
    p.add_argument("--config", required=True, help="the internals config (YAML)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config key (repeatable)")
    p.add_argument("--overwrite", action="store_true", help="recapture existing stores")

    p = sub.add_parser("capture", help="residuals at a position for every row -> a sharded store")
    model_opts(p)
    p.add_argument("--data", required=True, help="the rows, JSONL")
    p.add_argument("--out", required=True, help="where the result is written")
    p.add_argument("--position", default="last_prompt", help="which tokens of a row")
    p.add_argument("--layers", default="all", help='"all", "17-19", "0,6,12", "every:4", -1 = last')
    p.add_argument("--store-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16", help="of the stored activations")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("probe", help="per-layer probe sweep on a store (grouped splits, controls, transfer)")
    p.add_argument("--acts", required=True, help="the store that `pgs internals capture` wrote")
    p.add_argument("--out", default=None, help="save the probes (layer_<r>, best) and sweep.json here")
    p.add_argument("--test", action="append", default=[], metavar="NAME=STORE", help="extra test store (repeatable)")
    p.add_argument("--kind", choices=("logistic", "diffmean", "lda"), default="logistic", help="the probe: logistic regression, difference of means, or linear discriminant")
    p.add_argument("--layers", default=None, help="which layers: 1-8, 3,7,-1 or all")
    p.add_argument("--val", type=float, default=0.1, help="share of the groups held out to choose the layer")
    p.add_argument("--test-fraction", type=float, default=0.2, help="share of the groups held out for the test")
    p.add_argument("--bootstrap", type=int, default=1000, help="resamples behind the intervals (0 = none)")
    p.add_argument("--label-threshold", type=float, default=0.5, help="a numeric label at or above it is positive")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("compare", help="two checkpoints' stores on the same rows: CKA, cosine, probe transfer")
    p.add_argument("--a", required=True, help="the first store")
    p.add_argument("--b", required=True, help="the second store")
    p.add_argument("--kind", choices=("logistic", "diffmean", "lda"), default="logistic", help="the probe: logistic regression, difference of means, or linear discriminant")
    p.add_argument("--bootstrap", type=int, default=1000, help="resamples behind the intervals (0 = none)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("lens", help="logit / tuned lens per layer: KL to final, top-1, next-token CE, decision margin")
    model_opts(p)
    p.add_argument("--data", required=True, help="the rows, JSONL")
    p.add_argument("--position", default="assistant_all", help="which tokens of a row")
    p.add_argument("--layers", default="all", help="which layers: 1-8, 3,7,-1 or all")
    p.add_argument("--decision", action="append", default=[], help="decision token (repeatable: a token set)")
    p.add_argument("--tuned", default=None, help="a tuned lens saved by `tuned-lens`")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("tuned-lens", help="train a tuned lens (one affine translator per layer)")
    model_opts(p)
    p.add_argument("--data", required=True, help="the rows, JSONL")
    p.add_argument("--out", required=True, help="where the result is written")
    p.add_argument("--position", default="assistant_all", help="which tokens of a row")
    p.add_argument("--steps", type=int, default=250, help="optimizer steps")
    p.add_argument("--lr", type=float, default=1e-3, help="learning rate")

    p = sub.add_parser("causal", help="is the probe's direction used? steering dose-response + ablation vs random")
    model_opts(p)
    p.add_argument("--probe", required=True, help="a probe file, such as best.safetensors")
    p.add_argument("--data", required=True, help="the rows, JSONL")
    p.add_argument("--decision", action="append", required=True, help="decision token (repeatable: a token set)")
    p.add_argument("--alphas", default="-2,-1,0,1,2", help="multiples of |mu+ - mu-|")
    p.add_argument("--n-random", type=int, default=8, help="random directions to compare with")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("patch", help="activation patching between twin sides, per layer and position")
    model_opts(p)
    p.add_argument("--twins", required=True, help="palingenesis.margins twins: {pos: side, neg: side}")
    p.add_argument("--decision", action="append", required=True, help="the token whose margin is measured (repeatable: a set of tokens)")
    p.add_argument("--layers", default="all", help="which layers: 1-8, 3,7,-1 or all")
    p.add_argument("--offsets", default="-1", help="positions from the end of each prompt, e.g. -1,-2,-3")
    p.add_argument("--mode", choices=("denoise", "noise"), default="denoise", help="put the source's activation into the base (denoise) or the reverse (noise)")
    p.add_argument("--json", action="store_true")

    p = sub.add_parser("steer", help="generate with the probe's diff-of-means direction added at its layer")
    model_opts(p, data=False)
    p.add_argument("--probe", required=True, help="a probe file, such as best.safetensors")
    p.add_argument("--prompt", required=True, help="the user message")
    p.add_argument("--alpha", default="0,1", help="multiples of |mu+ - mu-| (0 = baseline)")
    p.add_argument("--positions", choices=("all", "last_and_new"), default="all", help="steer every token, or the last one of the prompt and the new ones")
    p.add_argument("--max-new-tokens", type=int, default=128, help="tokens to generate")

    p = sub.add_parser("score", help="add a probe's calibrated probability to every row of a dataset")
    p.add_argument("--probe", required=True, help="a probe file, such as best.safetensors")
    p.add_argument("--data", required=True, help="the rows, JSONL")
    p.add_argument("--out", required=True, help="where the result is written")
    p.add_argument("--model", default=None, help="default: the model recorded in the probe")
    p.add_argument("--column", default="probe", help="the field the score is written to")
    p.add_argument("--gate", default=None, help="also write <column>_flag at this threshold, e.g. fpr_0.05")
    p.add_argument("--device", default=None)
    p.add_argument("--batch-size", type=int, default=16)

    a = ap.parse_args(_join_negative_lists(list(argv if argv is not None else sys.argv[1:])))
    _foreign.show_info()
    console = terminal.make_console(sys.stderr if getattr(a, "json", False) else sys.stdout)
    subject = {"run": "config", "probe": "acts", "score": "probe", "steer": "probe"}.get(a.cmd, "model")
    terminal.title(
        console, f"pgs internals {a.cmd}", f"{a.a}  vs  {a.b}" if a.cmd == "compare" else getattr(a, subject)
    )
    if started := terminal.log_facts(console):
        terminal.facts(console, started)
    try:
        with _steps(console) as step:
            return _dispatch(a, step)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as e:
        print(f"pgs internals: error: {e}", file=sys.stderr)
        return 1


def _dispatch(a, step: Callable[[str, str], Callable[[int, int], None]]) -> int:
    from palingenesis.internals.capture import ActivationStore, capture_dataset, check_free, load_rows
    from palingenesis.internals.lens import TunedLens, fit_tuned_lens, lens_report
    from palingenesis.internals.probes import Probe
    from palingenesis.internals.run import load_model
    from palingenesis.margins import decision_ids, load_twins

    if a.cmd == "run":
        from palingenesis.internals.config import InternalsConfig
        from palingenesis.internals.run import run_internals

        cfg = InternalsConfig.from_yaml(a.config, a.set)
        if a.overwrite:
            cfg.overwrite = True
        report = run_internals(cfg, step)
        console = terminal.make_console()
        for name, res in report["sweeps"].items():
            terminal.heading(console, f"Sweep {name}")
            print_sweep(res, Path(cfg.output_dir) / "probes" / name)
        for pair, res in report["compare"].items():
            terminal.heading(console, f"Compare {pair}")
            _print_compare(res)
        _done(f"report written: {cfg.output_dir}/report.json")
        return 0

    if a.cmd == "probe":
        from palingenesis.internals.probes import sweep
        from palingenesis.internals.sites import parse_layers

        store = ActivationStore(a.acts)
        tests = {}
        for item in a.test:
            name, sep, path = item.partition("=")
            if not sep:
                raise ValueError(f"--test {item!r}: expected NAME=STORE")
            tests[name] = ActivationStore(path)
        layers = None
        if a.layers:  # residual indices of the model (-1 = its last layer), then those the store holds
            depth = store.meta.get("model", {}).get("num_layers")
            layers = parse_layers(a.layers, depth + 1 if depth else max(store.layers) + 1)
            if not set(layers) & set(store.layers):
                raise ValueError(f"--layers {a.layers}: {a.acts} holds residuals {store.layers}")
        report = sweep(
            store,
            layers=layers,
            kind=a.kind,
            tests=tests,
            val=a.val,
            test=a.test_fraction,
            seed=a.seed,
            resamples=a.bootstrap,
            label_threshold=a.label_threshold,
            save_dir=a.out,
            on_progress=step("probing", "layers"),
        )
        report.pop("probes")
        if a.json:
            print(terminal.strict_json_dumps(report, indent=2))
        else:
            print_sweep(report, a.out)
        return 0

    if a.cmd == "compare":
        from palingenesis.internals.similarity import compare_stores

        res = compare_stores(
            ActivationStore(a.a),
            ActivationStore(a.b),
            probe_kind=a.kind,
            resamples=a.bootstrap,
            seed=a.seed,
            on_progress=step("comparing", "layers"),
        )
        if a.json:
            print(terminal.strict_json_dumps(res, indent=2))
        else:
            _print_compare(res)
        return 0

    if a.cmd == "score":
        from palingenesis.internals.score import ProbeScorer, score_rows

        rows = load_rows(a.data)
        scorer = ProbeScorer(a.probe, a.model, device=a.device, batch_size=a.batch_size)
        rows = score_rows(scorer, rows, a.column, gate_at=a.gate, on_progress=step("scoring", "rows"))
        with open(a.out, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        scored = [r[a.column] for r in rows if r[a.column] is not None]
        mean = f"mean {sum(scored) / len(scored):.3f}" if scored else "no mean: no row could be scored"
        left = f"; not scored: {scorer.encoder.dropped}" if scorer.encoder.dropped else ""
        level = "OK" if scored and not left else "WARNING"
        _done(f"scored {len(scored)}/{len(rows)} rows -> {a.out} ({mean}){left}", level=level)
        return 0

    # What can be wrong with the files is found before the model is loaded
    kwargs = _kwargs(a.chat_template_kwargs)
    rows = load_rows(a.data, a.limit) if hasattr(a, "data") else []
    probe = Probe.load(a.probe) if hasattr(a, "probe") else None
    if a.cmd == "capture":
        check_free(a.out, a.overwrite)
    if a.cmd == "patch":
        twins = load_twins(a.twins)[: a.limit or None]
    lens = TunedLens.load(a.tuned) if a.cmd == "lens" and a.tuned else None
    model, tok = load_model(a.model, a.dtype, a.device)

    if a.cmd == "capture":
        store = capture_dataset(
            model,
            tok,
            rows,
            a.out,
            layers=a.layers,
            position=a.position,
            chat_template_kwargs=kwargs,
            batch_size=a.batch_size,
            max_tokens=a.max_tokens,
            dtype=a.store_dtype,
            overwrite=a.overwrite,
            extra_meta={"source": a.data},
            on_progress=step("capturing", "rows"),
        )
        lost = store.meta["dropped"]
        text = f"{len(store)} rows x {len(store.layers)} residuals -> {a.out}" + (f" (dropped {lost})" if lost else "")
        _done(text, ("fit a probe on every layer:", f"pgs internals probe --acts {shlex.quote(str(a.out))} --out <dir>"))
        return 0

    if a.cmd in ("lens", "tuned-lens"):
        if a.cmd == "tuned-lens":
            lens = fit_tuned_lens(
                model,
                tok,
                rows,
                position=a.position,
                steps=a.steps,
                lr=a.lr,
                batch_size=a.batch_size,
                chat_template_kwargs=kwargs,
                max_tokens=a.max_tokens,
                on_progress=step("training the lens", "steps"),
            )
            lens.save(a.out)
            use = f"pgs internals lens --model {a.model} --data {a.data} --tuned {a.out}"
            _done(f"tuned lens ({lens.n_layers} translators) -> {a.out}", ("read the layers with it:", use))
            return 0
        res = lens_report(
            model,
            tok,
            rows,
            position=a.position,
            layers=a.layers,
            decision=decision_ids(tok, a.decision) if a.decision else None,
            tuned=lens.to(next(model.parameters()).device) if lens else None,
            chat_template_kwargs=kwargs,
            batch_size=a.batch_size,
            max_tokens=a.max_tokens,
            on_progress=step("reading the layers", "rows"),
        )
        if a.json:
            print(terminal.strict_json_dumps(res, indent=2))
        else:
            _print_lens(res)
        return 0

    if a.cmd == "causal":
        from palingenesis.internals.causal import direction_effect

        res = direction_effect(
            model,
            tok,
            rows,
            probe,
            decision_ids(tok, a.decision),
            alphas=_floats(a.alphas),
            n_random=a.n_random,
            chat_template_kwargs=kwargs or None,
            batch_size=a.batch_size,
            max_tokens=a.max_tokens,
            seed=a.seed,
            on_progress=step("steering and ablating", "passes"),
        )
        if a.json:
            print(terminal.strict_json_dumps(res, indent=2))
        else:
            _print_causal(res)
        return 0

    if a.cmd == "patch":
        from palingenesis.internals.causal import patching_sweep

        res = patching_sweep(
            model,
            tok,
            twins,
            decision_ids(tok, a.decision),
            layers=a.layers,
            offsets=_ints(a.offsets),
            mode=a.mode,
            chat_template_kwargs=kwargs,
            batch_size=a.batch_size,
            max_tokens=a.max_tokens,
            on_progress=step("patching", "forwards"),
        )
        if a.json:
            print(terminal.strict_json_dumps(res, indent=2))
        else:
            _print_patch(res)
        return 0

    if a.cmd == "steer":
        from palingenesis.internals.causal import generate

        messages = [{"role": "user", "content": a.prompt}]
        kw = kwargs or probe.meta.get("chat_template_kwargs", {})
        for alpha in _floats(a.alpha):
            vectors = {probe.layer: alpha * probe.mean_diff} if alpha else None
            print(f"--- alpha {alpha:+g} (layer {probe.layer})")
            text = generate(
                model,
                tok,
                messages,
                vectors=vectors,
                positions=a.positions,
                chat_template_kwargs=kw,
                max_new_tokens=a.max_new_tokens,
            )
            print(f"{text}\n", flush=True)  # the model's text as it is: no colour, no tab expanded
        return 0
    raise ValueError(f"unknown command {a.cmd}")


def _print_compare(res: dict) -> None:
    console = terminal.make_console()
    terminal.facts(console, [("A", str(res["a"])), ("B", str(res["b"])), ("Rows", f"{res['n']}, at {res['position']}")])
    probed = any("transfer" in e for e in res["layers"].values())
    names = ["layer", "CKA", "cosine", "norm ratio"]
    names += ["AUROC A->A", "AUROC A->B", "AUROC B->B", "dir cos"] if probed else []
    rows = []
    for r, e in res["layers"].items():
        ratio = e["norm_ratio"]
        row = [str(r), _num(e, "cka"), _num(e, "cosine"), "nan" if ratio is None else f"x{ratio:.2f}"]
        if t := e.get("transfer"):
            row += [_num(t[k], "auroc") for k in ("a_on_a", "a_on_b", "b_on_b")] + [_num(t, "direction_cosine")]
        rows.append(row)
    terminal.table(console, [(name, "right") for name in names], rows)
    terminal.note(console, "norm ratio: |B| / |A|")
    if probed:
        terminal.note(console, "A->B: the probe fitted on A, tested on B")
        terminal.note(console, "dir cos: cosine of the two difference-of-means directions")
    else:
        terminal.note(console, "No probe transfer: rows without a label, or one class in the train split")


def _print_lens(res: dict) -> None:
    console = terminal.make_console()
    decision = any("margin" in e for e in res["layers"].values())
    keys = ["kl", "top1", "ce"] + ["margin"] * decision
    # no next token to compare with (last_prompt): ce is None, not computed
    rows = [
        [str(r), e["mixer"], *("-" if e[k] is None else _num(e, k) for k in keys)] for r, e in res["layers"].items()
    ]
    names = ["KL", "top1", "CE", "margin"][: len(keys)]
    terminal.table(console, [("layer", "right"), ("mixer", "left"), *((name, "right") for name in names)], rows)
    terminal.note(console, f"{res['positions']} positions ({'tuned' if res['tuned'] else 'logit'} lens)")
    terminal.note(console, "KL: nats to the final layer; top1: share with the final layer's top token")
    margin = "; margin: log-odds of the decision tokens" if decision else ""
    terminal.note(console, f"CE: of the actual next token{margin}")


def _print_causal(res: dict) -> None:
    console = terminal.make_console()
    prompts = f"{res['n']} prompts{_dropped(res['dropped'])}"
    facts = [
        ("Layer", f"{res['layer']}, {prompts}"),
        ("Base margin", f"{res['base_margin']:.3f} (log-odds of the decision tokens)"),
        ("Alpha 1", f"|mu+ - mu-| = {res['mean_diff_norm']:.3g}; mean residual norm {res['resid_norm']:.3g}"),
    ]
    terminal.facts(console, facts)
    console.print()
    rows = [[f"alpha {alpha:+.2f}", f"{m:.3f}"] for alpha, m in zip(res["alphas"], res["margins"])]
    terminal.table(console, [("steering", "left"), ("margin", "right")], rows)
    rs = torch.tensor(res["random_slopes"])
    z = "n/a" if res["z"] is None else f"{res['z']:.1f}"
    random = f"{float(rs.mean()):.3f} ± {float(rs.std()):.3f}"
    found = [f"INFO: steering: slope {res['slope']:.3f} vs random {random} (z {z})"]
    if "ablation" in res:
        ra = torch.tensor(res["ablation"]["random_deltas"])
        random = f"{float(ra.mean()):.3f} ± {float(ra.std()):.3f}"
        found.append(f"INFO: ablation: margin change {res['ablation']['delta']:.3f} vs random {random}")
    terminal.result(console, found)


def _print_patch(res: dict) -> None:
    console = terminal.make_console()
    way = "pos into neg" if res["mode"] == "denoise" else "neg into pos"
    facts = [
        ("Mode", f"{res['mode']} ({way}), {res['n']} twins{_dropped(res['dropped'])}"),
        ("Margins", f"source {res['source_margin']:.3f}, base {res['base_margin']:.3f}"),
    ]
    terminal.facts(console, facts)
    console.print()
    rows = [[str(r), res["mixers"][r], *(_fmt(v).strip() for v in vals)] for r, vals in res["layers"].items()]
    offsets = [(str(o), "right") for o in res["offsets"]]
    terminal.table(console, [("layer", "right"), ("mixer", "left"), *offsets], rows)
    terminal.note(console, "columns: the patched token, counted from the prompt's end (-1 = last)")
    terminal.note(console, "cells: 0 = base margin, 1 = source margin")
    best = max(
        ((v, r, o) for r, vals in res["layers"].items() for o, v in zip(res["offsets"], vals) if math.isfinite(v)),
        default=None,
    )
    if best:
        terminal.result(console, [f"INFO: the most is restored at layer {best[1]}, token {best[2]}: {best[0]:.3f}"])


if __name__ == "__main__":
    raise SystemExit(main())
