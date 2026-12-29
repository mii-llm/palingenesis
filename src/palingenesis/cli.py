"""CLI — the command interface for palingenesis.

Usage:
    palingenesis train --config configs/llama3_8b.yaml
    palingenesis diagnose --config configs/llama3_8b.yaml --mode pre
    palingenesis inspect --config configs/llama3_8b.yaml
    palingenesis profile --config configs/llama3_8b.yaml --gpu 80
    palingenesis version
"""

import argparse
import difflib
import importlib
import json
import os
import platform
import subprocess
import sys
from importlib import metadata
from pathlib import Path

from rich.text import Text

from palingenesis import __version__, _foreign, terminal
from palingenesis._entry import ending

BANNER = rf"""
             _ _                           _
  _ __  __ _| (_)_ _  __ _ ___ _ _  ___ __(_)___
 | '_ \/ _` | | | ' \/ _` / -_) ' \/ -_|_-< (_-<
 | .__/\__,_|_|_|_||_\__, \___|_||_\___/__/_/__/
 |_|                 |___/
                                        v{__version__}
"""

INTRO = """\
  Post-train LLMs from one config: SFT, Agentic RL,
  on-policy distillation, DPO/ProD, QAT, and merging.

  Alias: pgs (short form)
"""

# What `pgs --help` lists, by what the user wants to do
COMMANDS = {
    "Start": {
        "init": "Write an example config to start from (pgs init --list)",
        "autopilot": "Autonomous training: profile, sweep LR, train, monitor, stop",
    },
    "Train": {
        "train": "Start training (use with torchrun for multi-GPU); off-policy distillation with distill.enabled",
        "distill": "On-policy distillation: the student samples, its teachers score, KL update",
        "rl": "Reinforcement learning: rollouts scored by rewards (math, code, tools, your own)",
        "s0-tune": "S0 Tuning: zero-overhead adaptation for hybrid models (Qwen3.5, FalconH1)",
    },
    "Prepare data": {
        "prepare": "Clean data (broken rows, duplicates), hold out an eval set, select a budget; raw text (--mode "
        "pretrain): duplicates, near-duplicates, n-gram decontamination",
        "prepare-multi": "Prepare several sources, each on its own, with a row/token share manifest",
        "pairs": "Preference pairs: build contrastive twins, mine length-matched pairs from rollouts, check a pair "
        "file",
        "dpo": "DPO utilities (pgs dpo mine: mine length-matched on-policy preference pairs from rollouts)",
        "screen": "RL pool difficulty: k rollouts per row with the RL config's rewards, keep rows with "
        "0 < pass rate < 1",
        "distill-cache": "Precompute a teacher's top-k targets for off-policy distillation (HF or vLLM)",
        "distill-score": "Annotate an mcqa distillation pool with the teacher's answers (filter before training)",
        "distill-self": "Build verified self-distillation (OPSD) rows from Think or Best-of-K rollouts/evals",
    },
    "Check a config before a run": {
        "diagnose": "Run health diagnostics (pre/post/full)",
        "inspect": "Visualize tokenization and masking",
        "validate": "Validate masking across many samples",
        "gradients": "Check gradient flow (1 forward-backward pass)",
        "profile": "Estimate GPU memory usage",
        "fit": "Measure the fastest memory settings (checkpointing, SeCO) that fit a GPU memory budget",
        "bench": "Measure a config and variants of it: tokens/s, peak memory, GPU time by kind (--profile), SeCO's "
        "stages",
    },
    "RL environments": {
        "env": "Environment catalogue: list, info, test (oracle / degenerate audit), run (pass@k), rows, new",
        "harbor": "Harbor tasks (Docker envs with tests): check oracle/nop, inspect, fetch from the Hub, RL rows",
        "harness": "Harness profiles for Harbor tasks: list, record a real harness's requests (capture)",
        "scenario": "Multi-role RL scenarios: generate rows, audit verifiers, export episodes, plan a cluster layout",
    },
    "Follow a run": {
        "monitor": "Check status of a running training",
        "loss": "Analyze loss curve from log file",
        "rollouts": "Read RL / distillation rollout dumps: finish reasons, rewards, tool errors, loops, slowest, worst",
        "audit": "Audit RL / distillation trajectories: behaviour signals over steps, what to read (flips, suspicious "
        "successes, loops, failures), hypotheses; Markdown packet for people and agents, wandb export",
    },
    "Evaluate and compare": {
        "eval": "Evaluate a checkpoint on tasks (gsm8k, math500, mmlu_pro, ifeval, bfcl_simple, your YAML) through "
        "the training stack: k samples, thinking modes, results in the pgs compare format",
        "compare": "Evaluation results with intervals; two checkpoints on the same items: paired tests, pass@k",
        "diff-run": "Diff two eval/rollout runs: paired tests, flipped episodes, first diverging turn, DPO repair export",
    },
    "Read or edit weights": {
        "merge": "Weight-space merging: interpolate, linear, soup, task-arithmetic, transplant, geometry, "
        "model-stock, ram, materialize",
        "quantize": "Post-training FP4 / FP8 quantisation into a vLLM checkpoint (NVFP4, MXFP4, FP8; compressed-tensors)",
        "surgery": "Margin surgery: a minimal weight edit restoring a decision's margins (run, margins, span)",
        "internals": "Read the model's internals: capture, probes, lenses, compare checkpoints, steering, patching",
    },
    "About": {
        "version": "Show version info",
        "completion": "Complete commands, options and config options with Tab (fish, bash, zsh)",
    },
}

# A first run, in order: what `pgs` alone shows
FIRST_STEPS = (
    ("pgs init sft", "write an example config (--list: the others)"),
    ("pgs validate sft.yaml", "are the right tokens trained?"),
    ("pgs fit sft.yaml", "the fastest settings that fit this GPU"),
    ("pgs train sft.yaml", "train; add --train.max_steps 20 for a trial"),
)
MORE = (
    ("pgs --help", "what every command does"),
    ("pgs <command> --help", "the options of one"),
    ("pgs help train.learning_rate", "a config option, or a word to look for"),
    ("pgs completion", "commands and options with Tab"),
)

USAGE = """\
Every command takes --plain: no colour, no progress bars, one fixed width, as in a log file (PGS_PLAIN=1: always)

Usage:
  pgs init sft && pgs train sft.yaml
  pgs train --config configs/quickstart.yaml
  pgs distill --config configs/distill_math.yaml
  pgs rl --config configs/rl_math.yaml
  pgs autopilot --model Qwen/Qwen3.5-4B --dataset my_data.jsonl
  pgs prepare --model Qwen/Qwen3.5-4B --data traces.jsonl --budget 10000

  # Preprocess driven by the SAME config as training (model/data/preprocess
  # sections are shared; output is parquet in preprocess.output_dir):
  pgs prepare --config configs/qwen35_4b/a100_80gb.yaml
  # then set preprocess.enabled=true (or pass --preprocess.enabled true) and
  # training picks up the prepared dataset automatically:
  pgs train --config configs/qwen35_4b/a100_80gb.yaml --preprocess.enabled true

For multi-GPU training, use torchrun:
  torchrun --nproc_per_node=8 -m palingenesis.train --config configs/qwen35_4b/a100_80gb.yaml
"""


def main():
    if sys.argv[1:2] == ["__complete"]:  # the shell functions of `pgs completion`
        from palingenesis._completion import complete

        for value, text in complete(
            sys.argv[2:], {name: what for group in COMMANDS.values() for name, what in group.items()}
        ):
            print(f"{value}\t{text}" if text else value)
        return
    sys.argv[1:] = terminal.take_plain_flag(sys.argv[1:])
    for stream in (sys.stdout, sys.stderr):  # with LC_ALL=C: an escape for what cannot be written, not an error
        if hasattr(stream, "reconfigure") and stream.errors == "strict":
            stream.reconfigure(errors="backslashreplace")
    if sys.argv[1:2] == ["help"] and len(sys.argv) > 2 and sys.argv[2] not in _names():
        _print_topic(" ".join(sys.argv[2:]))
        sys.exit(0)
    if sys.argv[1:2] == ["help"]:  # pgs help, pgs help <command>
        sys.argv[1:] = [*sys.argv[2:3], "--help"]
    if len(sys.argv) < 2 and terminal.is_terminal(terminal.make_console()):
        _print_start()
        sys.exit(0)
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        _print_help()
        sys.exit(0)

    cmd = sys.argv[1]
    if cmd in CONFIG_COMMANDS and _asks_help(sys.argv[2:]):
        _print_config_help(cmd)
        sys.exit(0)
    # Remove the command from argv for downstream parsers
    typed = sys.argv[2:]
    if cmd not in CONFIG_COMMANDS:  # the log of a trainer has its own format

        _foreign.adopt()
    sys.argv = [f"pgs {cmd}", *_name_first_argument(cmd, typed)]  # argparse shows argv[0] in a usage line
    with ending(f"pgs {cmd}", typed):
        _check_config(cmd, sys.argv[1:])
        _run(cmd)


# The option that a first argument without a name stands for: `pgs monitor train.log`
FIRST_ARGUMENT = {
    "bench": "--config",
    "distill-cache": "--config",
    "distill-score": "--config",
    "internals run": "--config",
    "loss": "--log_file",
    "monitor": "--log_file",
    "prepare": "--config",
    "rollouts": "--dir",
    "scenario check": "--config",
    "scenario plan": "--config",
    "screen": "--config",
    "surgery run": "--config",
}


def _name_first_argument(cmd: str, argv: list[str]) -> list[str]:
    head = []
    if argv and f"{cmd} {argv[0]}" in FIRST_ARGUMENT:  # a subcommand
        cmd, head, argv = f"{cmd} {argv[0]}", argv[:1], argv[1:]
    option = FIRST_ARGUMENT.get(cmd)
    if option is None or not argv or argv[0].startswith("-") or option in argv:
        return [*head, *argv]
    return [*head, option, *argv]


def _check_config(cmd: str, argv: list[str]):
    """Read the config before the trainer is imported: a mistake in it shows at once, not after seconds of imports."""
    from palingenesis.config import cli_arguments

    if cmd not in CONFIG_COMMANDS or cli_arguments(argv)[0] is None:
        return
    if cmd == "train":
        from palingenesis.config import Config as Schema
    elif cmd == "rl":
        from palingenesis.rl.config import RLConfig as Schema
    else:
        from palingenesis.opd.config import OPDConfig as Schema
    Schema.from_cli(argv)


def _run(cmd: str):

    # Set CUDA allocator defaults BEFORE `import torch` for SFT/DPO/bench/fit/autopilot commands
    # (never for rl/distill/eval, where vLLM's CuMemAllocator sleep mode manages its own pools).
    if (
        cmd in ("train", "bench", "fit", "autopilot")
        and "PYTORCH_CUDA_ALLOC_CONF" not in os.environ
        and "PYTORCH_ALLOC_CONF" not in os.environ
    ):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True,garbage_collection_threshold:0.8"

    match cmd:
        case "init":
            from palingenesis.examples import main as init_main

            sys.exit(init_main())

        case "train":
            from palingenesis.train import main as train_main

            train_main()

        case "distill":
            from palingenesis.opd.trainer import main as distill_main

            distill_main()

        case "rl":
            from palingenesis.rl.trainer import main as rl_main

            rl_main()

        case "harbor":
            from palingenesis.rl.envs.harbor import main as harbor_main

            sys.exit(harbor_main())

        case "env":
            from palingenesis.rl.catalog.cli import main as env_main

            sys.exit(env_main())

        case "scenario":
            from palingenesis.rl.scenarios.cli import main as scenario_main

            sys.exit(scenario_main())

        case "harness":
            from palingenesis.rl.envs.harness.capture import main as harness_main

            sys.exit(harness_main())

        case "quantize":
            from palingenesis.qat.compressed import main as quantize_main

            sys.exit(quantize_main())

        case "merge":
            from palingenesis.merge import main as merge_main

            sys.exit(merge_main())

        case "surgery":
            from palingenesis.surgery import main as surgery_main

            sys.exit(surgery_main())

        case "internals":
            from palingenesis.internals.cli import main as internals_main

            sys.exit(internals_main())

        case "distill-cache":
            from palingenesis.distill.build import main as distill_cache_main

            sys.exit(distill_cache_main())

        case "distill-score":
            from palingenesis.opd.score_pool import main as distill_score_main

            distill_score_main()

        case "distill-self":
            from palingenesis.opd.self_distill import main as distill_self_main

            sys.exit(distill_self_main())

        case "autopilot":
            from palingenesis.autopilot.run import main as autopilot_main

            autopilot_main()

        case "prepare":
            from palingenesis.prepare import main as prepare_main

            prepare_main()

        case "prepare-multi":
            _run_prepare_multi()

        case "s0-tune":
            _run_s0_tune()

        case "diagnose":
            _run_agent_tool("palingenesis.agent_tooling.diagnose")

        case "inspect":
            _run_agent_tool("palingenesis.agent_tooling.inspect_batch")

        case "validate":
            _run_agent_tool("palingenesis.agent_tooling.validate_masking")

        case "profile":
            # Translate --gpu to --gpu_memory_gb for the tool
            _run_agent_tool("palingenesis.agent_tooling.profile_memory")

        case "fit":
            from palingenesis.agent_tooling.fit_memory import main as fit_main

            sys.exit(fit_main())

        case "bench":
            from palingenesis.agent_tooling.bench import main as bench_main

            sys.exit(bench_main())

        case "monitor":
            _run_agent_tool("palingenesis.agent_tooling.monitor_run")

        case "loss":
            _run_agent_tool("palingenesis.agent_tooling.check_loss")

        case "rollouts":
            _run_agent_tool("palingenesis.agent_tooling.rollouts")

        case "audit":
            from palingenesis.agent_tooling.audit import main as audit_main

            sys.exit(audit_main())

        case "eval":
            from palingenesis.eval.cli import main as eval_main

            sys.exit(eval_main())

        case "compare":
            from palingenesis.agent_tooling.compare import main as compare_main

            sys.exit(compare_main())

        case "diff-run":
            from palingenesis.diff_run import main as diff_run_main

            sys.exit(diff_run_main())

        case "screen":
            from palingenesis.rl.screen import main as screen_main

            sys.exit(screen_main())

        case "pairs":
            from palingenesis.pairs import main as pairs_main

            sys.exit(pairs_main())

        case "dpo":
            from palingenesis.pairs import main as pairs_main

            sys.exit(pairs_main())

        case "gradients":
            _run_agent_tool("palingenesis.agent_tooling.check_gradients")

        case "completion":
            from palingenesis._completion import main as completion_main

            sys.exit(completion_main())

        case "version" | "--version":
            description = "The versions of the library and of what it runs on; for a bug report."
            argparse.ArgumentParser(prog="pgs version", description=description).parse_args()
            _print_version()

        case _:
            near = difflib.get_close_matches(cmd, _names(), n=1)
            hint = f" Did you mean pgs {near[0]}?" if near else ""
            print(f"pgs: error: unknown command {cmd!r}.{hint} See pgs --help.", file=sys.stderr)
            sys.exit(2)


def _names() -> list[str]:
    return [name for group in COMMANDS.values() for name in group]


def _print_topic(topic: str):
    """pgs help <option, section or word of a config option>"""
    from palingenesis import _options

    near = [] if topic.endswith(".") else difflib.get_close_matches(topic, _names(), n=1, cutoff=0.8)
    if not near and _options.print_topic(terminal.make_console(), topic):
        return
    options = [name for command in _options.CONFIGS for name in _options.options(command)]
    near = near or difflib.get_close_matches(topic, options, n=1)
    hint = f" Did you mean pgs help {near[0]}?" if near else ""
    print(f"pgs: error: no command and no config option matches {topic!r}.{hint}", file=sys.stderr)
    sys.exit(2)


def _print_start():
    """`pgs` alone, on a terminal: one screen. A log gets the whole help."""
    console = terminal.make_console()
    terminal.title(console, f"palingenesis {__version__}", "post-train LLMs from one config file")
    console.print()
    terminal.facts(console, [(group, ", ".join(commands)) for group, commands in COMMANDS.items() if group != "About"])
    for title, rows in (("A first run", FIRST_STEPS), ("More", MORE)):
        console.print()
        terminal.title(console, title)
        terminal.table(console, [("", "left"), ("", "left")], [(Text(command, "bold"), what) for command, what in rows])
    console.print()


def _print_help():
    console = terminal.make_console()
    if terminal.is_terminal(console):
        print(BANNER)
    else:
        terminal.title(console, "palingenesis", __version__)
    print(INTRO)
    print("Commands (pgs <command> --help: its options):")
    for group, commands in COMMANDS.items():
        console.print()
        terminal.title(console, group)
        rows = terminal.Rows(console, [("", 13, "left"), ("", None, "left")])
        for name, what in commands.items():
            rows.row(name, what)
    print()
    print(USAGE)


# The commands whose options are all in the config file, without an argparse parser of their own: what --help says of
# the config file, and the module torchrun starts
CONFIG_COMMANDS = {
    "train": (
        "the config; `--config` itself can be left out. Without a file, a built-in demo config is trained",
        "palingenesis.train",
    ),
    "distill": ("the config", ""),
    "rl": ("the config", "palingenesis.rl.trainer"),
}
CONFIG_DOCS = "https://mii-llm.github.io/palingenesis/reference/configuration/"


def _asks_help(argv: list[str]) -> bool:
    options = argv[: argv.index("--")] if "--" in argv else argv
    return "--help" in options or "-h" in options


def _print_config_help(cmd: str):
    """--help of a command that reads a config, without importing the trainer."""
    config, module = CONFIG_COMMANDS[cmd]
    console = terminal.make_console()
    print(f"usage: pgs {cmd} --config FILE.yaml [--section.option value ...]\n")
    terminal.paragraph(console, COMMANDS["Train"][cmd])
    print()
    terminal.facts(
        console,
        [
            ("--config FILE.yaml", config),
            ("--section.option value", "replaces an option of the config, for example --train.learning_rate 1e-5"),
            ("--plain", "no colour, no progress bars, one fixed width, as in a log file"),
            ("-h, --help", "print this and exit"),
        ],
    )
    terminal.heading(console, "An example config, and a run")
    example = {"train": "sft"}.get(cmd, cmd)
    terminal.command_line(console, f"pgs init {example} && pgs {cmd} --config {example}.yaml")
    if module:
        terminal.heading(console, "Several GPUs")
        terminal.command_line(console, f"torchrun --nproc_per_node=8 -m {module} --config {example}.yaml")
    terminal.heading(console, "Every option and its default")
    terminal.command_line(console, CONFIG_DOCS)


def _run_agent_tool(module_name: str):
    """Run a palingenesis.agent_tooling module's main() function."""
    importlib.import_module(module_name).main()


def _run_prepare_multi():
    """CLI for multi-source data preparation."""
    import argparse

    import yaml

    from palingenesis.prepare import STRATEGIES, prepare_multi_source

    parser = argparse.ArgumentParser(description="Prepare multiple data sources, each on its own")
    parser.add_argument("--model", required=True, help="Model name/path (its tokenizer; its weights only for scoring)")
    parser.add_argument("--sources", required=True, help="YAML file with source configurations")
    parser.add_argument("--output", default="./prepared", help="Output directory")
    parser.add_argument("--max_seq_length", type=int, default=8192)
    parser.add_argument("--budget", type=int, help="Budget per source")
    parser.add_argument(
        "--strategy",
        default="random",
        choices=list(STRATEGIES),
        help="Every strategy but random is experimental and turns scoring on",
    )
    parser.add_argument("--score", action="store_true", help="Score every row with the model (response perplexity)")
    parser.add_argument("--min_ppl", type=float, default=0.0, help="Drop rows below this response PPL (0 = off)")
    parser.add_argument("--max_ppl", type=float, default=0.0, help="Drop rows above this response PPL (0 = off)")
    parser.add_argument("--batch_size", type=int, default=4, help="Max samples per scoring forward")
    parser.add_argument("--max_batch_tokens", type=int, default=16384, help="Padded-token cap per scoring forward")
    parser.add_argument("--hes", action="store_true", help="Also compute HES scores (experimental; turns scoring on)")
    parser.add_argument("--hes_top_k", type=float, default=0.5, help="Top-k%% for HES")
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Processes that tokenize the rows (0 = the CPUs available, at most 8; 1 = in this process)",
    )
    parser.add_argument(
        "--decontaminate",
        nargs="*",
        default=[],
        help="Raw-text sources (mode: pretrain): evaluation files (JSONL, JSON, parquet, text); documents "
        "sharing a word n-gram with any string in them are dropped",
    )
    parser.add_argument("--decontaminate_ngram", type=int, default=13, help="Words per decontamination n-gram")
    parser.add_argument(
        "--decontaminate_fields",
        nargs="*",
        default=[],
        help="Columns of the evaluation files to read (default: every string column)",
    )
    parser.add_argument(
        "--near_dedupe",
        type=float,
        default=0.0,
        help="Raw-text sources: drop near-duplicate documents at or above this Jaccard similarity (0 = off)",
    )
    parser.add_argument(
        "--decontaminate_shared_share",
        type=float,
        default=-1.0,
        help="N-grams in more than this share of an evaluation file's rows are not matched (0 = match all; "
        "default: 0.2, or off with --decontaminate_fields)",
    )
    parser.add_argument("--min_chars", type=int, default=0, help="Raw-text sources: drop documents shorter than this")
    args = parser.parse_args()

    with Path(args.sources).open() as f:
        sources_config = yaml.safe_load(f)

    sources = sources_config if isinstance(sources_config, list) else sources_config.get("sources", [])

    prepare_multi_source(
        model_name=args.model,
        sources=sources,
        output_path=args.output,
        max_seq_length=args.max_seq_length,
        budget_per_source=args.budget,
        strategy=args.strategy,
        compute_hes=args.hes,
        hes_top_k_pct=args.hes_top_k,
        score=args.score,
        min_ppl=args.min_ppl,
        max_ppl=args.max_ppl,
        batch_size=args.batch_size,
        max_batch_tokens=args.max_batch_tokens,
        num_workers=args.num_workers,
        decontaminate=args.decontaminate,
        decontaminate_ngram=args.decontaminate_ngram,
        decontaminate_fields=args.decontaminate_fields,
        decontaminate_shared_share=args.decontaminate_shared_share,
        near_dedupe=args.near_dedupe,
        min_chars=args.min_chars,
    )


def _run_s0_tune():
    """CLI for S0 Tuning of hybrid recurrent-attention models."""
    import argparse

    parser = argparse.ArgumentParser(description="S0 Tuning: zero-overhead PEFT for hybrid models")
    parser.add_argument("--model", required=True, help="Hybrid model name/path (e.g., Qwen/Qwen3.5-4B)")
    parser.add_argument("--data", required=True, help="Training data (JSONL with messages)")
    parser.add_argument("--output", default="./s0_states.pt", help="Output path for learned states")
    parser.add_argument("--alpha", type=float, default=0.07, help="State scaling (0.07 for Qwen3.5, 0.65 for FalconH1)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--weight_decay", type=float, default=1e-4, help="L2 penalty on states")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=4, help="Not used: every step has one row")
    parser.add_argument("--max_seq_length", type=int, default=4096, help="Max sequence length")
    parser.add_argument("--messages_field", default="messages", help="Messages field in data")
    args = parser.parse_args()

    import logging

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _foreign.show_info()
    logger = logging.getLogger(__name__)
    console = terminal.make_console()
    terminal.title(console, "pgs s0-tune", args.model)
    options = f"alpha {args.alpha:g}, learning rate {args.lr:g}, weight decay {args.weight_decay:g}"
    facts = [
        ("Data", args.data),
        ("Training", f"{terminal.count(args.epochs, 'epoch')}, {options}"),
        ("Output", args.output),
    ]
    terminal.facts(console, [*terminal.log_facts(console), *facts])

    # Load data
    data_path = Path(args.data)
    if data_path.suffix == ".jsonl":
        with data_path.open() as f:
            samples = [json.loads(line) for line in f if line.strip()]
    else:
        with data_path.open() as f:
            samples = json.load(f)
    logger.info(f"Loaded {len(samples)} training samples")

    # Load model
    logger.info(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    # Create S0 trainer
    from palingenesis.s0_tuning import S0Trainer, chat_batches, train_epochs

    device = next(model.parameters()).device
    trainer = S0Trainer(model, alpha=args.alpha, weight_decay=args.weight_decay, lr=args.lr, device=device)

    try:
        batches = chat_batches(samples, tokenizer, args.messages_field, args.max_seq_length)
    except ValueError as e:
        sys.exit(f"pgs s0-tune: error: {e}")
    losses = train_epochs(trainer, batches, args.epochs)
    trainer.save(args.output)
    fell = not losses or losses[-1] < losses[0]
    course = f", loss {losses[0]:.4f} -> {losses[-1]:.4f}" if losses else ""
    end = f"{'OK' if fell else 'WARNING: the loss did not fall'}: S0 states saved to {args.output}{course}"
    terminal.result(console, [end])
    use = f"hooks = inject_s0_states(model, {args.output!r})"
    lines = ["from palingenesis.s0_tuning import inject_s0_states", f"{use}  # keep the reference: it holds the hooks"]
    terminal.next_steps(console, [("use them on the loaded model, in Python:", lines)])


def _torch_version() -> str:
    try:
        import torch

        return torch.__version__
    except ImportError:
        return "not installed"


def _gpu_info() -> str:
    try:
        from palingenesis.accelerator import describe

        return describe()
    except Exception:
        return "unknown"


def _package(name: str, module: str = "") -> str:
    """The installed version of a package; with `module`, also why that module cannot be imported."""
    try:
        version = metadata.version(name)
    except metadata.PackageNotFoundError:
        return "not installed"
    try:
        if module:
            importlib.import_module(module)
    except Exception as e:  # noqa: BLE001 - a broken package is what a bug report is about
        return f"{version}, import fails: {terminal.visible(str(e))}"
    return version


def _commit(package: Path) -> str:
    """The commit of the running code, when it is a checkout or was installed from a git URL."""
    commit = ""
    try:
        if (package.parents[1] / ".git").exists():  # src/palingenesis of a checkout
            git = ["git", "-C", str(package), "describe", "--always", "--dirty", "--abbrev=12", "--exclude=*"]
            commit = subprocess.run(git, capture_output=True, text=True, timeout=10).stdout.strip()
        else:
            url = metadata.distribution("palingenesis").read_text("direct_url.json")
            commit = json.loads(url or "{}").get("vcs_info", {}).get("commit_id", "")
    except (OSError, subprocess.SubprocessError, metadata.PackageNotFoundError):
        pass
    if commit.endswith("-dirty"):
        return f"{commit.removesuffix('-dirty')} with local changes"
    return commit or "unknown"


def _print_version():
    from palingenesis.compat import transformers_error

    package = Path(__file__).resolve().parent
    console = terminal.make_console()
    terminal.title(console, "palingenesis", __version__)
    terminal.facts(
        console,
        [
            ("Installed in", str(package)),
            ("Commit", _commit(package)),
            ("Python", f"{platform.python_version()}, {platform.platform()}"),
            ("PyTorch", _torch_version()),
            ("Transformers", _package("transformers", "transformers")),
            ("GPU", _gpu_info()),
            ("Liger Kernel", _package("liger-kernel", "liger_kernel")),
            ("flash-linear-attention", _package("flash-linear-attention")),
            ("causal-conv1d", _package("causal-conv1d")),
            ("bitsandbytes", _package("bitsandbytes")),
            ("vLLM", _package("vllm")),
        ],
    )
    if error := transformers_error("memory.seco"):
        terminal.issues(console, [f"WARNING: {error}"])


if __name__ == "__main__":
    main()
