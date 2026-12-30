"""The help pages of the commands: one parser class, so that every page has the same form.

A page says what the command does, how to type it on one line, every option with a placeholder that tells what to type
(FILE, DIR, N) and its default, and one or two examples to copy."""

import argparse
import re
import sys

# What a command does, beyond the line `pgs --help` has of it
DETAILS = {
    "pgs train": "Start training (use with torchrun for multi-GPU); off-policy distillation with distill.enabled.",
    "pgs distill": "On-policy distillation: the student samples, its teachers score, KL update.",
    "pgs rl": "Reinforcement learning: rollouts scored by rewards (math, code, tools, your own).",
    "pgs distill-cache": "Precompute a teacher's top-k targets for off-policy distillation (HF or vLLM).",
    "pgs env": "Environment catalogue: list, info, test (oracle / degenerate audit), run (pass@k), rows, new.",
    "pgs harbor": "Harbor tasks (Docker envs with tests): check oracle/nop, inspect, fetch from the Hub, RL rows.",
    "pgs harness": "Harness profiles for Harbor tasks: list, record a real harness's requests (capture).",
    "pgs scenario": "Multi-role RL scenarios: generate rows, audit verifiers, export episodes, plan a cluster layout.",
    "pgs rollouts": "Read RL / distillation rollout dumps: finish reasons, rewards, tool errors, loops, slowest, worst.",
    "pgs audit": "Audit RL / distillation trajectories: behaviour signals over steps, what to read (flips, suspicious successes, loops, failures), hypotheses; Markdown packet for people and agents, wandb export.",
    "pgs loops": "Find tool-call and thinking loops in rollouts, eval folders, or Harbor jobs; build DeLoop DPO action pairs; check before/after evaluations.",
    "pgs internals": "Read the model's internals: capture, probes, lenses, compare checkpoints, steering, patching.",
}

EXAMPLES = {
    "pgs autopilot": ("pgs autopilot --model Qwen/Qwen3.5-4B --dataset my_data.jsonl",),
    "pgs s0-tune": ("pgs s0-tune --model Qwen/Qwen3.5-4B --data chats.jsonl --output s0_states.pt",),
    "pgs prepare": (
        "pgs prepare --model Qwen/Qwen3.5-4B --data traces.jsonl --budget 10000",
        "pgs prepare --config train.yaml  # model, data and preprocess of the training config",
        "pgs train train.yaml --preprocess.enabled true  # then trains on what was prepared",
    ),
    "pgs prepare-multi": ("pgs prepare-multi --model Qwen/Qwen3.5-4B --sources sources.yaml --output prepared/",),
    "pgs pairs": ("pgs pairs mine rollouts/ -o pairs.jsonl", "pgs pairs check pairs.jsonl"),
    "pgs pairs build": ("pgs pairs build twins.jsonl -o pairs.jsonl --prediction_field pred",),
    "pgs pairs mine": ("pgs pairs mine runs/rl/rollouts -o pairs.jsonl --eval-frac 0.05 --eval-out held_out.jsonl",),
    "pgs pairs check": ("pgs pairs check pairs.jsonl --require_balanced",),
    "pgs screen": ("pgs screen --config rl.yaml --k 8 --output screened.jsonl",),
    "pgs distill-cache": ("pgs distill-cache --config sft.yaml --teacher big --out cache/big",),
    "pgs distill-score": ("pgs distill-score --config distill.yaml --out scored.jsonl",),
    "pgs distill-self": ("pgs distill-self eval/think/ -o self.jsonl --min-reward 1",),
    "pgs diagnose": ("pgs diagnose sft.yaml --mode pre", "pgs diagnose sft.yaml --mode post --log_file train.log"),
    "pgs inspect": ("pgs inspect sft.yaml --num_samples 3",),
    "pgs validate": ("pgs validate sft.yaml --num_samples 500",),
    "pgs gradients": ("pgs gradients sft.yaml",),
    "pgs profile": ("pgs profile sft.yaml --gpu 80",),
    "pgs fit": ("pgs fit sft.yaml", "pgs fit sft.yaml --gpu 24 --data.max_seq_length 8192"),
    "pgs env": ("pgs env list --family tool-calling", "pgs env test wordle"),
    "pgs env test": ("pgs env test wordle --n 64", "pgs env test my_env.py:SPEC --dataset rows.jsonl"),
    "pgs env run": ("pgs env run wordle --model Qwen/Qwen3-4B --k 4 --output wordle.jsonl",),
    "pgs env rows": ("pgs env rows wordle --n 2000 --output rows.jsonl",),
    "pgs harbor": ("pgs harbor inspect tasks/my-task", "pgs harbor check tasks/"),
    "pgs harness": ("pgs harness profiles",),
    "pgs scenario": ("pgs scenario patterns", "pgs scenario check --config rl.yaml"),
    "pgs monitor": ("pgs monitor train.log --config sft.yaml", "watch -n 30 pgs monitor train.log --brief"),
    "pgs loss": ("pgs loss train.log",),
    "pgs rollouts": ("pgs rollouts --dir runs/rl", "pgs rollouts --dir runs/rl --json | jq .summary"),
    "pgs audit": ("pgs audit runs/rl --out runs/rl/audit",),
    "pgs loops": (
        "pgs loops find runs/rl/rollouts",
        "pgs loops pairs runs/rl/rollouts -o loops/actions.jsonl",
        "pgs loops check eval/base eval/fixed",
    ),
    "pgs loops find": ("pgs loops find runs/rl/rollouts --fail_over 0.05",),
    "pgs loops pairs": (
        "pgs loops pairs runs/rl/rollouts -o loops/actions.jsonl --eval_frac 0.05 --eval_out loops/eval.jsonl",
    ),
    "pgs loops check": ("pgs loops check eval/base eval/fixed --margin 0.01",),
    "pgs eval": (
        "pgs eval --model runs/sft/final --tasks gsm8k,ifeval --k 4 --modes plain,think --out eval/sft",
        "pgs eval --list",
    ),
    "pgs compare": ("pgs compare eval/base/gsm8k.think.jsonl eval/sft/gsm8k.think.jsonl --require not_worse",),
    "pgs diff-run": ("pgs diff-run rollouts/step_000100.jsonl rollouts/step_000500.jsonl",),
    "pgs merge": ("pgs merge interpolate --help  # the options of one method",),
    "pgs quantize": ("pgs quantize --model runs/sft/final --format nvfp4 --out runs/sft/final-nvfp4",),
    "pgs surgery": ("pgs surgery run --config surgery.yaml",),
    "pgs internals": ("pgs internals run --config internals.yaml",),
}

# Options that mean the same in every command, for the parsers that do not say it themselves
COMMON = {
    "json": "print the report as JSON on stdout, the progress on stderr",
    "seed": "random seed: the same one gives the same result",
    "resamples": "bootstrap resamples behind the intervals",
    "confidence": "of the intervals",
    "threshold": "a sample succeeds at or above this score",
    "id_field": "the field that identifies a row",
    "cluster_field": "rows with the same value in this field are not independent: resampled together",
    "top_p": "sampling: the smallest set of tokens with this probability",
    "top_k": "sampling: only the most likely tokens (0 = all)",
    "presence_penalty": "sampling: lowers the tokens that are already in the text",
    "concurrency": "episodes at the same time",
    "device": "where the model runs, such as cuda, cuda:1 or cpu",
    "dtype": "of the model's weights in memory",
    "batch_size": "rows in one forward pass",
    "limit": "only the first rows (0 = all)",
    "max_tokens": "longer prompts are left out",
    "model": "a Hugging Face id or a local path",
    "out": "where the result is written",
    "output": "where the result is written",
    "overwrite": "replace what is in the output",
}
FILES = ("file", "path", "config", "data", "script", "calibration", "sources")
FOLDERS = ("dir", "folder")
SHORT_USAGE = 5  # more options than this: `[options]` on the usage line, not all of them


def placeholder(action: argparse.Action) -> str:
    """What to type for an option that does not say it: N for a whole number, X for a number, FILE, DIR or its name."""
    if action.type in (int, float):
        return "N" if action.type is int else "X"
    last = action.dest.rpartition("_")[2].lower()
    return "FILE" if last in FILES else "DIR" if last in FOLDERS else "REPO" if last == "hub" else last.upper()


class Formatter(argparse.HelpFormatter):
    def __init__(self, prog: str, indent_increment: int = 2, max_help_position: int = 28, width: int | None = None):
        super().__init__(prog, indent_increment, max_help_position, width)

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        """Text with lines of its own keeps them."""
        if "\n" in text.strip():
            return "".join(indent + line for line in text.splitlines(keepends=True))
        return super()._fill_text(text, width, indent)

    def _get_default_metavar_for_optional(self, action: argparse.Action) -> str:
        return placeholder(action)

    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        shown = action.default
        if (
            not action.option_strings
            or action.nargs == 0
            or "default" in text
            or shown in (None, "", argparse.SUPPRESS)
        ):
            return text
        if isinstance(shown, (list, tuple)):
            if not shown:
                return text
            shown = " ".join(map(str, shown))
        shown = f"{shown:g}" if isinstance(shown, float) else str(shown).replace("%", "%%")
        if text.endswith(")"):
            return f"{text[:-1]}; default: {shown})"
        return f"{text} (default: {shown})".strip()


class _Commands(argparse._SubParsersAction):
    """The sub-commands: what the list says of one is also the first line of its page."""

    def add_parser(self, name: str, **kwargs):
        if text := kwargs.get("help"):
            kwargs.setdefault("description", text[0].upper() + text[1:])
        return super().add_parser(name, **kwargs)


class Parser(argparse.ArgumentParser):
    """An ArgumentParser whose help page has the form above. Sub-commands get the same class."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("formatter_class", Formatter)
        super().__init__(*args, **kwargs)
        self.register("action", "parsers", _Commands)
        self.details = DETAILS.get(self.prog, "")  # a paragraph after the description
        if not self.epilog or "\n" not in self.epilog:
            examples = "\n".join(f"  {line}" for line in EXAMPLES.get(self.prog, ()))
            if examples:
                self.epilog = "\n\n".join(filter(None, [self.epilog, f"examples:\n{examples}"]))

    def add_argument(self, *names, **kwargs):
        action = super().add_argument(*names, **kwargs)
        if action.help is None and action.option_strings:
            action.help = COMMON.get(action.dest)
        return action

    def add_subparsers(self, **kwargs):
        if "title" not in kwargs:
            kwargs["title"] = "commands"
        kwargs.setdefault("metavar", "COMMAND")
        return super().add_subparsers(**kwargs)

    def parse_known_args(self, args=None, namespace=None):
        raw = list(sys.argv[1:] if args is None else args)
        end = raw.index("--") if "--" in raw else len(raw)
        if "--plain" in raw[:end]:  # direct `python -m` invocations: cli.py already took it
            from palingenesis import terminal

            raw = terminal.take_plain_flag(raw)
        return super().parse_known_args(raw, namespace)

    def _line(self) -> str | None:
        """The usage line of a command with many options: the required ones and what has no option."""
        options = [a for a in self._actions if a.option_strings and a.help is not argparse.SUPPRESS]
        if self.usage is not None or len(options) <= SHORT_USAGE:
            return self.usage
        parts = ["%(prog)s"]
        for action in options:
            if action.required:
                name = max(action.option_strings, key=len)
                value = action.metavar or (
                    f"{{{','.join(map(str, action.choices))}}}" if action.choices else placeholder(action)
                )
                parts.append(name if action.nargs == 0 else f"{name} {value}")
        for action in self._actions:
            if action.option_strings or action.help == argparse.SUPPRESS:
                continue
            name = action.metavar or action.dest
            forms = {
                "?": f"[{name}]",
                "*": f"[{name} ...]",
                "+": f"{name} [{name} ...]",
                argparse.PARSER: f"{name} ...",
            }
            parts.append(forms.get(action.nargs, str(name)))
        return " ".join([*parts, "[options]"]).replace("%", "%%").replace("%%(prog)s", "%(prog)s")

    def _with_line(self, make):
        before, self.usage = self.usage, self._line()
        try:
            return make()
        finally:
            self.usage = before

    def format_usage(self) -> str:
        return self._with_line(super().format_usage)

    def format_help(self) -> str:
        description = self.description
        if self.details:
            width = Formatter(self.prog)._width
            texts = (Formatter(self.prog)._fill_text(t, width, "") for t in (description or "", self.details))
            self.description = "\n\n".join(filter(None, texts))
        try:
            return self._with_line(super().format_help)
        finally:
            self.description = description

    def print_help(self, file=None) -> None:
        from palingenesis import terminal

        file = file or sys.stdout
        console = terminal.make_console(file)
        text = self.format_help()
        if terminal.is_coloured(console):
            text = _styled(text)
        self._print_message(text, file)


def _styled(page: str) -> str:
    """The page on a terminal: headings bold, options and commands to copy in the colour they have in the reports."""
    page = re.sub(r"^(usage|[a-z][\w ]*):", "\x1b[1m\\1:\x1b[0m", page, flags=re.M)
    page = re.sub(r"^(  )(-{1,2}\w[^\n]*?)(?=  |\n|$)", "\\1\x1b[36m\\2\x1b[0m", page, flags=re.M)
    return re.sub(r"^(  )(pgs|torchrun|watch)( [^\n]*)$", "\\1\x1b[36m\\2\\3\x1b[0m", page, flags=re.M)
