"""The config options, for `pgs help train.learning_rate` and the shell completion: name, type and default from the
config classes, the description from the documentation's configuration page (shipped in the package), or from the comment
next to the option where the page has none. All of it is read as text: importing the classes would load torch."""

import ast
import functools
import io
import re
import tokenize
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
PAGES = (
    PACKAGE / "_configuration.md",
    PACKAGE.parents[1] / "mkdocs_docs/reference/configuration.md",
)  # wheel, checkout
# The config of each command: its module and class
CONFIGS = {"train": ("config", "Config"), "rl": ("rl/config", "RLConfig"), "distill": ("opd/config", "OPDConfig")}


@dataclass(frozen=True)
class Option:
    name: str  # train.learning_rate, sources.<name>.path
    type: str
    default: str  # as written in the source
    doc: str  # paragraphs and list items, one per line; "" when nothing describes it
    summary: str = field(default="", compare=False)  # its first sentence

    @property
    def section(self) -> str:
        return self.name.partition(".")[0]


@functools.cache
def options(command: str) -> dict[str, Option]:
    """Every option of the config that `pgs <command>` reads."""
    module, name = CONFIGS[command]
    found: dict[str, Option] = {}
    pages = _page()
    for section, kind, _, comment in _fields(module, name):
        entries = re.search(r"-> (\w+Config)", comment)  # one config per name: rewards.<name>.fn
        kind = entries[1] if entries else kind
        origin = _origin(module, kind.strip("\"'"))
        if origin is None:
            continue
        prefix = f"{section}.<name>." if entries else f"{section}."
        for key, of, default, doc in _fields(*origin):
            full = prefix + key
            # moe, eval_tasks: the same options in every config, described once
            doc = pages[command].get(full) or pages["train"].get(full) or doc
            found[full] = Option(full, of, default, doc, _first_sentence(doc))
    return found


@functools.cache
def _page() -> dict[str, dict[str, str]]:
    """The descriptions of the configuration page, by command and option. Its tables have one row for an option, or for
    a few (`eps_low`, `eps_high`), under the heading of their config and section."""
    found: dict[str, dict[str, str]] = {command: {} for command in CONFIGS}
    path = next((path for path in PAGES if path.is_file()), None)
    command, section = "train", ""
    for line in path.read_text(encoding="utf-8").splitlines() if path else ():
        if heading := re.match(r"(##+) (.*)", line):
            text = heading[2].replace("&lt;", "<").replace("&gt;", ">")
            if heading[1] == "##":
                named = re.search(r"\(`pgs (\w+)`\)", text)
                command = named[1] if named else "train"
            section = re.split(r"[: ]", text)[0]
            section = "rewards.<name>" if section == "rewards" else section
        elif command in found and (row := re.match(r"\| (`.*?) \|.*(?<!\\)\| (.*) \|$", line)):
            names = re.findall(r"`([\w.<>]+)`", row[1])
            first = names[0].rpartition(".")[0] if names else ""  # `roles.<name>.max_turns` / `max_new_tokens`
            for name in names:
                full = name if "." in name else f"{first or section}.{name}"
                found[command].setdefault(full, _plain_text(row[2]))
    return found


def _plain_text(markdown: str) -> str:
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown).replace("\\|", "|").replace("<br>", "\n").strip()


@functools.cache
def _source(module: str) -> tuple[ast.Module, dict[int, tuple[str, bool]]]:
    """The syntax tree, and the comments by line: (text, whether it has the line to itself)."""
    text = (PACKAGE / f"{module}.py").read_text(encoding="utf-8")
    comments = {}
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            alone = not token.line[: token.start[1]].strip()
            comments[token.start[0]] = (token.string[1:].removeprefix(" "), alone)
    return ast.parse(text), comments


def _origin(module: str, name: str) -> tuple[str, str] | None:
    """Where the class of a section is defined: here, or in the module it is imported from."""
    for node in _source(module)[0].body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            return module, name
        if isinstance(node, ast.ImportFrom) and node.module and any(alias.name == name for alias in node.names):
            package, _, rest = node.module.partition(".")
            return _origin(rest.replace(".", "/"), name) if package == "palingenesis" and rest else None
    return None


def _fields(module: str, name: str) -> list[tuple[str, str, str, str]]:
    """(name, type, default, comment) of every field of a config class, in the order of the source."""
    tree, comments = _source(module)
    node = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == name)
    found = []
    for item in node.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            above, line = [], item.lineno - 1
            while line in comments and comments[line][1]:
                above.insert(0, comments[line][0])
                line -= 1
            beside = [comments[n][0] for n in range(item.lineno, item.end_lineno + 1) if n in comments]
            doc = _paragraphs([*above, *beside])
            found.append((item.target.id, ast.unparse(item.annotation), _default(item.value), doc))
    return found


def _default(value: ast.expr | None) -> str:
    if value is None:
        return "required"
    if isinstance(value, ast.Call):  # field(default_factory=list)
        for keyword in value.keywords:
            if keyword.arg == "default":
                return _default(keyword.value)
            if keyword.arg == "default_factory":
                made = ast.unparse(keyword.value.body if isinstance(keyword.value, ast.Lambda) else keyword.value)
                return {"list": "[]", "dict": "{}"}.get(made, made)
    if isinstance(value, ast.BinOp):  # 1 << 20
        return str(eval(ast.unparse(value), {"__builtins__": {}}))  # of our own source file
    if isinstance(value, ast.Constant):  # as in the YAML file
        return {"None": "null", "True": "true", "False": "false", "": '""'}.get(str(value.value), str(value.value))
    return ast.unparse(value)


def _paragraphs(lines: list[str]) -> str:
    """Comment lines with their wrapping undone: a line starts anew after an empty one, where it is indented or a list
    item, and where the line before was cut short by choice, not by the margin."""
    out: list[str] = []
    room = max((len(line) for line in lines), default=0)
    before = 0
    for line in lines:
        text = line.strip()
        if not text or not any(c.isalnum() for c in text) or text.startswith("──"):  # a gap, a ruler, a heading
            before = -1
            continue
        starts = not out or before == -1 or text[0] in '-*•"' or before + len(text.split()[0]) + 1 < room - 25
        if starts and not (out and line.startswith("  ") and before != -1):
            out.append(text)
        else:
            out[-1] += " " + text
        before = len(line)
    return "\n".join(out)


def _first_sentence(doc: str) -> str:
    first = doc.split("\n")[0]
    for end in (r"(?<!e\.g)(?<!i\.e)\. ", ": ", "; "):  # not at "e.g. "
        for found in re.finditer(end, first):
            head = first[: found.start()]
            if len(head) > 15 and head.count("(") == head.count(")") and not head.count("`") % 2:
                first = head
                break
    return first.rstrip(".:;")


# ── pgs help <option, section or word> ────────────────────────────────────────


def print_topic(console, topic: str) -> bool:
    """What `topic` is: an option, a section, or a word to look for. False when nothing matches."""
    topic = topic.removeprefix("--").partition("=")[0].rstrip(".")
    commands = {command: _named(topic, options(command)) for command in CONFIGS}
    if exact := {command: option for command, option in commands.items() if option}:
        _print_option(console, exact)
        return True
    for command in CONFIGS:
        listed = [o for o in options(command).values() if o.section == topic]
        if listed:
            _print_list(console, f"{topic}:", command, listed)
    if any(o.section == topic for command in CONFIGS for o in options(command).values()):
        return True
    return _print_search(console, topic)


def _named(topic: str, known: dict[str, Option]) -> Option | None:
    if topic in known:
        return known[topic]
    parts = topic.split(".")
    if len(parts) == 3 and (option := known.get(f"{parts[0]}.<name>.{parts[2]}")):  # rewards.correct.weight
        return option
    if len(parts) > 2 and (option := known.get(".".join(parts[:2]))) and option.type == "dict":
        return option  # distill.teachers.big.model: a key inside a mapping
    return None


def _print_option(console, found: dict[str, Option]) -> None:
    """One option: its default in every command that reads it, what it does, how to set it."""
    from palingenesis import terminal

    first = next(iter(found.values()))
    name = first.name
    terminal.title(console, name)
    rows = [(f"pgs {command}", option.type, option.default) for command, option in found.items()]
    terminal.table(console, [("read by", "left"), ("type", "left"), ("default", "left")], rows)
    docs: dict[str, list[str]] = {}
    for command, option in found.items():
        docs.setdefault(option.doc or "No description yet.", []).append(f"pgs {command}")
    for doc, commands in docs.items():
        console.print()
        if len(docs) > 1:
            terminal.paragraph(console, ", ".join(commands), style=terminal.NAME)
        for paragraph in doc.split("\n"):
            terminal.paragraph(console, paragraph)
    section, _, key = name.rpartition(".")
    value = _example(first)
    in_file = f"{section.replace('.', ': {')}: {{{key}: {value}}}" + "}" * section.count(".")
    terminal.heading(console, "To set it")
    terminal.facts(console, [("Command line", f"--{name} {value}"), ("Config file", in_file)])


def _example(option: Option) -> str:
    """A value that is not the default: the other boolean, a number twice as large; VALUE where there is no telling."""
    if option.default in ("true", "false"):
        return {"true": "false", "false": "true"}[option.default]
    try:
        number = float(option.default)
    except ValueError:
        return "VALUE"
    whole = "." not in option.default and "e" not in option.default
    return str(int(number) * 2 or 1) if whole else f"{number * 2 or 0.1:g}"


def _print_list(console, title: str, command: str, listed: list[Option]) -> None:
    from palingenesis import terminal

    terminal.title(console, f"{title}", f"{len(listed)} options of pgs {command}")
    rows = [(o.name, terminal.shorten(o.default, 30), o.summary) for o in listed]
    terminal.table(console, [("option", "left"), ("default", "left"), ("", "left")], rows)
    console.print()


def _print_search(console, words: str) -> bool:
    """The options with `words` in their name, then the names of those whose description has them; without the first, the
    second in full."""
    from palingenesis import terminal

    everything: dict[str, tuple[Option, list[str]]] = {}
    for command in CONFIGS:
        for option in options(command).values():
            everything.setdefault(option.name, (option, []))[1].append(command)
    wanted = [re.compile(r"\b" + re.escape(word)) for word in words.lower().split()]
    name = "_".join(words.lower().replace("-", "_").split())
    named = [entry for key, entry in everything.items() if name in key.lower()]
    described = [e for e in everything.values() if e not in named and all(w.search(e[0].doc.lower()) for w in wanted)]
    hits = named or described
    if not hits:
        return False
    count = f"{len(hits)} option{'s' if len(hits) > 1 else ''}"
    where = "by name" if named else "whose description has " + ("it" if len(wanted) == 1 else "these words")
    terminal.title(console, words, f"{count} {where}")
    rows = [(o.name, ", ".join(commands), terminal.shorten(o.default, 24), o.summary) for o, commands in hits]
    terminal.table(console, [("option", "left"), ("pgs", "left"), ("default", "left"), ("", "left")], rows)
    if named and described:
        console.print()
        terminal.paragraph(console, "Also mentioned by " + ", ".join(option.name for option, _ in described))
    console.print()
    terminal.command_line(console, f"pgs help {hits[0][0].name}", indent=2)
    return True
