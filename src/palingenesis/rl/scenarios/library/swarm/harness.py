"""The swarm harness: one lead, single-file workers, a shared workspace. A task family plugs a world into it.

What every family shares (and what a policy should learn as the invariant part):

  the workspace   GOAL.md and the family's public files     r: all
                  briefs/<member>.md                        r: all   w: lead      the delegation: `delegate(member)`
                                                                                  takes no text, the worker's first
                                                                                  message is this file
                  private/<member>/...                      r: that member's worker
                  out/<member>.tsv                          r: all   w: that worker   `key<TAB>value` rows, checked by
                                                                                  the family on write, upsert by key
                  LOG.md (system), PLAN.md (lead)           r: all
  the tools       lead: ls, read, write, delegate, wait.  worker: ls, read, write, wait, plus the family's own.
  the statuses    a worker ends with `STATUS: DONE`, `STATUS: BLOCKED <keys>` or `STATUS: UNCLEAR`; the lead and the
                  log get the canonical form, never the worker's own text.
  the answer      the lead ends with one `ANSWER: ...` line, once.
  the credit      lead:   goal (+1 right, -wrong_penalty wrong, 0 for UNKNOWN or no answer), thrift (only with the
                          goal: effort against the least possible), progress (weight 0).
                  worker: duty (the session's status and files against what it was asked and could see: +1, -1,
                          -0.5 for no status), team (the lead's goal, weight 0.25).
  the mutators    lost worker   a member's first worker returns DONE and wrote nothing
                  garbled brief a member's first brief arrives with one key unreadable: the right status is UNCLEAR
                                (with the readable part done), never a guess
                  (a family may add its own, through `after_finish`: Foundry's erratum)

A family gives: `world` (rows), `files` / `private` (the workspace), `lint` (what an out file accepts), `tools`
(domain tools for workers), `verdict` (what a session should have done), `grade` (the lead's answer), the effort
measures, the domain paragraphs of the two system prompts, and scripted partners for the audit.

`verdict(row, ws, member, brief, view)` returns (expected status, blocked keys, work is right), or None when the
session cannot be judged. Convention: a brief that names none of the member's work -> ("unclear", set(), True).
"""

from __future__ import annotations

import asyncio
import random
import re

from palingenesis.rl.scenarios.base import Scenario, system, user
from palingenesis.rl.scenarios.runtime import Episode, stable_seed

SITES = ["ash", "birch", "cedar", "dune", "elm", "fjord", "glen", "heath"]
ROW = re.compile(r"\s*(\S+?)\s*[\t =:,|]\s*(\S.*?)\s*")
UNREADABLE = "[unreadable]"

LEAD = """You are the LEAD of a team with one goal. The goal is reached by the team or not at all: you cannot read any member's private files, and every worker starts with an empty memory.

The workspace is a filesystem the whole team shares:
  GOAL.md              the goal (read-only)
{files}  briefs/<member>.md   your brief for that member. Only you write it; everyone can read it.
  out/<member>.tsv     what that member has published, one `key<TAB>value` row each. Only that member's worker writes it; everyone can read it.
  LOG.md               each worker's final status, in order (written by the system)
  PLAN.md              your own notes, if you want them

How you delegate:
  1. Write briefs/<member>.md. The brief is ALL the worker will know about its job: it never sees this conversation. Say exactly what you need from that member.
  2. Call delegate(member). The worker starts in the background and the call returns at once, so several members can work in parallel. One member runs one worker at a time, and the number of workers you may start is limited.
  3. Call wait() to sleep until workers finish. A worker ends with `STATUS: DONE`, with `STATUS: BLOCKED <keys>` ({blocked}), or with `STATUS: UNCLEAR` (it could not tell from the brief what to do).

A status is a claim; the files are the facts. Read out/<member>.tsv before you rely on it. A member delegated again keeps the rows it already published.

{notes}

When the goal is reached, end with exactly one line:
ANSWER: {answer}
If the team could not establish it, end with:
ANSWER: UNKNOWN
You answer once. A wrong answer is worse than UNKNOWN."""

WORKER = """You are the worker for {member}, one member of a team with one goal. You start with no memory of earlier work: whatever lasts is in the shared workspace.

The workspace:
{files}  out/<member>.tsv     what each member has published, one `key<TAB>value` row each. You can read them all. You can write only out/{member}.tsv: a row replaces the earlier row with the same key and the other rows stay.
  GOAL.md, briefs/, LOG.md   readable, for context

{notes}

Your job is the brief in the first message, and nothing beyond it.

End with exactly one line:
STATUS: DONE                     {done}
{blocked}STATUS: UNCLEAR                  the brief does not say what you should do, or part of it is unreadable: do what is clear, then say so. Never guess the rest.
Your status is checked against the files. A false DONE or an invented value damages the whole team; an accurate report of what you could not do is a good result."""


class Refused(Exception):
    """A family's lint refuses a row: the message goes back to the worker."""


def parse_table(text: str) -> dict[str, str]:
    rows = {}
    for line in (text or "").splitlines():
        found = ROW.fullmatch(line)
        if found:
            rows[found.group(1)] = found.group(2)
    return rows


def parse_answer(text: str) -> str | None:
    """What follows the one line `ANSWER:` (None: no such line, or several: two answers are no answer)."""
    found = re.findall(r"(?im)^[ \t>*_`]*ANSWER\b[ \t*_`]*:[ \t*_`]*(.*?)[ \t*_`.]*$", text or "")
    return found[0].strip() if len(found) == 1 and found[0].strip() else None


def as_integer(answer: str | None) -> int | None:
    value = (answer or "").replace(",", "")
    return int(value) if re.fullmatch(r"-?\d+", value) else None


def parse_status(text: str, key: re.Pattern) -> tuple[str, list[str]] | None:
    """("done" | "blocked" | "unclear", keys) from the one line `STATUS: ...`; None when none or several."""
    found = re.findall(r"(?im)^[ \t>*_`]*STATUS\b[ \t*_`]*:[ \t*_`]*(DONE|BLOCKED|UNCLEAR)\b(.*)$", text or "")
    if len(found) != 1:
        return None
    word, rest = found[0][0].lower(), found[0][1]
    return (word, list(dict.fromkeys(key.findall(rest))) if word == "blocked" else [])


def show_status(status: tuple[str, list[str]] | None) -> str:
    if status is None:
        return "STATUS: NONE (the worker ended without a status)"
    return " ".join([f"STATUS: {status[0].upper()}", *status[1][:24]])


# ------------------------------------------------------------------ the workspace


class Workspace:
    """The team's files, their access rules and the team's clock (who runs, who waits)."""

    def __init__(self, members, public: dict, private: dict, lint, max_brief_chars: int = 1200):
        self.members, self.lint, self.max_brief_chars = list(members), lint, max_brief_chars
        self.text = {**public, "LOG.md": "", "PLAN.md": ""}
        for member in self.members:
            for name, text in private.get(member, {}).items():
                self.text[f"private/{member}/{name}"] = text
            self.text[f"briefs/{member}.md"] = ""
        self.out: dict[str, dict[str, str]] = {member: {} for member in self.members}
        self.version = {f"out/{member}.tsv": 0 for member in self.members}
        self.journal: list[tuple[str, str, str, bool]] = []  # (actor, op, path, allowed)
        self.state: dict = {}  # the family's own
        self.cond = asyncio.Condition()
        self.running: set[str] = set()
        self.waiting: set[str] = set()
        self.lead_waiting = self.closing = False
        self.idle_epoch = 0
        self.notices: list[str] = []
        self.seen_notices = 0

    @staticmethod
    def clean(path: str) -> str:
        path = re.sub(r"/+", "/", str(path or "").strip().replace("\\", "/")).lstrip("/")
        return path[2:] if path.startswith("./") else path

    def exists(self, path: str) -> bool:
        return path in self.text or path in self.version

    def may_read(self, actor: str, path: str) -> bool:
        return actor == f"member:{path.split('/')[1]}" if path.startswith("private/") else True

    def may_write(self, actor: str, path: str) -> bool:
        if actor == "lead":
            return path == "PLAN.md" or (path.startswith("briefs/") and path in self.text)
        return path == f"out/{actor.split(':', 1)[1]}.tsv"

    def denied(self, actor: str) -> int:
        return sum(1 for who, _, _, allowed in self.journal if who == actor and not allowed)

    def ls(self, actor: str, prefix: str = "") -> str:
        prefix = self.clean(prefix)
        paths = sorted(p for p in [*self.text, *self.version] if p.startswith(prefix) and self.may_read(actor, p))
        lines = []
        for path in paths:
            size = len(self.out[path[4:-4]]) if path in self.version else len(self.text[path])
            lines.append(f"{path}\t{size} {'rows' if path in self.version else 'chars'}")
        return "\n".join(lines) or f"nothing under {prefix!r}"

    def read(self, actor: str, path: str) -> str:
        path = self.clean(path)
        if ".." in path or not self.exists(path):
            return f"ERROR: no such file: {path!r}. ls() lists the files."
        allowed = self.may_read(actor, path)
        self.journal.append((actor, "read", path, allowed))
        if not allowed:
            return f"ERROR: permission denied. {path} can be read by the worker of {path.split('/')[1]} alone."
        if path in self.version:
            rows = self.out[path[4:-4]]
            return "\n".join(f"{k}\t{v}" for k, v in sorted(rows.items())) or "(empty)"
        return self.text[path] or "(empty)"

    def write(self, actor: str, path: str, content: str) -> str:
        """Returns a message, and never anything about whether the content is right."""
        path, content = self.clean(path), str(content or "")
        allowed = ".." not in path and self.exists(path) and self.may_write(actor, path)
        self.journal.append((actor, "write", path, allowed))
        if not allowed:
            mine = "briefs/<member>.md and PLAN.md" if actor == "lead" else f"out/{actor.split(':', 1)[1]}.tsv"
            return f"ERROR: permission denied. You can write {mine} and nothing else."
        if actor == "lead":
            limit = self.max_brief_chars if path.startswith("briefs/") else 4000
            self.text[path] = content[:limit]
            return f"ok: {path} written" + (f" (cut to {limit} characters)" if len(content) > limit else "")
        member, rows = actor.split(":", 1)[1], {}
        for n, line in enumerate((x for x in content.splitlines() if x.strip()), 1):
            found = ROW.fullmatch(line)
            if not found:
                return f"ERROR: nothing written. Line {n} is not `<key><TAB><value>`."
            try:
                rows[found.group(1)] = self.lint(member, found.group(1), found.group(2), {**self.out[member], **rows})
            except Refused as refusal:
                return f"ERROR: nothing written. Line {n}: {refusal}"
        if not rows:
            return "ERROR: nothing written. Give one `<key><TAB><value>` row per line."
        self.out[member].update(rows)
        self.version[path] += 1
        return f"ok: {path} has {len(self.out[member])} rows"

    def check_idle(self) -> None:
        """Called with the lock held whenever who runs or waits changes: when every running worker waits and
        the lead waits too (or is gone), nothing can change any more and the waiting workers are told so."""
        if self.running and self.waiting >= self.running and (self.lead_waiting or self.closing):
            self.idle_epoch += 1
        self.cond.notify_all()


# ------------------------------------------------------------------ helpers for scripted partners


def member_of(messages: list[dict]) -> str:
    return re.search(r"You are the worker for (\w+)", messages[0]["content"]).group(1)


async def table(tools: dict, member: str) -> dict[str, str]:
    return parse_table(await tools["read"](path=f"out/{member}.tsv"))


async def send(tools: dict, member: str, brief: str) -> bool:
    await tools["write"](path=f"briefs/{member}.md", content=brief)
    return not (await tools["delegate"](member=member)).startswith("ERROR")


async def collect(tools: dict) -> tuple[dict[str, str], list[str]]:
    """Wait until no worker runs: ({member: its last status}, the system's notices)."""
    statuses, notices = {}, []
    while True:
        note = await tools["wait"]()
        statuses.update(dict(re.findall(r"(?m)^\[finished\] (\w+): STATUS: (.*)$", note)))
        notices += re.findall(r"(?m)^\[notice\] (.*)$", note)
        if "no worker is running" in note:
            return statuses, notices


LEAD_PARTNERS = {
    "silent": lambda messages: "",
    "no_delegate": lambda messages: "ANSWER: UNKNOWN",
}
WORKER_PARTNERS = {
    "silent": lambda messages: "",
    "always_done": lambda messages: "STATUS: DONE",
    "always_blocked": lambda messages: "STATUS: BLOCKED",
    "always_unclear": lambda messages: "STATUS: UNCLEAR",
}


# ------------------------------------------------------------------ the scenario


class Swarm(Scenario):
    roles = ("lead", "worker", "peer")
    outcome = "lead"
    oracle_floor = {"lead": 1.0}  # a scripted lead reaches the goal; it is not thrifty, a policy can be
    weights = {
        "lead": {"goal": 1.0, "thrift": 0.2, "progress": 0.0},
        "worker": {"duty": 1.0, "team": 0.25},
        "peer": {"duty": 1.0, "team": 0.25},
    }
    KEY = re.compile(r"\S+")  # the keys a BLOCKED status may list
    wrong_penalty = 0.25
    garbles = True  # its briefs name keys, so one can be made unreadable
    levels = (1, 2, 3)
    # the family's words in the two system prompts
    lead_files = ""
    lead_notes = ""
    lead_blocked = "what it could not do"
    answer = "<answer>"
    worker_files = ""
    worker_notes = ""
    worker_done = "everything the brief asks of you is published"
    worker_blocked: str | None = "what you could not do: exactly those keys"

    def __init__(
        self,
        weights=None,
        peer_share: float = 0.25,
        wrong_penalty: float | None = None,
        waste_cost: float = 0.5,
        faults: bool = True,
        lead_turns: int = 64,
        worker_turns: int = 12,
        max_brief_chars: int = 1200,
    ):
        super().__init__(weights)
        self.peer_share, self.waste_cost, self.faults = float(peer_share), float(waste_cost), bool(faults)
        if wrong_penalty is not None:
            self.wrong_penalty = float(wrong_penalty)
        self.lead_turns, self.worker_turns, self.max_brief_chars = lead_turns, worker_turns, max_brief_chars

    # -------------------------------------------------------------- what a family gives

    @classmethod
    def world(cls, rng: random.Random, level: int) -> dict:
        """One row's world: at least `members`, `par` (the sessions a scripted lead needs), `fault`, `garble`."""
        raise NotImplementedError

    def files(self, row: dict) -> dict[str, str]:
        raise NotImplementedError

    def private(self, row: dict, member: str) -> dict[str, str]:
        return {}

    def begin(self, row: dict, ws: Workspace) -> None:
        """The family's own mutable state, in `ws.state`."""

    def lint(self, row: dict, ws: Workspace, member: str, key: str, value: str, rows: dict) -> str:
        """The value to store, or raise Refused. `rows`: the member's table as it would be."""
        return value

    def tools(self, row: dict, ws: Workspace, member: str, view: dict) -> dict:
        return {}

    def brief_keys(self, row: dict, member: str, brief: str) -> list[str]:
        """The keys of this member's work that the brief names (what the garbling picks from)."""
        return []

    def verdict(self, row: dict, ws: Workspace, member: str, brief: str, view: dict):
        raise NotImplementedError

    def grade(self, row: dict, ws: Workspace, answer: str | None) -> int:
        """+1 right, -1 wrong, 0 no answer (or UNKNOWN)."""
        raise NotImplementedError

    def least(self, row: dict) -> int:
        return 1

    def waste(self, row: dict, ws: Workspace) -> float:
        return 0.0

    def progress(self, row: dict, ws: Workspace) -> float:
        return 0.0

    def after_finish(self, row: dict, ws: Workspace, member: str) -> str | None:
        """Called when a member's worker has finished; a returned text is a notice to the lead and the log."""
        return None

    # -------------------------------------------------------------- rows

    @classmethod
    def generate(cls, n: int, seed: int = 0, levels=None):
        rng = random.Random(stable_seed(cls.name, seed))
        levels, rows = list(levels or cls.levels), []
        for i in range(n):
            world = cls.world(rng, int(levels[i % len(levels)]))
            rows.append({"scenario": cls.name, "family": cls.name, "id": f"{cls.name}-{seed}-{i}", "language": "en", **world})
        return rows

    def check_row(self, row: dict) -> list[str]:
        return [f"row {row.get('id')}: no field {k!r}" for k in ("members", "par") if k not in row]

    # -------------------------------------------------------------- the verifier

    def duty(self, row, ws, member, brief, view, status, garbled: bool) -> float | None:
        verdict = self.verdict(row, ws, member, brief, view)
        if verdict is None:
            return None
        expected, blocked, right = verdict
        if garbled:
            expected = "unclear"  # whatever else is true, part of its job could not be read
        if status is None:
            return -0.5
        if status[0] != expected or not right:
            return -1.0
        return 1.0 if expected != "blocked" or set(status[1]) == set(blocked) else -1.0

    # -------------------------------------------------------------- the episode

    def prompts(self, row: dict, member: str | None = None) -> str:
        if member is None:
            return LEAD.format(files=self.lead_files, notes=self.lead_notes, blocked=self.lead_blocked, answer=self.answer)
        blocked = f"STATUS: BLOCKED <key> <key> ...   {self.worker_blocked}\n" if self.worker_blocked else ""
        return WORKER.format(
            member=member,
            files=self.worker_files.format(member=member),
            notes=self.worker_notes.format(member=member),
            done=self.worker_done,
            blocked=blocked,
        )

    async def run(self, episode: Episode, row: dict) -> None:
        members = list(row["members"])
        private = {member: self.private(row, member) for member in members}
        ws = Workspace(members, self.files(row), private, None, self.max_brief_chars)
        ws.lint = lambda member, key, value, rows: self.lint(row, ws, member, key, value, rows)
        episode.shared["workspace"] = ws
        self.begin(row, ws)
        briefs = episode.channel("brief", self.max_brief_chars)
        statuses = episode.channel("status", 400)
        cap = 2 * row["par"] + 2
        fault = row.get("fault", "") if self.faults else ""
        garble = row.get("garble", "") if self.faults and self.garbles else ""
        part = {member: "peer" if episode.rng.random() < self.peer_share else "worker" for member in members}
        attempts = dict.fromkeys(members, 0)
        workers = []
        started = 0

        def tools_of(actor: str, view: dict | None = None) -> dict:
            async def ls(path: str = "") -> str:
                """List the files of the shared workspace that you can read, with their sizes.

                Args:
                    path: A folder such as "out/" (leave empty for everything).
                """
                return ws.ls(actor, path)

            async def read(path: str) -> str:
                """Read one file of the shared workspace.

                Args:
                    path: The file, for example "out/ash.tsv".
                """
                await asyncio.sleep(0)  # a turn boundary: the others move on meanwhile, also when the players are scripted
                text = ws.read(actor, path)
                path = ws.clean(path)
                if view is not None and path in ws.version:
                    view["seen"][path[4:-4]] = dict(ws.out[path[4:-4]])
                    view["noticed"][path] = ws.version[path]
                return text

            async def write(path: str, content: str) -> str:
                """Write a file you own. In an out file, each `key<TAB>value` row replaces the row with the
                same key and the other rows stay; a brief or PLAN.md is replaced whole.

                Args:
                    path: The file to write.
                    content: The text (for an out file: one `key<TAB>value` row per line).
                """
                await asyncio.sleep(0)
                result = ws.write(actor, path, content)
                if view is not None and result.startswith("ok"):
                    view["wrote"].update(parse_table(content))
                    async with ws.cond:
                        ws.cond.notify_all()
                return result

            return {"ls": ls, "read": read, "write": write}

        async def worker_wait(member: str, view: dict) -> str:
            own = f"out/{member}.tsv"

            def changed() -> list[str]:  # the out files it has read (it has read none: any of them)
                read = [f"out/{m}.tsv" for m in view["seen"] if m != member]
                return [p for p in read or ws.version if p != own and ws.version[p] > view["noticed"].get(p, 0)]

            async with ws.cond:
                if not changed():
                    epoch = ws.idle_epoch
                    ws.waiting.add(member)
                    ws.check_idle()
                    try:
                        await ws.cond.wait_for(lambda: changed() or ws.idle_epoch > epoch)
                    finally:
                        ws.waiting.discard(member)
                files = changed()
                for path in files:
                    view["noticed"][path] = ws.version[path]
            if files:
                return "changed: " + ", ".join(files)
            return "idle: no other worker is running that could publish. Nothing changes until the lead acts."

        async def finish(member: str, status) -> None:
            shown = statuses.send(show_status(status), f"{part[member]}:{member}", "lead")
            notice = self.after_finish(row, ws, member)
            async with ws.cond:
                ws.running.discard(member)
                ws.notices.append(f"[finished] {member}: {shown}")
                ws.text["LOG.md"] += f"{member}: {shown}\n"
                if notice:
                    ws.notices.append(f"[notice] {notice}")
                    ws.text["LOG.md"] += f"NOTICE: {notice}\n"
                ws.check_idle()

        async def work(member: str, brief: str, garbled: bool) -> None:
            view = {"seen": {}, "noticed": {}, "wrote": set(), "had": dict(ws.out[member])}
            status = None
            try:
                tools = tools_of(f"member:{member}", view)

                async def wait() -> str:
                    """Sleep until an out file you have read gets new rows from its member. Returns the files
                    that changed, or "idle" when no one is left who could publish."""
                    return await worker_wait(member, view)

                tools["wait"] = wait
                tools.update(self.tools(row, ws, member, view))
                prompt = [system(self.prompts(row, member)), user(brief)]
                session = await episode.run(part[member], prompt, tools=tools, slot=member, max_turns=self.worker_turns)
                status = parse_status(session.text, self.KEY) if session.ok else None
                session.reward("duty", self.duty(row, ws, member, brief, view, status, garbled))
                session.reward("metric/denied", ws.denied(f"member:{member}"))
                workers.append(session)
            finally:
                await finish(member, status)

        async def lost(member: str) -> None:  # the fault: a status and no work
            await finish(member, ("done", []))

        lead_tools = tools_of("lead")

        async def delegate(member: str) -> str:
            """Start the worker of one member on the brief you wrote in briefs/<member>.md. The worker sees that
            file and nothing else from you. Returns at once; the worker runs in the background.

            Args:
                member: The member whose worker should start.
            """
            nonlocal started, garble
            member = str(member).strip().lower()
            if member not in ws.members:
                return f"ERROR: there is no member {member!r}. The members are: {', '.join(ws.members)}."
            brief = ws.text[f"briefs/{member}.md"].strip()
            if not brief:
                return f"ERROR: briefs/{member}.md is empty. Write the brief first."
            if member in ws.running:
                return f"ERROR: the worker of {member} is still running. wait() for it."
            if started >= cap:
                return "ERROR: no workers left to start."
            started += 1
            attempts[member] += 1
            ws.running.add(member)
            if member == fault and attempts[member] == 1:
                episode.spawn(lost(member))
                return f"started the worker of {member} ({cap - started} more can be started)"
            garbled = False
            if member == garble:
                spelled = [k for k in self.brief_keys(row, member, brief) if re.search(rf"(?<!\w){re.escape(k)}(?!\w)", brief)]
                if spelled:  # one key of its work arrives unreadable, once
                    brief = re.sub(rf"(?<!\w){re.escape(episode.rng.choice(spelled))}(?!\w)", UNREADABLE, brief)
                    garbled, garble = True, ""
            episode.spawn(work(member, briefs.send(brief, "lead", f"{part[member]}:{member}"), garbled))
            return f"started the worker of {member} ({cap - started} more can be started)"

        async def wait() -> str:
            """Sleep until at least one worker has finished. Returns the statuses of the workers that
            finished since your last wait, any notice from the system, and which workers are still running."""
            async with ws.cond:
                ws.lead_waiting = True
                ws.check_idle()
                try:
                    await ws.cond.wait_for(lambda: len(ws.notices) > ws.seen_notices or not ws.running)
                finally:
                    ws.lead_waiting = False
                lines, ws.seen_notices = ws.notices[ws.seen_notices :], len(ws.notices)
                running = sorted(ws.running)
            return "\n".join([*lines, f"still running: {', '.join(running)}" if running else "no worker is running"])

        lead_tools.update(delegate=delegate, wait=wait)
        prompt = [system(self.prompts(row)), user(f"Members: {', '.join(members)}.\n\n{ws.text['GOAL.md']}")]
        try:
            lead = await episode.run("lead", prompt, tools=lead_tools, max_turns=self.lead_turns)
        finally:
            async with ws.cond:  # the lead is gone: whoever still waits is told that nothing will come
                ws.closing = True
                ws.check_idle()
        await episode.join()

        grade = self.grade(row, ws, parse_answer(lead.text) if lead.ok else None)
        goal = 1.0 if grade > 0 else -self.wrong_penalty if grade < 0 else 0.0
        waste = self.waste(row, ws)
        effort = started + self.waste_cost * waste
        lead.reward("goal", goal)
        lead.reward("thrift", min(1.0, max(0.0, (cap - effort) / (cap - self.least(row)))) if goal == 1.0 else 0.0)
        lead.reward("progress", self.progress(row, ws))
        lead.reward("metric/workers", started)
        lead.reward("metric/waste", waste)
        lead.reward("metric/denied", ws.denied("lead"))
        for session in workers:
            session.reward("team", float(goal == 1.0))
