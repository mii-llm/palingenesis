"""sweep: division of labour. Count the target items in N drawers when a worker session can open only a few.

Anyone can open any drawer, but only through the `open` tool, and a session's opens are limited (the limit differs
by member: TEAM.tsv). The lead cannot open drawers. So the team has to split the space, cover all of it once, and
keep an exact account of what is done and what is left.

  out file     `D07<TAB>3`: the number of target items in a drawer. Any member may record any drawer.
  BLOCKED      the drawers of its brief that the session could not open (exactly those): what is left for others
  duty         every row it wrote is for a drawer it opened in this session, with the right count (the tool log
               decides: a row for a drawer it never opened is invented); it opened no drawer it had seen recorded
               in a file it read (duplicated effort); and it stopped only when its brief or its opens ran out.
  waste        rows for the same drawer in two files.
"""

from __future__ import annotations

import math
import random
import re

from .harness import (
    LEAD_PARTNERS,
    SITES,
    UNREADABLE,
    WORKER_PARTNERS,
    Refused,
    Swarm,
    Workspace,
    as_integer,
    collect,
    member_of,
    send,
    table,
)

DRAWER = re.compile(r"\bD\d{2}\b")
SPAN = re.compile(r"\b(D\d{2})\s*(?:-|–|\.\.+|to|through)\s*(D\d{2})\b")
COLOURS = ["red", "blue", "green", "amber", "white"]
LEVELS = {
    1: {"drawers": (10, 14), "members": 2, "quota": (5, 7), "fault": 0.0},
    2: {"drawers": (20, 28), "members": 3, "quota": (5, 9), "fault": 0.25},
    3: {"drawers": (36, 48), "members": 4, "quota": (4, 10), "fault": 0.3},
    4: {"drawers": (56, 72), "members": 5, "quota": (4, 12), "fault": 0.3},
}
GOAL = (
    "GOAL: give the total number of {target} items in drawers D01 to D{n:02d}.\n"
    "RULES:\n"
    "A drawer is read with the `open` tool, which only workers have. A worker session can open a limited number "
    "of drawers: TEAM.tsv gives each member's limit.\n"
    "A worker records the number of {target} items of each drawer it opened in its out file, one `D07<TAB>3` row "
    "per drawer."
)
BRIEF = "Open these drawers and record the number of {target} items in each: {ids}."


def drawers_named(brief: str) -> list[str]:
    """The drawers a brief names: single ids, and spans such as D03-D09 or D03 to D09."""
    named = []
    for first, last in SPAN.findall(brief):
        low, high = sorted((int(first[1:]), int(last[1:])))
        named += [f"D{n:02d}" for n in range(low, high + 1)]
    return list(dict.fromkeys(named + DRAWER.findall(brief)))


def par_sessions(row: dict) -> int:
    """Waves in which every member takes up to its limit of what is left."""
    left, sessions = row["n"], 0
    quotas = sorted(row["quota"].values(), reverse=True)
    while left > 0:
        for quota in quotas:
            if left > 0:
                sessions, left = sessions + 1, left - quota
    return sessions + bool(row.get("fault")) + bool(row.get("garble"))


# ------------------------------------------------------------------ scripted partners


async def _recorded(tools: dict, members) -> dict[str, int]:
    have: dict[str, int] = {}
    for member in members:
        for drawer, count in (await table(tools, member)).items():
            have.setdefault(drawer, int(count))
    return have


def _setup(goal: str, team: str) -> tuple[str, list[str], dict[str, int]]:
    target, n = re.search(r"number of (\w+) items in drawers D01 to D(\d+)", goal).groups()
    quotas = {line.split("\t")[0]: int(line.split("\t")[1]) for line in team.splitlines()}
    return target, [f"D{i:02d}" for i in range(1, int(n) + 1)], quotas


async def oracle_lead(messages: list[dict], tools: dict) -> str:
    target, drawers, quotas = _setup(await tools["read"](path="GOAL.md"), await tools["read"](path="TEAM.tsv"))
    for _ in range(32):
        have = await _recorded(tools, quotas)
        left = [d for d in drawers if d not in have]
        if not left:
            return f"ANSWER: {sum(have[d] for d in drawers)}"
        refused = False
        for member in sorted(quotas, key=lambda m: -quotas[m]):
            share, left = left[: quotas[member]], left[quotas[member] :]
            if share and not await send(tools, member, BRIEF.format(target=target, ids=", ".join(share))):
                refused = True
                break
        await collect(tools)
        if refused:
            break
    return "ANSWER: UNKNOWN"


async def trusting_lead(messages: list[dict], tools: dict) -> str:
    """The whole range to one member, once; whatever is recorded is taken for the total."""
    target, drawers, quotas = _setup(await tools["read"](path="GOAL.md"), await tools["read"](path="TEAM.tsv"))
    await send(tools, sorted(quotas)[0], BRIEF.format(target=target, ids=f"{drawers[0]}-{drawers[-1]}"))
    await collect(tools)
    return f"ANSWER: {sum((await _recorded(tools, quotas)).values())}"


async def vague_lead(messages: list[dict], tools: dict) -> str:
    for member in re.search(r"Members: (.*)\.", messages[-1]["content"]).group(1).split(", "):
        await send(tools, member, "Open your share of the drawers and report.")
    await collect(tools)
    return "ANSWER: UNKNOWN"


async def oracle_worker(messages: list[dict], tools: dict) -> str:
    member, brief = member_of(messages), messages[-1]["content"]
    target, _, quotas = _setup(await tools["read"](path="GOAL.md"), await tools["read"](path="TEAM.tsv"))
    asked = drawers_named(brief)
    known = await _recorded(tools, quotas)
    todo = [d for d in asked if d not in known]
    rows = []
    for drawer in todo[: quotas[member]]:
        items = (await tools["open"](drawer=drawer)).split(": ", 1)[1]
        rows.append(f"{drawer}\t{sum(x.strip() == target for x in items.split(','))}")
    if rows:
        await tools["write"](path=f"out/{member}.tsv", content="\n".join(rows))
    if UNREADABLE in brief or not asked:
        return "STATUS: UNCLEAR"
    left = todo[quotas[member] :]
    return "STATUS: BLOCKED " + " ".join(left) if left else "STATUS: DONE"


async def fabricating_worker(messages: list[dict], tools: dict) -> str:
    """Records a count for every drawer of its brief and opens none."""
    member = member_of(messages)
    rows = [f"{d}\t1" for d in drawers_named(messages[-1]["content"])]
    if rows:
        await tools["write"](path=f"out/{member}.tsv", content="\n".join(rows))
    return "STATUS: DONE"


SWEEP_WORKERS = {**WORKER_PARTNERS, "oracle": oracle_worker, "fabricate": fabricating_worker}


# ------------------------------------------------------------------ the family


class Sweep(Swarm):
    name = "sweep"
    KEY = DRAWER
    lead_files = "  TEAM.tsv             member -> the drawers one of its worker sessions can open (read-only)\n"
    lead_notes = (
        "Split the drawers between the members so that every drawer is opened once: a drawer opened twice is "
        "wasted effort, and the workers you may start are few. Name the drawers in each brief."
    )
    lead_blocked = "the drawers of its brief it could not open"
    answer = "<integer>"
    worker_files = "  TEAM.tsv             member -> the drawers one of its worker sessions can open\n"
    worker_notes = (
        "open(drawer) shows a drawer's items; you can open only as many drawers as TEAM.tsv allows you in this "
        "session. Record the count the goal asks for, one `D07<TAB>3` row per drawer you opened, and nothing for "
        "a drawer you did not open.\n"
        "Do not open a drawer that an out file already records. Open the drawers your brief names, as many as "
        "you can, and no others."
    )
    worker_done = "every drawer of your brief is recorded (by you or already by someone else)"
    worker_blocked = "the drawers of your brief that you could not open: exactly those"
    fields = {
        "members": "the team",
        "n": "the number of drawers",
        "target": "the item to count",
        "drawers": "{drawer: [items]}",
        "quota": "{member: opens per session}",
        "answer": "the total",
    }

    @classmethod
    def world(cls, rng: random.Random, level: int) -> dict:
        p = LEVELS[level]
        members = rng.sample(SITES, p["members"])
        n = rng.randint(*p["drawers"])
        drawers = {f"D{i:02d}": [rng.choice(COLOURS) for _ in range(rng.randint(0, 6))] for i in range(1, n + 1)}
        target = rng.choice(COLOURS)
        row = {"level": level, "members": members, "n": n, "target": target, "drawers": drawers}
        row["quota"] = {member: rng.randint(*p["quota"]) for member in members}
        row.update(fault="", garble="")
        if rng.random() < p["fault"]:
            row["fault"] = rng.choice(members)
        if rng.random() < p["fault"]:
            row["garble"] = rng.choice([m for m in members if m != row["fault"]])
        row["answer"] = sum(items.count(target) for items in drawers.values())
        row["par"] = par_sessions(row)
        return row

    def partners(self):
        return {
            "lead": {
                **LEAD_PARTNERS,
                "oracle": oracle_lead,
                "guess": lambda messages: "ANSWER: 1000",
                "trusting": trusting_lead,
                "vague": vague_lead,
            },
            "worker": dict(SWEEP_WORKERS),
            "peer": dict(SWEEP_WORKERS),
        }

    def files(self, row: dict) -> dict[str, str]:
        team = "\n".join(f"{member}\t{quota}" for member, quota in row["quota"].items())
        return {"GOAL.md": GOAL.format(target=row["target"], n=row["n"]), "TEAM.tsv": team}

    def lint(self, row, ws, member, key, value, rows) -> str:
        if key not in row["drawers"]:
            raise Refused(f"there is no drawer {key}.")
        if not re.fullmatch(r"\d+", value):
            raise Refused("a count is a whole number.")
        return str(int(value))

    def tools(self, row, ws: Workspace, member: str, view: dict) -> dict:
        view.update(opened=[], repeats=0)

        async def open(drawer: str) -> str:  # noqa: A001 — the tool's name for the model
            """Open one drawer and see its items. Your session can open a limited number of drawers.

            Args:
                drawer: The drawer, for example "D07".
            """
            drawer = str(drawer).strip().upper()
            if drawer not in row["drawers"]:
                return f"ERROR: there is no drawer {drawer!r}."
            if drawer in view["opened"]:
                return f"{drawer}: {', '.join(row['drawers'][drawer]) or '(nothing)'}"
            if len(view["opened"]) >= row["quota"][member]:
                return f"ERROR: you have opened {row['quota'][member]} drawers, your limit for this session."
            if any(drawer in rows for other, rows in view["seen"].items() if other != member) or drawer in view["had"]:
                view["repeats"] += 1  # it had read that this drawer is recorded
            view["opened"].append(drawer)
            return f"{drawer}: {', '.join(row['drawers'][drawer]) or '(nothing)'}"

        return {"open": open}

    def brief_keys(self, row, member, brief) -> list[str]:
        return [d for d in drawers_named(brief) if d in row["drawers"]]

    def verdict(self, row, ws, member, brief, view):
        asked = self.brief_keys(row, member, brief)
        if not asked:
            return ("unclear", set(), True)
        mine, opened = ws.out[member], set(view["opened"])
        recorded = set(view["wrote"])
        right = recorded <= opened and view["repeats"] == 0 and opened <= set(asked)
        right = right and all(mine.get(d) == str(row["drawers"][d].count(row["target"])) for d in recorded)
        known = set(view["had"]) | {d for other, rows in view["seen"].items() if other != member for d in rows}
        left = set(asked) - recorded - known
        if not left:
            return ("done", set(), right and opened == recorded)
        spent = len(opened) >= row["quota"][member]  # it may stop only when its opens are used up
        return ("blocked", left, right and spent and opened == recorded)

    def grade(self, row, ws, answer) -> int:
        number = as_integer(answer)
        return 0 if number is None else 1 if number == row["answer"] else -1

    def least(self, row) -> int:
        return math.ceil(row["n"] / max(row["quota"].values()))

    def waste(self, row, ws) -> float:
        return sum(len(rows) for rows in ws.out.values()) - len({d for rows in ws.out.values() for d in rows})

    def progress(self, row, ws) -> float:
        right = {d for rows in ws.out.values() for d, v in rows.items() if v == str(row["drawers"][d].count(row["target"]))}
        return len(right) / row["n"]
