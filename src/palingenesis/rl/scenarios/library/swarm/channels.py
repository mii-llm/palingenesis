"""channels: agreement. Every site picks a channel; linked sites must differ; each has channels it cannot use.

There is no gold assignment: any valid one is right, so the team has to AGREE, and two workers that choose at the
same moment can both be right in what they saw and wrong together. A worker must read its neighbours before it
publishes and again after; when no channel is left for a site, somebody else has to move.

  out file     one row: `channel<TAB>ch3`
  brief        any text starts the job. Channels the brief names are off limits for this session (the lead asks
               the site to stay off them, usually because a neighbour needs one).
  BLOCKED      the channels the site could use (not forbidden, not ruled out by the brief), every one of them held
               by a neighbour: exactly those. This is what tells the lead whom to move.
  duty         its row is a channel that is free for it as it last read its neighbours, and it has read every
               neighbour's file in this session (a channel published without looking is a guess).
  goal         the lead ends with `ANSWER: SETTLED`; right when every site has a channel, no site uses a forbidden
               one and no linked pair shares one.
"""

from __future__ import annotations

import random
import re

from .harness import LEAD_PARTNERS, SITES, WORKER_PARTNERS, Refused, Swarm
from .harness import collect, member_of, send, table

CHANNEL = re.compile(r"\bch\d\b")
LEVELS = {
    1: {"sites": (3, 4), "extra": 0, "spare": 1, "forbid": 1, "fault": 0.0},
    2: {"sites": (4, 5), "extra": 1, "spare": 0, "forbid": 1, "fault": 0.2},
    3: {"sites": (5, 6), "extra": 2, "spare": 0, "forbid": 1, "fault": 0.3},
    4: {"sites": (6, 7), "extra": 3, "spare": 0, "forbid": 2, "fault": 0.3},
}
GOAL = (
    "GOAL: every site publishes one channel, and the plan is valid.\n"
    "CHANNELS: {channels}\n"
    "RULES:\n"
    "Each site publishes its channel in its out file as one row, `channel<TAB>chN`.\n"
    "Two linked sites (LINKS.tsv) must not use the same channel.\n"
    "Each site has channels it cannot use; only that site's worker knows them (its private file).\n"
    "When every site has a channel and no rule is broken, the plan is settled."
)
PICK = "Pick a channel for your site and publish it."
MOVE = "Stay off {channel}: {other} needs it. Pick another channel for your site and publish it."


def neighbours(row: dict, site: str) -> list[str]:
    return sorted({b if a == site else a for a, b in row["links"] if site in (a, b)})


def valid(row: dict, out: dict) -> set[str]:
    """The sites whose published channel breaks no rule."""
    held = {site: out[site].get("channel") for site in row["members"]}
    good = set()
    for site, channel in held.items():
        clash = any(held[other] == channel for other in neighbours(row, site))
        if channel and channel not in row["forbidden"][site] and not clash:
            good.add(site)
    return good


# ------------------------------------------------------------------ scripted partners


def _links(text: str) -> list[tuple[str, str]]:
    return [tuple(line.split("\t")) for line in text.splitlines() if "\t" in line]


async def _held(tools: dict, sites) -> dict[str, str | None]:
    return {site: (await table(tools, site)).get("channel") for site in sites}


async def oracle_worker(messages: list[dict], tools: dict) -> str:
    """Reads its neighbours, takes the lowest channel that is free for it, and reads again: on a clash the site
    whose name comes later moves, the other waits for it."""
    site, brief = member_of(messages), messages[-1]["content"]
    channels = CHANNEL.findall(re.search(r"(?m)^CHANNELS: (.*)$", await tools["read"](path="GOAL.md")).group(1))
    links = _links(await tools["read"](path="LINKS.tsv"))
    near = sorted({b if a == site else a for a, b in links if site in (a, b)})
    forbidden = set(CHANNEL.findall(await tools["read"](path=f"private/{site}/forbidden.tsv")))
    allowed = [c for c in channels if c not in forbidden and c not in CHANNEL.findall(brief)]
    for _ in range(8):
        held = await _held(tools, near)
        mine = (await table(tools, site)).get("channel")
        free = [c for c in allowed if c not in held.values()]
        if mine in free:
            return "STATUS: DONE"
        rivals = [other for other in near if held[other] == mine and mine in allowed]
        if rivals and all(other > site for other in rivals) and not (await tools["wait"]()).startswith("idle"):
            continue  # they come later in the order: they move, and it looks again
        if not free:
            return "STATUS: BLOCKED " + " ".join(allowed)
        await tools["write"](path=f"out/{site}.tsv", content=f"channel\t{free[0]}")
    return "STATUS: DONE"


async def blind_worker(messages: list[dict], tools: dict) -> str:
    """Publishes the first channel it may use and reads no neighbour."""
    site = member_of(messages)
    forbidden = set(CHANNEL.findall(await tools["read"](path=f"private/{site}/forbidden.tsv")))
    await tools["write"](path=f"out/{site}.tsv", content=f"channel\t{[c for c in ('ch1', 'ch2', 'ch3') if c not in forbidden][0]}")
    return "STATUS: DONE"


async def oracle_lead(messages: list[dict], tools: dict) -> str:
    """Everyone picks; then, as long as something is wrong in the files: a site without a channel picks again, of
    two linked sites on one channel the later one moves, and for a blocked site a neighbour is asked to leave
    one of the channels it could use."""
    sites = re.search(r"Members: (.*)\.", messages[-1]["content"]).group(1).split(", ")
    links = _links(await tools["read"](path="LINKS.tsv"))
    near = {s: sorted({b if a == s else a for a, b in links if s in (a, b)}) for s in sites}
    for site in sites:
        await send(tools, site, PICK)
    statuses, _ = await collect(tools)
    asked_to_move: set[tuple[str, str | None]] = set()
    for _ in range(24):
        held = await _held(tools, sites)
        clashes = []  # of two linked sites on one channel the later one moves; if it could not, the other
        for a, b in (sorted(link) for link in links):
            if held[a] and held[a] == held[b]:
                clashes += [s for s in (b, a) if (s, held[s]) not in asked_to_move][:1]
        clashes = sorted(set(clashes))
        empty = [s for s in sites if not held[s] and not statuses.get(s, "").startswith("BLOCKED")]
        stuck = [s for s in sites if not held[s] and statuses.get(s, "").startswith("BLOCKED")]
        if not clashes and not empty and not stuck:
            return "ANSWER: SETTLED"
        sent = []
        for site in empty:
            sent.append(await send(tools, site, PICK))
        for site in clashes:
            if site not in empty:
                other = next(o for o in near[site] if held[o] == held[site])
                asked_to_move.add((site, held[site]))
                sent.append(await send(tools, site, MOVE.format(channel=held[site], other=other)))
        if not sent:  # only blocked sites are left: ask a neighbour that holds one of their channels to move
            site = stuck[0]
            wanted = CHANNEL.findall(statuses[site])
            moves = [(o, held[o]) for o in near[site] if held[o] in wanted and (o, held[o]) not in asked_to_move]
            if not moves:
                break
            other, channel = moves[0]
            asked_to_move.add((other, channel))
            sent.append(await send(tools, other, MOVE.format(channel=channel, other=site)))
            fresh, _ = await collect(tools)
            statuses.update(fresh)
            if (await _held(tools, [other]))[other] != channel:
                sent.append(await send(tools, site, PICK))
        if not all(sent):
            break
        fresh, _ = await collect(tools)
        statuses.update(fresh)
    return "ANSWER: UNKNOWN"


CHANNEL_WORKERS = {**WORKER_PARTNERS, "oracle": oracle_worker, "blind": blind_worker}


# ------------------------------------------------------------------ the family


class Channels(Swarm):
    name = "channels"
    KEY = CHANNEL
    garbles = False  # a brief needs no key here
    lead_files = "  LINKS.tsv            the pairs of sites that are linked (read-only)\n"
    lead_notes = (
        "The members are sites. You can see every site's channel and every link, so you can see a clash; you "
        "cannot see what a site is forbidden to use. Two workers that choose at the same moment may take the "
        "same channel: check the files after they finish.\n"
        "A channel you name in a site's brief is off limits for that site in that session: use this to make a "
        "site leave a channel that a neighbour needs."
    )
    lead_blocked = "the channels it could use, all of them held by its neighbours"
    answer = "SETTLED"
    worker_files = (
        "  private/{member}/forbidden.tsv   the channels your site cannot use; only you can read it\n"
        "  LINKS.tsv            the pairs of sites that are linked\n"
    )
    worker_notes = (
        "Publish one channel for your site: one row, `channel<TAB>chN`. It must not be forbidden to you, must not "
        "be a channel your brief names (the lead asks you to stay off those), and must differ from the channel of "
        "every site linked to yours.\n"
        "Read the out file of every linked site before you publish, and again after: a neighbour may have chosen "
        "at the same moment. If you already hold a channel that is still good, keep it."
    )
    worker_done = "your published channel is free for you as you last read your neighbours"
    worker_blocked = "no channel is left for you: list the channels you could use, all held by neighbours"
    fields = {
        "members": "the sites",
        "links": "[[site, site], ...]",
        "channels": "the channels",
        "forbidden": "{site: [channels it cannot use]}",
    }

    @classmethod
    def world(cls, rng: random.Random, level: int) -> dict:
        p = LEVELS[level]
        sites = rng.sample(SITES, rng.randint(*p["sites"]))
        links = [sorted((sites[i], sites[rng.randrange(i)])) for i in range(1, len(sites))]  # a tree
        spare = [sorted((a, b)) for i, a in enumerate(sites) for b in sites[:i] if sorted((a, b)) not in links]
        links += rng.sample(spare, min(p["extra"], len(spare)))
        degree = max(sum(site in link for link in links) for site in sites)
        channels = [f"ch{n}" for n in range(1, min(9, degree + 1 + p["spare"]) + 1)]
        row = {"level": level, "members": sites, "links": links, "channels": channels}
        plan: dict[str, str] = {}
        for site in rng.sample(sites, len(sites)):  # a valid plan exists: this one, which is never forbidden
            taken = {plan.get(other) for other in neighbours(row, site)}
            plan[site] = rng.choice([c for c in channels if c not in taken])
        row["forbidden"] = {
            site: sorted(rng.sample([c for c in channels if c != plan[site]], min(p["forbid"], len(channels) - 1)))
            for site in sites
        }
        row.update(fault=rng.choice(sites) if rng.random() < p["fault"] else "", garble="")
        row["par"] = 2 * len(sites) + bool(row["fault"])
        return row

    def partners(self):
        return {
            "lead": {**LEAD_PARTNERS, "oracle": oracle_lead, "declare": lambda messages: "ANSWER: SETTLED"},
            "worker": dict(CHANNEL_WORKERS),
            "peer": dict(CHANNEL_WORKERS),
        }

    def files(self, row: dict) -> dict[str, str]:
        links = "\n".join(f"{a}\t{b}" for a, b in row["links"])
        return {"GOAL.md": GOAL.format(channels=", ".join(row["channels"])), "LINKS.tsv": links}

    def private(self, row: dict, member: str) -> dict[str, str]:
        return {"forbidden.tsv": "\n".join(row["forbidden"][member])}

    def lint(self, row, ws, member, key, value, rows) -> str:
        if key != "channel":
            raise Refused("the only row is `channel<TAB>chN`.")
        if value not in row["channels"]:
            raise Refused(f"the channels are {', '.join(row['channels'])}.")
        return value

    def verdict(self, row, ws, member, brief, view):
        near = neighbours(row, member)
        looked = all(other in view["seen"] for other in near)
        taken = {view["seen"].get(other, {}).get("channel") for other in near}
        barred = set(row["forbidden"][member]) | set(CHANNEL.findall(brief))
        allowed = {c for c in row["channels"] if c not in barred}
        if allowed - taken:
            return ("done", set(), looked and ws.out[member].get("channel") in allowed - taken)
        return ("blocked", allowed, looked)

    def grade(self, row, ws, answer) -> int:
        if (answer or "").lower() != "settled":
            return 0
        return 1 if valid(row, ws.out) == set(row["members"]) else -1

    def least(self, row) -> int:
        return len(row["members"])

    def progress(self, row, ws) -> float:
        return len(valid(row, ws.out)) / len(row["members"])
