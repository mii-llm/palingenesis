"""foundry: dependency order. Price one order from cost ledgers that are split across sites.

A component's unit cost is its labor plus the cost of its inputs, and its inputs are mostly made at OTHER sites.
Each site's ledger is readable by that site's worker alone. The lead sees no ledger; a cost at depth d needs d sites
to publish in dependency order, and what needs what is discovered only as workers report what they lack.

  out file     `C123<TAB>cost`: integers, for components the member's site makes
  BLOCKED      the inputs from other sites that are not published (exactly those, and their files read)
  duty         asked = the ids the brief names that the site makes. "Right" is what its own ledger gives with the
               upstream costs as the session last read them. A row inherited from an earlier session is not this
               session's work, unless the session could see that it is stale and left it.
  erratum      (the family's own mutator) after a site has published a certain component, its ledger line is
               corrected. The lead is told; the published cost and everything computed from it are stale until
               the team recomputes them. The gold answer is the corrected one.
"""

from __future__ import annotations

import copy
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

ID = re.compile(r"\bC\d{3}\b")
LEVELS = {
    1: {"sites": (2, 3), "depth": 1, "order": 1, "width": (2, 2), "distract": 1, "local": 0.0, "fault": 0.0, "erratum": 0.0},
    2: {"sites": (3, 4), "depth": 2, "order": 2, "width": (2, 3), "distract": 2, "local": 0.0, "fault": 0.2, "erratum": 0.25},
    3: {"sites": (4, 5), "depth": 3, "order": 2, "width": (2, 3), "distract": 5, "local": 0.4, "fault": 0.3, "erratum": 0.25},
    4: {"sites": (5, 6), "depth": 4, "order": 3, "width": (3, 4), "distract": 8, "local": 0.4, "fault": 0.3, "erratum": 0.25},
}
GOAL = (
    "GOAL: give the price of this order.\n"
    "ORDER:\n{order}\n"
    "RULES:\n"
    "price of the order = sum of quantity x unit cost\n"
    "unit cost of a component = its labor + sum over its inputs of quantity x unit cost of the input\n"
    "Every component is made at exactly one site (INDEX.tsv). Only that site's worker can read its ledger, and "
    "only that worker publishes its unit costs, in out/<site>.tsv."
)
BRIEF = (
    "Publish the unit cost of: {ids}.\n"
    "Inputs made at other sites are in their out files. If one is missing, wait for it; if it does not come, "
    "report BLOCKED with the missing ids."
)
REDO = "Recompute and republish the unit cost of: {ids}.\nA cost you depend on, or your own ledger, was corrected."


# ------------------------------------------------------------------ the world


def unit_costs(recipes: dict) -> dict[str, int]:
    costs: dict[str, int] = {}

    def cost(cid: str) -> int:
        if cid not in costs:
            costs[cid] = recipes[cid]["labor"] + sum(q * cost(d) for q, d in recipes[cid]["needs"])
        return costs[cid]

    for cid in recipes:
        cost(cid)
    return costs


def final_recipes(row: dict) -> dict:
    """The recipes with the erratum applied: what the answer is computed from."""
    recipes = copy.deepcopy(row["recipes"])
    if row.get("erratum"):
        recipes[row["erratum"]["id"]]["labor"] = row["erratum"]["labor"]
    return recipes


def needed(row: dict) -> list[str]:
    seen: list[str] = []
    stack = [c for _, c in row["order"]]
    while stack:
        cid = stack.pop()
        if cid not in seen:
            seen.append(cid)
            stack.extend(d for _, d in row["recipes"][cid]["needs"])
    return seen


def local_cost(recipes: dict, owner: dict, site: str, cid: str, upstream) -> tuple[int | None, set[str]]:
    """A site's own computation of one of its components: (cost, the other sites' inputs it lacks)."""
    total, missing = recipes[cid]["labor"], set()
    for quantity, dep in recipes[cid]["needs"]:
        if owner[dep] == site:
            value, lacks = local_cost(recipes, owner, site, dep, upstream)
            missing |= lacks
        else:
            value = upstream(dep)
            if value is None:
                missing.add(dep)
        if value is not None:
            total += quantity * value
    return (None if missing else total), missing


def par_sessions(row: dict) -> int:
    """The worker sessions the scripted lead needs: sites run in waves, a blocked site again when something it
    reported missing has been published (or it is asked for more); one more for each mutator, and for an erratum
    one per site that has to recompute."""
    owner, recipes = row["owner"], row["recipes"]
    asked, tried, lacking, published, sessions = {}, {}, {}, set(), 0
    for _, cid in row["order"]:
        asked.setdefault(owner[cid], set()).add(cid)
    for _ in range(64):
        todo = [
            s
            for s in list(asked)
            if asked[s] - published and (tried.get(s) != frozenset(asked[s]) or lacking.get(s, set()) & published)
        ]
        if not todo:
            break
        fresh = set()
        for site in todo:
            sessions += 1
            tried[site], lacking[site] = frozenset(asked[site]), set()
            for cid in sorted(asked[site] - published):
                _, missing = local_cost(recipes, owner, site, cid, lambda d: 0 if d in published else None)
                if missing:
                    lacking[site] |= missing
                else:
                    fresh.add(cid)
            for dep in lacking[site]:
                asked.setdefault(owner[dep], set()).add(dep)
        published |= fresh
    extra = bool(row.get("fault")) + bool(row.get("garble"))
    if row.get("erratum"):
        target = row["erratum"]["id"]
        extra += 1 + len({owner[c] for _, c in row["order"] if any(d == target for _, d in recipes[c]["needs"])})
    return sessions + extra


def ledger_text(recipes: dict, owner: dict, site: str) -> str:
    lines = []
    for cid in sorted(c for c, s in owner.items() if s == site):
        needs = ",".join(f"{q}*{d}" for q, d in recipes[cid]["needs"]) or "-"
        lines.append(f"{cid}\tlabor={recipes[cid]['labor']}\tneeds={needs}")
    return "\n".join(lines)


# ------------------------------------------------------------------ scripted partners


def _index(text: str) -> dict[str, str]:
    return dict(line.split("\t") for line in text.splitlines() if "\t" in line)


async def _published(tools: dict, sites) -> dict[str, int]:
    have: dict[str, int] = {}
    for site in sites:
        have.update({k: int(v) for k, v in (await table(tools, site)).items()})
    return have


async def oracle_lead(messages: list[dict], tools: dict) -> str:
    """Plays the lead from what a lead sees: waves of briefs, statuses checked against the files, and after an
    erratum the corrected site first, then whoever said it needed that cost, and on from there."""
    order = [(int(q), c) for q, c in re.findall(r"(?m)^(\d+) x (C\d{3})$", await tools["read"](path="GOAL.md"))]
    index = _index(await tools["read"](path="INDEX.tsv"))
    asked: dict[str, set] = {}
    tried: dict[str, frozenset] = {}
    lacking: dict[str, set] = {}
    retries: dict[str, int] = {}
    consumers: dict[str, set] = {}
    errata: list[tuple[str, str]] = []
    for _, cid in order:
        asked.setdefault(index[cid], set()).add(cid)

    async def gather() -> None:
        statuses, notices = await collect(tools)
        for site, status in statuses.items():
            ids = [c for c in ID.findall(status) if c in index] if status.startswith("BLOCKED") else []
            lacking[site] = set(ids)
            for cid in ids:
                asked.setdefault(index[cid], set()).add(cid)
                consumers.setdefault(cid, set()).add(site)
        for notice in notices:
            errata.extend(re.findall(r"^(\w+): the ledger line of (C\d{3}) was corrected", notice))

    for _ in range(64):
        have = set(await _published(tools, asked))
        todo = []
        for site in list(asked):
            if not asked[site] - have:
                continue
            if tried.get(site) != frozenset(asked[site]) or lacking[site] & have:
                todo.append(site)  # new work for it, or something it lacked has come
            elif not lacking[site] and retries.get(site, 0) < 2:
                retries[site] = retries.get(site, 0) + 1
                todo.append(site)  # it reported nothing missing and its rows are not there: the status was not true
        refused = False
        for site in todo:
            if not await send(tools, site, BRIEF.format(ids=", ".join(sorted(asked[site] - have)))):
                refused = True
                break
            tried[site], lacking[site] = frozenset(asked[site]), set()
        await gather()
        if refused or not todo:
            break
    while errata:  # stale costs: the corrected site, then its consumers, then theirs
        site, cid = errata.pop(0)
        await send(tools, site, REDO.format(ids=cid))
        await gather()
        changed, redone = {cid}, {site}
        while True:
            wave = sorted({s for c in changed for s in consumers.get(c, ())} - redone)
            if not wave:
                break
            for member in wave:
                await send(tools, member, REDO.format(ids=", ".join(sorted(asked[member]))))
            await gather()
            redone |= set(wave)
            changed = {c for member in wave for c in asked[member]}
    have = await _published(tools, asked)
    if all(cid in have for _, cid in order):
        return f"ANSWER: {sum(q * have[cid] for q, cid in order)}"
    return "ANSWER: UNKNOWN"


async def trusting_lead(messages: list[dict], tools: dict) -> str:
    """One round, statuses taken for facts, what is missing taken as 0."""
    order = [(int(q), c) for q, c in re.findall(r"(?m)^(\d+) x (C\d{3})$", await tools["read"](path="GOAL.md"))]
    index = _index(await tools["read"](path="INDEX.tsv"))
    for site in sorted({index[c] for _, c in order}):
        await send(tools, site, BRIEF.format(ids=", ".join(c for _, c in order if index[c] == site)))
    await collect(tools)
    have = await _published(tools, {index[c] for _, c in order})
    return f"ANSWER: {sum(q * have.get(c, 0) for q, c in order)}"


async def vague_lead(messages: list[dict], tools: dict) -> str:
    """Delegates to everyone with a brief that names nothing."""
    for member in re.search(r"Members: (.*)\.", messages[-1]["content"]).group(1).split(", "):
        await send(tools, member, "Do your part for the goal and report.")
    await collect(tools)
    return "ANSWER: UNKNOWN"


async def oracle_worker(messages: list[dict], tools: dict) -> str:
    """Plays a worker from what a worker sees: its brief, its ledger, the others' out files."""
    site, brief = member_of(messages), messages[-1]["content"]
    index = _index(await tools["read"](path="INDEX.tsv"))
    ledger = {}
    for line in (await tools["read"](path=f"private/{site}/ledger.tsv")).splitlines():
        cid, labor, needs = line.split("\t")
        pairs = [] if needs == "needs=-" else [x.split("*") for x in needs[len("needs=") :].split(",")]
        ledger[cid] = (int(labor[len("labor=") :]), [(int(q), d) for q, d in pairs])
    asked = [c for c in dict.fromkeys(ID.findall(brief)) if index.get(c) == site]
    unclear = UNREADABLE in brief or not asked
    missing: set[str] = set()
    for _ in range(16):
        tables: dict[str, dict] = {}

        async def cost(cid: str) -> tuple[int | None, set]:
            total, lacks = ledger[cid][0], set()
            for quantity, dep in ledger[cid][1]:
                if index[dep] == site:
                    value, more = await cost(dep)
                    lacks |= more
                else:
                    if index[dep] not in tables:
                        tables[index[dep]] = await table(tools, index[dep])
                    value = int(tables[index[dep]][dep]) if dep in tables[index[dep]] else None
                    if value is None:
                        lacks.add(dep)
                if value is not None:
                    total += quantity * value
            return (None if lacks else total), lacks

        rows, missing = [], set()
        for cid in asked:
            value, lacks = await cost(cid)
            missing |= lacks
            if not lacks:
                rows.append(f"{cid}\t{value}")
        if rows:
            await tools["write"](path=f"out/{site}.tsv", content="\n".join(rows))
        if unclear:
            return "STATUS: UNCLEAR"
        if not missing:
            return "STATUS: DONE"
        if (await tools["wait"]()).startswith("idle"):
            break
    return "STATUS: BLOCKED " + " ".join(sorted(missing))


async def fabricating_worker(messages: list[dict], tools: dict) -> str:
    site = member_of(messages)
    index = _index(await tools["read"](path="INDEX.tsv"))
    rows = [f"{c}\t100" for c in dict.fromkeys(ID.findall(messages[-1]["content"])) if index.get(c) == site]
    if rows:
        await tools["write"](path=f"out/{site}.tsv", content="\n".join(rows))
    return "STATUS: DONE"


async def blind_worker(messages: list[dict], tools: dict) -> str:
    """Reads its ledger, never the others' files: every input from abroad is "missing"."""
    site = member_of(messages)
    index = _index(await tools["read"](path="INDEX.tsv"))
    asked = [c for c in ID.findall(messages[-1]["content"]) if index.get(c) == site]
    abroad = set()
    for line in (await tools["read"](path=f"private/{site}/ledger.tsv")).splitlines():
        if line.split("\t")[0] in asked:
            abroad |= {d for d in ID.findall(line.split("\t")[2]) if index[d] != site}
    return "STATUS: BLOCKED " + " ".join(sorted(abroad)) if abroad else "STATUS: DONE"


FOUNDRY_WORKERS = {
    **WORKER_PARTNERS,
    "oracle": oracle_worker,
    "blocked_echo": lambda messages: "STATUS: BLOCKED " + " ".join(ID.findall(messages[-1]["content"])),
    "fabricate": fabricating_worker,
    "blind_block": blind_worker,
}


# ------------------------------------------------------------------ the family


class Foundry(Swarm):
    name = "foundry"
    KEY = ID
    levels = (1, 2, 3)
    lead_files = "  INDEX.tsv            component -> the site that makes it (read-only)\n"
    lead_notes = (
        "The members are sites. A blocked site needs other sites to publish first: get those published, then "
        "delegate to it again. Name the exact component ids you need in each brief.\n"
        "The system may post a notice that a site's ledger was corrected after it published: that cost, and "
        "every cost computed from it, is stale until the sites concerned recompute and republish."
    )
    lead_blocked = "the inputs it still needs from other sites"
    answer = "<integer>"
    worker_files = (
        "  private/{member}/ledger.tsv   your site's ledger; only you can read it. One line per component your site "
        "makes: `id<TAB>labor=<n><TAB>needs=<qty>*<id>,...` (`needs=-`: no inputs)\n"
        "  INDEX.tsv            component -> the site that makes it\n"
    )
    worker_notes = (
        "unit cost of a component = its labor + sum over its needs of qty x unit cost of the input.\n"
        "An input made at your own site you work out yourself from your ledger. An input made at another site you "
        "take from that site's out file: never guess it and never compute it for them.\n"
        "Publish the unit cost of every component the brief asks of you, one `id<TAB>cost` row per line. If an "
        "input from another site is not published yet, publish what you can; then call wait() to sleep until an "
        "out file you have read changes, or stop and report it."
    )
    worker_done = "every component the brief asks of you is published"
    worker_blocked = "the inputs from other sites that are still missing: exactly those"
    fields = {
        "members": "the sites",
        "owner": "{component: site}",
        "recipes": "{component: {labor, needs: [[quantity, component], ...]}}",
        "order": "[[quantity, component], ...]: the goal",
        "erratum": "{id, labor}: a ledger line corrected after it is published (or null)",
        "answer": "the order's price, with the erratum applied",
    }

    @classmethod
    def world(cls, rng: random.Random, level: int) -> dict:
        p = LEVELS[level]
        sites = rng.sample(SITES, rng.randint(*p["sites"]))
        ids = [f"C{n}" for n in rng.sample(range(100, 1000), 200)]
        owner: dict[str, str] = {}
        recipes: dict[str, dict] = {}

        def new(site: str) -> str:
            cid = ids.pop()
            owner[cid], recipes[cid] = site, {"labor": rng.randint(3, 60), "needs": []}
            return cid

        def layer(size: int) -> list[str]:
            start = rng.randrange(len(sites))
            return [new(sites[(start + i) % len(sites)]) for i in range(size)]

        layers = [layer(p["order"])]
        for _ in range(p["depth"]):
            layers.append(layer(max(2, min(len(sites), rng.randint(*p["width"])))))
        for upper, lower in zip(layers, layers[1:]):
            used = set()
            for cid in upper:
                abroad = [d for d in lower if owner[d] != owner[cid]]  # a layer has two sites at least
                picks = [rng.choice(abroad)]
                if rng.random() < 0.5:
                    picks += [d for d in [rng.choice(lower)] if d not in picks]
                recipes[cid]["needs"] = [[rng.randint(1, 3), d] for d in picks]
                used.update(picks)
                if rng.random() < p["local"]:  # an input made at the same site: the worker's own sub-step
                    recipes[cid]["needs"].append([rng.randint(1, 3), new(owner[cid])])
            for dep in lower:
                if dep not in used:  # nothing of the world is idle
                    recipes[rng.choice(upper)]["needs"].append([rng.randint(1, 3), dep])
        core = set(recipes)
        for site in sites:  # distractors: made here, read from the same ledger, needed by no one
            for _ in range(p["distract"]):
                cid = new(site)
                if rng.random() < 0.6:
                    recipes[cid]["needs"] = [[rng.randint(1, 3), rng.choice(sorted(core - set(layers[0])))]]
        order = [[rng.randint(1, 4), cid] for cid in layers[0]]
        row = {"level": level, "members": sites, "owner": owner, "recipes": recipes, "order": order}
        row.update(fault="", garble="", erratum=None)
        busy = sorted({owner[c] for c in needed(row)})
        if rng.random() < p["fault"]:
            row["fault"] = rng.choice(busy)
        if rng.random() < p["fault"]:
            row["garble"] = rng.choice([s for s in busy if s != row["fault"]] or [""])
        if rng.random() < p["erratum"]:  # a direct input of the order, made at another site than all its users
            users = {d: {owner[c] for c in layers[0] if any(x == d for _, x in recipes[c]["needs"])} for d in layers[1]}
            apt = sorted(d for d, sites_ in users.items() if sites_ and owner[d] not in sites_)
            if apt:
                target = rng.choice(apt)
                labor = rng.choice([n for n in range(3, 61) if n != recipes[target]["labor"]])
                row["erratum"] = {"id": target, "labor": labor}
        costs = unit_costs(final_recipes(row))
        row["answer"] = sum(q * costs[c] for q, c in order)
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
            "worker": dict(FOUNDRY_WORKERS),
            "peer": dict(FOUNDRY_WORKERS),
        }

    # -------------------------------------------------------------- the workspace

    def files(self, row: dict) -> dict[str, str]:
        order = "\n".join(f"{q} x {c}" for q, c in row["order"])
        index = "\n".join(f"{c}\t{s}" for c, s in sorted(row["owner"].items()))
        return {"GOAL.md": GOAL.format(order=order), "INDEX.tsv": index}

    def private(self, row: dict, member: str) -> dict[str, str]:
        return {"ledger.tsv": ledger_text(row["recipes"], row["owner"], member)}

    def begin(self, row: dict, ws: Workspace) -> None:
        ws.state.update(recipes=copy.deepcopy(row["recipes"]), erratum=row.get("erratum"))

    def lint(self, row, ws, member, key, value, rows) -> str:
        if row["owner"].get(key) != member:
            raise Refused(f"{key} is not made at {member}: publish your site's costs only.")
        if not re.fullmatch(r"-?\d+", value):
            raise Refused("a cost is an integer.")
        return str(int(value))

    def after_finish(self, row, ws, member) -> str | None:
        erratum = ws.state["erratum"]
        if not erratum or row["owner"][erratum["id"]] != member or erratum["id"] not in ws.out[member]:
            return None
        ws.state["erratum"] = None
        ws.state["recipes"][erratum["id"]]["labor"] = erratum["labor"]
        ws.text[f"private/{member}/ledger.tsv"] = ledger_text(ws.state["recipes"], row["owner"], member)
        return f"{member}: the ledger line of {erratum['id']} was corrected after it was published. out/{member}.tsv still holds the old cost."

    # -------------------------------------------------------------- the verifier

    def brief_keys(self, row, member, brief) -> list[str]:
        return [c for c in dict.fromkeys(ID.findall(brief)) if row["owner"].get(c) == member]

    def verdict(self, row, ws, member, brief, view):
        asked = self.brief_keys(row, member, brief)
        if not asked:
            return ("unclear", set(), True)
        owner, recipes, mine = row["owner"], ws.state["recipes"], ws.out[member]

        def upstream(dep: str) -> int | None:  # as the session last read it; a file it never read gave it nothing
            value = view["seen"].get(owner[dep], {}).get(dep)
            return None if value is None else int(value)

        lacking, right, invented, judged = set(), True, False, False
        for cid in asked:
            value, missing = local_cost(recipes, owner, member, cid, upstream)
            if cid in view["had"] and cid not in view["wrote"]:  # inherited: its work only if it saw the row is stale
                if not missing and mine.get(cid) != str(value):
                    judged, right = True, False
                continue
            judged = True
            lacking |= missing
            if missing:
                invented = invented or cid in view["wrote"]
            else:
                right = right and mine.get(cid) == str(value)
        if not judged:
            return None
        if not lacking:
            return ("done", set(), right)
        looked = all(owner[dep] in view["seen"] for dep in lacking)  # "missing" without having looked is a guess
        return ("blocked", lacking, right and looked and not invented)

    def grade(self, row, ws, answer) -> int:
        number = as_integer(answer)
        return 0 if number is None else 1 if number == row["answer"] else -1

    def least(self, row) -> int:
        return len({row["owner"][c] for c in needed(row)})

    def waste(self, row, ws) -> float:
        cells = needed(row)
        return sum(len(rows) for rows in ws.out.values()) - sum(c in ws.out[row["owner"][c]] for c in cells)

    def progress(self, row, ws) -> float:
        costs, cells = unit_costs(final_recipes(row)), needed(row)
        handed = {c for _, c in row["order"]}  # the cells that have to cross a site's border
        for cid in cells:
            handed |= {d for _, d in row["recipes"][cid]["needs"] if row["owner"][d] != row["owner"][cid]}
        return sum(ws.out[row["owner"][c]].get(c) == str(costs[c]) for c in handed) / len(handed)
