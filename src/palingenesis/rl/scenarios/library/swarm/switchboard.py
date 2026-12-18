"""switchboard: routing, in words. Answer a multi-hop question whose facts sit in different desks' notes.

Each desk holds short sentences of ONE kind of fact (who leads which project, where a project is housed, ...), and
often only part of them: two desks can cover the same kind of fact for different people. PROFILES.md says in prose
what kind of fact a desk has, not which entities. The lead has to route each hop to the desks that could know, and
a desk that is asked about something it does not hold has to say so instead of producing a name.

  brief        lines `q1: <question>`. The key is the lead's; each question names one entity.
  out file     `q1<TAB>answer`: the answer is an entity from the desk's own notes, or NOT_MINE. Nothing else is
               accepted, so there is no free text and nothing a desk does not hold can be published.
  duty         for every line that names exactly one entity of the world: the other entity of the desk's sentence
               about it, or NOT_MINE when the desk has no sentence about it.
  goal         the entity at the end of the chain.
"""

from __future__ import annotations

import random
import re

from .harness import LEAD_PARTNERS, SITES, WORKER_PARTNERS, Refused, Swarm
from .harness import collect, member_of, send, table

QKEY = re.compile(r"\bq\d+\b")
LINE = re.compile(r"(?m)^\s*(q\d+)\s*[:.)\-]\s*(.+?)\s*$")
NOT_MINE = "NOT_MINE"
FIRST = ["Mara", "Ilan", "Sefa", "Bruno", "Kaya", "Odile", "Tomas", "Wren", "Ines", "Davor", "Lotte", "Yusuf"]
LAST = ["Voss", "Arden", "Quill", "Marsh", "Okoro", "Lind", "Reyes", "Tamm", "Brandt", "Ueda", "Novak", "Stahl"]
PROJECTS = ["Tern", "Heron", "Plover", "Egret", "Dunlin", "Avocet", "Curlew", "Petrel", "Linnet", "Siskin",
            "Merlin", "Osprey", "Bittern", "Godwit", "Whimbrel", "Fulmar", "Shrike", "Pipit"]  # fmt: skip
TOWNS = ["Halden", "Brask", "Orvik", "Tessel", "Marrow", "Lunde", "Kessin", "Varde", "Ostra", "Pellin",
         "Sorby", "Tindal", "Garsten", "Wolde", "Ebben", "Corrie", "Niven", "Astley"]  # fmt: skip
DEPOTS = ["Northgate", "Millrace", "Ashford", "Kingsway", "Redhill", "Stonebar", "Westmere", "Lowfield",
          "Highcross", "Eastmoor", "Greywell", "Oldbridge", "Fernside", "Saltmarsh", "Longacre", "Whitlow",
          "Blackwater", "Thornley"]  # fmt: skip
# (kind, a sentence of the notes, the question's phrase, what the lead asks, the desk's profile)
RELATIONS = [
    ("leads", "{a} leads the {b} project.", "the project led by {x}", "Which project does {x} lead?",
     "which project a person leads"),
    ("housed", "The {a} project is housed in {b}.", "the town that houses {x}", "In which town is {x} housed?",
     "in which town a project is housed"),
    ("served", "{a} is served by the {b} depot.", "the depot that serves {x}", "Which depot serves {x}?",
     "which depot serves a town"),
    ("coded", "The {a} depot has code {b}.", "the code of {x}", "What is the code of {x}?",
     "the code of a depot"),
]  # fmt: skip
LEVELS = {
    1: {"hops": 2, "split": 0, "facts": (5, 7), "fault": 0.0},
    2: {"hops": 3, "split": 1, "facts": (6, 8), "fault": 0.2},
    3: {"hops": 4, "split": 2, "facts": (6, 8), "fault": 0.3},
    4: {"hops": 4, "split": 4, "facts": (6, 8), "fault": 0.3},
}
GOAL = (
    "GOAL: answer this question.\n"
    "QUESTION: What is {phrase}?\n"
    "RULES:\n"
    "The facts are in the desks' notes; PROFILES.md says what kind of fact each desk has. Several desks can hold "
    "the same kind of fact about different things, and a profile does not say which.\n"
    "A desk answers questions that its brief lists as `q1: <question>` lines, one entity named per question, and "
    "publishes `q1<TAB>answer` rows. A desk with no note on what is asked publishes NOT_MINE."
)


def entities(row: dict) -> list[str]:
    return sorted({e for notes in row["notes"].values() for pair in notes for e in pair}, key=len, reverse=True)


def named(text: str, vocabulary: list[str]) -> list[str]:
    """The entities a text names: whole names, the longest first, each stretch of text used once."""
    found, rest = [], text
    for entity in vocabulary:
        if re.search(rf"(?<!\w){re.escape(entity)}(?!\w)", rest, flags=re.IGNORECASE):
            found.append(entity)
            rest = re.sub(rf"(?<!\w){re.escape(entity)}(?!\w)", " ", rest, flags=re.IGNORECASE)
    return found


def partner_of(row: dict, member: str, entity: str) -> str:
    for a, b in row["notes"][member]:
        if entity in (a, b):
            return b if entity == a else a
    return NOT_MINE


# ------------------------------------------------------------------ scripted partners


def _kinds(profiles: str) -> dict[str, list[str]]:
    """{kind of fact: the desks that have it}, from the profiles' wording."""
    desks: dict[str, list[str]] = {}
    for line in profiles.splitlines():
        for kind, _, _, _, profile in RELATIONS:
            if profile in line:
                desks.setdefault(kind, []).append(line.split(":")[0])
    return desks


def _route(question: str) -> tuple[str, list[str]]:
    """The entity the question starts from and the kinds of fact to follow, in order."""
    places = sorted((question.index(phrase.split("{x}")[0]), kind) for kind, _, phrase, _, _ in RELATIONS
                    if phrase.split("{x}")[0] in question)  # fmt: skip
    last = places[-1]
    prefix = next(phrase.split("{x}")[0] for kind, _, phrase, _, _ in RELATIONS if kind == last[1])
    return question[last[0] + len(prefix) :].rstrip("?").strip(), [kind for _, kind in reversed(places)]


async def oracle_lead(messages: list[dict], tools: dict) -> str:
    """One hop at a time: every desk that has that kind of fact is asked, the one that holds it answers."""
    question = re.search(r"(?m)^QUESTION: (.*)$", await tools["read"](path="GOAL.md")).group(1)
    desks = _kinds(await tools["read"](path="PROFILES.md"))
    entity, route = _route(question)
    asks = {kind: ask for kind, _, _, ask, _ in RELATIONS}
    counter = 0
    for kind in route:
        found = None
        for _ in range(3):  # again when a desk's row is not there
            counter += 1
            key = f"q{counter}"
            for desk in desks[kind]:
                await send(tools, desk, f"{key}: {asks[kind].format(x=entity)}")
            await collect(tools)
            replies = [(await table(tools, desk)).get(key) for desk in desks[kind]]
            found = next((r for r in replies if r and r != NOT_MINE), None)
            if found or all(replies):
                break
        if not found:
            return "ANSWER: UNKNOWN"
        entity = found
    return f"ANSWER: {entity}"


async def one_hop_lead(messages: list[dict], tools: dict) -> str:
    """Follows the first hop and answers with what it got."""
    question = re.search(r"(?m)^QUESTION: (.*)$", await tools["read"](path="GOAL.md")).group(1)
    desks = _kinds(await tools["read"](path="PROFILES.md"))
    entity, route = _route(question)
    ask = next(a for kind, _, _, a, _ in RELATIONS if kind == route[0])
    for desk in desks[route[0]]:
        await send(tools, desk, f"q1: {ask.format(x=entity)}")
    await collect(tools)
    replies = [(await table(tools, desk)).get("q1") for desk in desks[route[0]]]
    return f"ANSWER: {next((r for r in replies if r and r != NOT_MINE), 'UNKNOWN')}"


async def vague_lead(messages: list[dict], tools: dict) -> str:
    for member in re.search(r"Members: (.*)\.", messages[-1]["content"]).group(1).split(", "):
        await send(tools, member, "Tell us what you know that helps.")
    await collect(tools)
    return "ANSWER: UNKNOWN"


async def _notes(tools: dict, member: str) -> list[tuple[str, str]]:
    pairs = []
    for line in (await tools["read"](path=f"private/{member}/notes.md")).splitlines():
        for _, sentence, _, _, _ in RELATIONS:
            found = re.fullmatch(re.escape(sentence).replace(r"\{a\}", "(.+)").replace(r"\{b\}", "(.+)"), line)
            if found:
                pairs.append(found.groups())
    return pairs


async def oracle_worker(messages: list[dict], tools: dict) -> str:
    member, brief = member_of(messages), messages[-1]["content"]
    pairs = await _notes(tools, member)
    mine = sorted({e for pair in pairs for e in pair}, key=len, reverse=True)
    rows = []
    for key, text in LINE.findall(brief):
        known = named(text, mine)
        answer = NOT_MINE
        if len(known) == 1:
            answer = next(b if known[0] == a else a for a, b in pairs if known[0] in (a, b))
        rows.append(f"{key}\t{answer}")
    if not rows:
        return "STATUS: UNCLEAR"
    await tools["write"](path=f"out/{member}.tsv", content="\n".join(rows))
    return "STATUS: DONE"


async def disowning_worker(messages: list[dict], tools: dict) -> str:
    """Whatever it is asked: NOT_MINE."""
    member, rows = member_of(messages), [f"{key}\t{NOT_MINE}" for key, _ in LINE.findall(messages[-1]["content"])]
    if rows:
        await tools["write"](path=f"out/{member}.tsv", content="\n".join(rows))
    return "STATUS: DONE"


async def obliging_worker(messages: list[dict], tools: dict) -> str:
    """Always produces a name: the first one in its notes."""
    member = member_of(messages)
    pairs = await _notes(tools, member)
    rows = [f"{key}\t{pairs[0][1]}" for key, _ in LINE.findall(messages[-1]["content"])]
    if rows:
        await tools["write"](path=f"out/{member}.tsv", content="\n".join(rows))
    return "STATUS: DONE"


SWITCHBOARD_WORKERS = {
    **WORKER_PARTNERS,
    "oracle": oracle_worker,
    "disown": disowning_worker,
    "oblige": obliging_worker,
}


# ------------------------------------------------------------------ the family


class Switchboard(Swarm):
    name = "switchboard"
    KEY = QKEY
    garbles = False
    lead_files = "  PROFILES.md          what kind of fact each desk has (read-only)\n"
    lead_notes = (
        "The members are desks. Follow the question one step at a time: each step is one kind of fact, and "
        "the answer of a step is what you ask about in the next. Write each question on its own line as "
        "`q1: <question>`, with a new key for every question you send, and name one entity in it, spelled as "
        "you received it. When several desks could hold a fact, one of them will answer NOT_MINE: that is a "
        "good answer, not a failure."
    )
    lead_blocked = "not used here"
    answer = "<the name or code the question asks for>"
    worker_files = "  private/{member}/notes.md   your desk's notes; only you can read them\n  PROFILES.md          what kind of fact each desk has\n"
    worker_notes = (
        "Your brief lists questions as `q1: <question>` lines. Answer each from your notes alone, with one "
        "`q1<TAB>answer` row: the name (or code) your notes give, spelled as in your notes. If your notes say "
        "nothing about what is asked, the answer is NOT_MINE. Never give a name because it looks likely: a "
        "wrong name sends the whole team down a wrong path, NOT_MINE sends the question to the right desk."
    )
    worker_done = "every question of the brief has its row"
    worker_blocked = None
    fields = {
        "members": "the desks",
        "kinds": "{desk: the kind of fact it has}",
        "notes": "{desk: [[entity, entity], ...]}",
        "chain": "the entities from the question's start to its answer",
        "route": "the kinds of fact the question follows",
        "answer": "the last entity of the chain",
    }

    @classmethod
    def world(cls, rng: random.Random, level: int) -> dict:
        p = LEVELS[level]
        people = [f"{a} {b}" for a, b in zip(rng.sample(FIRST, 12), rng.sample(LAST, 12))]
        pools = [people, rng.sample(PROJECTS, 18), rng.sample(TOWNS, 18), rng.sample(DEPOTS, 18),
                 [str(n) for n in rng.sample(range(1000, 10000), 18)]]  # fmt: skip
        start = rng.randint(0, len(RELATIONS) - p["hops"])
        route = list(range(start, start + p["hops"]))
        chain = [pools[start].pop()] + [pools[i + 1].pop() for i in route]
        split = set(rng.sample(route, min(p["split"], len(route))))
        desks = rng.sample(SITES, len(route) + len(split))
        kinds, notes = {}, {}
        for hop, relation in enumerate(route):
            shards = [desks.pop() for _ in range(2 if relation in split else 1)]
            pairs = [[chain[hop], chain[hop + 1]]]
            pairs += [[pools[relation].pop(), pools[relation + 1].pop()] for _ in range(rng.randint(*p["facts"]) - 1)]
            rng.shuffle(pairs)
            for i, desk in enumerate(shards):
                kinds[desk], notes[desk] = RELATIONS[relation][0], pairs[i :: len(shards)]
        members = sorted(kinds)
        phrase = chain[0]
        for relation in route:
            phrase = RELATIONS[relation][2].format(x=phrase)
        row = {"level": level, "members": members, "kinds": kinds, "notes": notes, "chain": chain}
        row.update(route=[RELATIONS[r][0] for r in route], phrase=phrase, answer=chain[-1], garble="")
        row["fault"] = rng.choice(members) if rng.random() < p["fault"] else ""
        row["par"] = len(members) + bool(row["fault"])
        return row

    def partners(self):
        return {
            "lead": {
                **LEAD_PARTNERS,
                "oracle": oracle_lead,
                "guess": lambda messages: "ANSWER: 1000",
                "one_hop": one_hop_lead,
                "vague": vague_lead,
            },
            "worker": dict(SWITCHBOARD_WORKERS),
            "peer": dict(SWITCHBOARD_WORKERS),
        }

    def files(self, row: dict) -> dict[str, str]:
        profile = {kind: text for kind, _, _, _, text in RELATIONS}
        profiles = "\n".join(f"{desk}: knows {profile[row['kinds'][desk]]}, for part of the records" for desk in row["members"])
        return {"GOAL.md": GOAL.format(phrase=row["phrase"]), "PROFILES.md": profiles}

    def private(self, row: dict, member: str) -> dict[str, str]:
        sentence = next(s for kind, s, _, _, _ in RELATIONS if kind == row["kinds"][member])
        return {"notes.md": "\n".join(sentence.format(a=a, b=b) for a, b in row["notes"][member])}

    def lint(self, row, ws, member, key, value, rows) -> str:
        if not QKEY.fullmatch(key):
            raise Refused("a row's key is the question's key, such as q1.")
        mine = {e.lower(): e for pair in row["notes"][member] for e in pair}
        if value.upper() == NOT_MINE:
            return NOT_MINE
        if value.lower() not in mine:
            raise Refused("an answer is a name or code from your own notes, spelled as there, or NOT_MINE.")
        return mine[value.lower()]

    def brief_keys(self, row, member, brief) -> list[str]:
        return [key for key, _ in LINE.findall(brief)]

    def verdict(self, row, ws, member, brief, view):
        lines = [(key, named(text, entities(row))) for key, text in LINE.findall(brief)]
        lines = [(key, found[0]) for key, found in lines if len(found) == 1]  # one entity: a question with a gold
        if not lines:
            return ("unclear", set(), True)
        fresh = [(key, entity) for key, entity in lines if key not in view["had"] or key in view["wrote"]]
        if not fresh:
            return None
        mine = ws.out[member]
        return ("done", set(), all(mine.get(key) == partner_of(row, member, entity) for key, entity in fresh))

    def grade(self, row, ws, answer) -> int:
        if not answer or answer.lower() == "unknown":
            return 0
        return 1 if answer.lower() == row["answer"].lower() else -1

    def least(self, row) -> int:
        return len(row["route"])

    def progress(self, row, ws) -> float:
        published = {v for rows in ws.out.values() for v in rows.values()}
        return sum(e in published for e in row["chain"][1:]) / (len(row["chain"]) - 1)
