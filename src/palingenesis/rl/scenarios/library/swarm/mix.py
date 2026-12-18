"""swarm: all the families in one run. A row says which family it belongs to; the roles, the protocol and the reward
components are the same in every one, so one policy is trained on the invariant part across different worlds.

    scenario: {type: "swarm.mix:Mix", args: {families: [foundry, sweep, channels, witness, switchboard]}}

`pgs scenario generate swarm.mix:Mix --params '{"families": ["foundry", "sweep"], "levels": {"foundry": [1, 2]}}'`
interleaves the families' rows. Hold a family out of training and evaluate on it: that is the test of whether what
was learned is coordination or one family's arithmetic.
"""

from __future__ import annotations

import inspect

from .channels import Channels
from .foundry import Foundry
from .harness import Swarm
from .sweep import Sweep
from .switchboard import Switchboard
from .witness import Witness

FAMILIES = {cls.name: cls for cls in (Foundry, Sweep, Channels, Witness, Switchboard)}


class Mix(Swarm):
    name = "swarm"

    def __init__(self, weights=None, families=None, **options):
        super().__init__(weights, **options)
        self.families = {name: FAMILIES[name](weights, **options) for name in families or FAMILIES}

    @classmethod
    def generate(cls, n: int, seed: int = 0, levels=None, families=None):
        """`n` rows, the families in turn. `levels`: {family: [levels]} (a family left out uses its own)."""
        names = list(families or FAMILIES)
        share = -(-n // len(names))
        pools = {name: FAMILIES[name].generate(share, seed, (levels or {}).get(name)) for name in names}
        rows = [pools[names[i % len(names)]][i // len(names)] for i in range(n)]
        return [{**row, "scenario": cls.name, "id": f"{cls.name}-{row['id']}"} for row in rows]

    def check_row(self, row: dict) -> list[str]:
        if row.get("family") not in self.families:
            return [f"row {row.get('id')}: family {row.get('family')!r} is not one of {sorted(self.families)}"]
        return self.families[row["family"]].check_row(row)

    async def run(self, episode, row: dict) -> None:
        await self.families[row["family"]].run(episode, row)

    def partners(self):
        """The scripted partners every family has, each playing its family's version on the row it is given."""
        tables = {name: family.partners() for name, family in self.families.items()}

        def shared(role: str, name: str):
            async def partner(messages, tools, row):
                play = tables[row["family"]][role][name]
                takes_tools = len(inspect.signature(play).parameters) >= 2
                reply = play(messages, tools) if takes_tools else play(messages)
                return await reply if inspect.isawaitable(reply) else reply

            return partner

        common = {role: set.intersection(*(set(t[role]) for t in tables.values())) for role in self.roles}
        return {role: {name: shared(role, name) for name in sorted(names)} for role, names in common.items()}
