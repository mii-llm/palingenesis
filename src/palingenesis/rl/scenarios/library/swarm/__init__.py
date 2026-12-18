"""Swarm environments for palingenesis multi-agent RL: one harness, five task families.

Built-in scenario names:
    scenario.type: "swarm" | "foundry" | "sweep" | "channels" | "witness" | "switchboard"
"""

from .channels import Channels
from .foundry import Foundry
from .harness import Swarm, Workspace
from .mix import FAMILIES, Mix
from .sweep import Sweep
from .switchboard import Switchboard
from .witness import Witness

__all__ = ["Channels", "FAMILIES", "Foundry", "Mix", "Swarm", "Sweep", "Switchboard", "Witness", "Workspace"]
