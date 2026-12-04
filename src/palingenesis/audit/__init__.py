"""Trajectory audit: what an RL or distillation run's policy did, beyond its reward curve.

A reward says what changed in the outcome; it cannot say how. Two rollouts can earn the same reward with 10 searches
or with 100, a loop costs nothing until it eats the budget, and a verifier can pay for a wrong answer. The audit works
on two levels:

1. Metrics over training: per-trajectory signals (loops in the text, the reasoning and the tool calls; calls that
   bring no new information; failures retried unchanged; turns that do nothing; how episodes end), followed over
   steps, with tests for a share that rises, a length that grows, a reward that stays flat.
2. Trajectories to read, picked by reason: suspicious successes, tasks that flip from failing to solved (and back)
   across steps or checkpoints, looping groups that carry no gradient, failures, loops, unproductive tool use, the
   long tail, and a random control sample. Each comes with its evidence, and the run's symptoms come with hypotheses
   about where to look (training, data, environment / verifier, policy / prompt / tools, infrastructure).

    pgs audit outputs/rl                          # a run's dumps (logging.dump_trajectories) and its eval_tasks
    pgs audit eval/step100 eval/step200           # two `pgs eval` outputs: checkpoints compared on the same items
    pgs audit outputs/rl --out outputs/rl/audit   # + the audit packet (Markdown cases, AGENT_AUDIT.md)
    pgs audit outputs/rl --wandb my-project       # + an audit run in wandb: the cases as a table to read in place
    pgs audit outputs/rl --trackio my-project     # + an audit run in trackio: the cases as traces

In Python:

    from palingenesis.audit import Options, discover, run_audit, write_packet
    result = run_audit(discover(["outputs/rl"]), Options(per_kind=8))
    write_packet(result, "outputs/rl/audit")

Signals, selectors, hypothesis rules and sources are registries (palingenesis.audit.registry): a plugin adds its own
(`--plugin module_or_file.py`, or the `palingenesis.audit` entry point group).

The idea of reading trajectories on these two levels follows "RL Training Notes (1): A Practical Guide to Reading
Trajectories" (kokolerk.github.io/blog/rl-trajectory-audit); the signals, thresholds and tests are this package's.
"""

from palingenesis.audit.core import AuditResult, Options, Row, load, run_audit
from palingenesis.audit.messages import to_messages
from palingenesis.audit.packet import write_packet
from palingenesis.audit.registry import hypothesis, load_plugin, register_selector, register_signal, register_source
from palingenesis.audit.report import print_report, to_dict
from palingenesis.audit.sources import DumpSource, EvalSource, Source, discover
from palingenesis.audit.view import Call, Trajectory, Turn, from_dump, from_eval_sample, from_messages

__all__ = [
    "AuditResult",
    "Call",
    "DumpSource",
    "EvalSource",
    "Options",
    "Row",
    "Source",
    "Trajectory",
    "Turn",
    "discover",
    "from_dump",
    "from_eval_sample",
    "from_messages",
    "hypothesis",
    "load",
    "load_plugin",
    "print_report",
    "register_selector",
    "register_signal",
    "register_source",
    "run_audit",
    "to_dict",
    "to_messages",
    "write_packet",
]
