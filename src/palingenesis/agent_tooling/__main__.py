"""Entry point: python -m palingenesis.agent_tooling <command>

Dispatches to the appropriate diagnostic tool.
"""

import sys

TOOLS = {
    "diagnose": "palingenesis.agent_tooling.diagnose",
    "inspect_batch": "palingenesis.agent_tooling.inspect_batch",
    "validate_masking": "palingenesis.agent_tooling.validate_masking",
    "check_loss": "palingenesis.agent_tooling.check_loss",
    "check_gradients": "palingenesis.agent_tooling.check_gradients",
    "profile_memory": "palingenesis.agent_tooling.profile_memory",
    "monitor_run": "palingenesis.agent_tooling.monitor_run",
    "rollouts": "palingenesis.agent_tooling.rollouts",
    "compare": "palingenesis.agent_tooling.compare",
}

HELP = """
palingenesis diagnostic tools

Usage:
    python -m palingenesis.agent_tooling <tool> [args...]

Available tools:
    diagnose          All-in-one health check (pre/post/full)
    inspect_batch     Visualize tokenization + masking (colored terminal)
    validate_masking  Verify assistant-only masking across N samples
    check_loss        Analyze loss curves for anomalies
    check_gradients   Per-layer gradient norm analysis (needs GPU)
    profile_memory    Estimate peak GPU memory from config
    monitor_run       Monitor active training from log output
    rollouts          Read RL / distillation rollout dumps (finish reasons, tool errors, loops, worst)
    compare           Evaluation results with intervals; paired tests between two checkpoints (pass@k)

Examples:
    python -m palingenesis.agent_tooling diagnose --config configs/llama3_8b.yaml --mode pre
    python -m palingenesis.agent_tooling check_loss --log_file train.log
    python -m palingenesis.agent_tooling profile_memory --config configs/long_context.yaml
"""


def main():
    from palingenesis import terminal

    sys.argv[1:] = terminal.take_plain_flag(sys.argv[1:])
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(HELP)
        sys.exit(0)

    tool = sys.argv[1]
    if tool not in TOOLS:
        print(f"Unknown tool: {tool}")
        print(f"Available: {', '.join(TOOLS.keys())}")
        sys.exit(1)

    # Remove the tool name from argv so argparse in the tool sees correct args
    sys.argv = [sys.argv[0] + " " + tool] + sys.argv[2:]

    # Import and run
    import importlib

    module = importlib.import_module(TOOLS[tool])
    code = module.main()
    if isinstance(code, int):
        sys.exit(code)


if __name__ == "__main__":
    main()
