#!/usr/bin/env bash
# Harbor task-format conformance on a real Docker host (no GPU needed but for the opt-in rl part): fetch a small sample of every pool of a task
# inventory, run each task's oracle / nop check (pgs harbor check), and report per pool. Written for a shared machine
# with little disk: a free-space guard before every pool, prebuilt images over a size limit skipped, and every image
# this script pulled or built removed after its pool (images other jobs use are never forced out).
#
#   PGS_PY=/path/to/venv/bin/python PGS_SRC=/path/to/palingenesis/src bash scripts/gpu_checks/harbor_conformance.sh [WORK]
#
# Every result is a JSON line {"check": ..., "status": "PASS" | "FAIL" | "SKIP" | "INFO", ...} on stdout, also
# collected in $WORK/results.jsonl; the exit code is 1 if any check failed. Everything is written inside WORK (default:
# a new directory under /tmp).
#
#   unit             the Docker tests of tests/test_harbor_format.py and tests/test_harbor.py (real containers:
#                    shared / separate verifiers, users, network modes with an allowlist, multi-step, artifacts)
#   sessions         tests/test_harbor_docker_sessions.py (a two-step task with fresh and with continued sessions,
#                    MCP servers as Compose sidecars on streamable-http and sse plus a stdio server, reached through
#                    the task's network with and without egress control, skills listed and readable, a registry
#                    fetch from a local Git repository then its oracle / nop check) and the CPU tests of
#                    test_harbor_steps.py, test_harbor_mcp.py, test_harbor_sources.py; its images are removed after
#   rl               (only with RL_MODEL) a 2-step pgs rl run of the harbor_steps scenario on two generated
#                    two-step tasks: PASS when it trains and the rollout dumps hold one trajectory per step
#   fetch            pgs harbor fetch of PER_POOL tasks per pool (restricted rows included: this checks the format,
#                    it does not train on them)
#   pool/<name>      pgs harbor check of that pool's tasks: PASS when every checked task is valid (oracle 1, nop < 1);
#                    the per-task results are in $WORK/check_<name>.json, the resolved plan of each task in
#                    $WORK/inspect_<name>.jsonl
#   cleanup          the images removed, the free space left
#
# Options (environment):
#   DATASET=harness-hub/UltraTerminal   the inventory (a Hub dataset id or a local .jsonl)
#   PER_POOL=3  SEED=0  POOLS=""        tasks per pool, sample seed, pools to check (default: every pool)
#   MAX_IMAGE_GB=8                      skip tasks whose prebuilt image is larger than this to download (compressed)
#   MIN_FREE_GB=40                      stop before a pool when Docker's data root has less free space
#   WORKERS=2                           checks at once (each runs up to two containers)
#   AGENT_NETWORK=""                    e.g. no-network: check the tasks with the agent offline
#   SHARED_VERIFIER=task                or isolated (grade shared-verifier tasks in a fresh container)
#   SKIP=""                             parts to leave out: "unit", "sessions", "fetch" (also skips the pools)
#   UNIT_MIN_FREE_GB=3                  skip unit / sessions / rl below this much free space on Docker's data root
#   RL_MODEL=""                         a small chat model (Hub id or path) for the rl part; RL_BACKEND=vllm (or hf)
set -uo pipefail

: "${PGS_PY:?set PGS_PY to the python of an environment with the palingenesis dependencies}"
: "${PGS_SRC:?set PGS_SRC to palingenesis/src}"
WORK="${1:-$(mktemp -d /tmp/pgs_harbor.XXXXXX)}"
mkdir -p "$WORK"
DATASET="${DATASET:-harness-hub/UltraTerminal}"
PER_POOL="${PER_POOL:-3}"
SEED="${SEED:-0}"
POOLS="${POOLS:-}"
MAX_IMAGE_GB="${MAX_IMAGE_GB:-8}"
MIN_FREE_GB="${MIN_FREE_GB:-40}"
WORKERS="${WORKERS:-2}"
AGENT_NETWORK="${AGENT_NETWORK:-}"
SHARED_VERIFIER="${SHARED_VERIFIER:-task}"
SKIP="${SKIP:-}"
UNIT_MIN_FREE_GB="${UNIT_MIN_FREE_GB:-3}"
RL_MODEL="${RL_MODEL:-}"
RL_BACKEND="${RL_BACKEND:-vllm}"
export PYTHONPATH="$PGS_SRC${PYTHONPATH:+:$PYTHONPATH}"
RESULTS="$WORK/results.jsonl"
: >"$RESULTS"
FAILED=0

emit() {  # emit CHECK STATUS JSON-FIELDS
  local line="{\"check\": \"$1\", \"status\": \"$2\"${3:+, $3}}"
  echo "$line" | tee -a "$RESULTS"
  [ "$2" = FAIL ] && FAILED=1
  return 0
}

free_gb() {  # free space (GiB) where Docker keeps its images
  local root
  root="$(docker info -f '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)"
  while [ ! -e "$root" ] || ! df -Pk "$root" >/dev/null 2>&1; do root="$(dirname "$root")"; done
  df -Pk "$root" | awk 'NR == 2 {printf "%d", $4 / 1048576}'
}

if ! docker info >/dev/null 2>&1; then
  emit docker FAIL '"error": "docker is not available to this user"'
  exit 1
fi
EGRESS_BEFORE="$(docker images -q 'pgs-harbor-egress' | sort -u)"
IMAGES_BEFORE="$(docker images --format '{{.ID}}' | sort -u)"
TESTS="$(cd "$PGS_SRC/.." && pwd)/tests"

BRIDGE_IMAGE="$("$PGS_PY" -c 'from palingenesis.rl.envs.harbor_mcp import BRIDGE_IMAGE; print(BRIDGE_IMAGE)')"
BRIDGE_BEFORE=0
docker image inspect "$BRIDGE_IMAGE" >/dev/null 2>&1 && BRIDGE_BEFORE=1

remove_new_images() {  # images that appeared since the start and that these tests make (never forced)
  docker images --format '{{.ID}} {{.Repository}}:{{.Tag}}' | while read -r id ref; do
    echo "$IMAGES_BEFORE" | grep -qx "$id" && continue
    case "$ref" in
      pgs-harbor*|python:3.12-slim|gogost/gost*) docker image rm "$id" >/dev/null 2>&1 ;;
    esac
  done
  [ "$BRIDGE_BEFORE" = 0 ] && docker image rm "$BRIDGE_IMAGE" >/dev/null 2>&1
  return 0
}
emit start INFO "\"work\": \"$WORK\", \"dataset\": \"$DATASET\", \"free_gb\": $(free_gb)"

# ---------------------------------------------------------------- unit: real-container tests
if [[ " $SKIP " != *" unit "* ]] && [ "$(free_gb)" -lt "$UNIT_MIN_FREE_GB" ]; then
  emit unit SKIP "\"reason\": \"only $(free_gb) GiB free (UNIT_MIN_FREE_GB=$UNIT_MIN_FREE_GB)\""
elif [[ " $SKIP " != *" unit "* ]]; then
  if (cd "$WORK" && "$PGS_PY" -m pytest -q -p no:cacheprovider "$TESTS/test_harbor_format.py" "$TESTS/test_harbor.py" \
      >"$WORK/unit.log" 2>&1); then
    emit unit PASS "\"summary\": \"$(tail -1 "$WORK/unit.log" | tr -d '"')\""
  else
    emit unit FAIL "\"summary\": \"$(tail -1 "$WORK/unit.log" | tr -d '"')\", \"log\": \"$WORK/unit.log\""
  fi
  remove_new_images
fi

# ---------------------------------------------------------------- sessions, MCP, skills, registries (real containers)
if [[ " $SKIP " != *" sessions "* ]]; then
  if [ "$(free_gb)" -lt "$UNIT_MIN_FREE_GB" ]; then
    emit sessions SKIP "\"reason\": \"only $(free_gb) GiB free (UNIT_MIN_FREE_GB=$UNIT_MIN_FREE_GB)\""
  elif (cd "$WORK" && "$PGS_PY" -m pytest -q -p no:cacheprovider -rs "$TESTS/test_harbor_docker_sessions.py" \
      "$TESTS/test_harbor_steps.py" "$TESTS/test_harbor_mcp.py" "$TESTS/test_harbor_sources.py" \
      >"$WORK/sessions.log" 2>&1); then
    if grep -q "docker unavailable" "$WORK/sessions.log"; then
      emit sessions FAIL "\"error\": \"the Docker tests were skipped\", \"log\": \"$WORK/sessions.log\""
    else
      emit sessions PASS "\"summary\": \"$(tail -1 "$WORK/sessions.log" | tr -d '"')\""
    fi
  else
    emit sessions FAIL "\"summary\": \"$(tail -1 "$WORK/sessions.log" | tr -d '"')\", \"log\": \"$WORK/sessions.log\""
  fi
  remove_new_images
fi

# ---------------------------------------------------------------- rl: a short harbor_steps run (opt-in)
if [ -n "$RL_MODEL" ]; then
  if [ "$(free_gb)" -lt "$UNIT_MIN_FREE_GB" ]; then
    emit rl SKIP "\"reason\": \"only $(free_gb) GiB free (UNIT_MIN_FREE_GB=$UNIT_MIN_FREE_GB)\""
  else
    "$PGS_PY" - "$WORK/rl" "$RL_MODEL" "$RL_BACKEND" <<'EOF'
import json, sys
from pathlib import Path
work, model, backend = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
for i in range(2):  # two-step tasks: write a file per step; each step's tests check it
    root = work / "tasks" / f"two_step_{i}"
    (root / "environment").mkdir(parents=True, exist_ok=True)
    (root / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\nWORKDIR /app\n")
    (root / "tests").mkdir(exist_ok=True)
    (root / "tests" / "test.sh").write_text("#!/bin/bash\necho 0 > /logs/verifier/reward.txt\n")
    (root / "task.toml").write_text('schema_version = "1.4"\nmulti_step_reward_strategy = "mean"\n'
                                    '[environment]\nnetwork_mode = "no-network"\n'
                                    '[[steps]]\nname = "one"\n[[steps]]\nname = "two"\n')
    for step, word in (("one", f"alpha{i}"), ("two", f"beta{i}")):
        d = root / "steps" / step
        (d / "tests").mkdir(parents=True, exist_ok=True)
        (d / "solution").mkdir(exist_ok=True)
        (d / "instruction.md").write_text(f"Create the file /app/{step}.txt containing the word {word}.")
        (d / "tests" / "test.sh").write_text(f"#!/bin/bash\ngrep -qx {word} /app/{step}.txt && echo 1 > "
                                             "/logs/verifier/reward.txt || echo 0 > /logs/verifier/reward.txt\n")
        (d / "solution" / "solve.sh").write_text(f"#!/bin/bash\necho {word} > /app/{step}.txt\n")
config = {
    "model": {"policy": model, "chat_template_kwargs": {"enable_thinking": False}},
    "data": {"dataset": str(work / "rows.jsonl"), "prompt_field": "messages"},
    "scenario": {"type": "harbor_steps", "timeout": 1800, "args": {"max_turns": 6, "max_concurrent": 8}},
    "roles": {"agent": {"max_completion_tokens": 2048}},
    "rollout": {"backend": backend, "batch_prompts": 2, "group_size": 4, "max_new_tokens": 512,
                "max_model_len": 8192, "gpu_memory_utilization": 0.3, "max_refill": 8},
    "loss": {"advantage_std": "role", "advantage_std_floor": 0.05},
    "train": {"output_dir": str(work / "run"), "steps": 2, "learning_rate": 1.0e-6},
    "logging": {"dump_trajectories": 2},
}
(work / "rl.yaml").write_text(json.dumps(config, indent=1))  # JSON is YAML
EOF
    if "$PGS_PY" -m palingenesis.rl.envs.harbor check "$WORK/rl/tasks" --json >"$WORK/rl/check.json" 2>"$WORK/rl/check.log" \
       && "$PGS_PY" -m palingenesis.rl.envs.harbor rows "$WORK/rl/tasks" "$WORK/rl/rows.jsonl" >/dev/null \
       && "$PGS_PY" -m palingenesis.rl.trainer --config "$WORK/rl/rl.yaml" >"$WORK/rl/train.log" 2>&1; then
      if "$PGS_PY" - "$WORK/rl/run" <<'EOF'
import sys
from palingenesis.rollouts import read_records
records = list(read_records(f"{sys.argv[1]}/rollouts"))
sessions = {str(r.get("session", "")).split("#")[0] for r in records}
sys.exit(0 if records and {"agent.one", "agent.two"} <= sessions else 1)
EOF
      then
        emit rl PASS "\"log\": \"$WORK/rl/train.log\""
      else
        emit rl FAIL "\"error\": \"no per-step trajectories in the dumps\", \"log\": \"$WORK/rl/train.log\""
      fi
    else
      emit rl FAIL "\"log\": \"$WORK/rl/train.log\", \"check\": \"$WORK/rl/check.json\""
    fi
    remove_new_images
  fi
fi

if [[ " $SKIP " == *" fetch "* ]]; then  # the inventory part needs the Hub and much more disk
  LEFT="$(docker ps -aq --filter label=palingenesis.harbor.owner | wc -l | tr -d ' ')"
  emit cleanup INFO "\"free_gb\": $(free_gb), \"harbor_containers_left\": $LEFT"
  exit $FAILED
fi

# ---------------------------------------------------------------- fetch a sample per pool
FETCH=(-m palingenesis.rl.envs.harbor fetch "$DATASET" --out "$WORK/tasks" --per-pool "$PER_POOL" --seed "$SEED"
       --include-restricted --workers 4)
for p in $POOLS; do FETCH+=(--pool "$p"); done
if "$PGS_PY" "${FETCH[@]}" >"$WORK/fetch.log" 2>&1; then
  emit fetch PASS "\"tasks\": $(ls -d "$WORK"/tasks/*/ 2>/dev/null | grep -vc '/licenses/$')"
else
  emit fetch FAIL "\"log\": \"$WORK/fetch.log\""
fi

# group the fetched tasks by pool (one directory of links per pool)
"$PGS_PY" - "$WORK" <<'EOF'
import json, os, sys
from pathlib import Path
work = Path(sys.argv[1])
for d in sorted((work / "tasks").iterdir()):
    record = d / ".pgs-fetch.json"
    if record.is_file():
        pool = json.loads(record.read_text()).get("pool") or "default"
        link = work / "pools" / pool / d.name
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            os.symlink(d, link)
EOF

# ---------------------------------------------------------------- check every pool
CHECK_OPTS=(--workers "$WORKERS" --json --cleanup-images --max-image-gb "$MAX_IMAGE_GB" --shared-verifier "$SHARED_VERIFIER")
[ -n "$AGENT_NETWORK" ] && CHECK_OPTS+=(--agent-network "$AGENT_NETWORK")
for pool_dir in "$WORK"/pools/*/; do
  [ -d "$pool_dir" ] || continue
  pool="$(basename "$pool_dir")"
  free="$(free_gb)"
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    emit "pool/$pool" SKIP "\"reason\": \"only ${free} GiB free (MIN_FREE_GB=$MIN_FREE_GB)\""
    continue
  fi
  : >"$WORK/inspect_$pool.jsonl"
  for t in "$pool_dir"*/; do
    "$PGS_PY" -m palingenesis.rl.envs.harbor inspect "$t" 2>/dev/null | "$PGS_PY" -c \
      'import json,sys; print(json.dumps(json.load(sys.stdin)))' >>"$WORK/inspect_$pool.jsonl" 2>/dev/null
  done
  start=$(date +%s)
  "$PGS_PY" -m palingenesis.rl.envs.harbor check "$pool_dir" "${CHECK_OPTS[@]}" \
    >"$WORK/check_$pool.json" 2>"$WORK/check_$pool.log"
  "$PGS_PY" - "$WORK/check_$pool.json" "$pool" "$(( $(date +%s) - start ))" "$(free_gb)" <<'EOF' | tee -a "$RESULTS"
import json, sys
path, pool, seconds, free = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
try:
    results = json.load(open(path))
except ValueError:
    print(json.dumps({"check": f"pool/{pool}", "status": "FAIL", "error": "no JSON from pgs harbor check"}))
    sys.exit(0)
checked = [r for r in results if not r.get("skipped")]
bad = [r for r in checked if not r.get("valid")]
status = "FAIL" if bad else ("PASS" if checked else "SKIP")
print(json.dumps({
    "check": f"pool/{pool}", "status": status, "tasks": len(results), "valid": len(checked) - len(bad),
    "skipped": [f"{r['task']}: {r['skipped']}" for r in results if r.get("skipped")],
    "invalid": [{k: r.get(k) for k in ("task", "oracle", "nop", "oracle_exit", "oracle_error", "nop_error")} for r in bad],
    "seconds": seconds, "free_gb": free,
}))
EOF
  grep -q "\"check\": \"pool/$pool\", \"status\": \"FAIL\"" "$RESULTS" && FAILED=1
done

# ---------------------------------------------------------------- cleanup
EGRESS_AFTER="$(docker images -q 'pgs-harbor-egress' | sort -u)"
for id in $EGRESS_AFTER; do
  echo "$EGRESS_BEFORE" | grep -qx "$id" || docker image rm "$id" >/dev/null 2>&1
done
LEFT="$(docker ps -aq --filter label=palingenesis.harbor.owner | wc -l | tr -d ' ')"
emit cleanup INFO "\"free_gb\": $(free_gb), \"harbor_containers_left\": $LEFT"
exit $FAILED
