#!/usr/bin/env bash
# Harbor task-format conformance on a real Docker host (no GPU needed): fetch a small sample of every pool of a task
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
#   SKIP=""                             parts to leave out: "unit"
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
emit start INFO "\"work\": \"$WORK\", \"dataset\": \"$DATASET\", \"free_gb\": $(free_gb)"

# ---------------------------------------------------------------- unit: real-container tests
if [[ " $SKIP " != *" unit "* ]]; then
  TESTS="$(cd "$PGS_SRC/.." && pwd)/tests"
  if (cd "$WORK" && "$PGS_PY" -m pytest -q -p no:cacheprovider "$TESTS/test_harbor_format.py" "$TESTS/test_harbor.py" \
      >"$WORK/unit.log" 2>&1); then
    emit unit PASS "\"summary\": \"$(tail -1 "$WORK/unit.log" | tr -d '"')\""
  else
    emit unit FAIL "\"summary\": \"$(tail -1 "$WORK/unit.log" | tr -d '"')\", \"log\": \"$WORK/unit.log\""
  fi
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
