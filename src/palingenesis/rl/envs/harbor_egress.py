"""Egress control for Harbor task containers: network allowlists and per-phase network policies on local Docker.

A task container that needs an allowlist, or a network policy that changes between phases (a public setup, an
allowlisted agent, an offline verifier), joins the network namespace of a small sidecar container
(`docker run --network container:<sidecar>`). The sidecar holds the only network interface and enforces the policy
with nftables: every outgoing TCP connection is redirected to a transparent proxy (gost) that lets through only the
allowlisted destinations, matched on the TLS SNI / HTTP Host name or the IP address; other protocols are rejected,
except DNS to the configured resolvers. The task container gets no capabilities, so not even its root user can change
the rules. `network-policy allow-all | deny-all | allow HOST...` in the sidecar switches the policy at runtime.

This is the same design as Harbor's Docker egress-control sidecar (harbor-framework/harbor,
src/harbor/environments/docker/harbor-docker-egress-control-sidecar, Apache-2.0), from which the scripts below are
adapted, so a policy behaves as it does under Harbor: "no-network" still resolves names (DNS) but connects nowhere,
"allowlist" accepts hostnames, leading wildcards (*.example.com), IP addresses and CIDR ranges. It needs a Linux Docker
host whose kernel has nftables (Docker Desktop's VM has it); the sidecar image is built once from a pinned gost image.
"""

from __future__ import annotations

import hashlib
import shlex
import tempfile
import time
from pathlib import Path
from typing import Callable

from palingenesis.rl.envs.harbor_spec import ALLOWLIST, NO_NETWORK, PUBLIC, NetworkPolicy

GOST_IMAGE = "gogost/gost:3.2.7-nightly.20260602@sha256:afc0137758ab4ce399d47a299f9abbacbf522b52a17e59cbb4b4e7a1a66e9196"
READY_FILE = "/tmp/pgs-egress.ready"

DOCKERFILE = f"""FROM {GOST_IMAGE}
COPY gost.yaml /opt/egress/gost.yaml
COPY --chmod=755 entrypoint.sh /opt/egress/entrypoint.sh
COPY --chmod=755 network-policy /usr/local/bin/network-policy
"""

GOST_YAML = """services:
  - name: transparent-egress
    addr: ":12345"
    bypass: allowlist
    metadata:
      so_mark: 114514
    handler:
      type: red
      metadata:
        sniffing: true
        sniffing.timeout: 5s
        sniffing.fallback: true
    listener:
      type: red
bypasses:
  - name: allowlist
    whitelist: true
    reload: 1s
    file:
      path: /opt/egress/allowlist.txt
"""

ENTRYPOINT = f"""#!/bin/sh
set -eu
READY_FILE={READY_FILE}
cleanup() {{
  rm -f "$READY_FILE"
  nft delete table inet pgs_egress 2>/dev/null || true
}}
: > /opt/egress/allowlist.txt
cleanup
trap cleanup INT TERM EXIT
/bin/gost -C /opt/egress/gost.yaml &
gost_pid="$!"
case "${{EGRESS_INITIAL_MODE:-public}}" in
  public) network-policy allow-all ;;
  no-network) network-policy deny-all ;;
  allowlist)
    set -f
    # shellcheck disable=SC2086
    network-policy allow ${{EGRESS_INITIAL_HOSTS:-}}
    set +f
    ;;
  *) echo "invalid EGRESS_INITIAL_MODE: $EGRESS_INITIAL_MODE" >&2; exit 2 ;;
esac
touch "$READY_FILE"
wait "$gost_pid"
"""

NETWORK_POLICY = r"""#!/bin/sh
set -eu
ALLOWLIST=/opt/egress/allowlist.txt
GOST_PORT=12345
GOST_MARK=114514
TABLE=pgs_egress
RELOAD_WAIT=2

dns_rules() {
  awk -v action="$1" '
    /^nameserver[[:space:]]+/ {
      ns = $2; sub(/%.*/, "", ns)
      if (ns ~ /^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$/) {
        printf "    ip daddr %s udp dport 53 %s\n", ns, action
        printf "    ip daddr %s tcp dport 53 %s\n", ns, action
      } else if (ns ~ /:/) {
        printf "    ip6 daddr %s udp dport 53 %s\n", ns, action
        printf "    ip6 daddr %s tcp dport 53 %s\n", ns, action
      }
    }' /etc/resolv.conf
}

enforce() {
  nft --file - <<EOF
add table inet $TABLE
flush table inet $TABLE
table inet $TABLE {
  chain output {
    type nat hook output priority dstnat; policy accept;
    meta mark $GOST_MARK return
    fib daddr type local return
$(dns_rules return)
    meta l4proto tcp redirect to :$GOST_PORT
  }
  chain egress {
    type filter hook output priority filter; policy accept;
    meta mark $GOST_MARK accept
    fib daddr type local accept
$(dns_rules accept)
    ip protocol icmp accept
    ip6 nexthdr icmpv6 accept
    meta l4proto != tcp reject
  }
}
EOF
}

mkdir -p "$(dirname "$ALLOWLIST")"
touch "$ALLOWLIST"
case "${1:-}" in
  allow-all)
    nft delete table inet "$TABLE" 2>/dev/null || true
    : > "$ALLOWLIST"
    ;;
  deny-all)
    : > "$ALLOWLIST"
    sleep "$RELOAD_WAIT"
    enforce
    ;;
  allow)
    shift
    : > "$ALLOWLIST"
    for item in "$@"; do
      [ -n "$item" ] && printf '%s\n' "$item" >> "$ALLOWLIST"
    done
    sleep "$RELOAD_WAIT"
    enforce
    ;;
  show)
    if nft list table inet "$TABLE" >/dev/null 2>&1; then echo "controlled"; else echo "allow-all"; fi
    cat "$ALLOWLIST"
    ;;
  *)
    echo "usage: network-policy allow-all | deny-all | allow [HOST...] | show" >&2
    exit 2
    ;;
esac
"""

FILES = {"Dockerfile": DOCKERFILE, "gost.yaml": GOST_YAML, "entrypoint.sh": ENTRYPOINT, "network-policy": NETWORK_POLICY}
IMAGE = "pgs-harbor-egress:" + hashlib.sha256("\0".join(f"{k}\0{v}" for k, v in sorted(FILES.items())).encode()).hexdigest()[:12]

Docker = Callable[..., "object"]  # harbor._docker


def ensure_image(docker: Docker, timeout: float = 900) -> str:
    """Build the sidecar image once (pulls the pinned gost image); returns its tag."""
    if docker("image", "inspect", IMAGE, check=False).returncode == 0:
        return IMAGE
    with tempfile.TemporaryDirectory(prefix="pgs-egress-") as ctx:
        for name, text in FILES.items():
            Path(ctx, name).write_text(text)
        r = docker("build", "-q", "-t", IMAGE, ctx, check=False, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"could not build the egress-control image: {r.stderr.decode(errors='replace')[-600:]}")
    return IMAGE


def policy_args(policy: NetworkPolicy) -> list[str]:
    """The network-policy command for a policy."""
    if policy.mode == PUBLIC:
        return ["allow-all"]
    if policy.mode == NO_NETWORK:
        return ["deny-all"]
    if policy.mode == ALLOWLIST:
        return ["allow", *policy.hosts]
    raise ValueError(policy.mode)


def run_args(name: str, label: str, policy: NetworkPolicy, image: str = IMAGE) -> list[str]:
    """`docker run` arguments of a sidecar starting with this policy."""
    return [
        "run",
        "-d",
        "--name",
        name,
        "--label",
        label,
        "--init",
        "--cap-add",
        "NET_ADMIN",
        "--cap-add",
        "NET_RAW",
        "--memory",
        "256m",
        "--cpus",
        "0.5",
        "-e",
        f"EGRESS_INITIAL_MODE={policy.mode}",
        "-e",
        "EGRESS_INITIAL_HOSTS=" + " ".join(policy.hosts),
        "--entrypoint",
        "/opt/egress/entrypoint.sh",
        image,
    ]


def wait_ready(docker: Docker, name: str, timeout: float = 60) -> None:
    """Until the initial policy is enforced (the entrypoint touches READY_FILE after applying it)."""
    deadline, last = time.monotonic() + timeout, ""
    while time.monotonic() < deadline:
        r = docker("exec", name, "test", "-f", READY_FILE, check=False, timeout=15)
        if r.returncode == 0:
            return
        last = (r.stderr or b"").decode(errors="replace")[-300:]
        state = docker("inspect", "-f", "{{.State.Running}}", name, check=False, timeout=15)
        if state.stdout.strip() == b"false":
            logs = docker("logs", "--tail", "20", name, check=False, timeout=15)
            raise RuntimeError(
                "the egress-control sidecar exited (allowlists and per-phase network policies need nftables in the "
                f"Docker host's kernel): {(logs.stdout + logs.stderr).decode(errors='replace')[-600:]}"
            )
        time.sleep(0.5)
    raise RuntimeError(f"the egress-control sidecar {name} was not ready after {timeout:g} s: {last}")


def apply(docker: Docker, name: str, policy: NetworkPolicy, timeout: float = 60) -> None:
    """Switch a running sidecar's policy (takes about 2 s for deny-all / allow: the proxy reloads its list first)."""
    r = docker("exec", name, "network-policy", *policy_args(policy), check=False, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(
            f"could not apply network policy {policy.describe()} ({shlex.join(policy_args(policy))}): "
            f"{r.stderr.decode(errors='replace')[-400:]}"
        )
