"""Harbor's own distribution formats for `pgs harbor fetch`: Harbor Hub packages, registry.json registries, dataset.toml
manifests and Git repositories of tasks.

Every source becomes rows for harbor_fetch's selection and fetching (one per task, with a "harbor_source" entry saying
how to get it); this module resolves the sources and materialises one task directory. Semantics follow harbor @86f2367
(docs: datasets/*, harbor-hub/download, news/harbor-registry; code: src/harbor/registry/client/*.py,
src/harbor/tasks/client.py, src/harbor/models/dataset/manifest.py, src/harbor/publisher/packager.py):

  hub:ORG/NAME[@REF]       a Harbor Hub package. REF is a tag ("latest" by default), a revision number or a digest
                           "sha256:<hex>". A dataset version lists its tasks, each pinned to a content hash; a task
                           package is one task. Archives come from the storage URL the API grants (HTTPS only, the
                           Hub credential never sent there), their size is checked against the grant, they are
                           extracted with the "data" tar filter, and the task's content hash (sha256 over
                           "<path>\\0<sha256 of the file>\\n" of its files, sorted by path: Packager.compute_content_hash)
                           must equal the pinned one. A dataset version that lists tasks the caller cannot see is
                           refused, as Harbor refuses it.
  dataset.toml             a local manifest: [[tasks]] name = "org/name", digest = "sha256:<hex>", fetched from the Hub
                           and verified the same way ([[files]], e.g. metric.py, are not tasks and are skipped).
  registry:NAME[@VERSION]  a dataset of a registry.json (a JSON array of {name, version, description, tasks: [{name,
                           git_url, git_commit_id, path}], metrics}): --registry-path FILE or --registry-url URL
                           (default: Harbor's public registry). Without @VERSION Harbor's choice: "head", else the
                           highest PEP 440 version, else the last in lexical order. Tasks with a git_url are fetched
                           from Git at their commit; tasks without one are paths next to a local registry file.
  git:URL[@REF]            a Git repository (GitHub, GitLab, Hugging Face or any URL git can clone; ORG/REPO means
                           GitHub; .../tree/REF/SUBDIR selects a subdirectory): --path DIR (default "tasks") is a
                           directory of tasks, or --name DATASET[@VERSION] selects a dataset of the repository's
                           registry.json (--registry-path inside the repository). Omitted git_url / git_commit_id of
                           that registry's tasks are the repository and its resolved commit, as in Harbor.

Git checkouts are sparse (only the tasks' paths), shallow, pinned to the commit when one is given (else the default
branch's head, whose commit is recorded; --require-pinned refuses such rows), with Git LFS files pulled when git-lfs is
installed. A task tree is copied with its links checked: absolute links and links leaving the task are refused, links
inside it are materialised.

Credentials: the Hub API key is read from HARBOR_API_KEY (public packages need none), Git uses the credentials of the
environment (SSH keys, credential helpers); neither is logged or written to a record.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tarfile
import tempfile
import tomllib
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

logger = logging.getLogger(__name__)

HUB_API = "https://api.harborframework.com/functions/v1/api"  # harbor_client.validation.DEFAULT_BASE_URL
HUB_API_VERSION = "2026-09-10.preview"  # the Harbor-API-Version header of harbor-framework-client 0.3
REGISTRY_URL = "https://raw.githubusercontent.com/laude-institute/harbor/main/registry.json"  # Harbor's default
ARCHIVE_LIMIT = 2 << 30
_NAME = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*/[a-zA-Z0-9][a-zA-Z0-9._-]*$")  # harbor.constants.ORG_NAME_PATTERN
_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_COMMIT = re.compile(r"^[0-9a-fA-F]{40}$|^[0-9a-fA-F]{64}$")


class SourceError(ValueError):
    """A source that cannot be resolved or a download that fails its checks."""


# ------------------------------------------------------------------ content hashes


def content_hash(task_dir: Path) -> str:
    """Harbor's task content hash (src/harbor/publisher/packager.py, compute_content_hash) over every file of a task
    directory, as a downloaded package holds exactly the published files."""
    outer = hashlib.sha256()
    files = sorted((p for p in task_dir.rglob("*") if p.is_file()), key=lambda p: p.relative_to(task_dir).as_posix())
    for f in files:
        h = hashlib.sha256()
        with open(f, "rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                h.update(chunk)
        outer.update(f"{f.relative_to(task_dir).as_posix()}\0{h.hexdigest()}\n".encode())
    return outer.hexdigest()


def _hex(digest: str) -> str:
    return str(digest).removeprefix("sha256:").lower()


# ------------------------------------------------------------------ Harbor Hub


class Hub:
    """The Harbor Hub package API (the endpoints of harbor-framework-client: packages.getVersionManifest,
    packages.downloadArchive). base: HARBOR_API_BASE_URL or the public API; the key: HARBOR_API_KEY, if set."""

    def __init__(self, base: str | None = None):
        self.base = (base or os.environ.get("HARBOR_API_BASE_URL") or HUB_API).rstrip("/")

    def _get_json(self, path: str, query: dict | None = None) -> Any:
        url = self.base + path + (("?" + urllib.parse.urlencode(query)) if query else "")
        headers = {"Harbor-API-Version": HUB_API_VERSION, "Accept": "application/json"}
        key = os.environ.get("HARBOR_API_KEY", "").strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = json.loads(e.read() or b"{}").get("detail") or ""
            except ValueError:
                pass
            if e.code == 404:
                raise SourceError(f"not found on the Hub: {path}" + (f" ({detail})" if detail else "")) from None
            if e.code in (401, 403):
                raise SourceError(f"the Hub refused access to {path} (set HARBOR_API_KEY for private packages)") from None
            raise SourceError(f"the Hub answered {e.code} for {path}" + (f": {detail}" if detail else "")) from None
        except (urllib.error.URLError, OSError) as e:
            raise SourceError(f"cannot reach the Hub at {self.base}: {e}") from None

    def manifest(self, org: str, name: str, ref: str) -> dict:
        quote = urllib.parse.quote
        return self._get_json(f"/v1/packages/{quote(org)}/{quote(name)}/versions/{quote(ref, safe='')}/manifest")

    def download_task(self, version_id: str, dest: Path, dataset_version_id: str | None = None) -> None:
        """A task version's archive (dist.tar.gz) to dest, through the storage grant the API returns."""
        query = {"dataset_version_id": dataset_version_id} if dataset_version_id else None
        grant = self._get_json(f"/v1/packages/versions/{urllib.parse.quote(version_id)}/archive", query)
        if grant.get("protocol") != "http" or grant.get("method") != "GET":
            raise SourceError("the Hub granted an unsupported transfer protocol or method")
        url = str(grant.get("url") or "")
        parts = urllib.parse.urlsplit(url)
        loopback = parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")
        if (parts.scheme != "https" and not loopback) or parts.username or parts.password or parts.fragment:
            raise SourceError("the Hub granted a storage URL that is not HTTPS")
        # only the grant's own headers: the Hub credential never goes to the storage origin
        request = urllib.request.Request(url, headers={str(k): str(v) for k, v in (grant.get("headers") or {}).items()})
        size = 0
        try:
            with urllib.request.urlopen(request, timeout=300) as response, open(dest, "wb") as out:
                for chunk in iter(lambda: response.read(1 << 20), b""):
                    size += len(chunk)
                    if size > ARCHIVE_LIMIT:
                        raise SourceError(f"the task archive is over {ARCHIVE_LIMIT >> 20} MiB")
                    out.write(chunk)
        except urllib.error.HTTPError as e:
            raise SourceError(f"the storage answered {e.code} for the task archive") from None
        except (urllib.error.URLError, OSError) as e:
            raise SourceError(f"cannot download the task archive: {e}") from None
        expected = grant.get("size_bytes")
        if isinstance(expected, (int, float)) and int(expected) != size:
            raise SourceError(f"the task archive has {size} bytes, the Hub announced {int(expected)}")


def parse_package(text: str) -> tuple[str, str, str]:
    """ORG/NAME[@REF] -> (org, name, ref); REF defaults to "latest"."""
    name, _, ref = text.partition("@")
    if not _NAME.fullmatch(name) or ".." in name:
        raise SourceError(f"a Hub package is ORG/NAME[@REF], not {text!r}")
    org, short = name.split("/")
    return org, short, ref or "latest"


def _metadata_fields(metadata: Any) -> dict:
    """The admissibility fields a task's [metadata] may carry (training_admissible, usage), as row columns."""
    if not isinstance(metadata, dict):
        return {}
    return {k: metadata[k] for k in ("training_admissible", "usage", "license", "source_license") if k in metadata}


def _hub_task_row(org: str, task: dict, dataset: dict | None) -> dict:
    name = task.get("task_name") or task.get("name")
    org = task.get("organization_name") or org
    row = {
        "task_id": f"{org}/{name}",
        **_metadata_fields(task.get("metadata")),
        "harbor_source": {
            "kind": "hub",
            "task": f"{org}/{name}",
            "version_id": task.get("task_version_id") or task.get("id"),
            "digest": f"sha256:{_hex(task['content_hash'])}",
            **({"dataset": dataset["ref"], "dataset_version_id": dataset["id"]} if dataset else {}),
        },
    }
    return row


def hub_rows(spec: str, hub: Hub | None = None) -> tuple[list[dict], dict]:
    """(rows, description) of a Hub dataset version or task package."""
    hub = hub or Hub()
    org, name, ref = parse_package(spec)
    m = hub.manifest(org, name, ref)
    digest = _hex(m.get("content_hash") or "")
    if _DIGEST.fullmatch(ref) and digest != _hex(ref):
        raise SourceError(f"{org}/{name}@{ref}: the Hub returned content hash {digest}")
    if m.get("yanked_at"):
        logger.warning("%s/%s@%s is yanked%s", org, name, ref, f": {m['yanked_reason']}" if m.get("yanked_reason") else "")
    pinned = f"{org}/{name}@sha256:{digest}"
    if m.get("type") == "task":
        return [_hub_task_row(org, m, None)], {"source": "hub", "package": pinned, "type": "task"}
    if m.get("type") != "dataset":
        raise SourceError(f"{org}/{name}@{ref} is neither a task nor a dataset")
    tasks = m.get("tasks") or []
    hidden = [t for t in tasks if not t.get("available")] or ([None] * int(m.get("missing_task_count") or 0))
    if hidden:
        raise SourceError(f"dataset {org}/{name}@{ref} lists {len(hidden)} task(s) that are unavailable to you")
    dataset = {"ref": pinned, "id": m.get("id")}
    seen, rows = set(), []
    for t in tasks:
        row = _hub_task_row(org, t, dataset)
        key = (row["task_id"], row["harbor_source"]["digest"])
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows, {"source": "hub", "package": pinned, "type": "dataset", "version": m.get("version")}


def manifest_rows(path: Path, hub: Hub | None = None) -> tuple[list[dict], dict]:
    """(rows, description) of a dataset.toml: each [[tasks]] entry from the Hub at its digest."""
    hub = hub or Hub()
    path = path / "dataset.toml" if path.is_dir() else path
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    rows, seen = [], set()
    for i, t in enumerate(data.get("tasks") or []):
        name, digest = str(t.get("name", "")), str(t.get("digest", ""))
        if not _NAME.fullmatch(name) or ".." in name:
            raise SourceError(f"{path}: tasks[{i}].name must be ORG/NAME, not {name!r}")
        if not _DIGEST.fullmatch(digest):
            raise SourceError(f"{path}: tasks[{i}].digest must be sha256:<64 hex>, not {digest!r}")
        if (name, digest) in seen:
            continue
        seen.add((name, digest))
        org, short = name.split("/")
        m = hub.manifest(org, short, digest)
        if m.get("type") != "task" or _hex(m.get("content_hash") or "") != _hex(digest):
            raise SourceError(f"{name}@{digest}: the Hub did not return that task version")
        rows.append(_hub_task_row(org, m, None))
    info = data.get("dataset") or {}
    return rows, {"source": "dataset.toml", "manifest": str(path), "dataset": info.get("name"),
                  "version": info.get("version")}  # fmt: skip


def fetch_hub_task(source: dict, staging: Path, hub: Hub | None = None) -> Path:
    """Download, extract (data filter) and verify one Hub task; returns its directory under staging."""
    hub = hub or Hub()
    archive = staging / "dist.tar.gz"
    hub.download_task(source["version_id"], archive, source.get("dataset_version_id"))
    task = staging / "task"
    task.mkdir()
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(task, filter="data")
    archive.unlink()
    got = content_hash(task)
    if got != _hex(source["digest"]):
        raise SourceError(f"{source['task']}: content hash {got} != {_hex(source['digest'])}")
    return task


# ------------------------------------------------------------------ registry.json


def resolve_version(versions: list[str]) -> str:
    """Harbor's default version (src/harbor/registry/client/base.py): "head", else the highest PEP 440 version, else
    the last in lexical order."""
    if not versions:
        raise SourceError("the dataset has no versions")
    if "head" in versions:
        return "head"
    try:
        from packaging.version import InvalidVersion, Version
    except ImportError:  # packaging missing: lexical order only
        return sorted(versions)[-1]
    parsed = []
    for v in versions:
        try:
            parsed.append((Version(v), v))
        except InvalidVersion:
            pass
    return max(parsed)[1] if parsed else sorted(versions)[-1]


def load_registry(registry_path: Path | None = None, registry_url: str | None = None) -> tuple[list[dict], Path | None]:
    """A registry.json's entries and the directory local task paths are relative to (None for a URL)."""
    if registry_path is not None:
        path = registry_path / "registry.json" if registry_path.is_dir() else registry_path
        data, base = json.loads(path.read_text(encoding="utf-8")), path.parent
    else:
        try:
            with urllib.request.urlopen(registry_url or REGISTRY_URL, timeout=60) as response:
                data, base = json.load(response), None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise SourceError(f"cannot read the registry {registry_url or REGISTRY_URL}: {e}") from None
    if not isinstance(data, list):
        raise SourceError("registry.json must be a JSON array of datasets")
    return data, base


def registry_rows(spec: str, entries: list[dict], base: Path | None, repo: tuple[str, str] | None = None) -> tuple[
        list[dict], dict]:  # fmt: skip
    """(rows, description) of NAME[@VERSION] in a registry. repo: (git_url, commit) filling omitted task fields
    (a registry read from a Git repository)."""
    name, _, version = spec.partition("@")
    versions = {str(e.get("version")): e for e in entries if e.get("name") == name}
    if not versions:
        raise SourceError(f"dataset {name!r} is not in the registry (it has {sorted({e.get('name') for e in entries})})")
    version = version or resolve_version(list(versions))
    if version not in versions:
        raise SourceError(f"version {version!r} of dataset {name!r} is not in the registry ({sorted(versions)})")
    rows, seen = [], set()
    for t in versions[version].get("tasks") or []:
        path = str(t.get("path") or "")
        git_url = t.get("git_url") or (repo[0] if repo else None)
        commit = t.get("git_commit_id") or (repo[1] if repo and git_url == repo[0] else None)
        key = (t.get("name"), git_url, commit, path)
        if key in seen:  # Harbor drops duplicate entries too
            continue
        seen.add(key)
        if git_url:
            source = {"kind": "git", "url": git_url, "commit": commit, "path": _relative(path)}
        else:
            if base is None:
                raise SourceError(f"task {t.get('name')!r} has no git_url and the registry is not a local file")
            source = {"kind": "local", "path": str((base / path).resolve())}
        rows.append({"task_id": str(t.get("name") or Path(path).name), "harbor_source": source})
    return rows, {"source": "registry", "dataset": name, "version": version}


def _relative(path: str) -> str:
    """A repository-relative task path (Harbor's normalize_git_task_path)."""
    p = PurePosixPath(path)
    if p.is_absolute():
        raise SourceError(f"a Git task path must be relative to the repository: {path!r}")
    parts: list[str] = []
    for part in p.parts:
        if part == "..":
            if not parts:
                raise SourceError(f"a Git task path must stay within the repository: {path!r}")
            parts.pop()
        elif part != ".":
            parts.append(part)
    if not parts:
        raise SourceError(f"empty Git task path {path!r}")
    return "/".join(parts)


# ------------------------------------------------------------------ Git


def repo_source(text: str) -> tuple[str, str | None, str | None]:
    """URL[@REF] (or ORG/REPO[@REF] on GitHub, or a .../tree/REF/SUBDIR URL) -> (clone URL, ref, subdirectory)."""
    ref = subdir = None
    url = text
    if "://" in text or text.startswith("git@"):
        tree = re.match(r"^(https?://[^/]+/[^/]+/[^/]+(?:/[^/]+)?)/tree/([^/]+)(?:/(.*))?$", text)
        hf = "huggingface.co" in text
        if tree and not hf:
            url, ref, subdir = tree.group(1), tree.group(2), (tree.group(3) or None)
        else:
            head, at, tail = text.rpartition("@")
            if at and "/" not in tail and ":" not in tail and "://" in head:
                url, ref = head, tail
    else:
        name, _, ref = text.partition("@")
        if not _NAME.fullmatch(name):
            raise SourceError(f"a Git repository is a URL or ORG/REPO[@REF], not {text!r}")
        url, ref = f"https://github.com/{name}.git", ref or None
    return url, ref, (subdir.strip("/") if subdir else None)


def _git(*args: str, cwd: Path | None = None, input: bytes | None = None) -> str:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", *args], cwd=cwd, input=input, capture_output=True, env=env, timeout=1800)
    if r.returncode != 0:
        message = r.stderr.decode(errors="replace").strip()[-400:]
        raise SourceError(f"git {args[0]} failed: {message}")
    return r.stdout.decode(errors="replace").strip()


def git_checkout(url: str, ref: str | None, paths: list[str], dest: Path) -> str:
    """A sparse, shallow checkout of `paths` of url at ref (a commit, a branch or a tag; None: the default branch)
    into dest; returns the commit checked out. LFS files are pulled when git-lfs is installed."""
    args = ["clone"]
    if "huggingface.co" not in url:  # the Hugging Face git server does not serve partial clones (as in Harbor)
        args.append("--filter=blob:none")
    _git(*args, "--depth", "1", "--no-checkout", "--", url, str(dest))
    _git("sparse-checkout", "set", "--no-cone", "--stdin", cwd=dest, input="\n".join(paths).encode())
    if ref:
        _git("fetch", "--depth", "1", "origin", ref, cwd=dest)
        _git("checkout", "--detach", "FETCH_HEAD", cwd=dest)
    else:
        _git("checkout", cwd=dest)
    commit = _git("rev-parse", "HEAD", cwd=dest)
    if _COMMIT.fullmatch(ref or "") and commit.lower() != ref.lower():
        raise SourceError(f"{url}: asked for commit {ref}, got {commit}")
    attributes = dest / ".gitattributes"
    if attributes.is_file() and not attributes.is_symlink() and "filter=lfs" in attributes.read_text(errors="replace"):
        if shutil.which("git-lfs"):
            _git("lfs", "pull", "--include=" + ",".join(f"{p}/**" for p in paths), cwd=dest)
        else:
            logger.warning("%s uses Git LFS and git-lfs is not installed: LFS files stay pointers", url)
    return commit


def copy_task_tree(source: Path, target: Path) -> None:
    """Copy a task directory from a checkout: no symlink in the task's own path, absolute links and links leaving
    the task refused, links inside it materialised (Harbor's _materialize_task_tree)."""
    root = source.resolve(strict=True)

    def copy(path: Path, destination: Path, active: frozenset) -> None:
        rel = path.relative_to(source) if path != source else Path(".")
        if path.is_symlink() and Path(os.readlink(path)).is_absolute():
            raise SourceError(f"task links must be relative: {rel}")
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError):
            raise SourceError(f"invalid task link: {rel}") from None
        if resolved != root and root not in resolved.parents:
            raise SourceError(f"task links must stay within the task: {rel}")
        mode = resolved.stat().st_mode
        if stat.S_ISDIR(mode):
            if resolved in active:
                raise SourceError(f"cyclic task directory: {rel}")
            destination.mkdir()
            for child in sorted(resolved.iterdir()):
                copy(child, destination / child.name, active | {resolved})
        elif stat.S_ISREG(mode):
            shutil.copy2(resolved, destination)
        else:
            raise SourceError(f"unsupported task entry: {rel}")

    copy(source, target, frozenset())


def git_rows(spec: str, path: str | None = None, name: str | None = None, registry_path: str | None = None,
             workdir: Path | None = None) -> tuple[list[dict], dict]:  # fmt: skip
    """(rows, description) of a Git repository dataset: the task directories under path (default: the URL's
    subdirectory, else "tasks"), or the dataset `name` of the repository's registry.json (registry_path inside it)."""
    url, ref, subdir = repo_source(spec)
    if name and path:
        raise SourceError("a Git dataset is either --path (a directory of tasks) or --name (a registry dataset)")
    work = Path(tempfile.mkdtemp(prefix="pgs-git-", dir=workdir))
    try:
        if name:
            registry = _relative("/".join(p for p in (subdir, registry_path or "registry.json") if p))
            commit = git_checkout(url, ref, [registry], work / "repo")
            entries, _ = load_registry(work / "repo" / registry)
            rows, info = registry_rows(name, entries, None, (url, commit))
            return rows, {**info, "source": "git", "repository": url, "commit": commit}
        base = _relative("/".join(p for p in (subdir, path or ("" if subdir else "tasks")) if p))
        commit = git_checkout(url, ref, [base], work / "repo")
        root = work / "repo" / base
        if not root.is_dir():
            raise SourceError(f"{url}@{commit}: no directory {base}")
        tasks = [base] if (root / "task.toml").is_file() else [
            f"{base}/{d.name}" for d in sorted(root.iterdir())
            if d.is_dir() and not d.is_symlink() and ((d / "task.toml").is_file() or (d / "instruction.md").is_file())
        ]  # fmt: skip
        rows = [{"task_id": PurePosixPath(t).name, "harbor_source": {"kind": "git", "url": url, "commit": commit,
                                                                     "path": t}} for t in tasks]  # fmt: skip
        return rows, {"source": "git", "repository": url, "commit": commit, "path": base}
    finally:
        shutil.rmtree(work, ignore_errors=True)


def fetch_git_tasks(sources: list[dict], staging: Path) -> dict[int, Path | Exception]:
    """Check out the Git tasks of `sources` (grouped by repository and commit: one clone each) into staging; returns
    {index: task directory, or the error}. A source without a commit gets the default branch's (recorded in it)."""
    groups: dict[tuple, list[int]] = {}
    for i, s in enumerate(sources):
        groups.setdefault((s["url"], s.get("commit")), []).append(i)
    out: dict[int, Path | Exception] = {}
    for n, ((url, commit), indices) in enumerate(groups.items()):
        checkout = staging / f"checkout-{n}"
        try:
            resolved = git_checkout(url, commit, sorted({sources[i]["path"] for i in indices}), checkout)
        except Exception as e:  # noqa: BLE001 — every task of the repository fails with it
            for i in indices:
                out[i] = e
            continue
        for i in indices:
            sources[i]["commit"] = resolved
            src = checkout / sources[i]["path"]
            target = staging / f"task-{i}"
            try:
                current = checkout
                for part in PurePosixPath(sources[i]["path"]).parts:
                    current = current / part
                    if current.is_symlink():
                        raise SourceError(f"Git task paths must not contain symlinks: {sources[i]['path']}")
                if not src.is_dir():
                    raise SourceError(f"{url}@{resolved}: no directory {sources[i]['path']}")
                copy_task_tree(src, target)
                out[i] = target
            except Exception as e:  # noqa: BLE001
                out[i] = e
        shutil.rmtree(checkout, ignore_errors=True)
    return out


def pinned(source: dict) -> bool:
    """Whether a row's source names an exact version (a Hub digest, a full Git commit, a local copy)."""
    kind = source.get("kind")
    if kind == "git":
        return bool(_COMMIT.fullmatch(source.get("commit") or ""))
    return True
