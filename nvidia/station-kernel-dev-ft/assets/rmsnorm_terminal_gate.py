"""Prepare and execute the truthful v4 primary-worktree terminal gate.

``--prepare`` runs before the evidence manifest is frozen and records the
candidate lineage plus two empty status artifacts.  ``--final`` verifies that
manifest and all immutable identity claims, then makes the ordinary and
ignored-inclusive status calls as its last subprocesses.  The status bytes
are compared in memory to the pre-hashed empty artifacts, so no command or
cleanup can mask a dirty primary worktree.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys


BASE = "3cf908d3104926683ae6e82fe9f382f7f9e2c404"
PROTECTED = {
    "nvidia/station-kernel-dev-ft/assets/rmsnorm_kernel.py": "9c8a827dbddd1e0111b9f5f583817eef34ed2002",
    "nvidia/station-kernel-dev-ft/assets/rmsnorm_musa.cpp": "b18c7b3bbfaa0e57e0cb474069e5c027ff69f22e",
    "nvidia/station-kernel-dev-ft/assets/rmsnorm_musa.mu": "6f8335805fc16e3503eeee9506c4b866ccaeb7d8",
}


def git(repo: pathlib.Path, *args: str) -> bytes:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"git {' '.join(args)} failed with status {result.returncode}")
    return result.stdout


def digest(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def identity(repo: pathlib.Path) -> dict:
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    parents = git(repo, "show", "-s", "--format=%P", "HEAD").decode().split()
    tree = git(repo, "show", "-s", "--format=%T", "HEAD").decode().strip()
    base_tree = git(repo, "show", "-s", "--format=%T", BASE).decode().strip()
    if head == BASE or parents != [BASE]:
        raise RuntimeError("candidate is not exactly one direct child of required base")
    protected = {}
    for path, expected in PROTECTED.items():
        candidate = git(repo, "rev-parse", f"HEAD:{path}").decode().strip()
        base = git(repo, "rev-parse", f"{BASE}:{path}").decode().strip()
        if candidate != expected or base != expected or candidate != base:
            raise RuntimeError(f"protected production blob changed: {path}")
        protected[path] = {"base_blob": base, "candidate_blob": candidate}
    ordinary = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    ignored = git(repo, "status", "--porcelain=v1", "--ignored", "--untracked-files=all")
    if ordinary or ignored:
        raise RuntimeError("primary worktree is not clean before terminal preparation")
    return {
        "base": BASE,
        "base_tree": base_tree,
        "head": head,
        "sole_parent": parents[0],
        "commit_tree": tree,
        "commits_after_base": int(git(repo, "rev-list", "--count", f"{BASE}..HEAD").decode().strip()),
        "protected_production_blobs": protected,
        "ordinary_status": ordinary.decode(),
        "ignored_inclusive_status": ignored.decode(),
    }


def prepare(repo: pathlib.Path, evidence: pathlib.Path) -> None:
    evidence.mkdir(parents=True, exist_ok=True)
    report = identity(repo)
    (evidence / "terminal_lineage.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (evidence / "final_status_ordinary.txt").write_bytes(b"")
    (evidence / "final_status_ignored.txt").write_bytes(b"")
    (evidence / "terminal_final.json").write_text(
        json.dumps(
            {
                "manifest_verified_before_status": True,
                "ordinary_status_byte_for_byte_empty": True,
                "ignored_inclusive_status_byte_for_byte_empty": True,
                "last_operations": [
                    "git status --porcelain=v1 --untracked-files=all",
                    "git status --porcelain=v1 --ignored --untracked-files=all",
                ],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    print("TERMINAL_PREPARE_PASS")


def final(repo: pathlib.Path, evidence: pathlib.Path, manifest: pathlib.Path) -> None:
    # Verify the frozen payload hashes before making the terminal status calls.
    entries = {}
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        value, filename = line.split("  ", 1)
        entries[filename] = value
    payloads = sorted(
        str(path.relative_to(evidence))
        for path in evidence.rglob("*")
        if path.is_file() and path != manifest
    )
    if sorted(entries) != payloads:
        raise RuntimeError("evidence manifest does not cover every v4 payload")
    for filename, expected in entries.items():
        actual = digest(evidence / filename)
        if actual != expected:
            raise RuntimeError(f"evidence hash mismatch: {filename}")
    report = identity(repo)
    recorded = json.loads((evidence / "terminal_lineage.json").read_text())
    if recorded != report:
        raise RuntimeError("terminal lineage changed after preparation")
    if not json.loads((evidence / "terminal_final.json").read_text())["manifest_verified_before_status"]:
        raise RuntimeError("terminal manifest was not verified before status")
    root = evidence.parent
    bounded = json.loads((evidence / "bounded_output.json").read_text())
    platform = evidence / bounded["platform_output"]
    platform_bytes = platform.read_bytes()
    if bounded.get("truncated") or not bounded.get("complete_marker"):
        raise RuntimeError("platform summary was marked truncated or incomplete")
    if len(platform_bytes) != bounded.get("bytes") or digest(platform) != bounded.get("sha256"):
        raise RuntimeError("platform summary byte/hash proof does not match")
    if len(platform_bytes) > bounded.get("max_bytes", 0) or not platform_bytes.startswith(b"V4_PLATFORM_BEGIN\n"):
        raise RuntimeError("platform summary exceeded its declared bounded envelope")
    if not platform_bytes.rstrip().endswith(b"V4_PLATFORM_COMPLETE"):
        raise RuntimeError("platform summary completion marker is missing")
    for path in evidence.rglob("*"):
        if not path.is_file():
            continue
        text = path.read_text(errors="replace")
        if "inherited_mapping_sha256" in text or "mapping_digest" in text:
            raise RuntimeError("scheduler mapping digest leaked into evidence")
    forbidden = []
    for path in root.rglob("*"):
        if path.is_file() and (path.suffix in {".pyc", ".pyo"} or path.name == ".pytest_cache"):
            forbidden.append(str(path))
        if path.is_dir() and path.name in {"__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}:
            forbidden.append(str(path))
    if forbidden:
        raise RuntimeError("bytecode/cache residue under v4 root")
    # These are deliberately the final subprocesses in this process.  Their
    # captured bytes must be exactly the two pre-hashed empty artifacts.
    ordinary = git(repo, "status", "--porcelain=v1", "--untracked-files=all")
    if ordinary != (evidence / "final_status_ordinary.txt").read_bytes():
        raise RuntimeError("ordinary primary status is not byte-for-byte empty")
    ignored = git(repo, "status", "--porcelain=v1", "--ignored", "--untracked-files=all")
    if ignored != (evidence / "final_status_ignored.txt").read_bytes():
        raise RuntimeError("ignored-inclusive primary status is not byte-for-byte empty")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", type=pathlib.Path, required=True)
    parser.add_argument("--evidence-dir", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path)
    parser.add_argument("--mode", choices=("prepare", "final"), required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.repo, args.evidence_dir)
    else:
        if args.manifest is None:
            raise SystemExit("--manifest is required in final mode")
        final(args.repo, args.evidence_dir, args.manifest)


if __name__ == "__main__":
    main()
