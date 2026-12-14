#!/usr/bin/env python3
"""Synchronize local repository code to the remote H200 host via rsync.

Usage:
    python scripts/sync_remote.py
    python scripts/sync_remote.py --pull outputs/table-hole-dodecahedron
    python scripts/sync_remote.py --dry-run
"""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

DEFAULT_HOST = "h200"
DEFAULT_REMOTE_DIR = "/root/nedo"
REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_EXCLUDES = [
    ".git/",
    "__pycache__/",
    "*.pyc",
    ".DS_Store",
    "outputs/",
    "*.mp4",
    "*.npz",
    "*.blend",
    ".venv/",
    ".mypy_cache/",
    ".pytest_cache/",
]


def push_code(host: str, remote_dir: str, *, dry_run: bool = False, delete: bool = False) -> None:
    subprocess.run(["ssh", host, f"mkdir -p {remote_dir}"], check=True)
    cmd = ["rsync", "-azh", "--stats"]
    if dry_run:
        cmd.append("--dry-run")
    if delete:
        cmd.append("--delete")
    for pattern in DEFAULT_EXCLUDES:
        cmd.extend(["--exclude", pattern])
    cmd.extend([f"{REPO_ROOT}/", f"{host}:{remote_dir}/"])
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def pull_path(host: str, remote_dir: str, rel_path: str, *, dry_run: bool = False) -> None:
    rel = rel_path.lstrip("/")
    local_target = REPO_ROOT / rel
    local_target.parent.mkdir(parents=True, exist_ok=True)
    remote_src = f"{host}:{remote_dir.rstrip('/')}/{rel}"
    cmd = ["rsync", "-azh", "--stats"]
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend([remote_src, str(local_target.parent) + "/"])
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help="SSH host alias (default: h200)")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="Remote workspace directory")
    parser.add_argument("--pull", metavar="REL_PATH", default=None,
                        help="Pull a file or directory from remote workspace to local workspace")
    parser.add_argument("--delete", action="store_true", help="Delete extraneous files on remote when pushing")
    parser.add_argument("--dry-run", action="store_true", help="Preview rsync actions without transferring")
    args = parser.parse_args()

    if args.pull:
        pull_path(args.host, args.remote_dir, args.pull, dry_run=args.dry_run)
    else:
        push_code(args.host, args.remote_dir, dry_run=args.dry_run, delete=args.delete)
    return 0


if __name__ == "__main__":
    sys.exit(main())
