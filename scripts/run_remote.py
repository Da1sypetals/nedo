#!/usr/bin/env python3
"""Execute commands inside the remote H200 NeDO environment over SSH.

Usage:
    python scripts/run_remote.py -- python infer.py --config ...
    python scripts/run_remote.py --sync -- python -m pytest tests/
    python scripts/run_remote.py --raw "nvidia-smi"
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sync_remote import DEFAULT_HOST, DEFAULT_REMOTE_DIR, push_code

DEFAULT_VENV = "/root/venvs/nedo"


def run_remote(
    command: str,
    *,
    host: str = DEFAULT_HOST,
    remote_dir: str = DEFAULT_REMOTE_DIR,
    venv: str = DEFAULT_VENV,
    activate: bool = True,
    sync_first: bool = False,
) -> int:
    if sync_first:
        push_code(host, remote_dir)

    parts = [f"cd {shlex.quote(remote_dir)}"]
    if activate:
        parts.append(f"source {shlex.quote(venv)}/bin/activate")
        parts.append("export PYVISTA_OFF_SCREEN=true")
        parts.append("export OMP_NUM_THREADS=8")
    parts.append(command)
    remote_cmd = " && ".join(parts)

    ssh_cmd = ["ssh", host, f"bash -lc {shlex.quote(remote_cmd)}"]
    print(f"+ [{host}] {command}", flush=True)
    proc = subprocess.run(ssh_cmd)
    return proc.returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_HOST, help="SSH host alias (default: h200)")
    parser.add_argument("--remote-dir", default=DEFAULT_REMOTE_DIR, help="Remote workspace directory")
    parser.add_argument("--venv", default=DEFAULT_VENV, help="Remote Python virtualenv path")
    parser.add_argument("--sync", action="store_true", help="Rsync local code before executing")
    parser.add_argument("--no-activate", action="store_true", help="Do not activate the virtualenv")
    parser.add_argument("--raw", type=str, default=None, help="Raw shell command string to execute")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="Command tokens to run (after --)")
    args = parser.parse_args()

    if args.raw is not None:
        command = args.raw
    else:
        tokens = args.cmd
        if tokens and tokens[0] == "--":
            tokens = tokens[1:]
        if not tokens:
            parser.error("Provide a command after -- or via --raw")
        command = shlex.join(tokens)

    return run_remote(
        command,
        host=args.host,
        remote_dir=args.remote_dir,
        venv=args.venv,
        activate=not args.no_activate,
        sync_first=args.sync,
    )


if __name__ == "__main__":
    sys.exit(main())
