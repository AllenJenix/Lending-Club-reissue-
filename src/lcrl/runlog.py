"""Run records under experiments/ (SW-03 role 3, SW-05).

Every CLI command writes one record: command, arguments, profile, sample_frac,
time, machine, git commit, raw-data hash and its own outputs.
"""

from __future__ import annotations

import hashlib
import json
import platform
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

from lcrl.config import PROJECT_ROOT


def git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, check=False, capture_output=True, text=True
        )
        commit = out.stdout.strip() if out.returncode == 0 else "nocommit"
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=PROJECT_ROOT, check=False, capture_output=True, text=True
        ).stdout.strip()
        return commit + ("+dirty" if dirty else "")
    except OSError:
        return "git-unavailable"


def file_sha256(path: Path, cache_dir: Path | None = None) -> str:
    """SHA-256 of a (large) file, streamed. Cached by size+mtime to avoid re-hashing 1.8GB."""
    stat = path.stat()
    key = f"{path.name}.{stat.st_size}.{int(stat.st_mtime)}.sha256"
    cache = (cache_dir / key) if cache_dir else None
    if cache and cache.exists():
        return cache.read_text().strip()
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(16 * 1024 * 1024):
            h.update(chunk)
    digest = h.hexdigest()
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(digest)
    return digest


def write_run_record(experiments_dir: Path, command: str, record: dict[str, Any]) -> Path:
    now = datetime.now()
    commit = git_commit()
    run_dir = experiments_dir / f"{now:%Y%m%d-%H%M%S}-{command}-{commit[:7]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    full = {
        "command": command,
        "time": now.isoformat(timespec="seconds"),
        "git_commit": commit,
        "machine": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        **record,
    }
    (run_dir / "run.json").write_text(
        json.dumps(full, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return run_dir
