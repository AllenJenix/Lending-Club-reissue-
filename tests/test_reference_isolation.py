"""LS team notebooks are reference material only (CLAUDE.md "LS 프로젝트 코드", 2026-12-10).

Project code and configs must never point at docs/reference/ (the LS notebooks or the
original report), so no new pipeline step can read or reuse them, even by accident.
The matching tool-level lock is the deny rule in .claude/settings.json. When the user lifts
that rule at the start of M3, the second test is relaxed in the same commit, on purpose.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED_DIRS = ("src", "configs")
SCANNED_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json", ".cfg", ".ini", ".txt"}
FORBIDDEN_FRAGMENTS = ("ls_code", "docs/reference", "docs\\reference", ".ipynb")


def _scanned_files() -> list[Path]:
    files: list[Path] = []
    for d in SCANNED_DIRS:
        files += [p for p in (ROOT / d).rglob("*") if p.is_file() and p.suffix in SCANNED_SUFFIXES]
    return files


def test_project_code_does_not_reference_ls_material():
    hits = []
    for path in _scanned_files():
        text = path.read_text(encoding="utf-8", errors="replace")
        for frag in FORBIDDEN_FRAGMENTS:
            if frag in text:
                hits.append(f"{path.relative_to(ROOT)}: {frag}")
    assert not hits, "project code must not reference LS reference material:\n" + "\n".join(hits)


def test_tool_deny_rule_for_ls_notebooks_is_present():
    settings = json.loads((ROOT / ".claude" / "settings.json").read_text(encoding="utf-8"))
    deny = settings.get("permissions", {}).get("deny", [])
    assert any(rule.startswith("Read(") and "ls_code" in rule for rule in deny), deny
    assert any(rule.startswith("Bash(") and "ls_code" in rule for rule in deny), deny
