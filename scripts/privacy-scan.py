#!/usr/bin/env python3
"""Pre-push privacy gate: scan tracked files for host/user/credential leaks.

Exit code 1 on any finding so it can be used as a pre-push hook or CI step.
Run from the repository root:  python scripts/privacy-scan.py
"""
from __future__ import annotations

import getpass
import platform
import re
import subprocess
import sys

TEXT_EXT = {
    ".py", ".rs", ".toml", ".json", ".jsonl", ".md", ".txt", ".xml", ".log",
    ".sh", ".ps1", ".yml", ".yaml", ".cfg", ".ini", ".html", ".css", ".js",
}
SKIP_PARTS = ("target/", "__pycache__/", ".git/", ".workbuddy-ai/")
ALLOW_SYNTHETIC_IP = {
    "deep-research-report.md",
    "ldm/tests/test_world_state.py",
    "ldm/tests/test_agent_flow.py",
    "ldm/tests/test_context.py",
    "dataset_generator/examples/example_episode.json",
    "dataset_generator/generator/scenario.py",
    "docs/v3/pre-upload-audit.md",
}
ALLOW_SYNTHETIC_PATH = {
    "dataset_generator/examples/example_episode.json",
    "deep-research-report.md",
    "ldm/world/entity.py",
}

RULES = [
    ("credential", re.compile(r"(BEGIN [A-Z ]*PRIVATE KEY|ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}|AKIA[0-9A-Z]{16})")),
    ("windows-user-path", re.compile(r"C:[\\/]Users[\\/](?!<)[A-Za-z0-9_.-]+")),
    ("home-user-path", re.compile(r"/home/(?!<|user/)[A-Za-z0-9_.-]+")),
    ("pytest-user", re.compile(r"pytest-of-(?!<)[A-Za-z0-9_.-]+")),
    ("private-ip", re.compile(r"\b(?:192\.168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b")),
    ("windows-hostname", re.compile(r"\bDESKTOP-[A-Z0-9]{5,}\b")),
]


def tracked_files() -> list[str]:
    out = subprocess.run(["git", "ls-files"], capture_output=True, text=True, encoding="utf-8")
    return [line for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    findings: list[str] = []
    host = platform.node() or ""
    user = getpass.getuser() or ""
    for path in tracked_files():
        if any(part in path for part in SKIP_PARTS):
            continue
        if path.rsplit(".", 1)[-1].lower() not in {e.lstrip(".") for e in TEXT_EXT} and "." in path:
            continue
        try:
            text = open(path, encoding="utf-8", errors="ignore").read()
        except OSError:
            continue
        for name, pattern in RULES:
            for match in pattern.finditer(text):
                value = match.group(0)
                if name == "private-ip" and path in ALLOW_SYNTHETIC_IP:
                    continue
                if name == "home-user-path" and path in ALLOW_SYNTHETIC_PATH:
                    continue
                findings.append(f"{path}: {name}: {value}")
                break
        if host and len(host) >= 4 and host in text:
            findings.append(f"{path}: local-hostname found")
        if user and len(user) >= 3 and f"Users\\{user}" in text:
            findings.append(f"{path}: local-username path found")
    if findings:
        print("PRIVACY SCAN FAILED:")
        for item in findings[:50]:
            print("  -", item)
        print(f"total findings: {len(findings)}")
        return 1
    print("privacy scan clean")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
