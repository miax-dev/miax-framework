# Managed by the component workflow sync.
"""Advisory agent hooks. Git hooks enforce the workflow independently."""

import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def git(*args):
    return subprocess.run(
        ["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True,
    ).stdout


def context():
    branch = git("rev-parse", "--abbrev-ref", "HEAD").strip()
    lines = [f"Current branch: {branch}. Read AGENTS.md before changing files."]
    focus = ROOT / "docs" / "context.md"
    if focus.is_file():
        lines += ["", "Current focus (docs/context.md):", focus.read_text(encoding="utf-8")[:2000]]
    for path in sorted((ROOT / "docs" / "work").glob("*/work.md")):
        if path.parent.name == "done":
            continue
        text = path.read_text(encoding="utf-8")
        if f"- Branch: {branch}" in text.splitlines():
            lines += ["", f"Work record ({path.relative_to(ROOT)}):", text[:3000]]
            break
    return "\n".join(lines)


def main():
    if len(sys.argv) != 3 or sys.argv[1] not in {"start", "stop"} or sys.argv[2] not in {"copilot", "compat"}:
        print(f"Usage: {sys.argv[0]} start|stop copilot|compat", file=sys.stderr)
        return 2
    event, client = sys.argv[1:]
    try:
        payload = json.load(sys.stdin)
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")
        # Copilot also imports Claude settings. Its compatibility payload uses
        # an ISO timestamp; skip that duplicate when the native hook is present.
        if client == "compat" and isinstance(payload.get("timestamp"), str) and "hook_event_name" in payload:
            print("{}")
            return 0
        if event == "start":
            text = context()
            if client == "copilot":
                print(json.dumps({"additionalContext": text}))
            else:
                print(json.dumps({
                    "hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": text},
                    "additional_context": text,
                }))
            return 0
        if git("status", "--porcelain", "--ignore-submodules=all").strip():
            warning = "Uncommitted files remain. If this work is finished, review the diff and update the work record before committing."
            if client == "copilot":
                print(warning, file=sys.stderr)
                return 2  # Copilot surfaces stderr without blocking Stop.
            print(warning, file=sys.stderr)
            print(json.dumps({"systemMessage": warning}))
        else:
            print("{}")
        return 0
    except subprocess.CalledProcessError as error:
        print(f"Workflow hook: {error.stderr.strip() or error}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as error:
        print(f"Workflow hook: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
