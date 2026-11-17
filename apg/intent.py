"""Intent layer: the human-owned intent file (F1) and boundaries enforced by a hook (F2)."""
import fnmatch, json, os, re, sys
from pathlib import Path
from .core import event, home, load_json, q

INTENT_TEMPLATE = """# Agent intent
<!-- Owned by you, not by agents. Versioned in git at ~/.apg. Machine-enforced limits live in boundaries.json. -->

## Goals
- <what agents on this machine are for>

## Preferences
- <style, taste, defaults>

## Boundaries
- See boundaries.json; the apg hook blocks tool calls outside them.

## Memory protocol
- Before a non-trivial task, call the apg `search` tool with the task's key terms and read past failures.
- After finishing a task, call `remember` with the task, result (pass/fail) and, the cause in one line: for failures the root cause, for passes what made it work (if it was not obvious).
"""

DEFAULT_BOUNDARIES = {
    "allow_tools": [],          # empty = all tools allowed unless denied
    "deny_tools": [],           # fnmatch patterns, e.g. "mcp__*__delete_*"
    "write_paths": [],          # empty = anywhere not denied; "{cwd}" = the session's working dir
    "deny_paths": ["~/.apg", "~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh"],
    "deny_commands": [r"rm\s+-rf\s+(/|~|\$HOME)(\s|$)", r"git\s+push\s+.*--force", r"(curl|wget)[^|]*\|\s*(ba|z)?sh",
                      r"--dangerously-skip-permissions"],
    "max_spend_usd_per_gate": 5.0,
}
WRITE_TOOLS = {"Write", "Edit", "MultiEdit", "NotebookEdit"}
PATH_KEYS = ("file_path", "path", "notebook_path")


def boundaries():
    b = dict(DEFAULT_BOUNDARIES)
    b.update(load_json(home() / "boundaries.json", {}))
    return b


def _expand(p, cwd):
    p = p.replace("{cwd}", cwd)
    return os.path.realpath(os.path.join(cwd, os.path.expanduser(p)))


def _under(path, root):
    return path == root or path.startswith(root.rstrip("/") + "/")


def decide(tool, tool_input, cwd, b=None):
    """Return a reason string if the call must be blocked, else None."""
    b = b or boundaries()
    if b["allow_tools"] and not any(fnmatch.fnmatch(tool, p) for p in b["allow_tools"]):
        return f"tool {tool} is not in allow_tools"
    if any(fnmatch.fnmatch(tool, p) for p in b["deny_tools"]):
        return f"tool {tool} is in deny_tools"
    # the apg home (gym, hidden verifiers) is always off-limits; in gym runs APG_PROTECT names the real one
    deny_paths = list(b["deny_paths"]) + [str(home())] + [p for p in os.environ.get("APG_PROTECT", "").split(":") if p]
    deny = [_expand(p, cwd) for p in deny_paths]
    for k in PATH_KEYS:
        v = tool_input.get(k)
        if isinstance(v, str) and v:
            path = _expand(v, cwd)
            for root in deny:
                if _under(path, root):
                    return f"path {v} is inside denied {root}"
            if tool in WRITE_TOOLS and b["write_paths"] and not any(
                    _under(path, _expand(w, cwd)) for w in b["write_paths"]):
                return f"writing {v} is outside write_paths"
    cmd = tool_input.get("command")
    if isinstance(cmd, str):
        for pat in b["deny_commands"]:
            if re.search(pat, cmd):
                return f"command matches denied pattern {pat!r}"
        for p, root in zip(deny_paths, deny):
            # ponytail: substring check on the command line; a determined agent can obfuscate paths. Pair with OS sandboxing.
            if root in cmd or p in cmd or p.replace("~", "$HOME") in cmd:
                return f"command touches denied path {p}"
    return None


def hook(stdin=sys.stdin):
    """Claude Code PreToolUse hook: exit 2 blocks the call and shows the reason to the agent."""
    agent = os.environ.get("APG_AGENT", "") or os.environ.get("APG_TASK", "")
    try:  # fail closed: any problem reading the call or the boundaries blocks it
        data = json.load(stdin)
        tool, ti = str(data.get("tool_name", "")), data.get("tool_input") or {}
        if not isinstance(ti, dict):
            raise ValueError("tool_input is not an object")
        reason = decide(tool, ti, data.get("cwd") or os.getcwd())
    except Exception as e:  # noqa: BLE001
        print(f"apg boundary: hook error, blocking to be safe: {e}", file=sys.stderr)
        return 2
    if reason:
        print(f"apg boundary: {reason}", file=sys.stderr)
        try:
            event("deny", agent, f"{tool}: {reason}")
        except Exception:  # noqa: BLE001 - logging must never turn a block into an allow
            pass
        return 2
    try:
        if not q("SELECT 1 FROM events WHERE kind='tool-seen' AND detail=? LIMIT 1", (tool,)):
            event("tool-seen", agent, tool)  # alerts list tools first seen since the last `apg alerts --ack`
    except Exception:  # noqa: BLE001
        pass
    return 0


def write_defaults():
    h = home()
    if not (h / "intent.md").exists():
        (h / "intent.md").write_text(INTENT_TEMPLATE)
    if not (h / "boundaries.json").exists():
        Path(h / "boundaries.json").write_text(json.dumps(DEFAULT_BOUNDARIES, indent=2) + "\n")
