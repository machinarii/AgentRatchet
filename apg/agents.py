"""Agents: versioned bundles of context artifacts (rules, skills, scripts, memory notes)."""
import json, re, shlex, shutil
from pathlib import Path
from .core import (ApgError, check_name, commit, config, home, ins, launcher_cmd, load_json, now, q,
                   save_json, set_config)

KINDS = {"rule": "rules/{}.md", "skill": "skills/{}/SKILL.md", "script": "scripts/{}", "memory": "memory/{}.md"}
ART_DIRS = ("rules", "skills", "scripts", "memory")
SKILL_LINE = "Read before doing this kind of task: {}"
DEFAULT_CMD = ["claude", "-p", "{prompt}", "--output-format", "json", "--permission-mode", "acceptEdits"]


def adir(name):
    return home() / "agents" / check_name(name, "agent")


def exists(name):
    return (adir(name) / "agent.json").exists()


def need(name):
    if not exists(name):
        raise ApgError(f"no agent {name!r} (apg agent list)")
    return adir(name)


def artifact_path(kind, name):
    if kind not in KINDS:
        raise ApgError(f"kind must be one of {', '.join(KINDS)}")
    return KINDS[kind].format(check_name(name, "artifact name"))


def parse_artifact_path(path):
    """'skills/foo/SKILL.md' -> ('skill', 'foo'); rejects anything else (path traversal included)."""
    for kind, pat in KINDS.items():
        pre, post = pat.split("{}")
        if path.startswith(pre) and path.endswith(post):
            name = path[len(pre):len(path) - len(post)]
            try:
                return kind, check_name(name)
            except ApgError:
                break
    raise ApgError(f"not an artifact path: {path!r}")


def artifacts(d):
    d = Path(d)
    out = []
    for sub in ART_DIRS:
        if (d / sub).exists():
            out += [p.relative_to(d).as_posix() for p in sorted((d / sub).rglob("*")) if p.is_file()]
    return out


def provenance(d):
    return load_json(Path(d) / "provenance.json", {})


def current(name):
    r = q("SELECT * FROM versions WHERE agent=? ORDER BY n DESC LIMIT 1", (name,))
    return r[0] if r else None


def version(name, n=None):
    if n is None:
        v = current(name)
    else:
        r = q("SELECT * FROM versions WHERE agent=? AND n=?", (name, int(n)))
        v = r[0] if r else None
    if not v:
        raise ApgError(f"no version {n} of agent {name!r}")
    return v


def version_by_id(vid):
    return q("SELECT * FROM versions WHERE id=?", (vid,))[0]


def record_version(name, kind, parents=(), note="", evidence=None):
    cur = current(name)
    n = cur["n"] + 1 if cur else 1
    gen = max((version_by_id(p)["gen"] for p in parents), default=-1) + 1
    sha = commit(f"{name} v{n}: {kind} {note}".strip(), f"agents/{name}")
    vid = ins("INSERT INTO versions(agent,n,parents,commit_sha,kind,note,evidence,ts,gen) VALUES (?,?,?,?,?,?,?,?,?)",
              (name, n, json.dumps(list(parents)), sha, kind, note, json.dumps(evidence or {}), now(), gen))
    refresh_active(name)
    return vid


def export(agent, sha, dst):
    """Write agents/<agent> as it was at commit `sha` into `dst` (the git index and live folder are untouched)."""
    from .core import git
    pre = f"agents/{agent}/"
    for f in git("ls-tree", "-r", "--name-only", sha, "--", pre).splitlines():
        p = Path(dst) / f[len(pre):]
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(git("show", f"{sha}:{f}", raw=True))
        if f[len(pre):].startswith("scripts/"):
            p.chmod(0o755)


def create(name, cmd=None, timeout=900, fork=None, fork_version=None):
    """`fork_version` branches from an archived version, not just the current one: older versions are stepping
    stones (Darwin Gödel Machine), so a new line can start from any point in the lineage."""
    d = adir(name)
    if exists(name):
        raise ApgError(f"agent {name!r} exists")
    if fork_version is not None and not fork:
        raise ApgError("--version needs --from")
    parents = []
    if fork:
        need(fork)
        src = version(fork, fork_version)
        if fork_version is None:
            shutil.copytree(adir(fork), d)
        else:
            export(fork, src["commit_sha"], d)
        parents = [src["id"]]
    d.mkdir(parents=True, exist_ok=True)
    spec = load_json(d / "agent.json", {}) if fork else {}
    if cmd or not spec:
        spec = {"cmd": cmd or DEFAULT_CMD, "timeout": timeout}
    if "{prompt}" not in " ".join(spec["cmd"]):
        raise ApgError("agent cmd must contain {prompt}")
    save_json(d / "agent.json", spec)
    note = f"from {fork} v{version_by_id(parents[0])['n']}" if fork else ""
    return record_version(name, "fork" if fork else "init", parents, note)


def render(d, base, gym=False):
    """Context text an agent session loads: intent + this agent's artifacts. `base` is where artifact files live.
    Gym runs drop the memory protocol so held-out tasks never get written into (or recalled from) shared memory."""
    intent = (home() / "intent.md").read_text() if (home() / "intent.md").exists() else ""
    if gym:
        intent = re.sub(r"\n## Memory protocol\n.*?(?=\n## |\Z)", "\n", intent, flags=re.S)
    return intent.rstrip() + "\n\n\n" + lessons(d, base)


def lessons(d, base):
    """The lessons part of the context: rules in full, everything else as a one-line pointer. Its length is what
    the lesson budget (config max_context_chars) counts, because this is what every session pays for."""
    d = Path(d)
    arts = artifacts(d)
    out = [f"# Lessons (apg agent: {d.name})"]
    rules = [a for a in arts if a.startswith("rules/")]
    if rules:
        out.append("\n## Rules\n" + "\n".join("- " + " ".join((d / a).read_text().split()) for a in rules))
    for title, pre, line in (("Skills", "skills/", SKILL_LINE),
                             ("Checks", "scripts/", "Run before you finish: {}"),
                             ("Notes", "memory/", "Background notes, read when relevant: {}")):
        items = [a for a in arts if a.startswith(pre)]
        if items:
            out.append(f"\n## {title}\n" + "\n".join("- " + line.format(f"{base}/{a}") for a in items))
    if not arts:
        out.append("\n(no lessons promoted yet)")
    return "\n".join(out) + "\n"


def hook_settings(existing=None, hook_home=None):
    """`|| exit 2`: if the launcher or Python itself fails, the call is blocked, not allowed (exit 1 = allow)."""
    s = existing or {}
    env = f"APG_HOME={shlex.quote(str(hook_home or home()))}"
    if hook_home:
        env += f" APG_PROTECT={shlex.quote(str(home()))}"
    cmd = f"{env} {launcher_cmd('hook')} || exit 2"
    s.setdefault("hooks", {}).setdefault("PreToolUse", []).append(
        {"matcher": "*", "hooks": [{"type": "command", "command": cmd}]})
    return s


def install(d, wt, hook_home=None):
    """Put an agent's context into a gym worktree: AGENTS.md/CLAUDE.md, .apg/ files, skills, boundary hook."""
    d, wt = Path(d), Path(wt)
    ctx = render(d, ".apg", gym=True)
    for f in ("AGENTS.md", "CLAUDE.md"):
        p = wt / f
        old = p.read_text() if p.exists() else ""
        p.write_text(old + ("\n\n" if old else "") + ctx)
    for sub in ART_DIRS:
        if (d / sub).exists():
            shutil.copytree(d / sub, wt / ".apg" / sub, dirs_exist_ok=True)
    if (d / "skills").exists():
        shutil.copytree(d / "skills", wt / ".claude" / "skills", dirs_exist_ok=True)
    for p in (wt / ".apg" / "scripts").glob("*"):
        p.chmod(0o755)
    sp = wt / ".claude" / "settings.local.json"
    save_json(sp, hook_settings(load_json(sp, {}), hook_home))


def activate(name):
    d = need(name)
    set_config(active_agent=name)
    (home() / "CONTEXT.md").write_text(render(d, str(d)))
    return home() / "CONTEXT.md"


def refresh_active(name):
    if config().get("active_agent") == name and exists(name):
        activate(name)


def restore(name, sha):
    """Make agents/<name> exactly what it was at commit `sha`."""
    from .core import git
    d = adir(name)
    shutil.rmtree(d, ignore_errors=True)
    git("checkout", sha, "--", f"agents/{name}")


def listing():
    return q("SELECT agent, MAX(n) AS n FROM versions GROUP BY agent ORDER BY agent")
