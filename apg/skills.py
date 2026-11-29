"""Skill benchmark: every installed skill is tested on tasks for its job, against no skill at all and against the
skills that do the same job, and only the best of each group stays enabled.

Usage data can't decide this: an agent may never pick a skill that would have helped. So each skill is put in front
of the agent on purpose (its folder is copied into the task and the prompt says to follow it), with every other skill,
hook and MCP server switched off, and the same tasks are run with no skill as the baseline.

Every result is stored with the skill's version (plugin version and commit, or its folder's git commit, plus a hash
of its files). A skill whose files change substantially is tested again; small edits keep their results.

Claude Code can switch off a skill from ~/.claude/skills (settings skillOverrides) but not one that ships in a
plugin: those are reported instead. Codex can switch off either (config.toml [[skills.config]]).
"""
import difflib, hashlib, json, math, os, re, shutil, subprocess, threading, time, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import gym
from .core import ApgError, config, home, ins, load_json, now, q, runs_dir, save_json, sha256, slug, warn
from .gym import parse_meta

AGENT = ["claude", "-p", "{prompt}", "--model", "sonnet", "--output-format", "json", "--permission-mode", "acceptEdits",
         "--allowedTools", "Bash,Read,Write,Edit,Glob,Grep", "--setting-sources", "project", "--strict-mcp-config",
         "--disable-slash-commands", "--no-session-persistence"]  # no other skills, hooks, plugins or MCP servers
FOLLOW = "Use the skill in .skill/SKILL.md for this task: read it first and follow it. Its other files are in .skill/."
SCHEMA = """
CREATE TABLE IF NOT EXISTS skill_versions(id INTEGER PRIMARY KEY, key TEXT, sha TEXT, bench_sha TEXT, version TEXT,
  source TEXT, path TEXT, text TEXT, files TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS skill_runs(id INTEGER PRIMARY KEY, ts TEXT, task TEXT, arm TEXT, sha TEXT, version TEXT,
  passed INT, output TEXT, error TEXT, seconds REAL, cost REAL);
CREATE TABLE IF NOT EXISTS skill_judgements(id INTEGER PRIMARY KEY, ts TEXT, a INT, b INT, outcome INT);
"""


def _db():
    from .core import connect
    with connect() as c:
        c.executescript(SCHEMA)


def cdir():
    return Path(os.environ.get("APG_CLAUDE_DIR", "~/.claude")).expanduser()


def xdir():
    return Path(os.environ.get("APG_CODEX_DIR", "~/.codex")).expanduser()


def sdir():
    return home() / "skillbench"


# ---------- inventory and versions ----------

def meta(text):
    """(name or None, description) from a SKILL.md: its frontmatter, else the first line of text."""
    m = re.match(r"﻿?---\s*\n(.*?)\n---", text, re.S)
    fm = m.group(1) if m else ""
    name = re.search(r"^name:\s*[\"']?([^\"'\n]+?)[\"']?\s*$", fm, re.M)
    desc = re.search(r"^description:[ \t]*(.*(?:\n[ \t]+.*)*)", fm, re.M)
    d = " ".join((desc.group(1) if desc else "").split()).strip("\"'>|- ")
    if not d:
        d = next((l.strip() for l in (text[m.end():] if m else text).splitlines() if l.strip() and not l.startswith("#")), "")
    return (name.group(1).strip() if name else None), d[:1536]


def files_of(d):
    return {p.relative_to(d).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).rglob("*")) if p.is_file() and ".git" not in p.relative_to(d).parts}


def _commit(d):
    r = subprocess.run(["git", "-C", str(d), "log", "-1", "--format=%h %cs", "--", "."], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else ""


def _plugin_dirs(root, plug, mkt):
    """Skill folders of one installed plugin: plugin.json "skills", else the marketplace entry's, else skills/*."""
    paths = load_json(root / ".claude-plugin" / "plugin.json", {}).get("skills")
    if not paths:
        for e in load_json(cdir() / "plugins" / "marketplaces" / mkt / ".claude-plugin" / "marketplace.json", {}).get("plugins", []):
            if e.get("name") == plug and e.get("skills"):
                paths = e["skills"]
    if not paths:
        return sorted(s.parent for s in root.glob("skills/*/SKILL.md"))
    out = []
    for p in [paths] if isinstance(paths, str) else paths:
        d = (root / p).resolve()
        out += [d] if (d / "SKILL.md").is_file() else sorted(s.parent for s in d.glob("*/SKILL.md"))
    return out


def inventory():
    """{key: entry} for every skill Claude Code loads: ~/.claude/skills and the skills of enabled user plugins.
    Keys are the names Claude Code lists: a folder's name for ~/.claude/skills (not the name inside SKILL.md: that is
    what skillOverrides matches, checked with a real session), "plugin:name" for a plugin's."""
    found = [(d.resolve(), "user", None, _commit(d.resolve()), d.name) for d in sorted((cdir() / "skills").glob("*"))
             if (d / "SKILL.md").is_file()]
    on = load_json(cdir() / "settings.json", {}).get("enabledPlugins", {})
    for key, insts in load_json(cdir() / "plugins" / "installed_plugins.json", {}).get("plugins", {}).items():
        if on.get(key) is not True:
            continue
        plug, mkt = key.rsplit("@", 1)
        for i in insts:
            if i.get("scope", "user") == "user":
                ver, sha = str(i.get("version") or "?"), str(i.get("gitCommitSha") or "")[:12]
                ver = ver if not sha or sha.startswith(ver[:7]) or ver.startswith(sha[:7]) else f"{ver} {sha}"
                found += [(d, key, plug, ver, None) for d in _plugin_dirs(Path(i["installPath"]), plug, mkt)]
    out = {}
    for d, source, plug, ver, folder in found:
        text = (d / "SKILL.md").read_text(errors="replace")
        name, desc = meta(text)
        name = folder or name or d.name
        key = f"{plug}:{name}" if plug else name
        if key in out:  # one plugin from two marketplaces: both are kept
            key = f"{key}#{source}"
        files = files_of(d)
        out[key] = {"key": key, "name": name, "source": source, "path": str(d), "version": ver, "desc": desc,
                    "text": text, "files": files, "locked": bool(plug), "cost": len(name) + len(desc) + len(text),
                    "sha": sha256(json.dumps(files, sort_keys=True))}
    return out


def substantial(old_text, old_files, text, files):
    """A change worth testing again: any file besides SKILL.md added, removed or edited (scripts, references), or
    SKILL.md less than 90% the same. Typo fixes and small rewordings keep the old results."""
    rest = lambda f: {k: v for k, v in f.items() if k != "SKILL.md"}  # noqa: E731
    return rest(old_files) != rest(files) or difflib.SequenceMatcher(None, old_text, text, autojunk=False).ratio() < 0.9


def scan():
    """Inventory, with every new version logged. Each entry gets "bench_sha": the version its results belong to (the
    last one that changed substantially), compared with what was last tested, so small edits can't add up unnoticed."""
    _db()
    inv = inventory()
    for k, e in inv.items():
        last = q("SELECT sha, bench_sha FROM skill_versions WHERE key=? ORDER BY id DESC LIMIT 1", (k,))
        if last and last[0]["sha"] == e["sha"]:
            e["bench_sha"] = last[0]["bench_sha"]
            continue
        tested = q("SELECT text, files, bench_sha FROM skill_versions WHERE key=? AND sha=bench_sha ORDER BY id DESC LIMIT 1", (k,))
        small = tested and not substantial(tested[0]["text"], json.loads(tested[0]["files"]), e["text"], e["files"])
        e["bench_sha"] = tested[0]["bench_sha"] if small else e["sha"]
        ins("INSERT INTO skill_versions(key,sha,bench_sha,version,source,path,text,files,ts) VALUES (?,?,?,?,?,?,?,?,?)",
            (k, e["sha"], e["bench_sha"], e["version"], e["source"], e["path"], e["text"], json.dumps(e["files"]), now()))
    return inv


# ---------- groups and tasks ----------

def _ask(cmd, prompt, timeout=600):
    """The JSON object in `cmd`'s reply to `prompt` on stdin, or None."""
    if not cmd:
        return None
    try:
        out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout).stdout
        obj = json.loads(out[out.index("{"):out.rindex("}") + 1])
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        warn(f"skill bench: model call failed ({e})")
        return None


def writer():
    return config().get("skillbench_writer") or config().get("proposer")


GROUP_PROMPT = """You sort an AI coding agent's installed skills into groups by the job they do, so that skills doing the
same job can be tested against each other and only the best kept. Put skills together only when one could replace the
other for the same request (two skills that both write commit messages), not when they merely share a topic (git).
Most skills are alone in their group.

Existing groups (id: job):
{groups}
New skills (key: description):
{skills}
For each new skill give the id of the existing group it belongs to, or a new group id (short, lowercase, hyphens) and
that group's job in one sentence. Reply with only JSON:
{"assign": {"<skill key>": "<group id>"}, "new": {"<group id>": "<job>"}}
"""


def grouped(inv):
    """{group id: {"job", "members"}}, kept in skillbench/groups.json. New skills are sorted in by the writer model
    in batches; without one (or for a skill it skips) a skill is a group of its own."""
    g = load_json(sdir() / "groups.json", {})
    for v in g.values():
        v["members"] = [k for k in v["members"] if k in inv]
    have = {k for v in g.values() for k in v["members"]}
    new = [k for k in inv if k not in have]
    for i in range(0, len(new), 40):
        batch = new[i:i + 40]
        jobs = "".join(f"- {gid}: {v['job']}\n" for gid, v in g.items() if v["members"]) or "(none yet)\n"
        obj = _ask(writer(), GROUP_PROMPT.replace("{groups}", jobs).replace(
            "{skills}", "".join(f"- {k}: {inv[k]['desc'][:300]}\n" for k in batch))) or {}
        made = {slug(str(a), 40): str(b)[:300] for a, b in (obj.get("new") or {}).items()} if isinstance(obj.get("new"), dict) else {}
        assign = obj.get("assign") if isinstance(obj.get("assign"), dict) else {}
        for k in batch:
            gid = slug(str(assign.get(k) or ""), 40)
            if gid == "x" or (gid not in g and gid not in made):
                gid = slug(k, 36)
                while gid in g and g[gid]["members"]:
                    gid += "-2"
                made[gid] = inv[k]["desc"][:300]
            g.setdefault(gid, {"job": made.get(gid) or inv[k]["desc"][:300], "members": []})["members"].append(k)
    g = {gid: v for gid, v in g.items() if v["members"]}
    save_json(sdir() / "groups.json", g)
    return g


TASK_PROMPT = """Write {n} test tasks for a benchmark of AI-agent skills that do this job: {job}
The same tasks are given to an AI coding agent once with each skill and once with no skill, and the results are
compared. So write the kind of request this job is for, typical of the user described below if that fits, and do not
name or assume any particular skill or tool.
{profile}
Each task runs headless in an empty folder (plus the small files you give it), with no internet, no accounts or API
keys, no GUI and no human to answer questions, in at most 10 minutes. If this job can't be done there (it needs an
outside service, credentials, hardware, a GUI or a person, or it is about how the agent itself works rather than a
kind of task), reply {"untestable": "<why, one sentence>"} instead.
For each task give "prompt" (what the user asks), "files" (relative path -> content the agent works with, optional,
keep it small), "check_files" (files only the check uses, such as a verifier script: they are added after the agent
has finished, so it never sees them; never put a verifier in "files"), a
"check" where the result can be tested (a shell command run in the folder afterwards that exits 0 only if the job
was done right, and fails if nothing was done: hard requirements, measured, not guessed), and a "rubric" where
quality varies beyond pass or fail (what a reviewer should compare when two results are side by side). Give at
least one of the two; give both when there are hard requirements and also better and worse ways to meet them.
Reply with only JSON: {"tasks": [{"prompt": "...", "files": {}, "check": "...", "rubric": "..."}]}
"""


def _valid(t):
    if not isinstance(t, dict) or not isinstance(t.get("prompt"), str) or not t["prompt"].strip():
        return None
    files = t.get("files") if isinstance(t.get("files"), dict) else {}
    hidden = t.get("check_files") if isinstance(t.get("check_files"), dict) else {}
    if any(not isinstance(v, str) or Path(f).is_absolute() or ".." in Path(f).parts or f.startswith(".skill")
           for f, v in [*files.items(), *hidden.items()]):
        return None
    check = t.get("check") if isinstance(t.get("check"), str) and t["check"].strip() else None
    rubric = t.get("rubric") if isinstance(t.get("rubric"), str) and t["rubric"].strip() else None
    if not (check or rubric):
        return None
    return {"prompt": t["prompt"].strip(), "files": files, "check_files": hidden if check else {}, "check": check,
            "rubric": rubric}


def _fresh(files):
    ws = runs_dir() / f"skill-{uuid.uuid4().hex[:12]}"
    for f, body in files.items():
        (ws / f).parent.mkdir(parents=True, exist_ok=True)
        (ws / f).write_text(body)
    ws.mkdir(parents=True, exist_ok=True)
    return ws


def _check(task, ws, env):
    for f, body in (task.get("check_files") or {}).items():  # only now, so the agent never saw them
        if (ws / f).is_symlink() or (ws / f).is_dir():
            shutil.rmtree(ws / f) if (ws / f).is_dir() and not (ws / f).is_symlink() else (ws / f).unlink()
        (ws / f).parent.mkdir(parents=True, exist_ok=True)
        (ws / f).write_text(body)
    cmd, _ = gym.isolate(["sh", "-c", task["check"]])
    return gym._sh(cmd, ws, env, 120)[0] == 0


def tasks_for(gid, job, n=3, harder=False):
    """The group's tasks (skillbench/tasks/<gid>.json), written once by the writer model. A check that already passes
    in the untouched folder would reward doing nothing, so that task is dropped. `harder`: the stored set separated
    nothing (an agent with no skill did as well), so write a second, harder one. None: no writer answer yet."""
    p = sdir() / "tasks" / f"{gid}.json"
    t = load_json(p, None)
    if t is not None and not harder:
        return t
    prof = sdir() / "profile.md"
    profile = f"About the user:\n{prof.read_text().strip()}\n" if prof.exists() and prof.read_text().strip() else ""
    if harder:
        profile += ("An earlier set of tasks did not separate these skills: an agent with no skill did just as well "
                    "on all of them. Write harder tasks, where real expertise in this job changes the result. The "
                    "earlier tasks were:\n" + "".join(f"- {x['prompt'][:300]}\n" for x in t.get("tasks", [])))
    obj = _ask(writer(), TASK_PROMPT.replace("{n}", str(n)).replace("{job}", job).replace("{profile}", profile))
    if obj is None:
        return None
    if obj.get("untestable"):
        t = {"untestable": str(obj["untestable"])[:300]}
    else:
        tasks, env = [], {k: v for k, v in os.environ.items() if not k.startswith("APG_")}
        for x in obj.get("tasks") or []:
            x = _valid(x)
            if not x:
                continue
            if x["check"]:
                ws = _fresh(x["files"])
                try:
                    if _check(x, ws, env):
                        continue
                finally:
                    shutil.rmtree(ws, ignore_errors=True)
            x["id"] = f"{gid}#{sha256(json.dumps(x, sort_keys=True))[:10]}"
            tasks.append(x)
        t = ({"tasks": tasks} if tasks else {"untestable": "no usable task could be written for this job"}) | (
            {"attempt": 2} if harder else {})
    t["ts"] = now()
    save_json(p, t)
    return t


# ---------- runs and judging ----------

class Budget:
    """Agent sessions plus judge calls one run of the benchmark may spend."""
    def __init__(self, n):
        self.left, self.lock = n, threading.Lock()

    def take(self, n=1):
        with self.lock:
            if self.left < n:
                return False
            self.left -= n
            return True


def agent_cmd():
    return config().get("skillbench_agent") or AGENT


def base_sha():
    return "base-" + sha256(json.dumps(agent_cmd()))[:12]


def _result(out):
    for chunk in (out, *reversed(out.strip().splitlines()[-5:])):
        try:
            v = json.loads(chunk)
            if isinstance(v, dict) and isinstance(v.get("result"), str):
                return v["result"]
        except ValueError:
            pass
    return out[-6000:]


def _files_text(ws, limit=14000):
    parts, size = [], 0
    for p in sorted(ws.rglob("*")):
        rel = p.relative_to(ws)
        if not p.is_file() or rel.parts[0] in (".skill", ".git", "node_modules", ".claude"):
            continue
        try:
            body = p.read_text()
        except (UnicodeDecodeError, OSError):
            body = f"(binary, {p.stat().st_size} bytes)"
        parts.append(f"--- {rel}\n{body[:4000]}")
        size += len(parts[-1])
        if size > limit:
            break
    return "\n".join(parts)[:limit]


def run_one(task, arm, skill):
    """One agent session on `task`, with `skill` (an inventory entry) put in front of it, or with none (arm "-")."""
    ws = _fresh(task["files"])
    try:
        prompt = task["prompt"]
        if skill:
            shutil.copytree(skill["path"], ws / ".skill", ignore=shutil.ignore_patterns(".git"))
            prompt = f"{FOLLOW}\n\n{prompt}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("APG_")}
        cmd, _ = gym.isolate([a.replace("{prompt}", prompt) for a in agent_cmd()])
        t0 = time.time()
        rc, out, err = gym._sh(cmd, ws, env, int(config().get("skillbench_timeout") or 600))
        cost, is_err = parse_meta(out)
        error = None if rc in (0, 124) and not is_err else f"agent exited {rc}: {(err or out).strip()[-200:]}"
        passed = int(_check(task, ws, env)) if task["check"] and not error else None
        output = f"{_result(out)}\n\nFiles in the folder afterwards:\n{_files_text(ws)}"
        return ins("INSERT INTO skill_runs(ts,task,arm,sha,version,passed,output,error,seconds,cost) VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (now(), task["id"], arm, skill["bench_sha"] if skill else base_sha(), skill["version"] if skill else "",
                    passed, output[:20000], error, round(time.time() - t0, 1), cost))
    finally:
        shutil.rmtree(ws, ignore_errors=True)


def runs(task_id, arm, sha, errors=False):
    """Stored runs; with `errors`, failed agent runs too (they count as failures of that arm)."""
    return q("SELECT id, passed, output, cost, seconds FROM skill_runs WHERE task=? AND arm=? AND sha=?"
             + ("" if errors else " AND error IS NULL") + " ORDER BY id", (task_id, arm, sha))


JUDGE_PROMPT = """Several AI assistants were given the same request. Rank their results against the rubric, best first.
Judge what they produced, not how long it is or how it is worded, unless the rubric says so. Results that are equally
good share a place.

Request:
{prompt}

Rubric:
{rubric}

{results}
Reply with only JSON: {"ranking": [["R2"], ["R1", "R3"]]} (best place first; every result exactly once)
"""


def _blind(text):  # a result that says which skill it followed would tell the judge which arm it came from
    return "\n".join(l for l in text.splitlines() if ".skill" not in l and "SKILL.md" not in l)


def judge(task, rs):
    """{(i, j): +1 | -1 | 0} for every pair of the runs `rs` (i < j): +1 if rs[i] is better. The judge ranks all of
    them at once (2 calls, whatever the group size, where pairwise judging grows with its square), twice, the second
    time in reverse order: a pair counts only where both rankings agree, so position bias becomes a tie. None if the
    judge gave no usable answer."""
    cmd = config().get("skillbench_judge") or writer()

    def places(order):
        body = "".join(f"Result R{n + 1}:\n{_blind(rs[i]['output'])[:5000]}\n\n" for n, i in enumerate(order))
        obj = _ask(cmd, JUDGE_PROMPT.replace("{prompt}", task["prompt"]).replace("{rubric}", task["rubric"])
                   .replace("{results}", body))
        tiers = obj.get("ranking") if isinstance(obj, dict) else None
        if not isinstance(tiers, list):
            return None
        place = {}
        for p, tier in enumerate(tiers):
            for label in (tier if isinstance(tier, list) else [tier]):
                m = re.fullmatch(r"R(\d+)", str(label).strip())
                if m and 0 < int(m.group(1)) <= len(order):
                    place.setdefault(order[int(m.group(1)) - 1], p)
        return place if len(place) == len(order) else None
    one, two = places(list(range(len(rs)))), places(list(reversed(range(len(rs)))))
    if one is None or two is None:
        return None
    sign = lambda x: (x > 0) - (x < 0)  # noqa: E731
    return {(i, j): sign(one[j] - one[i]) if sign(one[j] - one[i]) == sign(two[j] - two[i]) else 0
            for i in range(len(rs)) for j in range(i + 1, len(rs))}


def outcome(task, a, b):
    """The check decides first, as a gate; the rubric only ranks two results the check can't tell apart (in the IG
    video test the pick by eye was the model that failed lipsync, so the measured gate has to come first)."""
    if task["check"]:
        d = (a["passed"] or 0) - (b["passed"] or 0)
        if d or not task.get("rubric"):
            return d
    r = q("SELECT a, outcome FROM skill_judgements WHERE (a=? AND b=?) OR (a=? AND b=?)", (a["id"], b["id"], b["id"], a["id"]))
    if r:
        return r[0]["outcome"] if r[0]["a"] == a["id"] else -r[0]["outcome"]
    return None


# ---------- deciding ----------

def p_more(w, n):
    """One-sided sign test: chance of at least `w` wins in `n` decided comparisons if both sides were equal."""
    return sum(math.comb(n, i) for i in range(w, n + 1)) / 2 ** n if n else 1.0


def decide(arms, tally, cost, alpha, final):
    """arms: ["-", skill keys...]; tally[(a, b)] = [wins of a, wins of b, ties] over paired results.
    Returns ({skill: (state, reason)}, close). A skill goes off if no skill beats it beyond noise; among the rest only
    the best stays on. Too close to call while not `final` means more runs (close=True). At the repeat limit a tie
    goes to the cheaper skill (shorter listing and text), as only one of a group may stay on."""
    def wl(a, b):
        if (a, b) in tally:
            return tally[(a, b)]
        w, l, t = tally.get((b, a), [0, 0, 0])
        return [l, w, t]
    score = {a: sum(wl(a, b)[0] - wl(a, b)[1] for b in arms if b != a) for a in arms}
    out, close, alive = {}, False, []
    for s in arms[1:]:
        w, l, _ = wl("-", s)
        if p_more(w, w + l) <= alpha:
            out[s] = ("off", f"worse than no skill ({l} wins, {w} losses against it)")
        else:
            close |= w > l and not final
            alive.append(s)
    if alive:
        best = max(alive, key=lambda s: (score[s], -cost[s]))
        out[best] = ("on", "best of its group" if len(alive) > 1 else "not worse than no skill")
        for s in alive:
            if s == best:
                continue
            w, l, _ = wl(best, s)
            if p_more(w, w + l) <= alpha:
                out[s] = ("off", f"beaten by {best} ({w} wins, {l} losses against it)")
            elif not final:
                close = True
            else:
                out[s] = ("off", f"no better than {best} at the repeat limit ({l} wins, {w} losses against it); "
                                 f"only one of a group stays on, and {best} " + ("scored higher" if score[best] > score[s] else "costs less context"))
    return out, close


def bench(gid, members, inv, tasks, budget, jobs=3, retry=False):
    """Run and judge group `gid` until every decision is beyond noise or at the repeat limit. Results already stored
    for the same task, arm and version are reused. None if the budget ran out first (the group stays queued)."""
    arms = ["-", *members]
    sha = {a: inv[a]["bench_sha"] if a != "-" else base_sha() for a in arms}
    r0 = int(config().get("skillbench_repeats") or 2)
    cap, alpha = int(config().get("skillbench_max_repeats") or 4 * r0), float(config().get("gate_alpha") or 0.1)
    r = r0
    have = lambda t, a: runs(t["id"], a, sha[a], errors=a != "-")  # noqa: E731
    while True:
        todo = [(t, a) for t in tasks for a in arms for _ in range(max(0, r - len(have(t, a))))]
        if not budget.take(len(todo)):
            return None
        start = q("SELECT COALESCE(MAX(id), 0) AS n FROM skill_runs")[0]["n"]
        with ThreadPoolExecutor(max(1, jobs)) as ex:
            list(ex.map(lambda ta: run_one(ta[0], ta[1], inv.get(ta[1])), todo))
        base_short = any(len(runs(t["id"], "-", sha["-"])) < r for t in tasks)
        failed = q("SELECT 1 FROM skill_runs WHERE id>? AND error IS NOT NULL LIMIT 1", (start,))
        # A skill run that failed is that skill's loss (like a model that fails silently), but only if the agent
        # works without it: one fresh run with no skill tells a bad skill from an outage, as the gym's gate does.
        if base_short or (failed and budget.take(1) and q("SELECT error FROM skill_runs WHERE id=?",
                                                         (run_one(tasks[0], "-", None),))[0]["error"]):
            q("DELETE FROM skill_runs WHERE id>? AND error IS NOT NULL", (start,))
            raise ApgError(f"the agent fails even without a skill while testing {gid}; nothing decided "
                           "(see skill_runs.error, or run one agent session by hand)")
        tally = {}
        for t in tasks:
            rs = {a: have(t, a)[:r] for a in arms}
            for i, a in enumerate(arms):
                for b in arms[i + 1:]:
                    for x, y in zip(rs[a], rs[b]):
                        o = outcome(t, x, y)
                        if o is None:  # judge this repeat's whole lineup at once, then every pair in it is known
                            line = [rs[z][rs[a].index(x)] for z in arms if len(rs[z]) > rs[a].index(x)]
                            if not budget.take(2):
                                return None
                            got = judge(t, line)
                            if got is None:
                                raise ApgError(f"the judge gave no answer for {gid}; nothing decided")
                            for (i, j), v in got.items():
                                ins("INSERT INTO skill_judgements(ts,a,b,outcome) VALUES (?,?,?,?)",
                                    (now(), line[i]["id"], line[j]["id"], v))
                            o = outcome(t, x, y)
                        c = tally.setdefault((a, b), [0, 0, 0])
                        c[0 if o > 0 else 1 if o < 0 else 2] += 1
        spend = {a: [x["cost"] or 0 for t in tasks for x in have(t, a)[:r]] for a in arms}
        cost = ({a: sum(spend[a]) / len(spend[a]) for a in members} if all(any(spend[a]) for a in members)
                else {a: inv[a]["cost"] for a in members})  # measured $ per run, else characters of context
        out, close = decide(arms, tally, cost, alpha, final=r >= cap)
        separated = any(p_more(w, w + l) <= alpha or p_more(l, w + l) <= alpha for w, l, _ in tally.values())
        if not close and not separated and len(members) > 1 and retry:
            return "harder"  # nothing told the skills apart: test them on harder tasks before choosing by cost
        if not close:
            mean = lambda xs: round(sum(xs) / len(xs), 4) if xs else None  # noqa: E731
            secs = {a: [x["seconds"] or 0 for t in tasks for x in have(t, a)[:r]] for a in arms}
            return {s: {"state": st, "reason": why, "group": gid, "bench_sha": sha[s], "version": inv[s]["version"],
                        "repeats": r, "tasks": len(tasks), "ts": now(), "usd_per_run": mean(spend[s]),
                        "usd_no_skill": mean(spend["-"]), "seconds_per_run": mean(secs[s]),
                        "seconds_no_skill": mean(secs["-"])} for s, (st, why) in out.items()}
        r = min(cap, r * 2)


# ---------- applying ----------

def _codex_paths(skills):
    """Where Codex finds each of `skills`: its own folder, or a copy under ~/.codex/skills or ~/.agents/skills."""
    idx = {}
    for root in (xdir() / "skills", Path(os.environ.get("APG_AGENTS_DIR", "~/.agents")).expanduser() / "skills"):
        for s in root.glob("*/SKILL.md"):
            try:
                idx.setdefault(s.parent.resolve(), s)
                idx.setdefault(sha256(s.read_text(errors="replace")), s)
            except OSError:
                pass
    return sorted({str(idx.get(Path(e["path"]).resolve()) or idx.get(sha256(e["text"])) or "") for e in skills} - {""})


def _write(p, text):
    tmp = p.with_name(p.name + ".apg-tmp")
    tmp.write_text(text)
    if p.exists():
        os.chmod(tmp, p.stat().st_mode & 0o777)
    tmp.replace(p)


BLOCK = re.compile(r"\n?# BEGIN apg-skills.*?# END apg-skills\n?", re.S)


def _claude_overrides(change):
    """Set (value "off") or remove (value None) skillOverrides entries in Claude Code's user settings."""
    sp = cdir() / "settings.json"
    if not sp.exists():
        return
    settings = load_json(sp, {})
    ov = dict(settings.get("skillOverrides") or {})
    for name, v in change.items():
        if v:
            ov[name] = v
        else:
            ov.pop(name, None)
    if ov != (settings.get("skillOverrides") or {}):
        shutil.copy2(sp, sp.with_name("settings.json.bak-apg-skills"))
        settings["skillOverrides"] = ov
        _write(sp, json.dumps(settings, indent=2) + "\n")


def _codex_block(paths):
    cp = xdir() / "config.toml"
    if not cp.exists():
        return
    old = cp.read_text()
    block = ("\n# BEGIN apg-skills (written by `apg skills`; `apg skills undo` removes it)\n"
             + "".join(f'[[skills.config]]\npath = {json.dumps(p)}\nenabled = false\n' for p in paths)
             + "# END apg-skills\n") if paths else ""
    new = BLOCK.sub("\n", old).rstrip("\n") + "\n" + block
    if new != old:
        shutil.copy2(cp, cp.with_name("config.toml.bak-apg-skills"))
        _write(cp, new)


def apply(decisions, inv):
    """Switch off what the benchmark turned down and back on what it now keeps, touching only what apg wrote: a
    skillOverrides entry you set yourself is left alone. Claude Code can't switch off a plugin's skill on its own,
    so those go off in Codex only. Pinned skills (config skillbench_pinned) are never switched off, and at most
    config skillbench_max_off_per_run (default 10) new skills go off per run."""
    owned = load_json(sdir() / "applied.json", {})  # skill key -> {"claude": name or None}
    pinned = set(config().get("skillbench_pinned") or [])
    user_set = load_json(cdir() / "settings.json", {}).get("skillOverrides") or {}
    limit, newly, change, off = int(config().get("skillbench_max_off_per_run") or 10), 0, {}, []
    for key in list(owned):
        d = decisions.get(key, {})
        if key not in inv or d.get("state") != "off" or key in pinned:
            if owned[key].get("claude"):
                change[owned[key]["claude"]] = None
            owned.pop(key)
    for key, d in sorted(decisions.items()):
        e = inv.get(key)
        if not e or d.get("state") != "off" or key in pinned:
            continue
        if key not in owned:
            if newly >= limit:
                d["applied"] = "waiting: the limit of skills switched off per run was reached"
                continue
            newly += 1
            name = None if e["locked"] or e["name"] in user_set else e["name"]
            owned[key] = {"claude": name}
            if name:
                change[name] = "off"
        off.append(e)
        d["applied"] = ("off in Claude Code and Codex" if owned[key]["claude"] else
                        "off in Codex only: Claude Code can't switch off a plugin's skill on its own" if e["locked"] else
                        "off in Codex only: you set this skill's Claude Code entry yourself")
    _claude_overrides(change)
    _codex_block(_codex_paths(off))
    save_json(sdir() / "applied.json", owned)


def undo():
    """Remove every switch apg set, in Claude Code and Codex; the decisions are marked undone."""
    owned = load_json(sdir() / "applied.json", {})
    _claude_overrides({v["claude"]: None for v in owned.values() if v.get("claude")})
    _codex_block([])
    save_json(sdir() / "applied.json", {})
    d = load_json(sdir() / "decisions.json", {})
    for v in d.values():
        if v.get("state") == "off":
            v.update(state="on", reason="undone by apg skills undo", applied="")
    save_json(sdir() / "decisions.json", d)
    return len(owned)


# ---------- the nightly run ----------

def run(budget=150, jobs=3, say=print, dry=False):
    """Log versions, sort new skills into groups, test the groups that need it (new or substantially changed skills
    first, then groups never tested, largest first) until the budget is spent, then apply and write the report."""
    inv = scan()
    decisions = load_json(sdir() / "decisions.json", {})
    for k in list(decisions):
        if k not in inv:
            decisions.pop(k)
    # identical copies need no test: keep one (a plugin's copy if any, since that one can't be switched off)
    by_sha = {}
    for k, e in inv.items():
        by_sha.setdefault(e["sha"], []).append(k)
    copies = {}
    for ks in by_sha.values():
        keep = sorted(ks, key=lambda k: (not inv[k]["locked"], k))[0]
        for k in ks:
            if k != keep:
                copies[k] = keep
                decisions[k] = {"state": "off", "reason": f"identical copy of {keep}", "group": "",
                                "bench_sha": inv[k]["bench_sha"], "version": inv[k]["version"], "ts": now()}
    g = grouped({k: e for k, e in inv.items() if k not in copies})

    def due(gid):
        return any(decisions.get(k, {}).get("bench_sha") != inv[k]["bench_sha"]
                   or decisions.get(k, {}).get("group") != gid for k in g[gid]["members"])
    # groups tested before come first (one of their skills is new or changed), then the largest untested ones
    queue = sorted((gid for gid in g if due(gid)), key=lambda gid: (
        not any(k in decisions for k in g[gid]["members"]), -len(g[gid]["members"]), gid))
    b, done = Budget(budget), 0
    for gid in queue:
        members = sorted(g[gid]["members"])
        t = tasks_for(gid, g[gid]["job"])
        if t is None:
            say(f"{gid}: no task writer answer; tried again next run")
            continue
        if "untestable" in t:
            for k in members:
                decisions[k] = {"state": "on", "reason": f"not testable here: {t['untestable']}", "group": gid,
                                "bench_sha": inv[k]["bench_sha"], "version": inv[k]["version"], "ts": now()}
            continue
        try:
            res = bench(gid, members, inv, t["tasks"], b, jobs, retry=t.get("attempt", 1) < 2)
            if res == "harder":
                t = tasks_for(gid, g[gid]["job"], harder=True)
                if t is None or "untestable" in t:
                    say(f"{gid}: no harder tasks could be written; tried again next run")
                    continue
                say(f"{gid}: the first tasks told the skills apart from nothing; testing on harder ones")
                res = bench(gid, members, inv, t["tasks"], b, jobs)
        except ApgError as err:
            say(f"stopped: {err}")
            break
        if res is None:
            say(f"budget spent; {len(queue) - done} group(s) still queued")
            break
        decisions.update(res)
        done += 1
        save_json(sdir() / "decisions.json", decisions)
        say(f"{gid}: " + "; ".join(f"{k} {v['state']} ({v['reason']})" for k, v in sorted(res.items())))
    if dry:  # decide and report, but switch nothing
        report(inv, decisions)
        return decisions
    apply(decisions, inv)
    save_json(sdir() / "decisions.json", decisions)
    with open(sdir() / "decisions.log", "a") as f:
        f.write(json.dumps({"ts": now(), "decisions": decisions}) + "\n")
    report(inv, decisions)
    return decisions


def report(inv, decisions):
    rows = sorted(inv.values(), key=lambda e: (decisions.get(e["key"], {}).get("group", "~"), e["key"]))
    lines = ["# Skill benchmark", "", f"{len(inv)} skills, {sum(1 for d in decisions.values() if d.get('state') == 'off')} "
             f"switched off, {sum(1 for k in inv if k not in decisions)} not tested yet. Updated {now()[:16]}.", "",
             "Cost and time are per run, with the skill against without it.", "",
             "| skill | version | group | state | why | cost | time | applied |", "|---|---|---|---|---|---|---|---|"]
    for e in rows:
        d = decisions.get(e["key"], {})
        vs = lambda a, b, f: f"{f(d[a])} vs {f(d[b])}" if d.get(a) is not None and d.get(b) is not None else ""  # noqa: E731
        lines.append(f"| {e['key']} | {e['version'] or e['sha'][:8]} | {d.get('group', '')} | {d.get('state', 'not tested')} "
                     f"| {d.get('reason', '')} | {vs('usd_per_run', 'usd_no_skill', lambda x: f'${x:.3f}')} "
                     f"| {vs('seconds_per_run', 'seconds_no_skill', lambda x: f'{x:.0f}s')} | {d.get('applied', '')} |")
    (sdir() / "report.md").write_text("\n".join(lines) + "\n")
    return sdir() / "report.md"
