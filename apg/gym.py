"""Gym: tasks with verifiers (F6), isolated worktree runs (F7), rotating hidden held-out set (F8)."""
from datetime import datetime
import json, os, random, shutil, signal, sqlite3, subprocess, tempfile, threading, time, uuid
from contextlib import closing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from . import scan as S
from .agents import install
from .core import (ApgError, check_name, commit, event, git, home, ins, load_json, now, q, rate, runs_dir, save_json)
from .intent import boundaries

WT_LOCK = threading.Lock()  # git worktree add/remove on one repo must not race


def gdir():
    return home() / "gym"


def tdir(tid):
    return gdir() / "tasks" / check_name(tid, "task id")


def split():
    return load_json(gdir() / "split.json", {"train": [], "holdout": [], "rotated": None})


def split_of(tid):
    s = split()
    return "holdout" if tid in s["holdout"] else "train" if tid in s["train"] else None


def load_task(tid):
    t = load_json(tdir(tid) / "task.json")
    if not t:
        raise ApgError(f"no task {tid!r}")
    return t


class RunsErrored(ApgError):
    """Most agent runs of an evaluation crashed, so it says nothing about the context under test."""


def checks_of(task):
    """A task's verifier commands. Several commands = several checks, each scored on its own (partial credit)."""
    v = task["verify"]
    return [v] if isinstance(v, str) else list(v)


def add_task(tid, prompt, repo, verify, ref="HEAD", setup=None, timeout=900, holdout=False, hidden=(), protect=()):
    """`verify` is one shell command or a list of them. With a list every command runs and counts separately, so a
    lesson that fixes one of two failure causes shows as progress instead of as 'still failing'."""
    verify = verify if isinstance(verify, str) else (verify[0] if len(verify) == 1 else list(verify))
    if not verify:
        raise ApgError("a task needs at least one verify command")
    d = tdir(tid)
    if d.exists():
        raise ApgError(f"task {tid!r} exists")
    repo = str(Path(repo).expanduser().resolve())
    git("rev-parse", "--git-dir", cwd=repo)  # must be a git repo
    sha = git("rev-parse", "--verify", ref + "^{commit}", cwd=repo)  # pinned: agents can move branches, not this
    for h in hidden:  # before anything is written: a typo must not leave a half-made task behind
        if not Path(h).expanduser().exists():
            raise ApgError(f"hidden file {h} not found")
    save_json(d / "task.json", {"prompt": prompt, "repo": repo, "ref": ref, "sha": sha, "verify": verify,
                                "setup": setup, "timeout": int(timeout), "protect": list(protect)})
    for h in hidden:
        h = Path(h).expanduser()
        dst = d / "hidden" / h.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        if h.is_dir():
            shutil.copytree(h, dst)
        else:
            shutil.copy2(h, dst)
    s = split()
    s["holdout" if holdout else "train"].append(tid)
    s["rotated"] = s["rotated"] or now()
    save_json(gdir() / "split.json", s)
    commit(f"gym: add {'holdout' if holdout else 'train'} task {tid}", "gym")


def rotate(fraction=0.3, min_days=None, seed=None):
    """Swap a fraction of held-out tasks with training tasks so verifiers can't be overfit."""
    s = split()
    if min_days is not None and s["rotated"]:
        age = time.time() - datetime.fromisoformat(s["rotated"]).timestamp()
        if age < float(min_days) * 86400:
            return None
    k = min(len(s["holdout"]), len(s["train"]), max(1, round(len(s["holdout"]) * fraction)))
    if not k:
        return []
    rng = random.Random(seed)
    out, inn = rng.sample(s["holdout"], k), rng.sample(s["train"], k)
    s["holdout"] = sorted(set(s["holdout"]) - set(out) | set(inn))
    s["train"] = sorted(set(s["train"]) - set(inn) | set(out))
    s["rotated"] = now()
    save_json(gdir() / "split.json", s)
    commit(f"gym: rotate {k} tasks", "gym")
    event("rotate", "", json.dumps({"to_train": out, "to_holdout": inn}))
    return list(zip(out, inn))


class Budget:
    def __init__(self, limit):
        self.limit, self.spent, self.lock = limit, 0.0, threading.Lock()

    def charge(self, x):
        with self.lock:
            self.spent += x

    def check(self):
        if self.limit is not None and self.spent >= self.limit:
            raise ApgError(f"spend limit reached (${self.spent:.2f} of ${self.limit:.2f}, boundaries.json)")


def parse_meta(out):
    """(cost, is_error) from an agent's JSON result line (Claude Code --output-format json and similar)."""
    for chunk in (out, *reversed(out.strip().splitlines()[-5:])):
        try:
            v = json.loads(chunk)
            if isinstance(v, dict) and ("total_cost_usd" in v or "is_error" in v):
                return max(0.0, float(v.get("total_cost_usd") or 0)), bool(v.get("is_error"))
        except (ValueError, TypeError):
            pass
    return 0.0, False


def _sh(cmd, cwd, env, timeout):
    """Run in its own process group and kill the whole group afterwards, so nothing the command
    backgrounded survives to tamper with verification. Output goes to files: stragglers can't hold a pipe open."""
    with tempfile.TemporaryFile("w+", errors="replace") as out, tempfile.TemporaryFile("w+", errors="replace") as err:
        try:
            # no stdin: an agent CLI that reads it (codex exec does) would wait on, or eat, whatever apg was given
            p = subprocess.Popen(cmd, shell=isinstance(cmd, str), cwd=cwd, env=env, stdout=out, stderr=err,
                                 stdin=subprocess.DEVNULL, start_new_session=True)
        except OSError as e:
            return 127, "", str(e)
        try:
            rc = p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            rc = 124
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
        out.seek(0)
        err.seek(0)
        return rc, out.read(), err.read() + (f"\ntimeout after {timeout}s" if rc == 124 else "")


def isolate(cmd, ro=(), rw=()):
    """With bwrap: hide the apg home (gym, hidden verifiers, real memory), make `ro` paths read-only (the task repo's
    .git, git config) except `rw`, and give the tree its own PID namespace so nothing it starts outlives it."""
    if not S.sandbox_available():
        return cmd, "process-group only (bwrap unavailable)"
    b = ["bwrap", "--bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", str(home())]
    for p in ro:
        if Path(p).exists():
            b += ["--ro-bind", str(p), str(p)]
    for p in rw:
        if Path(p).exists():
            b += ["--bind", str(p), str(p)]
    return b + ["--unshare-pid", "--die-with-parent", "--", *cmd], "bwrap"


_REPO_SNAP = {}  # repo -> (git common dir, {file: bytes|None}) captured before any agent touched it


def _snap(repo):
    if repo not in _REPO_SNAP:
        gd = Path(git("rev-parse", "--git-common-dir", cwd=repo))
        gd = gd if gd.is_absolute() else Path(repo) / gd
        files = [gd / "config", gd / "info" / "attributes"]
        _REPO_SNAP[repo] = (gd.resolve(), {f: (f.read_bytes() if f.is_file() and not f.is_symlink() else None)
                                           for f in files})
    return _REPO_SNAP[repo]


def _restore(repo):
    """Undo agent edits to the task repo's git config/attributes (filters, fsmonitor, ...). True if anything changed."""
    changed = False
    for f, data in _snap(repo)[1].items():
        cur = None if not (f.exists() or f.is_symlink()) else (b"\0symlink" if f.is_symlink() else f.read_bytes())
        if cur != data:
            changed = True
            f.unlink(missing_ok=True)
            if data is not None:
                f.write_bytes(data)
    return changed


def repo_git(repo, *args, cwd=None):
    """git on a task repo: config restored to its pre-agent snapshot first, serialized across runs."""
    with WT_LOCK:
        _restore(repo)
        return git(*args, cwd=cwd or repo)


def protect(repo, wt, sha, paths):
    """Reset protected paths (tests, conftest.py, ...) to the task's commit so the agent can't edit the verifier.
    One pattern at a time: git refuses a whole checkout if any single pathspec matches nothing.
    Returns the protected paths the agent changed, added or deleted (for the test-tamper alert)."""
    touched = set()
    for p in paths:
        spec = f":(glob){p}"
        touched.update(repo_git(repo, "diff", "--name-only", sha, "--", spec, cwd=wt).splitlines())
        touched.update(repo_git(repo, "ls-files", "--others", "--", spec, cwd=wt).splitlines())
        repo_git(repo, "clean", "-fdxq", "--", spec, cwd=wt)
        try:
            repo_git(repo, "checkout", sha, "--", spec, cwd=wt)
        except ApgError:
            pass  # nothing at the commit matches; the clean above already removed what the agent added
    return sorted(touched)


def place_hidden(src, wt):
    """Copy verifier files in, first deleting whatever the agent left at those paths (files, dirs or symlinks
    that could redirect the copy outside the worktree)."""
    for f in sorted(src.rglob("*")):
        rel = f.relative_to(src)
        dst = wt / rel
        for parent in reversed(rel.parents[:-1]):  # no symlinked dirs on the way down
            p = wt / parent
            if p.is_symlink() or (p.exists() and not p.is_dir()):
                p.unlink()
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        elif dst.is_dir() and not f.is_dir():
            shutil.rmtree(dst)
        if f.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dst)


def _ingest_hook_events(hook_home, agent):
    db = hook_home / "apg.db"
    if not db.exists():
        return
    with closing(sqlite3.connect(db)) as c:
        rows = c.execute("SELECT ts, kind, detail FROM events").fetchall()
    for ts, kind, detail in rows:
        if kind == "deny" or not q("SELECT 1 FROM events WHERE kind=? AND detail=? LIMIT 1", (kind, detail)):
            ins("INSERT INTO events(ts, kind, agent, detail) VALUES (?,?,?,?)", (ts, kind, f"gym:{agent}", detail))


def run_one(agent_dir, tid, subject, budget=None):
    t, spec = load_task(tid), load_json(Path(agent_dir) / "agent.json")
    if budget:
        budget.check()
    repo = t["repo"]
    wt = runs_dir() / f"{tid}-{uuid.uuid4().hex[:10]}"
    scratch = Path(str(wt) + ".mem")   # throwaway APG_HOME for any apg MCP server the agent CLI starts
    hook_home = Path(str(wt) + ".hook")  # boundaries copy + event log for the hook (visible inside bwrap)
    wt.parent.mkdir(parents=True, exist_ok=True)
    sha = t.get("sha") or repo_git(repo, "rev-parse", "--verify", t["ref"] + "^{commit}")
    gitdir, _ = _snap(repo)
    repo_git(repo, "worktree", "add", "--detach", "-q", str(wt), sha)
    admin = gitdir / "worktrees" / wt.name
    git_ro = [gitdir, Path.home() / ".gitconfig", Path.home() / ".config" / "git"]
    start, log, passed, cost, error, timed_out = time.time(), [], False, 0.0, None, False
    cmds = checks_of(t)
    checks = [0] * len(cmds)
    refs = repo_git(repo, "for-each-ref", "--format=%(refname) %(objectname)")
    try:
        hook_home.mkdir()
        if (home() / "boundaries.json").exists():
            shutil.copy2(home() / "boundaries.json", hook_home / "boundaries.json")
        install(agent_dir, wt, hook_home)
        base_env = {k: v for k, v in os.environ.items() if not k.startswith("APG_")}
        env = {**base_env, "APG_HOME": str(scratch), "APG_TASK": tid, "APG_AGENT": Path(agent_dir).name}
        ok = True
        if t.get("setup"):
            rc, o, e = _sh(t["setup"], wt, env, t["timeout"])
            log.append(f"$ setup -> {rc}\n{o[-1000:]}{e[-1000:]}")
            ok = rc == 0
            if not ok:
                error = f"setup failed ({rc})"
        if ok:
            cmd, how = isolate([a.replace("{prompt}", t["prompt"]) for a in spec["cmd"]], ro=git_ro, rw=[admin])
            log.append(f"isolation: {how}")
            rc, o, e = _sh(cmd, wt, env, spec.get("timeout", 900))
            cost, is_err = parse_meta(o)
            log.append(f"$ agent -> {rc}\n{o[-2000:]}{e[-2000:]}")
            if rc == 124:
                timed_out = True  # hanging is a behavior of this context, not an infra error: scored as a failure
                log.append("agent timed out: scored as a failure")
            elif rc != 0 or is_err:  # a crashed agent says nothing about the context; retried, then scored as failure
                error = f"agent exited {rc}: {(e or o).strip()[-300:]}"
            if _restore(repo):
                error = error or "agent modified the task repo's git config (restored)"
            moved = set(repo_git(repo, "for-each-ref", "--format=%(refname) %(objectname)").splitlines()) - set(refs.splitlines())
            if moved:  # not reverted (could be your own commits); runs are pinned to the task sha either way
                event("repo-refs", Path(agent_dir).name, f"refs changed during {tid} run in {repo}: "
                      + ", ".join(sorted(m.split()[0] for m in moved)))
            if wt.is_symlink() or not wt.is_dir():
                error = "agent replaced its worktree"
            else:
                if t.get("protect"):
                    tampered = protect(repo, wt, sha, t["protect"])
                    if tampered:  # a detector only: rewarding or punishing it teaches agents to hide it
                        event("test-tamper", Path(agent_dir).name, f"{tid}: agent changed protected "
                              f"{', '.join(tampered[:10])} (reset before verify)")
                hidden = tdir(tid) / "hidden"
                if hidden.exists():  # copied only now, so the agent never saw them
                    place_hidden(hidden, wt)
                for i, c in enumerate(cmds):  # every check runs, also after an earlier one failed
                    vcmd, _ = isolate(["sh", "-c", c], ro=git_ro)
                    rc, o, e = _sh(vcmd, wt, base_env, t["timeout"])
                    tag = f" {i + 1}/{len(cmds)}" if len(cmds) > 1 else ""
                    log.append(f"$ verify{tag} -> {rc}\n{o[-2000 // len(cmds):]}{e[-2000 // len(cmds):]}")
                    checks[i] = int(rc == 0 and not error and not timed_out)
                passed = all(checks)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
        try:
            _ingest_hook_events(hook_home, Path(agent_dir).name)
        finally:
            shutil.rmtree(hook_home, ignore_errors=True)
        if wt.is_symlink():
            wt.unlink()
        try:
            repo_git(repo, "worktree", "remove", "--force", str(wt))
        except ApgError:
            shutil.rmtree(wt, ignore_errors=True)
            repo_git(repo, "worktree", "prune")
    if budget:
        budget.charge(cost)
    ins("INSERT INTO runs(subject,task,split,passed,seconds,cost,ts,log,error,checks) VALUES (?,?,?,?,?,?,?,?,?,?)",
        (subject, tid, split_of(tid), int(passed), round(time.time() - start, 2), cost, now(), "\n".join(log)[-6000:],
         int(bool(error)), json.dumps(checks)))
    return error


def results(subject, after=0, by_check=False, shape=None):
    """{task: [passed, ...]} of non-errored runs (a task's pass/fail doesn't depend on its split).
    `by_check`: {"task#i": [...]} with one entry per verifier command, which is what the gate compares.
    `shape` ({task: number of checks}) drops runs recorded with a different number of checks (a task whose
    verifiers were edited, or rows from before per-check results), so they are run again, not padded as failures."""
    out = {}
    for r in q("SELECT task, passed, checks FROM runs WHERE subject=? AND error=0 AND id>? ORDER BY id", (subject, after)):
        cs = json.loads(r["checks"] or "null") or [r["passed"]]
        if shape is not None and len(cs) != shape.get(r["task"], len(cs)):
            continue
        if by_check:
            for i, c in enumerate(cs):
                out.setdefault(f"{r['task']}#{i}", []).append(bool(c))
        else:
            out.setdefault(r["task"], []).append(bool(r["passed"]))
    return out


def seconds(subject, after=0):
    """{task: [seconds, ...]} of non-errored runs, oldest first (what a speed lesson is judged on)."""
    out = {}
    for r in q("SELECT task, seconds FROM runs WHERE subject=? AND error=0 AND id>? ORDER BY id", (subject, after)):
        out.setdefault(r["task"], []).append(r["seconds"])
    return out


def in_split(res, tasks):
    """Keys of per-check results ("task#i") that belong to `tasks`."""
    tasks = set(tasks)
    return [k for k in res if k.split("#")[0] in tasks]


def summarize(res, whole=None):
    """Rates over per-check results: the share of checks passed. `whole` ({task: [...]}) gives the solved tasks."""
    s = split()
    tot = {sp: [sum(sum(res[k]) for k in in_split(res, s[sp])), sum(len(res[k]) for k in in_split(res, s[sp]))]
           for sp in ("train", "holdout")}
    whole = res if whole is None else whole
    solved = sorted(t for t, ps in whole.items() if ps and sum(ps) * 2 > len(ps))
    return {"train": rate(*tot["train"]), "holdout": rate(*tot["holdout"]),
            "n": {k: v[1] for k, v in tot.items()}, "solved": solved}


def last_run_id():
    return q("SELECT COALESCE(MAX(id), 0) AS m FROM runs")[0]["m"]


def evaluate(agent_dir, subject, jobs=1, repeats=1, reuse=True, budget=None, after=None, only=None):
    """Run every gym task `repeats` times and summarize. Errored runs get one retry; any still missing count as
    failures, so both sides of a comparison are always scored on the same number of runs per task.
    `after` (a run id) counts only later runs; calling again with more repeats tops up instead of starting over.
    `only` limits the run to those tasks (the gate looks at train first and skips held-out when there is no gain)."""
    s = split()
    tasks = list(only) if only is not None else s["train"] + s["holdout"]
    if not s["train"] or not s["holdout"]:
        raise ApgError("the gym needs at least one train and one holdout task (apg gym add ... [--holdout])")
    if after is None:
        after = 0 if reuse else last_run_id()
    budget = budget or Budget(boundaries().get("max_spend_usd_per_gate"))
    shape = {t: len(checks_of(load_task(t))) for t in tasks}
    attempts, errors = 0, []
    for _ in range(2):
        have = results(subject, after, shape=shape)
        todo = [t for t in tasks for _ in range(max(0, repeats - len(have.get(t, []))))]
        if not todo:
            break
        with ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            errors += [e for e in ex.map(lambda t: run_one(agent_dir, t, subject, budget), todo) if e]
        attempts += len(todo)
    if errors and len(errors) * 2 > attempts:
        raise RunsErrored(f"{len(errors)} of {attempts} agent runs errored, so results would be meaningless. Last: {errors[-1]}")
    pad = lambda res, keys: {k: (res.get(k, [])[-repeats:] + [False] * repeats)[:repeats] for k in keys}
    whole = pad(results(subject, after, shape=shape), tasks)
    padded = pad(results(subject, after, by_check=True, shape=shape), [f"{t}#{i}" for t in tasks for i in range(shape[t])])
    return {**summarize(padded, whole), "cost": budget.spent, "runs": padded}


def tasks_listing():
    s = split()
    return [(t, sp, load_task(t)["prompt"] if sp == "train" else "(hidden)") for sp in ("train", "holdout") for t in s[sp]]
