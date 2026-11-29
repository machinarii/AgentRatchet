"""Build a gym from a repo's own fix history: every fix commit that changed source and tests together is a task.

The task starts from the commit before the fix; the tests the fix added or changed are its hidden verifier. Each task
is proven before it is registered: those tests must fail on the old code and pass with the real fix. Extra checks
(lint, typecheck) are added to a task only if the real fix passes them, so each failure the agent sees is its own.

The gym lives in its own folder, not in your working copy: a new repo that holds only the pre-fix commits (shallow,
so the fixes themselves are not in it), plus a copy of the dependency folder that each run links to.

  python3 bench/gym_from_fixes.py --repo ~/projects/app --dest ~/.local/share/apg-gym/app --branch master \
      --check 'npx tsc --noEmit' --max 15

Task prompts are written by the proposer (config.json "proposer") from the fix's message and diff; without one the
commit message is the prompt. Re-running skips tasks that already exist.
"""
import argparse, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from apg import evolve as E, gym as G  # noqa: E402
from apg.core import slug  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--repo", required=True, help="your working copy (only read)")
p.add_argument("--dest", required=True, help="folder for the gym repo, dependency copy and hidden tests")
p.add_argument("--branch", default="HEAD")
p.add_argument("--since", default="8 months ago")
p.add_argument("--max", type=int, default=15, help="stop after this many tasks exist")
p.add_argument("--grep", default="^fix", help="commit subjects to use (extended regex, case-insensitive)")
p.add_argument("--test-re", default=r"^(src|addons)/.*\.test\.tsx?$", help="which changed files are tests")
p.add_argument("--src-re", default=r"^src/", help="a fix must also change a non-test file matching this")
p.add_argument("--avoid-re", default=r"package(-lock)?\.json|pnpm-lock|yarn\.lock|^prisma/|vitest\.|tsconfig|eslint\.config",
               help="skip fixes that touch these (the copied dependencies would not match)")
p.add_argument("--test-cmd", default="npx vitest run {tests}")
p.add_argument("--check", action="append", default=[], help="extra verifier, kept per task if the real fix passes it")
p.add_argument("--deps", default="node_modules", help="dependency folder to copy once and link into every run")
p.add_argument("--max-files", type=int, default=10)
p.add_argument("--timeout", type=int, default=600)
p.add_argument("--dry", action="store_true", help="prove the tasks but register nothing and write no prompts")
o = p.parse_args()
SRC, DEST = Path(o.repo).expanduser().resolve(), Path(o.dest).expanduser().resolve()
REPO, DEPS = DEST / "repo", DEST / o.deps

PROMPT = """You are writing a task for a coding agent from a real bug fix. Below are the fix's commit message and
diff. Write the bug report a maintainer would have filed BEFORE the fix existed, so that an agent working on the code
as it was can fix it.
- Describe the wrong behaviour and the expected behaviour, covering every behaviour the tests check.
- Name the files and existing functions involved. If the tests import or call anything that does not exist before
  the fix (a new export, parameter or file), state its exact name, location and signature: hidden tests rely on it.
- Do not include the fix's code, and do not mention the tests or this commit.
- At most 200 words.
Reply with only JSON: {"prompt": "..."}

"""


def sh(cmd, cwd, timeout=None):
    r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True, errors="replace",
                       timeout=timeout or o.timeout)
    return r.returncode, r.stdout + r.stderr


def git(*a, cwd=SRC):
    rc, out = sh(["git", *a], cwd)
    if rc:
        sys.exit(f"git {' '.join(a)}: {out.strip()[-400:]}")
    return out


def put(sha, path, dst):
    """Write `path` as it is at `sha` under `dst` (bytes, so images and the like survive)."""
    f = dst / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(subprocess.run(["git", "show", f"{sha}:{path}"], cwd=SRC, capture_output=True, check=True).stdout)


DEST.mkdir(parents=True, exist_ok=True)
if not (REPO / ".git").exists():
    git("init", "-q", str(REPO), cwd=DEST)
if not DEPS.exists() and (SRC / o.deps).exists():
    sh(["cp", "-a", "--reflink=auto", str(SRC / o.deps), str(DEPS)], DEST, 3600)
setup = f"ln -s {DEPS} {o.deps}" if DEPS.exists() else None

have = [t for t in G.split()["train"] + G.split()["holdout"] if G.load_task(t)["repo"] == str(REPO)]
made = 0
for line in git("log", o.branch, "--no-merges", f"--since={o.since}", "-E", "-i", f"--grep={o.grep}", "--format=%H %s").splitlines():
    if len(have) + made >= o.max:
        break
    sha, subject = line.split(" ", 1)
    tid = f"{slug(subject, 28)}-{sha[:7]}"
    if tid in have:
        continue
    files = [l.split("\t") for l in git("diff-tree", "--no-commit-id", "-r", "--name-status", f"{sha}^", sha).splitlines()]
    tests = [f for s, f in files if s in "AM" and re.search(o.test_re, f)]
    code = [(s, f) for s, f in files if f not in tests]
    if (not tests or not any(re.search(o.src_re, f) for _, f in code) or len(files) > o.max_files
            or any(re.search(o.avoid_re, f) for _, f in files) or any(s not in "AMD" for s, _ in files)):
        continue
    parent = git("rev-parse", f"{sha}^").strip()
    # shallow, by commit id: the gym repo gets this one commit and nothing after it
    git("-c", "uploadpack.allowAnySHA1InWant=true", "fetch", "-q", "--depth=1", str(SRC), parent, cwd=REPO)
    git("update-ref", f"refs/gym/{tid}", parent, cwd=REPO)
    stage = DEST / "hidden" / tid
    shutil.rmtree(stage, ignore_errors=True)
    for f in tests:
        put(sha, f, stage)
    wt = Path(tempfile.mkdtemp(prefix="apg-gymcheck-")) / "wt"
    git("worktree", "add", "--detach", "-q", str(wt), parent, cwd=REPO)
    try:
        if setup:
            sh(setup, wt)
        shutil.copytree(stage, wt, dirs_exist_ok=True)
        test_cmd = o.test_cmd.format(tests=" ".join(tests))
        t0 = time.time()
        before, _ = sh(test_cmd, wt)
        for s, f in code:
            (wt / f).unlink(missing_ok=True) if s == "D" else put(sha, f, wt)
        after, out = sh(test_cmd, wt)
        took = time.time() - t0
        if before == 0 or after != 0:
            print(f"skip {tid}: " + ("tests already pass before the fix" if before == 0 else
                                     f"tests fail even with the fix: {out.strip()[-200:]!r}"), flush=True)
            git("update-ref", "-d", f"refs/gym/{tid}", cwd=REPO)
            shutil.rmtree(stage)
            continue
        checks = [test_cmd] + [c for c in o.check if sh(c, wt)[0] == 0]
    finally:
        git("worktree", "remove", "--force", str(wt), cwd=REPO)
    made += 1
    hold = (len(have) + made) % 3 == 0  # every third task is held out
    print(f"ok   {tid}: {len(tests)} test file(s), {len(checks)} check(s), tests took {took:.0f}s"
          f"{', held out' if hold else ''}", flush=True)
    if o.dry:
        continue
    body = git("log", "-1", "--format=%B", sha)
    diff = lambda paths: git("diff", f"{sha}^", sha, "--", *paths)[:7000]  # noqa: E731
    obj = E.ask(PROMPT + f"Commit message:\n{body}\nSource diff:\n{diff([f for _, f in code])}\nTest diff:\n{diff(tests)}") or {}
    prompt = obj.get("prompt") if isinstance(obj.get("prompt"), str) and obj["prompt"].strip() else f"Fix this bug: {body.strip()}"
    G.add_task(tid, prompt, REPO, checks, ref=parent, setup=setup, timeout=o.timeout, holdout=hold,
               hidden=sorted(stage.iterdir()))
s = G.split()
print(f"{made} task(s) added; the gym now has {len(s['train'])} train and {len(s['holdout'])} held-out")
