"""Use apg on its own code: do agents that work on apg learn anything from apg's own past bugs?

Each gym task is this repo with one real, previously fixed bug put back, and a bug report as the prompt. The agent sees
the code and the older part of the test suite (which does not cover the bug). The hidden verifier is the full suite.
`apg evolve` then runs the normal loop: score the agent, draft lessons from what it fails, gate them.

  python3 bench/dogfood.py --check                         # build the gym and prove every planted bug (no agent runs)
  python3 bench/dogfood.py --agent codex -r 3 -j 4         # the real thing; prints the lessons that were promoted
The apg home it uses is kept (path printed), so `APG_HOME=<path> bin/apg lineage main` etc. work afterwards.
"""
import argparse, json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
p = argparse.ArgumentParser()
p.add_argument("--check", action="store_true", help="only build the gym and verify the planted bugs")
p.add_argument("--smoke", action="store_true", help="run the gym once with a scripted agent that applies the known fix "
               "(every task must pass) and once with one that does nothing (every task must fail); no model")
p.add_argument("--agent", choices=["claude", "codex"], default="codex")
p.add_argument("--model")
p.add_argument("-r", "--repeats", type=int, default=3)
p.add_argument("-j", "--jobs", type=int, default=4)
p.add_argument("--rounds", type=int, default=2)
p.add_argument("--home", help="apg home to use (default: a new folder under the temp dir)")
o = p.parse_args()

# id, held-out?, file, the fixed code, the buggy code it replaces, the bug report (symptom only, no location)
BUGS = [
    ("stdin", False, "apg/gym.py", "stdin=subprocess.DEVNULL, start_new_session=True)", "start_new_session=True)",
     "Gym runs hang until the timeout when the agent CLI reads standard input (codex exec does) and apg itself was "
     "started with an open stdin, e.g. from another program's pipe. Nothing a gym run starts through its shell helper "
     "(setup, agent or verifier) may inherit apg's stdin: each must see end-of-input at once."),
    ("grouping", False, "apg/evolve.py", 'groups.setdefault(failure_signature(last(t, 0)) or f"task:{t}", []).append(t)',
     'groups.setdefault(f"task:{t}", []).append(t)',
     "`apg propose` drafts one candidate per failing train task even when several tasks fail with the same verifier "
     "message (apart from quoted names, numbers and paths). Tasks that fail the same way should share one candidate."),
    ("noise", False, "apg/evolve.py", "    if p_shift(base, cand, tr) <= alpha and hc >= hb:", "    if hc >= hb:",
     "The gate promotes a candidate whose only advantage is one extra passing run out of six on train. That is within "
     "noise: with runs left to spend it should ask for more (not decide yet), and at the repeat limit it should reject."),
    ("train-first", False, "apg/evolve.py", '                if ev["cand"]["train"] <= ev["base"]["train"]:', "                if False:",
     "Gating a candidate that brings no train gain still runs every held-out task for it. Those runs are wasted and "
     "each one is an extra look at the hidden set: without a train gain the held-out tasks must not be run at all."),
    ("names", False, "apg/evolve.py", "    while A.artifact_path(kind, name) in taken:", "    while False:",
     "When the proposer drafts a second lesson and gives it the same name as a lesson the agent already has, promoting "
     "it silently replaces the first lesson. A drafted lesson must get a free name instead (name-2, name-3, ...)."),
    ("checks", False, "apg/gym.py", "                    checks[i] = int(rc == 0 and not error and not timed_out)",
     "                    checks[i] = int(rc == 0 and not error and not timed_out)\n                checks = [int(all(checks))] * len(cmds)",
     "A task with several --verify commands is scored all-or-nothing: when the first check passes and the second fails, "
     "both are recorded as failed. Each check must be recorded on its own, so a lesson that fixes one of two failure "
     "causes shows as progress (0% -> 50%)."),
    ("trim-mode", False, "apg/evolve.py", '    mode = "remove" if c["kind"] == "remove" or trim or ev0.get("demote") else "speed" if ev0.get("speed") else c["kind"]',
     '    mode = "speed" if ev0.get("speed") else c["kind"]',
     "A trim candidate (a lesson with one part left out, drafted by `apg propose` once nothing is failing) is always "
     "rejected with 'no train gain'. A shortened lesson can't raise the score; it should be kept when the scores hold."),
    ("rollback", False, "apg/evolve.py", '"log,error,checks FROM runs WHERE subject=?"', '"log,error,NULL FROM runs WHERE subject=?"',
     "After `apg rollback`, the restored version's cached results for tasks with several checks are wrong: the first "
     "check carries the whole-task result and the other checks are missing, so its baseline reads lower than it was."),
    ("loop-errors", True, "apg/evolve.py", "            except CandidateSkipped as err:\n                # Only these.",
     "            except ApgError as err:\n                # Only these.",
     "When `apg evolve` hits an error that has nothing to do with the candidate (say the spend limit is reached), it "
     "marks the waiting candidate as rejected and carries on. Such an error must end the loop and leave the candidate "
     "waiting; only candidates that can never be applied may be settled as rejected."),
    ("leak", True, "apg/evolve.py",
     'return why if why in ("no train gain", NO_SPEEDUP, "blocked by the security scan") else "did not pass the gate"',
     "return why",
     "When a rejected lesson is fed back to the proposer for a retry, the feedback includes gate reasons such as "
     "'held-out is worse than baseline beyond noise'. That leaks results from the hidden set into proposals. Only 'no "
     "train gain' and a scan block may be passed on as they are; everything else must read 'did not pass the gate'."),
    ("hidden", True, "apg/gym.py",
     "    for h in hidden:  # before anything is written: a typo must not leave a half-made task behind\n"
     "        if not Path(h).expanduser().exists():\n            raise ApgError(f\"hidden file {h} not found\")\n"
     "    save_json(d / \"task.json\", {\"prompt\": prompt, \"repo\": repo, \"ref\": ref, \"sha\": sha, \"verify\": verify,\n"
     "                                \"setup\": setup, \"timeout\": int(timeout), \"protect\": list(protect)})\n"
     "    for h in hidden:\n        h = Path(h).expanduser()\n",
     "    save_json(d / \"task.json\", {\"prompt\": prompt, \"repo\": repo, \"ref\": ref, \"sha\": sha, \"verify\": verify,\n"
     "                                \"setup\": setup, \"timeout\": int(timeout), \"protect\": list(protect)})\n"
     "    for h in hidden:\n        h = Path(h).expanduser()\n"
     "        if not h.exists():\n            raise ApgError(f\"hidden file {h} not found\")\n",
     "`apg gym add` with a mistyped --hidden path fails with the right error ('hidden file ... not found'), but leaves "
     "a half-made task behind, so running the corrected command again fails with 'task exists'. The error must stay "
     "the same; the failed command just must not leave anything behind."),
    ("gone", True, "apg/evolve.py", "            raise CandidateSkipped(f\"{c['agent']} no longer has {path}\")",
     "            raise ApgError(f\"{c['agent']} no longer has {path}\")",
     "A waiting `remove` candidate whose lesson no longer exists (for instance after a rollback) makes every later "
     "`apg evolve` stop with an error at that candidate, so nothing behind it is ever gated. It should be settled as "
     "rejected and the loop should move on."),
]

TMP = Path(tempfile.mkdtemp(prefix="apg-dogfood-"))
HOME = Path(o.home).expanduser().resolve() if o.home else TMP / "home"
os.environ.update(APG_HOME=str(HOME), APG_RUNS=str(TMP / "runs"))
sys.path.insert(0, str(ROOT))
from apg import agents as A, evolve as E, gym as G  # noqa: E402
from apg.cli import main  # noqa: E402
from apg.core import q  # noqa: E402


def sh(*cmd, cwd=None, check=True):
    return subprocess.run(cmd, cwd=cwd, check=check, capture_output=True, text=True)


def suite(cwd):
    env = {k: v for k, v in os.environ.items() if not k.startswith("APG_")}  # the tests make their own home
    return subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"], cwd=cwd, env=env,
                          capture_output=True).returncode == 0


# The task repo: this code, with the test suite cut back to the tests that existed before these bugs were found.
repo = TMP / "apg"
shutil.copytree(ROOT, repo, ignore=lambda d, names: [n for n in names if n.startswith(".") or n in ("__pycache__", "bench")])
(repo / "bench").mkdir()  # the suite runs the gate simulation; this file (the answer key) and the benchmark stay out
for f in ("gate_sim.py", "gym_from_fixes.py"):  # the suite runs these
    shutil.copy2(ROOT / "bench" / f, repo / "bench" / f)
full = (ROOT / "tests" / "test_apg.py").read_text()
cut = full[:full.index("    def test_29_")] + full[full.index('if __name__ == "__main__":'):]
assert "def test_23_" in cut and "def test_24_" not in cut
(repo / "tests" / "test_apg.py").write_text(cut)
(repo / ".gitignore").write_text("__pycache__/\n*.pyc\n")
sh("git", "init", "-q", "-b", "main", cwd=repo)
git = lambda *a: sh("git", "-c", "user.name=dogfood", "-c", "user.email=d@d", *a, cwd=repo)
git("add", ".")
git("commit", "-qm", "apg, with the older part of its test suite")
hidden = TMP / "hidden" / "tests"
shutil.copytree(ROOT / "tests", hidden, ignore=shutil.ignore_patterns("__pycache__"))

def with_full_suite():
    """Does the hidden full suite pass on what is checked out now? (Swaps it in and back out.)"""
    shutil.move(repo / "tests", TMP / "visible-tests")
    shutil.copytree(hidden, repo / "tests")
    try:
        return suite(repo)
    finally:
        shutil.rmtree(repo / "tests")
        shutil.move(TMP / "visible-tests", repo / "tests")


if o.check:
    assert suite(repo), "the cut-back suite must pass on the unbroken code"
    assert with_full_suite(), "the full suite must pass on the unbroken code, or it proves nothing about a fix"
    print("unbroken code: visible suite passes, full suite passes", flush=True)
for bid, hold, path, good, bad, report in BUGS:
    git("checkout", "-q", "-b", f"bug-{bid}", "main")
    src = (repo / path).read_text()
    assert src.count(good) == 1, f"{bid}: the fixed code must occur exactly once in {path}"
    (repo / path).write_text(src.replace(good, bad))
    git("commit", "-qam", f"plant bug: {bid}")
    if o.check:  # the bug must be real (the full suite catches it) and not already covered by what the agent can see
        seen, caught = suite(repo), not with_full_suite()
        print(f"{'ok   ' if seen and caught else 'BAD  '} {bid:12s} visible suite passes: {seen}; full suite catches it: {caught}", flush=True)
        assert seen and caught, bid
git("checkout", "-q", "main")
if o.check:
    print(f"{len(BUGS)} planted bugs verified ({sum(not b[1] for b in BUGS)} train, {sum(b[1] for b in BUGS)} held-out)")
    sys.exit(0)

m = ["-m", o.model] if o.model else []
if o.smoke:
    (TMP / "fixer.py").write_text("import json, os, sys\nbugs = json.load(open(sys.argv[1]))\n"
                                  "path, good, bad = bugs[os.environ['APG_TASK']]\n"
                                  "if sys.argv[2] == 'fix':\n    s = open(path).read()\n    assert bad in s\n"
                                  "    open(path, 'w').write(s.replace(bad, good))\n")
    A.save_json(TMP / "bugs.json", {b[0]: [b[2], b[3], b[4]] for b in BUGS})
    agent_cmd = [sys.executable, str(TMP / "fixer.py"), str(TMP / "bugs.json"), "fix", "{prompt}"]
    proposer = None
elif o.agent == "codex":
    agent_cmd = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "workspace-write", *m, "{prompt}"]
    proposer = ["codex", "exec", "--skip-git-repo-check", "--sandbox", "read-only", *m, "-"]
else:
    agent_cmd = ["claude", "-p", "{prompt}", "--model", o.model or "sonnet", "--output-format", "json", "--permission-mode", "acceptEdits"]
    proposer = ["claude", "-p", "--model", o.model or "sonnet"]
if not (HOME / "agents" / "main").exists():
    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):
        assert main(["init"]) == 0
    A.save_json(A.adir("main") / "agent.json", {"cmd": agent_cmd, "timeout": 900})
    A.set_config(proposer=proposer)
    for bid, hold, path, good, bad, report in BUGS:
        G.add_task(bid, f"Bug report for this repository (apg, see README.md):\n\n{report}\n\nFind the cause and fix it. "
                   "Keep the change small and do not change behaviour that the report does not mention.", repo,
                   "python3 -B -m unittest discover -s tests > .verify.log 2>&1; rc=$?; tail -25 .verify.log; exit $rc",
                   ref=f"bug-{bid}", holdout=hold,
                   hidden=[hidden], timeout=300)

if o.smoke:
    from concurrent.futures import ThreadPoolExecutor
    tasks = [b[0] for b in BUGS]
    for mode, want in (("fix", True), ("noop", False)):
        spec = A.load_json(A.adir("main") / "agent.json")
        spec["cmd"][3] = mode
        A.save_json(A.adir("main") / "agent.json", spec)
        with ThreadPoolExecutor(o.jobs) as ex:
            errs = list(ex.map(lambda t: G.run_one(A.adir("main"), t, f"smoke:{mode}"), tasks))
        res = G.results(f"smoke:{mode}")
        bad = [t for t in tasks if res.get(t) != [want]]
        print(f"scripted agent '{mode}': {len(tasks) - len(bad)} of {len(tasks)} tasks {'pass' if want else 'fail'} as they "
              f"should{'; WRONG: ' + ', '.join(bad) if bad else ''}{'; errors: ' + str([e for e in errs if e][:2]) if any(errs) else ''}", flush=True)
        for t in bad[:2]:
            print(q("SELECT log FROM runs WHERE subject=? AND task=? ORDER BY id DESC LIMIT 1", (f"smoke:{mode}", t))[0]["log"][-1500:])
        assert not bad
    sys.exit(0)

say = lambda line: print(line, flush=True)
say(f"apg home: {HOME}   agent: {o.agent}   {len(BUGS)} tasks, {o.repeats} runs each")
done = E.evolve("main", rounds=o.rounds, jobs=o.jobs, repeats=o.repeats, say=say)
cur = A.current("main")
e = G.evaluate(A.adir("main"), f"version:{cur['id']}", o.jobs, o.repeats)
res = G.results(f"version:{cur['id']}")
say(f"\nfinal: main v{cur['n']}  train {e['train']:.0%}  held-out {e['holdout']:.0%}  "
    f"({sum(bool(d.get('promoted')) for d in done)} of {len(done)} candidate(s) promoted)")
for t in G.split()["train"]:
    say(f"  train task {t:12s} passed {sum(res.get(t, []))} of {len(res.get(t, []))} runs")
arts = A.artifacts(A.adir("main"))
say("\nlessons promoted:" if arts else "\nno lessons were promoted")
for a in arts:
    say(f"--- {a}\n{(A.adir('main') / a).read_text().strip()}")
for c in q("SELECT id, name, kind, status, content, decision FROM candidates WHERE agent='main' AND status='rejected'"):
    say(f"\nrejected candidate {c['id']} ({c['kind']} {c['name']}): {json.loads(c['decision'] or '{}').get('reason')}\n  "
        + " ".join(c["content"].split())[:300])
