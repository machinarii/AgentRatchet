"""Lineage: version archive with per-task results (F12) and tested merges between agents (F13)."""
import json, shutil, tempfile, uuid
from pathlib import Path
from . import agents as A, gym, scan as S
from .core import ApgError, git, ins, now, q, save_json
from .evolve import adopt, limits, verdict
from .intent import boundaries


def version_results(vid):
    """Rates as they were measured: each run counts in the split it had at run time; errored runs count as failures."""
    rows = q("SELECT task, split, passed, checks, error FROM runs WHERE subject=?", (f"version:{vid}",))
    if not rows:
        return None
    tot, per = {"train": [0, 0], "holdout": [0, 0]}, {}
    for r in rows:
        if r["split"] in tot:
            cs = json.loads(r["checks"] or "null") or [r["passed"]]  # share of checks passed, as the gate counts
            tot[r["split"]][0] += sum(cs)
            tot[r["split"]][1] += len(cs)
        per.setdefault(r["task"], []).append(r["passed"])
    rt = lambda k: tot[k][0] / tot[k][1] if tot[k][1] else None
    return {"train": rt("train"), "holdout": rt("holdout"), "solved": sorted(t for t, p in per.items() if sum(p) * 2 > len(p))}


def label(vid):
    v = A.version_by_id(vid)
    return f"{v['agent']} v{v['n']}"


def lineage(agent=None):
    rows = q("SELECT * FROM versions" + (" WHERE agent=?" if agent else "") + " ORDER BY agent, n",
             (agent,) if agent else ())
    out = []
    for v in rows:
        s = version_results(v["id"])
        out.append({"id": v["id"], "agent": v["agent"], "n": v["n"], "kind": v["kind"], "gen": v["gen"],
                    "parents": [label(p) for p in json.loads(v["parents"])], "note": v["note"], "ts": v["ts"],
                    "rolled_back": bool(v["rolled_back"]), "train": s and s["train"], "holdout": s and s["holdout"],
                    "solved": s and s["solved"], "commit": v["commit_sha"][:10]})
    return out


def artifacts_at(agent, n):
    """Artifacts a version carried, with their provenance at that commit."""
    v = A.version(agent, n)
    files = git("ls-tree", "-r", "--name-only", v["commit_sha"], "--", f"agents/{agent}/").splitlines()
    try:
        prov = json.loads(git("show", f"{v['commit_sha']}:agents/{agent}/provenance.json"))
    except (ApgError, ValueError):
        prov = {}
    pre = f"agents/{agent}/"
    arts = [f[len(pre):] for f in files if f[len(pre):].split("/")[0] in A.ART_DIRS]
    return [(a, prov.get(a, {})) for a in arts]


def score(e):
    return (e["holdout"], e["train"])


def merge(a, b, into, pick=None, jobs=1, repeats=1):
    """Child = a + selected artifacts of b. Tested against both parents; adopted only if it is not worse than the
    best one beyond noise (close calls get more runs, as in the gate)."""
    da, dbb = A.need(a), A.need(b)
    if A.exists(into) and into not in (a, b):
        raise ApgError(f"--into must be a new agent name or one of the parents")
    va, vb = A.current(a), A.current(b)
    have = set(A.artifacts(da))
    pick = list(pick or [p for p in A.artifacts(dbb) if p not in have])
    if not pick:
        raise ApgError(f"{b} has no artifacts that {a} lacks; pass --pick to override some")
    key = json.dumps(sorted(pick))
    rotated = gym.split().get("rotated") or ""
    if q("SELECT 1 FROM merges WHERE a_version=? AND b_version=? AND pick=? AND adopted=0 AND ts>=?",
         (va["id"], vb["id"], key, rotated)):
        raise ApgError("this exact merge was already rejected on the current held-out set; rotate it first")
    td = Path(tempfile.mkdtemp(prefix="apg-merge-")) / into
    shutil.copytree(da, td)
    try:
        prov, prov_b = A.provenance(td), A.provenance(dbb)
        for p in pick:
            if p not in A.artifacts(dbb):
                raise ApgError(f"{b} has no artifact {p}")
            text = (dbb / p).read_text()
            res = S.scan(text, p)
            if not res["ok"]:
                raise ApgError(f"scan blocked {b}:{p}: {S.summary(res)}")
            (td / p).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dbb / p, td / p)
            pb = prov_b.get(p, {})
            prov[p] = {**pb, "merged_from": f"{b} v{vb['n']}", "scan": S.summary(res),
                       "parents": pb.get("parents", []) + [{"agent": b, "version": vb["n"], "commit": vb["commit_sha"]}]}
        save_json(td / "provenance.json", prov)
        budget = gym.Budget(boundaries().get("max_spend_usd_per_gate"))
        start = gym.last_run_id()
        ea = gym.evaluate(da, f"version:{va['id']}", jobs, repeats, budget=budget)
        eb = gym.evaluate(dbb, f"version:{vb['id']}", jobs, repeats, budget=budget)
        tag = f"merge:{uuid.uuid4().hex[:8]}"
        best_name, best_dir, best_v = max(((a, da, va), (b, dbb, vb)), key=lambda x: score(ea if x[0] == a else eb))
        ev = {}

        def measure(r):  # same noise-aware rule as the gate: close calls get more runs, not a coin flip
            ev["best"] = gym.evaluate(best_dir, f"version:{best_v['id']}", jobs, r, budget=budget)
            ev["child"] = gym.evaluate(td, tag, jobs, r, budget=budget, after=start)
            return ev["best"]["runs"], ev["child"]["runs"]

        adopted, why, used = verdict("merge", measure, gym.split(), repeats, *limits(repeats))
        best, ec = ev["best"], ev["child"]
        beats = score(ec) > score(best)
        result = {"a": {"train": ea["train"], "holdout": ea["holdout"]}, "b": {"train": eb["train"], "holdout": eb["holdout"]},
                  "child": {"train": ec["train"], "holdout": ec["holdout"]}, "best_parent": best_name,
                  "beats_best_parent": beats, "adopted": adopted, "reason": why, "repeats": used, "picked": pick}
        vid = None
        if adopted:
            tested = {a: va["id"], b: vb["id"]}.get(into)
            vid = adopt(into, td, "merge", f"{a} v{va['n']} + {b} v{vb['n']}", result, parents=[va["id"], vb["id"]],
                        expect=tested, expect_new=tested is None)
            q("UPDATE runs SET subject=? WHERE subject=?", (f"version:{vid}", tag))
            result["version"] = vid
        ins("INSERT INTO merges(ts,a_version,b_version,child_version,child,best_parent,beats,adopted,pick) VALUES (?,?,?,?,?,?,?,?,?)",
            (now(), va["id"], vb["id"], vid, into, best_name, int(beats), int(adopted), key))
        return result
    finally:
        shutil.rmtree(td.parent, ignore_errors=True)
