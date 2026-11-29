"""Evolution: candidate changes (F9), the promotion gate (F10), versioned promotion and rollback (F11)."""
import json, math, random, re, shutil, statistics, subprocess, tempfile
from collections import Counter
from pathlib import Path
from . import agents as A, gym, memory, scan as S
from .intent import boundaries
from .core import ApgError, check_name, config, event, ins, locked, now, q, save_json, set_config, sha256, slug, warn


class CandidateSkipped(ApgError):
    """This candidate can't be applied (same change already rejected, the lesson it edits has changed or is gone,
    or the agent crashes with it). It says nothing about the others, so the loop moves on."""


def add_candidate(agent, kind, name, content, evidence=None, source="manual", status="proposed"):
    """kind "remove": `content` is the artifact path to drop (e.g. rules/x.md); it goes through the same gate."""
    d = A.need(agent)
    if kind == "remove":
        content = str(content).strip()
        A.parse_artifact_path(content)
        if content not in A.artifacts(d):
            raise ApgError(f"{agent} has no artifact {content}")
        check_name(name, "candidate name")
    else:
        A.artifact_path(kind, name)
    if not str(content).strip():
        raise ApgError("candidate content is empty")
    return ins("INSERT INTO candidates(agent,kind,name,content,evidence,source,status,ts) VALUES (?,?,?,?,?,?,?,?)",
               (agent, kind, name, content, json.dumps(evidence or {}), source, status, now()))


def candidate(cid):
    r = q("SELECT * FROM candidates WHERE id=?", (int(cid),))
    if not r:
        raise ApgError(f"no candidate {cid}")
    return r[0]


def set_status(cid, status, decision):
    q("UPDATE candidates SET status=?, decision=? WHERE id=?", (status, json.dumps(decision), cid))


def _content(kind, name, content):
    if kind == "skill" and not content.lstrip().startswith("---"):
        first = content.strip().splitlines()[0][:150].replace('"', "'")
        content = f'---\nname: {name}\ndescription: "{first}"\n---\n{content.strip()}\n'
    return content if content.endswith("\n") else content + "\n"


def materialize(c):
    """Copy the agent and apply candidate `c` to the copy. Returns (dir, scan result); dir is None if the scan blocks."""
    if c["kind"] == "remove":  # deleting needs no scan
        if c["source"].startswith("bundle:"):
            raise ApgError("bundles can't remove artifacts")
        td = Path(tempfile.mkdtemp(prefix="apg-cand-")) / c["agent"]
        shutil.copytree(A.need(c["agent"]), td)
        path = c["content"]
        if path not in A.artifacts(td):
            shutil.rmtree(td.parent)
            raise CandidateSkipped(f"{c['agent']} no longer has {path}")
        kind, _ = A.parse_artifact_path(path)
        shutil.rmtree((td / path).parent) if kind == "skill" else (td / path).unlink()
        prov = A.provenance(td)
        prov.pop(path, None)
        save_json(td / "provenance.json", prov)
        return td, {"ok": True, "findings": [], "behavioral": {"status": "n/a"}}
    path = A.artifact_path(c["kind"], c["name"])
    trim = json.loads(c["evidence"] or "{}")
    # A trim or a revision was written against one exact wording; on any other it would undo later changes.
    drafted = {**(trim.get("replaces") or {}), **({trim["trim"]: trim.get("of")} if trim.get("trim") else {})}
    if trim.get("replaces") and c["source"].startswith("bundle:"):
        raise ApgError("bundles can't remove artifacts")
    live = A.artifacts(A.need(c["agent"]))
    for old, digest in drafted.items():
        if old not in live or sha256((A.need(c["agent"]) / old).read_text().strip()) != digest:
            raise CandidateSkipped(f"{old} changed after this was drafted")
    # A demotion only has to hold the scores (like a removal), so it must not be a way to slip in other text.
    if trim.get("demote") and sha256(c["content"].strip()) != drafted.get(trim["demote"]):
        raise ApgError("a demotion must keep the lesson's text")
    content = _content(c["kind"], c["name"], c["content"])
    res = S.scan(content, path)
    if c["kind"] == "script" and c["source"].startswith("bundle:"):
        S.require_behavioral(res, "script from another agent")
    if not res["ok"]:
        return None, res
    td = Path(tempfile.mkdtemp(prefix="apg-cand-")) / c["agent"]
    shutil.copytree(A.need(c["agent"]), td)
    p = td / path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    if c["kind"] == "script":
        p.chmod(0o755)
    ev = json.loads(c["evidence"] or "{}")
    prov = A.provenance(td)
    entry = {"origin": c["source"], "candidate": c["id"], "kind": c["kind"], "sha256": sha256(content),
             "scan": S.summary(res), "tier": prov.get(path, {}).get("tier", "private"),
             "parents": ev.get("provenance", []), "version": A.current(c["agent"])["n"] + 1, "ts": now()}
    same = ev.get("trim") or ev.get("demote")
    if same in prov:  # a shortened or demoted lesson is still the same lesson: keep where it came from
        entry = {**prov[same], "kind": c["kind"], "sha256": entry["sha256"], "scan": entry["scan"],
                 "version": entry["version"], **({"trimmed_by": c["id"]} if ev.get("trim") else {})}
    gone = [old for old in ev.get("replaces") or {} if old != path]
    if gone:  # a revision takes the place of the lessons it rewrites, and inherits what they were shown to be worth
        entry.update(replaces=gone, gain=sum(prov.get(old, {}).get("gain", 0) for old in gone))
        for old in gone:
            (td / old).unlink()
            prov.pop(old, None)
    prov[path] = entry
    save_json(td / "provenance.json", prov)
    return td, res


def adopt(agent, src, kind, note, evidence, parents=None, expect=None, expect_new=False):
    """Replace the live agent with `src`, refusing if it changed since `expect` (the version that was tested)."""
    with locked():
        cur = A.current(agent) if A.exists(agent) else None
        if expect_new and cur:
            raise ApgError(f"agent {agent} was created meanwhile; re-run")
        if expect is not None and (cur["id"] if cur else None) != expect:
            raise ApgError(f"agent {agent} changed while this was being tested (now v{cur['n']}); re-run")
        d = A.adir(agent)
        live, new = A.provenance(d), A.provenance(src)
        for path, meta in new.items():  # tiers changed while this was being tested survive the swap
            if "tier" in live.get(path, {}):
                meta["tier"] = live[path]["tier"]
        save_json(Path(src) / "provenance.json", new)
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(src, d)
        parents = parents if parents is not None else ([cur["id"]] if cur else [])
        return A.record_version(agent, kind, parents, note, evidence)


def _rates(e):
    return {k: e[k] for k in ("train", "holdout", "solved", "n", "cost")}


def p_shift(base, cand, tasks, worse=False):
    """Exact one-sided p-value that the candidate's passes on `tasks` are this much higher (or lower, `worse`) than
    baseline's by chance alone. Stratified by task: under 'no difference', which side a task's passing runs landed
    on is random (hypergeometric), and the per-task distributions are convolved. Stdlib only, no approximation."""
    dist, obs = {0: 1.0}, 0
    for t in tasks:
        b, c = base[t], cand[t]
        n, k, m = len(b) + len(c), sum(b) + sum(c), len(c)
        obs += sum(c)
        new = {}
        for x in range(max(0, k - (n - m)), min(k, m) + 1):
            px = math.comb(k, x) * math.comb(n - k, m - x) / math.comb(n, m)
            for tot, p in dist.items():
                new[tot + x] = new.get(tot + x, 0.0) + p * px
        dist = new
    return min(1.0, sum(p for tot, p in dist.items() if (tot <= obs if worse else tot >= obs)))


SPEEDUP = 0.9  # a speed lesson must cut run time by at least 10%: a smaller gain does not pay for the context it adds
NO_SPEEDUP = "not 10% faster beyond noise on train"


def p_time(base, cand, tasks, slower=False, draws=4000):
    """One-sided p-value that the candidate's log run times on `tasks` are this much lower (or higher, `slower`) than
    baseline's by chance alone. Paired by task like p_shift: under 'no difference' which side each of a task's run
    times landed on is random, so the labels are shuffled within each task (Monte Carlo, fixed seed)."""
    pools = [(cand[t] + base[t], len(cand[t])) for t in tasks if cand.get(t) and base.get(t)]
    if not pools:
        return 1.0
    stat = lambda ps: sum(sum(p[:m]) / m - sum(p[m:]) / (len(p) - m) for p, m in ps)  # noqa: E731
    obs, rng, hits = stat(pools), random.Random(0), 0
    for _ in range(draws):
        s = stat([(rng.sample(p, len(p)), m) for p, m in pools])
        hits += s >= obs - 1e-12 if slower else s <= obs + 1e-12
    return (hits + 1) / (draws + 1)


def faster(base, cand, split, n, alpha, seen=None):
    """(ok, reason) for a speed lesson whose scores already held: train runs at least 10% faster beyond noise, on
    tasks other than the one it was drafted from (that one could just have been handed its answer), and held-out runs
    not slower beyond noise. `base`/`cand`: {task: [seconds]}, of which the last `n` per task count."""
    logs = lambda runs: {t: [math.log(max(s, 0.01)) for s in v[-n:]] for t, v in runs.items()}  # noqa: E731
    b, c = logs(base), logs(cand)
    if p_time(b, c, split["holdout"], slower=True) <= alpha:
        return False, "held-out runs slower beyond noise"
    tr = [t for t in split["train"] if t != seen and b.get(t) and c.get(t)]
    if not tr:
        return False, NO_SPEEDUP
    ratio = math.exp(sum(statistics.mean(c[t]) - statistics.mean(b[t]) for t in tr) / len(tr))
    if ratio > SPEEDUP or p_time(b, c, tr) > alpha:
        return False, NO_SPEEDUP
    return True, f"scores held and train runs {1 - ratio:.0%} faster beyond noise"


def decide(kind, base, cand, split, alpha=0.1, final=True, seen=None):
    """(True | False | None, reason): promote, reject, or too close to call (None, only when not `final`).
    A plain 'candidate scored higher' rule promotes a do-nothing lesson about 1 time in 4 when the agent is noisy
    (bench/gate_sim.py), so a gain has to be bigger than chance explains, and close calls get more runs first.
    `seen` is the task whose run log a drafted lesson was written from: a gain on that task alone may be nothing
    more than its answer, so the lesson also has to help somewhere it was not written from."""
    def rate(runs, tasks):
        return sum(sum(runs[t]) for t in tasks) / max(1, sum(len(runs[t]) for t in tasks))
    tr, ho = gym.in_split(base, split["train"]), gym.in_split(base, split["holdout"])  # one entry per check
    tb, tc, hb, hc = rate(base, tr), rate(cand, tr), rate(base, ho), rate(cand, ho)
    if kind in ("remove", "merge", "speed"):  # only has to hold the line: the same scores with less context (or time)
        # One test over all tasks, not one per split: two tests reject a harmless removal twice as often by chance.
        p = p_shift(base, cand, tr + ho, worse=True)
        if p <= alpha:
            return False, "worse than baseline beyond noise"
        if tc >= tb and hc >= hb:
            return True, "scores held without it" if kind == "remove" else "scores held"
        if not final:
            return None, "slightly below baseline, within noise"
        return p > 2.5 * alpha, "no sign of harm at the repeat limit" if p > 2.5 * alpha else "below baseline at the repeat limit"
    if p_shift(base, cand, ho, worse=True) <= alpha:
        return False, "held-out is worse than baseline beyond noise"
    if tc <= tb:
        return False, "no train gain"
    if p_shift(base, cand, tr) <= alpha and hc >= hb:
        if seen:
            other = [k for k in tr + ho if k.split("#")[0] != seen]
            if p_shift(base, cand, other) > alpha:
                if not final and sum(sum(cand[k]) for k in other) > sum(sum(base[k]) for k in other):
                    return None, "gain beyond its own task within noise"
                return False, "gain only on the task the lesson was drafted from"
        return True, "train gain beyond noise, held-out did not drop"
    if not final:
        return None, "train gain within noise" if hc >= hb else "held-out slightly below baseline, within noise"
    return False, "train gain still within noise at the repeat limit" if hc >= hb else "held-out below baseline"


def limits(repeats):
    """(most runs per task a close call may use, chance level a gain must beat), from config.json."""
    cfg = config()
    return max(repeats, int(cfg.get("gate_max_repeats") or 4 * repeats)), float(cfg.get("gate_alpha") or 0.1)


def verdict(kind, measure, split, repeats, cap, alpha, seen=None):
    """Ask `measure(r)` for (baseline runs, candidate runs) at r runs per task, doubling r while too close to call."""
    r, confirmed = repeats, False
    while True:
        base, cand = measure(r)
        ok, why = decide(kind, base, cand, split, alpha, final=r >= cap, seen=seen)
        # A promotion rests on "held-out did not drop". When held-out results are mixed (the same task both passes
        # and fails), a few runs can hide a real drop, so look once more with double the runs before promoting.
        mixed = any(0 < sum(x[t]) < len(x[t]) for x in (base, cand) for t in gym.in_split(base, split["holdout"]))
        if ok and kind not in ("remove", "merge", "speed") and mixed and not confirmed and r < cap:
            ok, confirmed = None, True
        if ok is not None:
            return ok, why, r
        r = min(cap, r * 2)


def gate(cid, jobs=1, repeats=1, fresh=False):
    """Promote only if the candidate beats baseline on train beyond noise and does not regress on the hidden
    held-out set. Starts at `repeats` runs per task and doubles them (up to config gate_max_repeats, default
    4x) only while the result is too close to call."""
    c = candidate(cid)
    if c["status"] not in ("proposed", "rejected"):
        raise ApgError(f"candidate {cid} is {c['status']}")
    # re-rolling the same change against the same held-out set until noise passes is overfitting
    rotated = gym.split().get("rotated") or ""
    for r in q("SELECT id, decision FROM candidates WHERE agent=? AND kind=? AND name=? AND content=? AND status='rejected'",
               (c["agent"], c["kind"], c["name"], c["content"])):
        if json.loads(r["decision"] or "{}").get("ts", "") >= rotated:
            raise CandidateSkipped(f"the same change (candidate {r['id']}) was rejected on the current held-out "
                                   "set; rotate it first (apg gym rotate)")
    cur = A.current(c["agent"])
    ev0 = json.loads(c["evidence"] or "{}")
    trim = ev0.get("trim")  # a shortened lesson is judged like a removal, and so is one demoted to a pointer
    mode = "remove" if c["kind"] == "remove" or trim or ev0.get("demote") else "speed" if ev0.get("speed") else c["kind"]
    fresh = fresh or mode == "speed"  # run times drift with the provider's load: both sides must be timed together
    try:
        td, res = materialize(c)
    except CandidateSkipped as err:  # can never be applied: settle it, or it would block every later run of the loop
        set_status(cid, "rejected", {"reason": str(err), "promoted": False})
        raise
    if td is None:
        set_status(cid, "blocked", {"scan": res})
        event("scan-block", c["agent"], f"candidate {cid}: {S.summary(res)}")
        return {"promoted": False, "blocked": S.summary(res)}
    try:
        budget = gym.Budget(boundaries().get("max_spend_usd_per_gate"))
        start, ev = gym.last_run_id(), {}

        def measure(r):
            ev["side"] = "baseline"
            ev["base"] = gym.evaluate(A.need(c["agent"]), f"version:{cur['id']}", jobs, r, budget=budget,
                                      after=start if fresh else 0)
            sp = gym.split()
            ev["side"] = "candidate"
            if mode not in ("remove", "speed"):
                # Train first. Without a train gain the answer is already no, so the held-out runs are skipped:
                # most proposals end here, it saves their share of the cost, and every look at held-out leaks a little.
                ev["cand"] = gym.evaluate(td, f"candidate:{cid}", jobs, r, budget=budget, after=start, only=sp["train"])
                if ev["cand"]["train"] <= ev["base"]["train"]:
                    return ev["base"]["runs"], {**{k: [] for k in ev["base"]["runs"]}, **ev["cand"]["runs"]}
            ev["cand"] = gym.evaluate(td, f"candidate:{cid}", jobs, r, budget=budget, after=start)
            return ev["base"]["runs"], ev["cand"]["runs"]

        cap, alpha = limits(repeats)
        try:
            # A lesson drafted from one task's run log must also help a task it was not written from, or it may be
            # just that task's answer: in a real run the only "lesson" learned was the fix for one gym task.
            seen = ev0.get("seen") if config().get("require_transfer") is not False else None
            ok, why, used = verdict(mode, measure, gym.split(), repeats, cap, alpha, seen)
        except gym.RunsErrored:
            # Is it this candidate, or is the agent CLI down? One run of the current version tells them apart.
            if ev["side"] == "baseline" or gym.run_one(A.need(c["agent"]), gym.split()["train"][0], f"probe:{cid}", budget):
                raise  # the baseline side failed, or the probe did too: nothing to do with the candidate
            set_status(cid, "rejected", {"reason": "the agent crashes with this change", "promoted": False, "ts": now()})
            raise CandidateSkipped(f"candidate {cid}: the agent crashes with this change (it runs fine without it)")
        base, cand = ev["base"], ev["cand"]
        if ok and ev0.get("demote"):
            why = "scores held with only a pointer loaded"
        if ok and mode == "speed":
            ok, why = faster(gym.seconds(f"version:{cur['id']}", start), gym.seconds(f"candidate:{cid}", start),
                             gym.split(), used, alpha, seen)
        decision = {"baseline": _rates(base), "candidate": _rates(cand), "baseline_version": cur["id"],
                    "rule": ("train and held-out not worse than baseline beyond noise" if mode == "remove" else
                             "scores not worse beyond noise, train runs >=10% faster beyond noise, held-out not slower"
                             if mode == "speed" else "train gain beyond noise and holdout >= baseline") + f" (alpha {alpha:g})",
                    "reason": why, "repeats": used, "promoted": ok, "scan": S.summary(res), "ts": now()}
        if ok:
            if mode != "remove":  # it showed a measurable gain, so the gym may later trim or prune it on evidence
                prov = A.provenance(td)
                entry = prov[A.artifact_path(c["kind"], c["name"])]
                # the gain is kept so that, over budget, the lesson worth least is offered for removal first
                entry.update(gated=True, gain=round(entry.get("gain", 0) + cand["train"] - base["train"], 4))
                save_json(td / "provenance.json", prov)
            vid = adopt(c["agent"], td, "promote", f"candidate {cid} ({c['kind']} {c['name']})",
                        {"candidate": cid, **decision}, expect=cur["id"])
            q("UPDATE runs SET subject=? WHERE subject=?", (f"version:{vid}", f"candidate:{cid}"))
            decision["version"] = vid
            if trim:  # the other trims of this lesson were cut from the old wording; adopting one would undo this
                for r in q("SELECT id, evidence FROM candidates WHERE agent=? AND status='proposed' AND source='propose:trim'",
                           (c["agent"],)):
                    if r["id"] != cid and json.loads(r["evidence"] or "{}").get("trim") == trim:
                        set_status(r["id"], "rejected", {"reason": f"superseded by candidate {cid}", "promoted": False})
        set_status(cid, "accepted" if ok else "rejected", decision)
        return decision
    finally:
        shutil.rmtree(td.parent, ignore_errors=True)


def evolve(agent, rounds=3, jobs=1, repeats=1, say=lambda line: None):
    """The whole loop in one call: score the current version, propose from what fails, gate every waiting candidate,
    and start over from the new version after a promotion. Stops when a round has nothing to gate or promotes
    nothing new to build on (rejected lessons are retried with feedback in the next round, see propose)."""
    A.need(agent)
    out = []
    for n in range(1, rounds + 1):
        cur = A.current(agent)
        e = gym.evaluate(A.adir(agent), f"version:{cur['id']}", jobs, repeats)
        say(f"round {n}: {agent} v{cur['n']} train {e['train']:.0%} held-out {e['holdout']:.0%}")
        propose(agent)
        waiting = q("SELECT id, kind, name FROM candidates WHERE agent=? AND status='proposed' ORDER BY id", (agent,))
        if not waiting:
            break
        for w in waiting:
            try:
                d = gate(w["id"], jobs, repeats)
            except CandidateSkipped as err:
                # Only these. Any other error (agent logged out, spend limit) says nothing about the candidate: it
                # stays waiting and the error ends the loop, instead of burning every candidate as "rejected".
                say(f"  candidate {w['id']} ({w['kind']} {w['name']}) skipped: {err}")
                if candidate(w["id"])["status"] == "proposed":
                    set_status(w["id"], "rejected", {"reason": "same change already rejected", "promoted": False})
                continue
            out.append({**d, "id": w["id"], "round": n})
            say(f"  candidate {w['id']} ({w['kind']} {w['name']}): "
                + ("blocked by scan" if "blocked" in d else f"{'PROMOTED' if d['promoted'] else 'rejected'}, {d['reason']}"))
            if d.get("promoted"):
                break  # the rest were drafted against the old version; the next round re-reads what still fails
    return out


def promote_manual(cid, note=""):
    """Promote without the gym (Phase 0, or tasks with no verifier). Evidence is still recorded."""
    c = candidate(cid)
    if c["status"] != "proposed":
        raise ApgError(f"candidate {cid} is {c['status']}")
    if c["source"].startswith("bundle:"):
        raise ApgError("artifacts from other agents must pass the gate: apg gate " + str(cid))
    cur = A.current(c["agent"])
    td, res = materialize(c)
    if td is None:
        set_status(cid, "blocked", {"scan": res})
        raise ApgError(f"scan blocked candidate {cid}: {S.summary(res)}")
    try:
        ev = {"candidate": cid, "manual": True, "note": note, **json.loads(c["evidence"] or "{}"), "scan": S.summary(res)}
        vid = adopt(c["agent"], td, "manual", f"candidate {cid} ({c['kind']} {c['name']})", ev, expect=cur["id"])
    finally:
        shutil.rmtree(td.parent, ignore_errors=True)
    set_status(cid, "accepted", {"manual": True, "version": vid})
    return vid


def accept(agent, rule, episode_ids):
    """Phase 0 shortcut: a reviewed rule from a failure cluster goes straight into the agent."""
    known = {r["id"] for r in q("SELECT rowid AS id FROM ep")}
    missing = [i for i in episode_ids if i not in known]
    if missing:
        raise ApgError(f"unknown episodes: {missing}")
    rule = " ".join(rule.split())
    cid = add_candidate(agent, "rule", f"{slug(rule, 30)}-{sha256(rule)[:4]}", rule,
                        {"episodes": list(episode_ids)}, source="distill")
    return promote_manual(cid, "accepted from failure cluster")


def rollback(agent, to=None):
    """One step back by default (to v n-1); `to` restores any earlier version. Recorded as a new version."""
    A.need(agent)
    with locked():
        cur = A.current(agent)
        target = A.version(agent, to if to is not None else cur["n"] - 1) if cur["n"] > 1 else None
        if not target or target["n"] >= cur["n"]:
            raise ApgError(f"{agent} has no earlier version to roll back to")
        A.restore(agent, target["commit_sha"])
        q("UPDATE versions SET rolled_back=1 WHERE agent=? AND n>? AND kind IN ('promote','manual','merge')",
          (agent, target["n"]))
        q("UPDATE versions SET rolled_back=0 WHERE id=?", (target["id"],))
        vid = A.record_version(agent, "rollback", [cur["id"]], f"restore v{target['n']}", {"to": target["id"]})
    q("INSERT INTO runs(subject,task,split,passed,seconds,cost,ts,log,error,checks) SELECT ?,task,split,passed,seconds,0,ts,"
      "log,error,checks FROM runs WHERE subject=?", (f"version:{vid}", f"version:{target['id']}"))
    event("rollback", agent, f"v{cur['n']} -> v{target['n']}")
    return vid


PROPOSER_PROMPT = """You improve a coding agent by editing its context (instructions, skills, check scripts), never its weights.
From the evidence below, write ONE lesson: one that would have prevented the failures, or one that repeats what
worked in the successes. Pick the form that fits:
- "rule": one always-true sentence for the agent's instruction file
- "skill": a short markdown procedure for a kind of task
- "script": a POSIX sh check that exits non-zero when the mistake is present
The agent never sees this evidence or the verifier, only your lesson. So make it self-contained and concrete: state
the exact action, file, command or format the evidence shows (e.g. "Run `npm run lint` and fix every warning before
you finish"). Never write meta-advice like "read the instructions" or "follow the house rules": if the agent could
have learned it from its instructions, it would not have failed.
The evidence may end with the lessons the agent already has. If yours repeats, corrects or extends one of them, do
not add a near-copy next to it: write ONE lesson that keeps every instruction of the old one that still holds, plus
what was missing, and list the lessons it takes the place of in "replaces". Leave "replaces" out for a new cause.
Reply with only JSON: {"kind": "rule|skill|script", "name": "kebab-case-name", "content": "...", "replaces": ["rules/x.md"]}

Evidence:
"""


def ask(prompt):
    """Send `prompt` to the configured proposer command; the JSON object in its reply, or None."""
    cmd = config().get("proposer")
    if not cmd:
        return None
    try:
        out = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=300).stdout
        obj = json.loads(out[out.index("{"):out.rindex("}") + 1])
        return obj if isinstance(obj, dict) else None
    except (OSError, ValueError, subprocess.TimeoutExpired) as e:
        warn(f"proposer failed ({e}); using the heuristic instead")
        return None


def draft(evidence_text, fallback):
    obj = ask(PROPOSER_PROMPT + evidence_text) or {}
    content = obj.get("content")
    if obj.get("kind") in ("rule", "skill", "script") and isinstance(content, str) and content.strip():
        rep = obj.get("replaces")
        rep = [p for p in rep if isinstance(p, str)] if isinstance(rep, list) else []
        return (obj["kind"], slug(str(obj.get("name") or content), 30), content, *([rep] if rep else []))
    return fallback


def revisable(agent):
    """{path: text} of the rules a new lesson may take the place of. Only rules the gym measured (see `measured`):
    a rule added by hand was never shown to matter, so the gate could not tell if rewriting it lost something."""
    d = A.adir(agent)
    prov = A.provenance(d)
    return {a: (d / a).read_text().strip() for a in A.artifacts(d) if a.startswith("rules/") and measured(prov, a)}


def lesson_budget(agent):
    """(characters of lessons every session loads, the limit from config max_context_chars)."""
    return len(A.lessons(A.adir(agent), str(A.adir(agent)))), int(config().get("max_context_chars") or 4000)


SPLIT_PROMPT = """This lesson is part of a coding agent's standing instructions. Split it into its separate
instructions so each can be tested on its own. Keep the original wording, make each part readable alone, add nothing.
If it is a single instruction, return it as one part.
Reply with only JSON: {"parts": ["...", "..."]}

Lesson:
"""


def words(text):
    return frozenset(tokens(text))


def tokens(text):
    return re.findall(r"[a-z0-9_]+", text.lower())


POLARITY = {"never", "not", "no", "don", "cannot", "without", "unless", "only", "always", "must", "avoid", "except"}


def faithful(parts, text):
    """May `parts` stand in for the lesson `text`? A trim is judged leniently (it only has to hold the scores), so a
    split must not be a way to change what a lesson says. Each part has to be at most two runs of the lesson's own
    words in their original order (a shared opening plus one clause, as in splitting "do X and Y"); every word of the
    lesson (bar joining words such as "and") must survive in some part; and words that flip meaning ("never", "not", ...) must keep the word that
    followed them. Not airtight against a hostile splitter, but what gets through still has to pass the gate."""
    full = tokens(text)

    def run_at(seq, start):  # first position >= start where `seq` occurs as a contiguous run in the lesson
        return next((i for i in range(start, len(full) - len(seq) + 1) if full[i:i + len(seq)] == seq), None)

    pairs = set(zip(full, full[1:]))
    for part in parts:
        t = tokens(part)
        if not t or not any((i := run_at(t[:k], 0)) is not None and run_at(t[k:], i + k) is not None
                            for k in range(len(t) + 1)):
            return False
        if any(a in POLARITY and (a, b) not in pairs for a, b in zip(t, t[1:])) or (t[-1] in POLARITY and t[-1] != full[-1]):
            return False
    kept = [w for part in parts for w in tokens(part)]
    glue = {"and", "or", "then", "also", "plus"}  # joining words may fall away at a seam
    return set(full) - glue <= set(kept) and all(kept.count(w) >= full.count(w) for w in POLARITY & set(full))


def split_lesson(text):
    """(parts, settled). Not settled = the proposer was asked but gave no usable answer; ask again another time."""
    obj = ask(SPLIT_PROMPT + text)
    parts = (obj or {}).get("parts")
    parts = [p.strip() for p in parts if isinstance(p, str) and p.strip()] if isinstance(parts, list) else []
    if parts and faithful(parts, text):
        return parts, True
    return [p.strip() for p in re.split(r"(?<=[.!?])\s+", " ".join(text.split())) if p.strip()], not config().get("proposer")


def measured(prov, path):
    """Did this lesson show a gain in the gym? Only then is 'the scores hold without it' evidence that it can go.
    A rule added by hand (Phase 0 `apg accept`) was never measured, so automatic trimming and pruning leave it
    alone unless config "cut_unmeasured" is true."""
    entry = prov.get(path, {})
    if entry.get("gated") or config().get("cut_unmeasured"):
        return True
    # lessons promoted before the flag existed: the candidate that put them there passed the gate with a real gain
    r = q("SELECT kind, status, decision FROM candidates WHERE id=?", (entry.get("candidate") or 0,))
    d = json.loads(r[0]["decision"] or "{}") if r else {}
    return bool(r) and r[0]["status"] == "accepted" and r[0]["kind"] != "remove" and bool(d.get("promoted")) and "baseline" in d


def propose_trims(agent, cur):
    """A promoted lesson can carry dead weight: in a real run the proposer added a wrong guess to a correct rule, and
    the gate promoted both because the correct half helped. So for one rule at a time, draft one candidate per part
    with that part left out. Each goes through the gate as a removal: kept if the scores hold without the part.
    A part the gate already found necessary is not tried again in a later wording of the same lesson, and a lesson
    trimmed down to one part that was never shown to be necessary is offered for removal as a whole."""
    d = A.adir(agent)
    prov, seen = A.provenance(d), list(config().get("trim_seen") or [])
    rotated = gym.split().get("rotated") or ""
    leaving, kept, needed = set(), set(), {}  # removal waiting / removal already judged / parts found necessary
    for r in q("SELECT kind, content, status, evidence, decision FROM candidates WHERE agent=?", (agent,)):
        e, dec = json.loads(r["evidence"] or "{}"), json.loads(r["decision"] or "{}")
        judged = dec.get("ts", "") >= rotated if dec.get("ts") else False  # a real gate decision on this held-out set
        if r["kind"] == "remove" and (r["status"] == "proposed" or judged):
            (leaving if r["status"] == "proposed" else kept).add(r["content"])
        elif e.get("trim") and r["status"] == "rejected" and judged:
            needed.setdefault(e["trim"], set()).add(words(e.get("dropped", "")))
    for path in sorted((a for a in A.artifacts(d) if a.startswith("rules/")), key=lambda a: prov.get(a, {}).get("ts", "")):
        if path in leaving or not measured(prov, path):
            continue
        text = (d / path).read_text().strip()
        key = f"{agent}:{path}:{sha256(text)[:12]}"
        if key in seen:
            continue  # this wording was already split
        parts, settled = split_lesson(text)
        if not settled:
            continue  # the proposer did not answer (logged out, timeout): try this wording again next time
        seen.append(key)
        set_config(trim_seen=seen[-500:])
        todo = [i for i, part in enumerate(parts) if words(part) not in needed.get(path, ())]
        if len(parts) == 1 and todo and prov.get(path, {}).get("trimmed_by") and path not in kept:
            return [add_candidate(agent, "remove", f"drop-{slug(path, 30)}", path,
                                  {"version": cur["id"], "reason": "what is left after trimming was never shown to be needed"},
                                  "propose:trim")]
        if not 2 <= len(parts) <= 6 or not todo:
            continue
        name = A.parse_artifact_path(path)[1]
        return [add_candidate(agent, "rule", name, " ".join(parts[:i] + parts[i + 1:]),
                              {"trim": path, "of": sha256(text), "dropped": parts[i], "version": cur["id"]}, "propose:trim")
                for i in todo]
    return []


def failure_signature(log):
    """The failing checks' last output lines with task-specific bits (quoted text, numbers, paths) blanked out.
    Several lines, not one, so generic summaries ("1 failed in 0.1s") don't lump unrelated failures together."""
    parts = re.split(r"^\$ verify[^\n]*-> (-?\d+)\n", log, flags=re.M)[1:]  # rc, output, rc, output, ...
    lines = [l.strip() for rc, out in zip(parts[::2], parts[1::2]) if rc != "0" for l in out.splitlines() if l.strip()]
    if not lines:
        return ""
    sig = re.sub(r"(['\"`]).*?\1", "<q>", "\n".join(lines[-5:]))
    return re.sub(r"[\w./-]*/[\w./-]*|\d+", "#", sig)


def feedback_reason(r):
    """Why a lesson was turned down, as the proposer may hear it. Held-out results are withheld (each hint would leak
    a little of the hidden set into the next proposal), and so is everything that would reveal them by elimination:
    only "it changed nothing on train" and a scan block are told apart from the rest."""
    why = json.loads(r["decision"] or "{}").get("reason", "blocked by the security scan")
    return why if why in ("no train gain", NO_SPEEDUP, "blocked by the security scan") else "did not pass the gate"


def free_name(agent, kind, name):
    """A drafted lesson must not land on an existing artifact's path (it would silently replace that lesson), nor
    on the path of a candidate still waiting for the gate. Proposers reuse names like 'changelog' all the time."""
    taken = set(A.artifacts(A.adir(agent))) | {A.artifact_path(r["kind"], r["name"]) for r in q(
        "SELECT kind, name FROM candidates WHERE agent=? AND status='proposed' AND kind!='remove'", (agent,))}
    base, n = name[:36], 1
    while A.artifact_path(kind, name) in taken:
        n += 1
        name = f"{base}-{n}"
    return name


def propose(agent):
    """Candidates from uncovered failure clusters (episodes) and from failing *train* tasks. Held-out never feeds this."""
    A.need(agent)
    made, old = [], revisable(agent)
    size, cap = lesson_budget(agent)
    known = ""
    if old:
        known = "\n\nLessons the agent already has:\n" + "".join(f"- {p}: {' '.join(t.split())}\n" for p, t in old.items())
        if size > cap:
            known += "The agent's lesson budget is full, so replace one of these if yours covers the same ground.\n"

    def add(kind, name, content, evidence, source, rep):
        """File a draft; the lessons it rewrites are pinned to the wording it was drafted against."""
        gone = {p: sha256(old[p]) for p in (rep[0] if rep else []) if p in old}
        return add_candidate(agent, kind, free_name(agent, kind, name), content,
                             {**evidence, **({"replaces": gone} if gone else {})}, source)

    for g in memory.uncovered_clusters():
        ids = [f["id"] for f in g]
        cause, n = Counter(f["cause"] or f["task"] for f in g).most_common(1)[0]
        ev = "\n".join(f"- task: {f['task']}\n  failure cause: {f['cause']}" for f in g)
        fb = ("rule", f"{slug(cause, 30)}-{sha256(cause)[:4]}",
              f"Known recurring failure ({len(g)}x): {cause}. Check for it before you finish.")
        kind, name, content, *rep = draft(ev + known, fb)
        made.append(add(kind, name, content, {"episodes": ids}, "propose:episodes", rep))
    # what worked, not only what failed (ReasoningBank, Training-Free GRPO); only passes that say what worked
    for g in memory.uncovered_clusters("pass"):
        ids = [f["id"] for f in g]
        note = Counter(f["cause"] for f in g).most_common(1)[0][0]
        ev = "Successes to repeat:\n" + "\n".join(f"- task: {f['task']}\n  what worked: {f['cause']}" for f in g)
        fb = ("rule", f"worked-{slug(note, 22)}-{sha256(note)[:4]}",
              f"Worked before ({len(g)}x): {note}. Prefer this approach on similar tasks.")
        kind, name, content, *rep = draft(ev + known, fb)
        made.append(add(kind, name, content, {"episodes": ids}, "propose:successes", rep))
    cur = A.current(agent)
    train = gym.split()["train"]
    res = gym.results(f"version:{cur['id']}", shape={t: len(gym.checks_of(gym.load_task(t))) for t in train})
    # Per task at this version: is a candidate still waiting, and which lessons did the gate already turn down?
    # A rejected lesson is feedback, not the end: the next draft is shown what failed (reflective retries, as in
    # GEPA), up to max_attempts per task. In a real run three near-identical vague drafts were rejected in a row
    # because the proposer never learned its earlier ones had failed.
    pending, tried = set(), {}
    for r in q("SELECT id, kind, content, status, decision, evidence FROM candidates WHERE agent=? ORDER BY id", (agent,)):
        e = json.loads(r["evidence"] or "{}")
        for t in e.get("tasks", []):
            if r["status"] == "proposed":
                pending.add(t)  # drafted against any version: gate it before drafting another for the same task
            elif r["status"] in ("rejected", "blocked") and e.get("version") == cur["id"]:
                tried.setdefault(t, []).append(r)
    limit = int(config().get("max_attempts") or 3)
    # Like DAPO's group filter, tasks that always pass carry no signal and are skipped. Mixed tasks (run with
    # --repeats) come first: the agent can do them, and a passing run next to a failing one shows what differs.
    # One failed run among passes is a fluke, not a pattern: a real agent fails about 1 run in 30 for no reason, and
    # chasing that cost three rounds of invented lessons in a real run. A mixed task needs two failures, at least 1 in 5.
    def failing(ps):
        fails = len(ps) - sum(ps)
        return bool(ps) and (not any(ps) or (fails >= 2 and fails >= 0.2 * len(ps)))
    todo = [t for t in train if t not in pending and len(tried.get(t, [])) < limit and failing(res.get(t, []))]
    todo.sort(key=lambda t: not any(res[t]))

    def last(t, passed):
        r = q("SELECT log FROM runs WHERE subject=? AND task=? AND error=0 AND passed=? ORDER BY id DESC LIMIT 1",
              (f"version:{cur['id']}", t, passed))
        return r[0]["log"] if r else ""  # whole stored log: the signature needs every check's header

    def retry(ts, ev, fb, extra, source):
        """Draft for tasks `ts`, shown the lessons already turned down for them, and file it if it is new."""
        past = list({r["content"].strip(): r for x in ts for r in tried.get(x, [])}.values())
        if past:
            ev += ("\nAlready tried for these tasks and turned down. Do not repeat or reword them; work out what they "
                   "missed:\n" + "".join(f"- [{r['kind']}] {' '.join(r['content'].split())[:300]} -> "
                                         f"{feedback_reason(r)}\n" for r in past))
        kind, name, content, *rep = draft(ev + known, fb)
        if content.strip() in {r["content"].strip() for r in past}:
            return  # nothing new to try (e.g. the heuristic draft again)
        if past:
            name = f"{name[:36]}-{len(past) + 1}"
        made.append(add(kind, name, content, {"tasks": ts, "seen": ts[0], "version": cur["id"], **extra}, source, rep))

    # tasks failing with the same verifier message share one cause, so they get one candidate, not one each
    # (a real run proposed the same CHANGELOG fix four times, and each extra gate costs a full evaluation)
    groups = {}
    for t in todo:
        groups.setdefault(failure_signature(last(t, 0)) or f"task:{t}", []).append(t)
    for ts in groups.values():
        t, task, ps = ts[0], gym.load_task(ts[0]), res[ts[0]]
        ev = f"task: {task['prompt']}\nverifier: {task['verify']}\npassed {sum(ps)} of {len(ps)} runs\n"
        if len(ts) > 1:
            ev += (f"{len(ts) - 1} more train task(s) fail with the same verifier message, so look for the shared "
                   "cause:\n" + "".join(f"- {gym.load_task(x)['prompt'][:200]}\n" for x in ts[1:]))
        if any(ps):
            ev += f"a FAILING run log (tail):\n{last(t, 0)[-3000:]}\n\na PASSING run log (tail), compare them:\n{last(t, 1)[-3000:]}"
            fb = ("rule", f"task-{t}"[:40], f"For tasks like '{task['prompt'][:100]}': this passes only sometimes; "
                  f"check `{' && '.join(gym.checks_of(task))}` passes before you finish and fix it if not.")
        else:
            ev += f"last run log (tail):\n{last(t, 0)[-3000:]}"
            fb = ("rule", f"task-{t}"[:40], f"For tasks like '{task['prompt'][:100]}': make sure `{' && '.join(gym.checks_of(task))}` passes before you finish.")
        retry(ts, ev, fb, {"pass_rate": [sum(sum(res[x]) for x in ts), sum(len(res[x]) for x in ts)]}, "propose:gym")
    # Nothing fails. In self-rewriting (arXiv 2611.21885) the largest gain came from answers that were right but did
    # not stop; here that is a task every run passes, slowly. A lesson that gets there in fewer steps is a gain too.
    secs = gym.seconds(f"version:{cur['id']}")
    slow = [t for t in train if t not in pending and len(tried.get(t, [])) < limit and res.get(t) and all(res[t])
            and secs.get(t)]
    if not made and slow and config().get("speed") is not False:
        med = lambda t: statistics.median(secs[t])  # noqa: E731
        t = max(slow, key=med)
        task = gym.load_task(t)
        ev = (f"task: {task['prompt']}\nThis task passes in every run ({len(res[t])} of {len(res[t])}), but it is the "
              f"slowest: {med(t):.0f}s per run, against a typical {statistics.median(map(med, slow)):.0f}s. Write ONE "
              "lesson that gets the agent to the same result in fewer steps and tokens on tasks like it, from what the "
              "log shows it spending time on (re-reading files, re-running the whole test suite, exploring code the "
              "task does not touch). Never tell it to skip a test, build or check that its work needs. It is judged "
              "only on OTHER tasks, so it must be a habit for this repository and kind of work: name no file, "
              "function or fix of this task (a real draft that spelled out this task's fix sped up nothing else).\n"
              f"a passing run log (tail):\n{last(t, 1)[-3000:]}")
        fb = ("rule", f"speed-{t}"[:40], f"For tasks like '{task['prompt'][:100]}': go straight to the files the task "
              "names, run only the tests that cover your change while you work, and run the full checks once at the end.")
        retry([t], ev, fb, {"speed": True, "seconds": round(med(t), 1)}, "propose:speed")
    if not made and config().get("trim") is not False:  # nothing left to fix: see if a lesson can be shortened
        made += propose_trims(agent, cur)
    # Over the lesson budget: offer to drop the lesson that showed the smallest gain when it was promoted (the
    # oldest among equals), skipping any already tried on this held-out set. The gate still decides. A rule the gate
    # would not let go is worth keeping, so it is offered for demotion instead: its text moves to a skill file and
    # only a one-line pointer stays loaded, kept if the scores hold (that is, if the agent follows the pointer).
    if size > cap:
        d, rotated = A.adir(agent), gym.split().get("rotated") or ""
        prov, drops, demoted = A.provenance(d), {}, set()  # drops: path -> status of its removal candidate
        for r in q("SELECT kind, content, status, decision, evidence FROM candidates WHERE agent=? ORDER BY id", (agent,)):
            if r["status"] == "proposed" or json.loads(r["decision"] or "{}").get("ts", "") >= rotated:
                if r["kind"] == "remove":
                    drops[r["content"]] = r["status"]
                else:
                    demoted.add(json.loads(r["evidence"] or "{}").get("demote"))
        why = {"version": cur["id"], "reason": f"{size} characters of lessons > max_context_chars {cap}"}
        for path in sorted((a for a in A.artifacts(d) if measured(prov, a)),
                           key=lambda a: (prov.get(a, {}).get("gain", 0), prov.get(a, {}).get("ts", ""))):
            # needed: its removal was turned down, under this path or the one it took the place of
            needed = any(drops.get(p) == "rejected" for p in [path, *prov.get(path, {}).get("replaces", [])])
            if path not in drops and not needed:
                made.append(add_candidate(agent, "remove", f"drop-{slug(path, 30)}", path, why, "propose:prune"))
                break
            text, name = (d / path).read_text().strip(), A.parse_artifact_path(path)[1]
            if (needed and path.startswith("rules/") and path not in demoted  # only when the pointer is the shorter one
                    and len(" ".join(text.split())) > len(A.SKILL_LINE.format(d / A.artifact_path("skill", name)))):
                made.append(add_candidate(agent, "skill", free_name(agent, "skill", name), text,
                                          {**why, "demote": path, "replaces": {path: sha256(text)}}, "propose:demote"))
                break
    return made
