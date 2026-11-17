"""Memory layer: episodes (F3), search (F4), failure clustering (F5), repeat-failure metric."""
import json, re
from .core import ApgError, now, q, ins

SIM = 0.5  # Jaccard threshold for "same failure"
STOP = set("the and for with was not this that from are but has had have into when then than were its "
           "again also did does didn".split())


def remember(task, result, cause="", context="", actions="", agent=""):
    if result not in ("pass", "fail"):
        raise ApgError("result must be 'pass' or 'fail'")
    if not str(task).strip():
        raise ApgError("task is required")
    return ins("INSERT INTO ep VALUES (?,?,?,?,?,?,?)",
               (now(), agent, result, task, context, actions, cause))


def search(query, limit=10):
    terms = re.findall(r"\w+", str(query))  # \w only, so the quoting below cannot inject FTS syntax
    if not terms:
        return []
    fts = " OR ".join(f'"{t}"' for t in terms)
    rows = q("SELECT rowid AS id, ts, agent, result, task, cause FROM ep WHERE ep MATCH ? ORDER BY rank LIMIT ?",
             (fts, max(1, min(int(limit), 100))))
    return [dict(r) for r in rows]


def sig(text):
    return {w for w in re.findall(r"[a-z0-9_]+", text.lower()) if len(w) > 2 and w not in STOP}


def jac(a, b):
    return len(a & b) / len(a | b) if a | b else 0.0


def failures(result="fail"):
    """Episodes with `result`. Passes count only with a note on what worked (in `cause`): a bare task name isn't a lesson."""
    rows = q("SELECT rowid AS id, ts, task, cause, agent FROM ep WHERE result=? ORDER BY rowid", (result,))
    return [{**dict(r), "sig": sig(r["cause"] or r["task"])} for r in rows if result == "fail" or (r["cause"] or "").strip()]


def clusters(fails, min_size=2):
    # ponytail: O(n^2) single-link over word sets; swap for embeddings or LightRAG once the log is large.
    parent = list(range(len(fails)))

    def find(i):
        while parent[i] != i:
            i = parent[i]
        return i
    for i in range(len(fails)):
        for j in range(i):
            if jac(fails[i]["sig"], fails[j]["sig"]) >= SIM:
                parent[find(i)] = find(j)
    groups = {}
    for i, f in enumerate(fails):
        groups.setdefault(find(i), []).append(f)
    return sorted((g for g in groups.values() if len(g) >= min_size), key=len, reverse=True)


def covered_episodes():
    ids = set()
    for r in q("SELECT evidence FROM candidates"):
        ids.update(json.loads(r["evidence"] or "{}").get("episodes", []))
    return ids


def uncovered_clusters(result="fail"):
    done = covered_episodes()
    return [g for g in clusters(failures(result)) if not {f["id"] for f in g} <= done]


def repeat_rate(fails, idx):
    """(failures, repeats): a failure is a repeat if any earlier failure looks the same."""
    idx = list(idx)
    reps = sum(any(jac(fails[i]["sig"], fails[j]["sig"]) >= SIM for j in range(i)) for i in idx)
    return len(idx), reps


def first_lesson_ts():
    r = q("SELECT MIN(ts) AS t FROM versions WHERE kind IN ('manual','promote','merge')")
    return r[0]["t"] if r else None


def repeat_stats(split=None):
    fails = failures()
    split = split or first_lesson_ts()
    if not split:
        n, r = repeat_rate(fails, range(len(fails)))
        return {"split": None, "failures": n, "repeats": r, "rate": r / n if n else None}
    before = [i for i, f in enumerate(fails) if f["ts"] < split]
    after = [i for i, f in enumerate(fails) if f["ts"] >= split]
    (nb, rb), (na, ra) = repeat_rate(fails, before), repeat_rate(fails, after)
    rb_, ra_ = (rb / nb if nb else None), (ra / na if na else None)
    red = (1 - ra_ / rb_) if rb_ and ra_ is not None else None
    return {"split": split, "before": (rb, nb, rb_), "after": (ra, na, ra_), "reduction": red}
