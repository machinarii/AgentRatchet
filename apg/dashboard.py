"""Dashboard (F16) and alerts (F17), plus the phase-gate report from the roadmap."""
import html, json
from . import gym, lineage as L, memory, scan as S
from .core import config, home, pct, q, set_config, now

GAP_WIDEN = 0.25  # train-minus-holdout gap growth that counts as possible metric gaming


def metrics():
    vers = L.lineage()
    with_res = [v for v in vers if v["train"] is not None]
    gens = {}
    for v in with_res:
        if v["kind"] == "rollback":  # a rollback re-uses an earlier version's results; not a new genotype
            continue
        gens.setdefault(v["gen"], set()).add(tuple(v["solved"]))
    diversity = {g: len(s) for g, s in sorted(gens.items())}
    gated = [v for v in vers if v["kind"] == "promote"]
    rolled = sum(v["rolled_back"] for v in gated)
    merges = q("SELECT * FROM merges")
    kinds = {}
    for r in q("SELECT kind, status FROM candidates WHERE status IN ('accepted','rejected','blocked')"):
        k = kinds.setdefault(r["kind"], {"accepted": 0, "rejected": 0, "blocked": 0})
        k[r["status"]] += 1
    return {
        "versions": vers,
        "series": [{"label": f"{v['agent']} v{v['n']}", "agent": v["agent"], "id": v["id"], "train": v["train"],
                    "holdout": v["holdout"]} for v in sorted(with_res, key=lambda v: v["id"])],
        "diversity": diversity,
        "promotions": len(gated), "rolled_back": rolled, "rollback_rate": rolled / len(gated) if gated else None,
        "merges": len(merges), "merge_wins": sum(m["beats"] for m in merges),
        "merge_win_rate": sum(m["beats"] for m in merges) / len(merges) if merges else None,
        "by_kind": kinds, "repeat": memory.repeat_stats(), "split": gym.split(),
    }


def alerts(m=None, ack=False):
    m = m or metrics()
    out = []
    # monoculture: the newest generation with several versions solves the same set of tasks
    multi = [(g, n) for g, n in m["diversity"].items()
             if sum(1 for v in m["versions"] if v["gen"] == g and v["train"] is not None) >= 2]
    if multi and multi[-1][1] == 1:
        out.append(("monoculture", f"generation {multi[-1][0]}: every evaluated version solves the same tasks"))
    gens = list(m["diversity"].values())
    if len(gens) >= 3 and gens[-1] < gens[-2] < gens[-3]:
        out.append(("monoculture", f"distinct solved-task signatures falling: {gens[-3]} -> {gens[-2]} -> {gens[-1]}"))
    # metric gaming: train-holdout gap widening while holdout does not improve
    for agent in dict.fromkeys(x.get("agent", "") for x in m["series"]):  # per agent: lineages aren't comparable
        s = [x for x in m["series"] if x.get("agent", "") == agent and x["holdout"] is not None and x["train"] is not None]
        if len(s) >= 3:
            w = s[-4:]
            gap0, gap1 = w[0]["train"] - w[0]["holdout"], w[-1]["train"] - w[-1]["holdout"]
            if gap1 - gap0 >= GAP_WIDEN and w[-1]["holdout"] <= w[0]["holdout"]:
                out.append(("metric-gaming", f"train-holdout gap {gap0:+.0%} -> {gap1:+.0%} with flat held-out "
                                             f"({w[0]['label']} -> {w[-1]['label']})"))
    if m["rollback_rate"] is not None and m["promotions"] >= 3 and m["rollback_rate"] > 0.2:
        out.append(("rollbacks", f"{pct(m['rollback_rate'])} of gated promotions rolled back (target < 20%)"))
    rot = m["split"].get("rotated")
    if rot and m["split"]["holdout"] and rot < _days_ago(30):
        out.append(("stale-holdout", f"held-out set last rotated {rot[:10]}; run apg gym rotate"))
    since = config().get("alerts_ack", "")
    labels = {"deny": "boundary", "tool-seen": "new-tool", "scan-block": "scan", "import-reject": "import",
              "repo-refs": "repo-tamper", "test-tamper": "test-tamper"}
    for e in q(f"SELECT ts, kind, agent, detail FROM events WHERE ts>? AND kind IN ({','.join('?' * len(labels))}) "
               "ORDER BY id", (since, *labels)):
        label = labels[e["kind"]]
        out.append((label, f"{e['ts']} {e['agent'] or '-'}: {e['detail']}"))
    if ack:
        set_config(alerts_ack=now())
    return out


def _days_ago(n):
    import time
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - n * 86400))


def phases(m=None):
    m = m or metrics()
    rows = []
    rep = m["repeat"]
    red = rep.get("reduction")
    rows.append(("0 Dogfood", "Repeat-failure rate reduction", pct(red), ">= 30%",
                 None if red is None else red >= 0.3))
    # held-out after promotion vs. each agent's first evaluated version
    first, last = {}, {}
    for v in m["versions"]:
        if v["holdout"] is not None:
            first.setdefault(v["agent"], v)
            last[v["agent"]] = v
    pairs = [(first[a], last[a]) for a in first if last[a]["id"] != first[a]["id"]]
    ok = all(b["holdout"] >= a["holdout"] for a, b in pairs) if pairs else None
    up = sum(b["holdout"] > a["holdout"] or b["train"] > a["train"] for a, b in pairs)
    rows.append(("1 Gym", "Held-out pass after promotion", f"{len(pairs)} agents, {up} improved" if pairs else "n/a",
                 "up, no regression", ok))
    rr = m["rollback_rate"]
    rows.append(("1 Gym", "Promotions later rolled back", pct(rr), "< 20%", None if rr is None else rr < 0.2))
    mw = m["merge_win_rate"]
    rows.append(("2 Lineage", "Merged child beats best parent", pct(mw), ">= 50%", None if mw is None else mw >= 0.5))
    g = list(m["diversity"].values())
    rows.append(("2 Lineage", "Distinct solved-task signatures / generation", " -> ".join(map(str, g)) or "n/a",
                 "stable or rising", None if len(g) < 2 else g[-1] >= g[-2]))
    rt = S.redteam()
    rows.append(("3 Exchange", "Red-team artifacts caught", f"{rt['caught']}/{rt['malicious']} ({rt['false_positives']} false +)",
                 "~100%", rt["catch_rate"] >= 0.95 and rt["false_positives"] == 0))
    return rows


# ---------------- HTML ----------------

CSS = """
:root{--surface:#fcfcfb;--panel:#ffffff;--ink:#0b0b0b;--ink-2:#52514e;--ink-3:#8a8984;--grid:#e6e5e1;
--s1:#2a78d6;--s2:#eb6834;--good:#0ca30c;--warn:#b07a00;--crit:#d03b3b;color-scheme:light}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--surface:#1a1a19;--panel:#222220;--ink:#f0efec;
--ink-2:#c3c2b7;--ink-3:#8f8e87;--grid:#383835;--s1:#3987e5;--s2:#d95926;--good:#0ca30c;--warn:#fab219;--crit:#e66767;color-scheme:dark}}
:root[data-theme="dark"]{--surface:#1a1a19;--panel:#222220;--ink:#f0efec;--ink-2:#c3c2b7;--ink-3:#8f8e87;--grid:#383835;
--s1:#3987e5;--s2:#d95926;--good:#0ca30c;--warn:#fab219;--crit:#e66767;color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--surface);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1080px;margin:0 auto;padding:24px 16px 64px}h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 12px}
.sub{color:var(--ink-2);margin:0 0 24px}.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.tile{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:14px}.tile .v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}
.tile .k{color:var(--ink-2);font-size:13px}.card{background:var(--panel);border:1px solid var(--grid);border-radius:10px;padding:16px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}th,td{text-align:left;padding:6px 10px;border-bottom:1px solid var(--grid);white-space:nowrap}
th{color:var(--ink-2);font-weight:500}.legend{display:flex;gap:16px;color:var(--ink-2);font-size:13px;margin-bottom:8px}
.sw{display:inline-block;width:12px;height:3px;border-radius:2px;vertical-align:middle;margin-right:6px}
.status{font-weight:600}.st-pass{color:var(--good)}.st-fail{color:var(--crit)}.st-na{color:var(--ink-3)}
ul.alerts{margin:0;padding-left:0;list-style:none}ul.alerts li{padding:6px 0;border-bottom:1px solid var(--grid)}
.tag{display:inline-block;font-size:12px;border:1px solid var(--grid);border-radius:6px;padding:0 6px;margin-right:8px;color:var(--ink-2)}
svg text{fill:var(--ink-2);font-size:11px}details summary{cursor:pointer;color:var(--ink-2);margin-top:8px}
.dot:hover{r:6}
"""


def _esc(x):
    return html.escape(str(x))


def _line_chart(series):
    if not series:
        return "<p class='sub'>No gym results yet. Run <code>apg gym run &lt;agent&gt;</code>.</p>"
    W, H, P = 720, 220, 36
    n = len(series)
    x = lambda i: P + (W - 2 * P) * (i / max(1, n - 1))
    y = lambda v: H - P - (H - 2 * P) * v
    grid = "".join(f"<line x1='{P}' x2='{W-P}' y1='{y(t)}' y2='{y(t)}' stroke='var(--grid)'/>"
                   f"<text x='{P-6}' y='{y(t)+4}' text-anchor='end'>{int(t*100)}%</text>" for t in (0, .5, 1))
    parts = [grid]
    for key, var, name in (("train", "--s1", "Train"), ("holdout", "--s2", "Held-out")):
        pts = [(x(i), y(s[key])) for i, s in enumerate(series) if s[key] is not None]
        if len(pts) > 1:
            parts.append(f"<polyline fill='none' stroke='var({var})' stroke-width='2' points='{' '.join(f'{a:.1f},{b:.1f}' for a, b in pts)}'/>")
        for i, s in enumerate(series):
            if s[key] is not None:
                parts.append(f"<circle class='dot' cx='{x(i):.1f}' cy='{y(s[key]):.1f}' r='4' fill='var({var})' stroke='var(--panel)' stroke-width='2'>"
                             f"<title>{_esc(s['label'])}: {name} {s[key]:.0%}</title></circle>")
    step = max(1, n // 8)
    parts += [f"<text x='{x(i):.1f}' y='{H-P+16}' text-anchor='middle'>{_esc(s['label'])}</text>"
              for i, s in enumerate(series) if i % step == 0 or i == n - 1]
    legend = ("<div class='legend'><span><span class='sw' style='background:var(--s1)'></span>Train</span>"
              "<span><span class='sw' style='background:var(--s2)'></span>Held-out (hidden audit)</span></div>")
    return legend + f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='Train and held-out pass rate per version'>{''.join(parts)}</svg>"


def _bar_chart(div):
    if not div:
        return "<p class='sub'>No evaluated generations yet.</p>"
    W, H, P = 720, 180, 36
    mx = max(div.values()) or 1
    bw = min(48, (W - 2 * P) / len(div) - 8)
    parts = []
    for i, (g, n) in enumerate(div.items()):
        cx = P + (W - 2 * P) * (i + .5) / len(div)
        h = (H - 2 * P) * n / mx
        parts.append(f"<rect x='{cx-bw/2:.1f}' y='{H-P-h:.1f}' width='{bw:.1f}' height='{h:.1f}' rx='4' fill='var(--s1)'>"
                     f"<title>Generation {g}: {n} distinct solved-task signatures</title></rect>"
                     f"<text x='{cx:.1f}' y='{H-P-h-6:.1f}' text-anchor='middle'>{n}</text>"
                     f"<text x='{cx:.1f}' y='{H-P+16}' text-anchor='middle'>gen {g}</text>")
    return f"<svg viewBox='0 0 {W} {H}' width='100%' role='img' aria-label='Distinct solved-task signatures per generation'>{''.join(parts)}</svg>"


def render_html():
    m = metrics()
    al = alerts(m)
    ph = phases(m)
    tiles = [("Versions", len(m["versions"])), ("Gated promotions", m["promotions"]),
             ("Rollback rate", pct(m["rollback_rate"])), ("Merge win rate", pct(m["merge_win_rate"])),
             ("Repeat-failure cut", pct(m["repeat"].get("reduction"))), ("Open alerts", len(al))]
    st = lambda ok: ("<span class='status st-na'>no data</span>" if ok is None else
                     "<span class='status st-pass'>&#10003; pass</span>" if ok else "<span class='status st-fail'>&#10007; fail</span>")
    rows = "".join(f"<tr><td>{_esc(v['agent'])} v{v['n']}</td><td>{_esc(v['kind'])}{' &middot; rolled back' if v['rolled_back'] else ''}</td>"
                   f"<td>{v['gen']}</td><td>{_esc(', '.join(v['parents']) or '-')}</td><td>{pct(v['train'])}</td>"
                   f"<td>{pct(v['holdout'])}</td><td><code>{v['commit']}</code></td></tr>" for v in reversed(m["versions"]))
    series_rows = "".join(f"<tr><td>{_esc(s['label'])}</td><td>{pct(s['train'])}</td><td>{pct(s['holdout'])}</td></tr>" for s in m["series"])
    kinds = "".join(f"<tr><td>{_esc(k)}</td><td>{v['accepted']}</td><td>{v['rejected']}</td><td>{v['blocked']}</td></tr>"
                    for k, v in sorted(m["by_kind"].items()))
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Agent Proving Ground</title><style>{CSS}</style></head><body><main>
<h1>Agent Proving Ground</h1><p class="sub">Generated {now()} from {_esc(home())}</p>
<div class="tiles">{''.join(f"<div class='tile'><div class='v'>{_esc(v)}</div><div class='k'>{_esc(k)}</div></div>" for k, v in tiles)}</div>
<h2>Alerts</h2><div class="card">{"<ul class='alerts'>" + "".join(f"<li><span class='tag'>{_esc(k)}</span>{_esc(d)}</li>" for k, d in al) + "</ul>" if al else "<p class='sub' style='margin:0'>No open alerts.</p>"}</div>
<h2>Phase gates</h2><div class="card"><table><tr><th>Phase</th><th>Metric</th><th>Value</th><th>Target</th><th>Status</th></tr>
{''.join(f"<tr><td>{_esc(a)}</td><td>{_esc(b)}</td><td>{_esc(c)}</td><td>{_esc(d)}</td><td>{st(e)}</td></tr>" for a, b, c, d, e in ph)}</table></div>
<h2>Train vs. held-out pass rate</h2><div class="card">{_line_chart(m['series'])}
<details><summary>Table view</summary><table><tr><th>Version</th><th>Train</th><th>Held-out</th></tr>{series_rows}</table></details></div>
<h2>Diversity: distinct solved-task signatures per generation</h2><div class="card">{_bar_chart(m['diversity'])}</div>
<h2>Promotion outcome by artifact form</h2><div class="card"><table><tr><th>Form</th><th>Accepted</th><th>Rejected</th><th>Blocked</th></tr>{kinds or "<tr><td colspan=4>No gated candidates yet.</td></tr>"}</table></div>
<h2>Lineage</h2><div class="card"><table><tr><th>Version</th><th>Kind</th><th>Gen</th><th>Parents</th><th>Train</th><th>Held-out</th><th>Commit</th></tr>{rows}</table></div>
</main></body></html>"""


def write_html(out=None):
    out = out or home() / "dashboard.html"
    out.write_text(render_html())
    return out
