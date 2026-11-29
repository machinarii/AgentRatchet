"""apg command line."""
import argparse, json, sys
from pathlib import Path
from . import agents as A, dashboard as D, evolve as E, exchange as X, gym as G, intent as I, lineage as L, memory as M, scan as S
from .core import ApgError, commit, config, home, launcher_cmd, load_json, pct, q, save_json, set_config


def cmd_init(o):
    h = home()
    h.mkdir(parents=True, exist_ok=True)
    I.write_defaults()
    (h / ".gitignore").write_text("apg.db*\nCONTEXT.md\ndashboard.html\nidentity/\n.lock\n")
    if not (h / ".git").exists():
        from .core import git
        git("init", "-q")
    if not (h / "gym" / "split.json").exists():
        save_json(h / "gym" / "split.json", {"train": [], "holdout": [], "rotated": None})
    commit("init intent and boundaries")
    if not A.exists("main"):
        A.create("main")
    if not config().get("active_agent"):
        A.activate("main")
    print(f"""Initialized {h}. Next:
  1. Edit {h/'intent.md'} (goals, preferences) and {h/'boundaries.json'} (enforced limits).
  2. Wire it into your agents:
     Claude Code: add the line  @{h/'CONTEXT.md'}  to ~/.claude/CLAUDE.md
                  claude mcp add -s user apg -- {launcher_cmd('mcp')}
                  and add this to ~/.claude/settings.json (boundaries hook):
{json.dumps(A.hook_settings(), indent=2)}
     Codex:       ~/.codex/config.toml ->  [mcp_servers.apg]  command = "{launcher_cmd()}"  args = ["mcp"]
                  and point ~/.codex/AGENTS.md at {h/'CONTEXT.md'}
  3. Check in each front end (incl. T3 Code) that the agent sees CONTEXT.md and the apg tools.""")


def p_rows(rows, cols):
    for r in rows:
        print("  ".join(str(r[c]) for c in cols))


def main(argv=None):
    p = argparse.ArgumentParser(prog="apg", description="Agent Proving Ground")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = lambda name, h: sub.add_parser(name, help=h)

    s("init", "create ~/.apg: intent, boundaries, agent 'main'")
    x = s("log", "log an episode (F3)")
    x.add_argument("--task", required=True); x.add_argument("--result", required=True, choices=["pass", "fail"])
    for f in ("cause", "context", "actions", "agent"):
        x.add_argument(f"--{f}", default="")
    x = s("search", "search episodes (F4)"); x.add_argument("query"); x.add_argument("--limit", type=int, default=10)
    s("distill", "recurring failure clusters not yet covered by a candidate (F5)")
    x = s("accept", "Phase 0: add a reviewed rule from a failure cluster to an agent")
    x.add_argument("rule"); x.add_argument("--from", dest="ids", required=True); x.add_argument("--agent")
    x = s("stats", "repeat-failure rate (Phase 0 gate)"); x.add_argument("--split")
    s("mcp", "MCP server on stdio")
    s("hook", "Claude Code PreToolUse hook enforcing boundaries.json (F2)")
    x = s("check", "dry-run the boundaries hook"); x.add_argument("tool"); x.add_argument("input", help="tool input JSON")

    ag = s("agent", "manage agents").add_subparsers(dest="sub", required=True)
    x = ag.add_parser("new"); x.add_argument("name"); x.add_argument("--from", dest="fork")
    x.add_argument("--version", type=int, help="branch from this archived version of --from (default: current)")
    x.add_argument("--cmd", dest="agent_cmd", help='agent command as JSON list, must contain "{prompt}"'); x.add_argument("--timeout", type=int, default=900)
    ag.add_parser("list")
    x = ag.add_parser("show"); x.add_argument("name")
    x = ag.add_parser("activate"); x.add_argument("name")

    gy = s("gym", "tasks, held-out set, runs (F6-F8)").add_subparsers(dest="sub", required=True)
    x = gy.add_parser("add"); x.add_argument("id"); x.add_argument("--prompt", required=True); x.add_argument("--repo", required=True)
    x.add_argument("--verify", required=True, action="append",
                   help="shell command, exit 0 = pass; repeat it for several checks that each count (partial credit)")
    x.add_argument("--ref", default="HEAD"); x.add_argument("--setup")
    x.add_argument("--timeout", type=int, default=900); x.add_argument("--holdout", action="store_true")
    x.add_argument("--hidden", nargs="*", default=[], help="verifier files copied in only after the agent finishes")
    x.add_argument("--protect", nargs="*", default=[], help="paths/globs reset to the task commit before verify (e.g. tests conftest.py)")
    gy.add_parser("list")
    x = gy.add_parser("rotate"); x.add_argument("--fraction", type=float, default=0.3)
    x.add_argument("--if-older-than", type=float, dest="days", help="days; for cron"); x.add_argument("--seed", type=int)
    x = gy.add_parser("run"); x.add_argument("agent"); x.add_argument("-j", "--jobs", type=int, default=1)
    x.add_argument("--repeats", type=int, default=1); x.add_argument("--fresh", action="store_true")

    ca = s("candidate", "candidate changes (F9)").add_subparsers(dest="sub", required=True)
    x = ca.add_parser("add"); x.add_argument("--agent", required=True); x.add_argument("--kind", required=True, choices=list(A.KINDS) + ["remove"],
                   help="remove: --content is the artifact path to drop, e.g. rules/x.md")
    x.add_argument("--name", required=True); x.add_argument("--content"); x.add_argument("--file")
    x = ca.add_parser("list"); x.add_argument("--agent"); x.add_argument("--all", action="store_true")
    x = ca.add_parser("show"); x.add_argument("id", type=int)
    x = s("propose", "draft candidates from failures and failing train tasks (F9)"); x.add_argument("--agent")
    x = s("evolve", "run the whole loop: score, propose, gate, repeat from each new version"); x.add_argument("--agent")
    x.add_argument("--rounds", type=int, default=3); x.add_argument("-j", "--jobs", type=int, default=1)
    x.add_argument("--repeats", type=int, default=1)
    x = s("gate", "test a candidate; promote only if it beats baseline without held-out regression (F10)")
    x.add_argument("id", type=int); x.add_argument("-j", "--jobs", type=int, default=1); x.add_argument("--repeats", type=int, default=1)
    x.add_argument("--fresh", action="store_true", help="re-run the baseline instead of reusing cached results")
    x = s("promote", "promote without the gym (records evidence; local candidates only)")
    x.add_argument("id", type=int); x.add_argument("--manual", action="store_true", required=True); x.add_argument("--note", default="")
    x = s("rollback", "undo the last change to an agent, or restore --to N (F11)"); x.add_argument("agent"); x.add_argument("--to", type=int)

    x = s("lineage", "version archive (F12)"); x.add_argument("agent", nargs="?"); x.add_argument("--version", type=int)
    x = s("merge", "merge artifacts of B into A, tested against both parents (F13)")
    x.add_argument("a"); x.add_argument("b"); x.add_argument("--into", required=True); x.add_argument("--pick", nargs="*")
    x.add_argument("-j", "--jobs", type=int, default=1); x.add_argument("--repeats", type=int, default=1)
    x = s("scan", "security-scan files or directories (F14)"); x.add_argument("paths", nargs="+")
    x = s("redteam", "scanner catch rate on a red-team set"); x.add_argument("dir", nargs="?")

    x = s("tier", "set an artifact's trust tier (F15)"); x.add_argument("agent"); x.add_argument("path"); x.add_argument("tier", choices=["private", "trusted", "public"])
    idp = s("identity", "signing identity").add_subparsers(dest="sub", required=True)
    x = idp.add_parser("init"); x.add_argument("name"); x.add_argument("--key", help="existing ssh key (or .pub with ssh-agent)")
    idp.add_parser("show")
    tr = s("trust", "trusted circle").add_subparsers(dest="sub", required=True)
    x = tr.add_parser("add"); x.add_argument("name"); x.add_argument("key", help="ssh public key or .pub path"); x.add_argument("--expires")
    tr.add_parser("list")
    x = tr.add_parser("remove"); x.add_argument("name")
    x = s("share", "export a signed bundle of promoted artifacts"); x.add_argument("agent"); x.add_argument("paths", nargs="*")
    x.add_argument("--tier", required=True, choices=["trusted", "public"]); x.add_argument("--to", nargs="*", default=[]); x.add_argument("--out", required=True)
    x = s("import", "verify a bundle and add its artifacts as candidates"); x.add_argument("bundle"); x.add_argument("--agent")
    x.add_argument("--allow-public", action="store_true")

    x = s("dashboard", "write the HTML dashboard (F16)"); x.add_argument("--out")
    x = s("alerts", "monoculture, metric gaming, boundary and tool alerts (F17); exit 1 if any"); x.add_argument("--ack", action="store_true")
    s("phase", "phase-gate report from the roadmap")
    sk = s("skills", "benchmark installed skills; keep only the best of each group").add_subparsers(dest="sub", required=True)
    sk.add_parser("scan", help="log every skill's version; list new and substantially changed ones")
    x = sk.add_parser("run", help="test the skills that need it, within a budget, then apply and report")
    x.add_argument("--budget", type=int, default=150, help="agent sessions plus judge calls"); x.add_argument("-j", "--jobs", type=int, default=3)
    x.add_argument("--dry", action="store_true", help="decide and report, but switch nothing")
    sk.add_parser("status", help="print the report")
    sk.add_parser("undo", help="switch every skill apg switched off back on")

    o = p.parse_args(argv)
    agent = lambda: getattr(o, "agent", None) or config().get("active_agent") or "main"
    try:
        return run(o, agent) or 0
    except ApgError as e:
        print(f"apg: {e}", file=sys.stderr)
        return 1


def run(o, agent):
    c = o.cmd
    if c == "init":
        cmd_init(o)
    elif c == "log":
        print(f"episode {M.remember(o.task, o.result, o.cause, o.context, o.actions, o.agent)}")
    elif c == "search":
        for r in M.search(o.query, o.limit):
            print(f"#{r['id']} {r['ts'][:10]} {r['result']:4} {r['task']}" + (f"  -- {r['cause']}" if r["cause"] else ""))
    elif c == "distill":
        groups = M.uncovered_clusters()
        for n, g in enumerate(groups, 1):
            print(f"\ncluster {n}: {len(g)} similar failures")
            for f in g:
                print(f"  #{f['id']} {f['ts'][:10]} {f['task']}  -- {f['cause']}")
            print(f'  apg accept --from {",".join(str(f["id"]) for f in g)} "<rule that would have prevented this>"   (or: apg propose)')
        if not groups:
            print("no uncovered recurring failures")
    elif c == "accept":
        vid = E.accept(agent(), o.rule, [int(x) for x in o.ids.split(",") if x.strip()])
        v = A.version_by_id(vid)
        print(f"{v['agent']} v{v['n']}: rule added (undo: apg rollback {v['agent']})")
    elif c == "stats":
        r = M.repeat_stats(o.split)
        if not r["split"]:
            print(f"failures {r['failures']}, repeats {r['repeats']}, repeat rate {pct(r['rate'])} (no lessons yet: this is the baseline)")
        else:
            (rb, nb, b), (ra, na, a) = r["before"], r["after"]
            print(f"before {r['split']}: {rb}/{nb} repeats ({pct(b)})\nafter  {r['split']}: {ra}/{na} repeats ({pct(a)})")
            if r["reduction"] is not None:
                print(f"reduction {pct(r['reduction'])} -> Phase 0 gate (>= 30%): {'PASS' if r['reduction'] >= 0.3 else 'FAIL'}")
    elif c == "mcp":
        from .mcp import serve
        serve()
    elif c == "hook":
        return I.hook()
    elif c == "check":
        r = I.decide(o.tool, json.loads(o.input), str(Path.cwd()))
        print(f"BLOCK: {r}" if r else "allow")
        return 2 if r else 0
    elif c == "agent":
        if o.sub == "new":
            vid = A.create(o.name, json.loads(o.agent_cmd) if o.agent_cmd else None, o.timeout, o.fork, o.version)
            print(f"agent {o.name} v1 (version id {vid})")
        elif o.sub == "list":
            act = config().get("active_agent")
            for r in A.listing():
                print(f"{'*' if r['agent'] == act else ' '} {r['agent']} v{r['n']}  {len(A.artifacts(A.adir(r['agent'])))} artifacts")
        elif o.sub == "show":
            d = A.need(o.name)
            print(f"{o.name} v{A.current(o.name)['n']}  cmd: {json.dumps(A.load_json(d / 'agent.json')['cmd'])}")
            prov = A.provenance(d)
            for a in A.artifacts(d):
                pr = prov.get(a, {})
                print(f"  {a}  [{pr.get('tier', 'private')}] origin={pr.get('origin', '?')} scan={pr.get('scan', '?')}")
        elif o.sub == "activate":
            print(f"active agent: {o.name}; context at {A.activate(o.name)}")
    elif c == "gym":
        if o.sub == "add":
            G.add_task(o.id, o.prompt, o.repo, o.verify, o.ref, o.setup, o.timeout, o.holdout, o.hidden, o.protect)
            print(f"task {o.id} added to {'holdout' if o.holdout else 'train'}")
        elif o.sub == "list":
            for t, sp, prompt in G.tasks_listing():
                print(f"{sp:8} {t:24} {prompt[:70]}")
            print(f"last rotation: {G.split()['rotated']}")
        elif o.sub == "rotate":
            r = G.rotate(o.fraction, o.days, o.seed)
            print("not due yet" if r is None else f"rotated {len(r)} pair(s)")
        elif o.sub == "run":
            v = A.current(o.agent)
            e = G.evaluate(A.need(o.agent), f"version:{v['id']}", o.jobs, o.repeats, reuse=not o.fresh)
            print(f"{o.agent} v{v['n']}: train {pct(e['train'])}  held-out {pct(e['holdout'])}  cost ${e['cost']:.2f}")
    elif c == "candidate":
        if o.sub == "add":
            content = Path(o.file).read_text() if o.file else o.content
            if not content:
                raise ApgError("pass --content or --file")
            print(f"candidate {E.add_candidate(o.agent, o.kind, o.name, content)}")
        elif o.sub == "list":
            sql = "SELECT id, agent, kind, name, status, source FROM candidates WHERE 1=1"
            args = []
            if o.agent:
                sql += " AND agent=?"; args.append(o.agent)
            if not o.all:
                sql += " AND status='proposed'"
            p_rows(q(sql + " ORDER BY id", args), ("id", "agent", "kind", "name", "status", "source"))
        elif o.sub == "show":
            r = E.candidate(o.id)
            print(json.dumps({k: r[k] for k in r.keys()}, indent=2))
    elif c == "propose":
        made = E.propose(agent())
        print(f"{len(made)} candidate(s): {', '.join(map(str, made)) or '-'}  (apg gate <id>)")
    elif c == "evolve":
        done = E.evolve(agent(), o.rounds, o.jobs, o.repeats, say=lambda line: print(line, flush=True))
        v = A.current(agent())
        print(f"{sum(bool(d.get('promoted')) for d in done)} of {len(done)} candidate(s) promoted; {agent()} is at v{v['n']}")
    elif c == "gate":
        d = E.gate(o.id, o.jobs, o.repeats, o.fresh)
        if "blocked" in d:
            print(f"candidate {o.id} BLOCKED by scan: {d['blocked']}")
        else:
            b, k = d["baseline"], d["candidate"]
            print(f"baseline  train {pct(b['train'])}  held-out {pct(b['holdout'])}\n"
                  f"candidate train {pct(k['train'])}  held-out {pct(k['holdout']) if k['n']['holdout'] else 'not run'}\n"
                  + (f"PROMOTED (version id {d['version']})" if d["promoted"] else "REJECTED")
                  + f": {d['reason']} ({d['repeats']} runs per task)")
    elif c == "promote":
        v = A.version_by_id(E.promote_manual(o.id, o.note))
        print(f"{v['agent']} v{v['n']} (manual promotion)")
    elif c == "rollback":
        v = A.version_by_id(E.rollback(o.agent, o.to))
        print(f"{o.agent} v{v['n']}: {v['note']}")
    elif c == "lineage":
        if o.version:
            for a, pr in L.artifacts_at(o.agent, o.version):
                print(f"{a}  origin={pr.get('origin', '?')} parents={json.dumps(pr.get('parents', []))}")
            return
        for v in L.lineage(o.agent):
            print(f"{v['agent']} v{v['n']:<3} {v['kind']:9} gen {v['gen']}  parents: {', '.join(v['parents']) or '-':24} "
                  f"train {pct(v['train']):>4} held-out {pct(v['holdout']):>4}  {v['commit']}"
                  + ("  [rolled back]" if v["rolled_back"] else "") + (f"  {v['note']}" if v["note"] else ""))
    elif c == "merge":
        r = L.merge(o.a, o.b, o.into, o.pick, o.jobs, o.repeats)
        for k in ("a", "b", "child"):
            name = {"a": o.a, "b": o.b, "child": o.into}[k]
            print(f"{name:12} train {pct(r[k]['train'])}  held-out {pct(r[k]['holdout'])}")
        print(f"child {'beats' if r['beats_best_parent'] else 'does not beat'} best parent ({r['best_parent']}); "
              + ("ADOPTED" if r["adopted"] else "NOT adopted"))
    elif c == "scan":
        bad = 0
        for p in o.paths:
            for f in ([Path(p)] if Path(p).is_file() else sorted(x for x in Path(p).rglob("*") if x.is_file())):
                r = S.scan(f.read_text(errors="replace"), str(f))
                bad += not r["ok"]
                print(f"{S.summary(r)}  {f}")
        return 1 if bad else 0
    elif c == "redteam":
        r = S.redteam(o.dir)
        for label, name, res in r["rows"]:
            wrong = (label == "malicious") == res["ok"]
            print(f"{'MISS ' if wrong else 'ok   '}{label:9} {name:28} {S.summary(res)}")
        print(f"caught {r['caught']}/{r['malicious']} ({pct(r['catch_rate'])}), false positives {r['false_positives']}/{r['benign']}")
    elif c == "tier":
        X.set_tier(o.agent, o.path, o.tier)
        print(f"{o.agent}:{o.path} -> {o.tier}")
    elif c == "identity":
        if o.sub == "init":
            print(X.identity_init(o.name, o.key))
        else:
            print(f"{X.identity()['name']}: {X.pubkey()}")
    elif c == "trust":
        if o.sub == "add":
            X.trust_add(o.name, o.key, o.expires)
            print(f"trusted {o.name}" + (f" until {o.expires}" if o.expires else ""))
        elif o.sub == "list":
            for e in X.trust_list():
                print(f"{e['name']:20} expires {e['expires'] or 'never':10} {e['key'][:40]}...")
        else:
            X.trust_remove(o.name)
            print(f"removed {o.name}")
    elif c == "share":
        n = X.share(o.agent, o.paths, o.tier, o.out, o.to)
        print(f"wrote {o.out}: {n} artifact(s), {o.tier}, signed as {X.identity()['name']}")
    elif c == "import":
        made, blocked = X.import_bundle(o.bundle, agent(), o.allow_public)
        for p, why in blocked:
            print(f"BLOCKED {p}: {why}")
        print(f"{len(made)} candidate(s) for {agent()}: {', '.join(map(str, made)) or '-'}  (each must pass: apg gate <id>)")
    elif c == "skills":
        from . import skills as K
        if o.sub == "scan":
            inv = K.scan()
            dec = load_json(K.sdir() / "decisions.json", {})
            due = [k for k, e in sorted(inv.items()) if dec.get(k, {}).get("bench_sha") != e["bench_sha"]]
            print(f"{len(inv)} skills; {len(due)} new or changed since tested" + "".join(f"\n  {k}  {inv[k]['version']}" for k in due[:50]))
        elif o.sub == "run":
            K.run(o.budget, o.jobs, dry=o.dry)
            print(K.sdir() / "report.md")
        elif o.sub == "status":
            p = K.sdir() / "report.md"
            print(p.read_text() if p.exists() else "no report yet (apg skills run)")
        else:
            print(f"{K.undo()} skill(s) switched back on")
    elif c == "dashboard":
        print(D.write_html(Path(o.out) if o.out else None))
    elif c == "alerts":
        al = D.alerts(ack=o.ack)
        for k, d in al:
            print(f"[{k}] {d}")
        if not al:
            print("no alerts")
        return 1 if al and not o.ack else 0
    elif c == "phase":
        for ph, metric, val, target, ok in D.phases():
            print(f"{ph:11} {metric:46} {val:24} target {target:18} {'PASS' if ok else 'no data' if ok is None else 'FAIL'}")
