"""Find the moments a person corrected an agent, or had to ask to understand it, in Claude Code and Codex logs.

A correction is a human turn, after the first, that pushes back on what the agent did ("no", "that's
wrong", "still failing", "revert", "I said ..."), or an interruption of the agent mid-turn.
A clarification is a follow-up question about the agent's own work or report: whether something got done
("did you save it?", "is it pushed?"), what it implies ("so X still works, right?"), or why it happened
("why do I have to add this by hand?"). New research questions ("any tools for X?") are not counted.
A repeat is the same message sent twice in a session: a question or request the agent did not answer.

  python3 bench/corrections.py                          # how often, per agent and project
  python3 bench/corrections.py --samples 30 [--kind K]  # matched turns (cut to 140 chars) to check the matcher
  python3 bench/corrections.py --json                   # per-session counts, no message text

Reads only the logs; writes nothing. Skips folders named *private* and runs with no human in them.
"""
import argparse, collections, glob, hashlib, json, os, random, re

CORRECTION = re.compile(r"""^\W*(
    no\b(?![-\s]?(?:need|worries|problem|rush|thanks))|nope|wrong|incorrect|not\s+quite|not\s+(?:what|right|correct)
  | (?:that|this|it)(?:'s|\s+is)\s+(?:not|wrong|broken|incorrect)
  | (?:you|it)\s+(?:didn'?t|did\s+not|haven'?t|missed|forgot|broke|ignored)
  | (?:still|it'?s\s+still)\s+(?:not|broken|fail|failing|wrong|the\s+same|doesn'?t|isn'?t|there|happening|showing)
  | (?:doesn'?t|does\s+not|didn'?t|did\s+not|isn'?t|is\s+not)\s+work
  | revert|undo|roll\s*back|try\s+again|again,|why\s+did\s+you|why\s+(?:is|are)\s+(?:it|there|you)\s+still
  | i\s+(?:said|asked|told\s+you|meant)|that'?s\s+not\s+what|stop\b|wait\b|redo\b|got\s+this\s+error
)""", re.I | re.X)
# the owner often corrects by describing what is wrong with the result, anywhere in the turn
ANYWHERE = re.compile(r"""
    \b(?:doesn'?t|does\s+not|didn'?t|did\s+not|still\s+(?:not|isn'?t|doesn'?t))\s+(?:work|fix|show|load|render|appear)
  | \b(?:you|it)\s+broke\b|\bnot\s+what\s+i\s+(?:asked|wanted|meant)\b|\bwhy\s+(?:was|did)\s+(?:it|this|that|you)\b
  | \blooks?\s+(?:a\s+bit\s+|very\s+|too\s+)?(?:awkward|bizarre|worse|wrong|off|weird|broken|disabled|fake|unnatural)
  | \b(?:is|are|looks?)\s+(?:incorrect|misaligned|crooked|cut\s+off|overlapping|still\s+\w+)
  | \b(?:facing|pointing)\s+(?:the\s+)?wrong\b|\btoo\s+(?:tight|small|big|large|dark|long|short)\b
  | \bshould\s+not\s+have\b|\bstill\s+(?:blocked|broken|failing|there|showing|happening)\b|\berror:
""", re.I | re.X)
# turns that match but are about the setup or the owner's own slip, not the agent's work
NOT_AGENT = re.compile(r"\bi'?ve\s+(?:fixed|updated|installed|added|changed)\b|\bwrong\s+project\b|"
                       r"\bif\s+(?:this|it)\s+doesn'?t\s+work\b|\bignore\s+(?:my\s+)?(?:last|previous)\b", re.I)
CLARIFY = re.compile(r"""^\W*(?:(?:also|and|but|ok|okay|hmm|then)\W+)?(?:
    so\b|what\s+happened|what'?s\s+(?:the\s+)?\S+(?:\s+\S+)?\s*\?$|how\s+does\s+(?:it|this|that|the)\b|are\s+you\s+using
  | (?:does|do|is|are)\s+(?:this|it|that|these|the\s+\w+)\s+(?:need|work|apply|include|use|still|for)\b|do\s+you\s+need\s+to
  | which\s+\w+(?:\s+\w+)?\s+(?:were|was)\s+(?:used|incorrect|changed|wrong|removed|added)
  | any(?:thing)?\s+(?:outstanding|remaining|left)|is\s+there\s+(?:anything\s+)?else|that\s+means|(?:does|doesn'?t)\s+(?:that|this|it)\s+mean|which\s+means|what\s+(?:was|were)\b
  | did\s+(?:you|it|my|the|this|that)|have\s+you|has\s+(?:it|the|this|that|my)|were\s+(?:you|they|the)
  | (?:is|are|was)\s+(?:it|this|that|these|they|the|my|above|tool|\w+)\s+(?:\w+\s+)?(?:already|still|done|saved|installed|
        built|deployed|pushed|committed|documented|included|updated|enabled|live|working|safe|secure|correct|right|ok|needed|there)
  | (?:you'?re|you\s+are|it'?s|is\s+it)\s+still|where(?:'?s|\s+is|\s+are|\s+did|\s+does)
  | why\s+(?:does|doesn'?t|is|isn'?t|are|aren'?t|was|not|would|can|do|did)|how\s+come|how\s+would\s+(?:it|this|that)
  | shouldn'?t|isn'?t|wouldn'?t|won'?t|will\s+(?:my|this|it|that|the|i)\b|would\s+(?:that|this|allowing)|can\s+i\s+still
  | do\s+i\s+(?:still|need|have)|should\s+i\s+(?:run|use|pick|choose)|i'?m\s+assuming|i\s+assume
  | i\s+don'?t\s+(?:understand|get|follow|see)|not\s+sure\s+(?:what|why|how)|confused
  | what\s+happens\s+(?:when|if|to)|how\s+do\s+i\s+(?:start|use|run|access|know|get|see|find|check|open|approve)
)""", re.I | re.X)
QWORD = re.compile(r"^\W*(?:who|what|which|when|where|why|how|can|could|is|are|does|do|did|should|would|will)\b", re.I)
CLARIFY_ANY = re.compile(r"\bwhat\s+does\s+.{1,60}\s+mean\b|(?:,\s*right|\bcorrect|\bright)\s*\?\s*$", re.I)
# a question the person pasted from another agent, or a new research question, is not a clarification
AGENT_VOICE = re.compile(r"\b(?:do\s+you\s+want|should\s+we|would\s+you\s+like|i[’']ll|i[’']m\s+treating|you\s+own\s+that\s+i|"
                         r"where\s+is\s+the\s+source)\b", re.I)
RESEARCH = re.compile(r"^\W*(?:any\b(?!\s+(?:outstanding|remaining|left))|anyway\b|best\b|is\s+there\s+(?:a|an|any)\b|are\s+there\b|how\s+about\b|potential\b|"
                      r"more\s+\w+\s+options|can\s+you\b|could\s+you\b)", re.I)
# messages people resend for reasons other than being ignored
ROUTINE = re.compile(r"^\W*(?:continue|go|ok|okay|yes|no|done|push|commit|commit and push|try again|redeploy|proceed|next)\W*$", re.I)
INTERRUPT = "[Request interrupted by user"
# text in a user turn that a tool, the harness or another agent wrote, not the person
NOT_HUMAN = re.compile(r"^\s*(<|This session is being continued|Delegated task|Context handoff|Act as |Caveat:|"
                       r"\[Image|Base directory for this skill|# |```)")


def human_text(s):
    s = s.strip()
    return "" if not s or NOT_HUMAN.match(s) else s


def claude_sessions(root):
    for f in glob.glob(os.path.join(root, "*", "*.jsonl")):
        turns, cwd, start, interrupts = [], "", "", 0
        with open(f, errors="replace") as fh:
            lines = fh.readlines()
        for line in lines:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("type") != "user" or d.get("isMeta") or d.get("isSidechain"):
                continue
            cwd, start = cwd or d.get("cwd", ""), start or d.get("timestamp", "")
            c = d.get("message", {}).get("content")
            if isinstance(c, list):
                if any(x.get("type") == "tool_result" for x in c):
                    continue
                c = " ".join(x.get("text", "") for x in c if x.get("type") == "text")
            if not isinstance(c, str):
                continue
            if c.startswith(INTERRUPT):
                interrupts += 1
            elif human_text(c):
                turns.append(human_text(c))
        yield {"agent": "claude", "file": f, "cwd": cwd, "start": start, "turns": turns, "interrupts": interrupts}


def codex_sessions(root):
    for f in glob.glob(os.path.join(root, "**", "*.jsonl"), recursive=True):
        with open(f, errors="replace") as fh:
            try:
                meta = json.loads(fh.readline()).get("payload", {})
            except ValueError:
                continue
            if meta.get("source") == "exec":  # unattended `codex exec`: no person in the loop
                continue
            turns, interrupts = [], 0
            for line in fh:
                if '"turn_aborted"' not in line and '"role":"user"' not in line.replace(" ", ""):
                    continue
                try:
                    p = json.loads(line).get("payload", {})
                except ValueError:
                    continue
                if p.get("type") == "turn_aborted" and p.get("reason") == "interrupted":
                    interrupts += 1
                elif p.get("type") == "message" and p.get("role") == "user":
                    t = human_text(" ".join(x.get("text", "") for x in p.get("content", [])
                                            if x.get("type") == "input_text"))
                    if t:
                        turns.append(t)
        yield {"agent": "codex", "file": f, "cwd": meta.get("cwd", ""), "start": meta.get("timestamp", ""),
               "turns": turns, "interrupts": interrupts}


def corrections(turns):
    """Indexes of turns, after the first, that push back on the agent."""
    return [i for i, t in enumerate(turns)
            if i and (CORRECTION.match(t) or ANYWHERE.search(t[:300])) and not NOT_AGENT.search(t[:300])]


def clarifications(turns):
    """Indexes of turns, after the first, that ask about the agent's own work or report."""
    out = []
    for i, t in enumerate(turns):
        head = re.sub(r"\S*\?(?=\S)\S*", " ", t[:300])  # a ? inside a link or a shell expansion is no question
        if not i or "?" not in head or AGENT_VOICE.search(head):
            continue
        q = head[:head.index("?") + 1]  # the first question in the turn
        sentences = re.split(r"(?<=[.!])\s+", q)
        last = sentences[-1]
        # a short question in statement form asks about the work: "fnox on proxmox?", "dependencies documented?"
        short = len(last.split()) <= 8 and " or " not in last and not QWORD.match(last)
        if RESEARCH.match(last):
            continue
        if CLARIFY.match(last) or CLARIFY_ANY.search(last) or short:
            out.append(i)
    return out


def repeats(turns):
    """Indexes of turns that resend an earlier message of the same session word for word."""
    seen, out = set(), []
    for i, t in enumerate(turns):
        k = re.sub(r"\W+", " ", t.lower()).strip()
        if k in seen and not ROUTINE.match(t):
            out.append(i)
        seen.add(k)
    return out


def scan(claude_root, codex_root):
    out, seen = [], set()
    ss = sorted(list(claude_sessions(claude_root)) + list(codex_sessions(codex_root)), key=lambda s: s["start"])
    for s in ss:
        cwd = s["cwd"]
        if not s["turns"] or "private" in cwd or cwd.startswith(("/tmp", "/private/tmp")) or "/.apg" in cwd:
            continue
        # a resumed or forked session copies the earlier conversation into a new log: count each turn once
        h, s["new"] = hashlib.sha1(), 0
        for i, t in enumerate(s["turns"]):
            h.update(t.encode() + b"\0")
            if h.hexdigest() in seen:
                s["new"] = i + 1
            seen.add(h.hexdigest())
        for k, f in (("corrections", corrections), ("clarifications", clarifications), ("repeats", repeats)):
            s[k] = [i for i in f(s["turns"]) if i >= s["new"]]
        s["followups"] = max(len(s["turns"]) - max(s["new"], 1), 0)
        s["project"] = os.path.basename(cwd.rstrip("/")) or "~"
        out.append(s)
    return out


def cut(t, n=140):
    t = re.sub(r"\s+", " ", t)
    t = re.sub(r"[A-Za-z0-9_\-]{32,}", "<long>", t)  # never echo anything shaped like a key or token
    t = re.sub(r"\b(code|token|key|secret|state|password|sig|auth)=[^&\s]+", r"\1=<hidden>", t, flags=re.I)
    return t[:n] + ("..." if len(t) > n else "")


KINDS = ("corrections", "clarifications", "repeats")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--claude", default=os.path.expanduser("~/.claude/projects"))
    ap.add_argument("--codex", default=os.path.expanduser("~/.codex/sessions"))
    ap.add_argument("--samples", type=int, default=0, help="print N matched turns (cut to 140 chars) per kind")
    ap.add_argument("--kind", choices=KINDS, help="only this kind of samples")
    ap.add_argument("--json", action="store_true", help="per-session counts, no message text")
    a = ap.parse_args()
    ss = scan(a.claude, a.codex)
    if a.json:
        print(json.dumps([{k: s[k] for k in ("agent", "project", "start", "file", "followups", "interrupts")}
                          | {k: len(s[k]) for k in KINDS} for s in ss], indent=1))
        return
    pct = lambda n, d: f"{n:4} ({n / max(d, 1):4.0%})"  # noqa: E731
    print(f"{'':8}{'follow-ups':>11}{'corrections':>14}{'clarifications':>15}{'repeats':>13}{'interrupts':>12}")
    for who in ("claude", "codex", None):
        g = [s for s in ss if who in (None, s["agent"])]
        f = sum(s["followups"] for s in g)
        print(f"{who or 'all':8}{f:11}" + "".join(f"{pct(sum(len(s[k]) for s in g), f):>14}" for k in KINDS)
              + f"{sum(s['interrupts'] for s in g):12}")
    print("\nby project (share of follow-ups):")
    for p in sorted({s["project"] for s in ss}, key=lambda p: -sum(x["followups"] for x in ss if x["project"] == p))[:12]:
        g = [s for s in ss if s["project"] == p]
        f = sum(s["followups"] for s in g)
        print(f"  {p:24}{f:6}" + "".join(f"{pct(sum(len(s[k]) for s in g), f):>14}" for k in KINDS))
    for k in ([a.kind] if a.kind else KINDS) if a.samples else ():
        pool = [(s, i) for s in ss for i in s[k]]
        print(f"\n{k}:")
        for s, i in random.Random(0).sample(pool, min(a.samples, len(pool))):
            print(f"- [{s['agent']}/{s['project']}] {cut(s['turns'][i])}")


if __name__ == "__main__":
    main()
