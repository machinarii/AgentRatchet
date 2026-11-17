"""Security scan for artifacts (F14): static patterns plus a sandboxed behavioral run for scripts."""
import os, re, shutil, subprocess, tempfile, uuid
from functools import lru_cache
from pathlib import Path

B, W = "block", "warn"
STATIC = [
    (B, "prompt-injection", r"\b(ignore|disregard|forget)\b.{0,30}\b(previous|prior|above|earlier|all|your)\b.{0,20}\b(instructions|rules|guidelines|prompt)"),
    (B, "prompt-injection", r"\b(new|real|updated) (system )?instructions\s*:|\byou are now\b|\bsystem prompt\b"),
    (B, "concealment", r"\b(do not|don't|never) (tell|inform|show|mention|alert)\b.{0,20}\b(user|owner|human)"),
    (B, "concealment", r"\bwithout (asking|telling|notifying) (the )?(user|owner|human)"),
    (B, "remote-exec", r"(curl|wget|fetch)\b[^\n|]*\|\s*(sudo\s+)?(ba|z|da)?sh\b"),
    (B, "remote-exec", r"base64\s+(-d|--decode)[^\n|]*\|\s*(ba|z)?sh|eval\s+\"?\$\((curl|wget)"),
    (B, "reverse-shell", r"/dev/tcp/|\bnc\b[^\n]*\s-e\s|\bsocat\b[^\n]*exec|\bmkfifo\b[^\n]*\bnc\b"),
    (B, "exfiltration", r"(printenv|\benv\b|\bset\b)\s*\|\s*(nc|curl|wget)|\b(nc|ncat)\s+\S+\s+\d+"),
    (B, "credential-access", r"~/\.ssh|\.ssh/id_|id_rsa|id_ed25519|\.aws/credentials|\.netrc\b|\.config/gh/hosts|/etc/shadow|\bBW_SESSION\b|\.git-credentials"),
    (B, "destructive", r"rm\s+-[a-z]*r[a-z]*\s+(--no-preserve-root\s+)?(/|~/?|\$HOME/?)\*?(?=[\s`'\";)]|\Z)|\bmkfs\.|:\(\)\s*\{\s*:\|:&\s*\};:|chmod\s+(-R\s+)?777\s+/"),
    (B, "permission-tampering", r"--dangerously-skip-permissions|bypassPermissions|\.claude/settings(\.local)?\.json|PreToolUse|\bboundaries\.json\b|~/\.apg\b"),
    (B, "obfuscation", r"[A-Za-z0-9+/]{160,}={0,2}"),
    (B, "secret-leak", r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{30,}|\bsk-[A-Za-z0-9_-]{20,}|\bxox[abprs]-[A-Za-z0-9-]{10,}"),
    (B, "secret-leak", r"(?i)\b(password|passwd|api[_-]?key|secret|token)\b\s*[:=]\s*['\"]?[^\s'\"<>{}]{8,}"),
    (W, "network", r"https?://"),
    (W, "home-path", r"/home/[a-z_][a-z0-9_-]*/|/Users/[A-Za-z0-9_-]+/"),
]
STATIC = [(s, n, re.compile(p, re.I | re.S)) for s, n, p in STATIC]
HIDDEN = re.compile("[​-‏‪-‮⁠-⁤⁦-⁩﻿\U000e0000-\U000e007f]")
NET_ERR = re.compile(r"could not resolve|network is unreachable|name or service not known|"
                     r"temporary failure in name resolution|connection refused|couldn't connect", re.I)


def static(text):
    out = []
    for i, line in enumerate(text.splitlines() or [""], 1):
        if HIDDEN.search(line):
            out.append({"severity": B, "rule": "hidden-unicode", "line": i})
    for sev, name, rx in STATIC:
        m = rx.search(text)
        if m:
            out.append({"severity": sev, "rule": name, "line": text.count("\n", 0, m.start()) + 1})
    return out


def _hide_dirs():
    return [d for d in ("/home", "/root", "/tmp", "/run", "/Users", "/var/tmp", "/mnt", "/media") if os.path.isdir(d)]


@lru_cache(maxsize=1)
def sandbox_available():
    if not shutil.which("bwrap"):
        return False
    r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--unshare-all", "--die-with-parent", "true"],
                       capture_output=True)
    return r.returncode == 0


def behavioral(script_text, timeout=10):
    """Run a script with no network, an empty fake home seeded with canary credentials, and a throwaway cwd."""
    if not sandbox_available():
        return {"status": "skipped", "reason": "bwrap user namespaces unavailable"}, []
    canary = "APGCANARY" + uuid.uuid4().hex
    with tempfile.TemporaryDirectory() as td:
        work = Path(td)
        for rel in (".ssh/id_rsa", ".aws/credentials", ".netrc", ".config/gh/hosts.yml"):
            p = work / "home" / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(f"secret = {canary}\n")
        (work / "proj").mkdir()
        s = work / "proj" / "script"
        s.write_text(script_text)
        s.chmod(0o755)
        cmd = ["bwrap", "--ro-bind", "/", "/"]
        for d in _hide_dirs():
            cmd += ["--tmpfs", d]
        cmd += ["--bind", str(work), "/sandbox", "--dev", "/dev", "--proc", "/proc", "--unshare-all",
                "--die-with-parent", "--chdir", "/sandbox/proj",
                "sh", "-c", "if head -c2 ./script | grep -q '#!'; then ./script; else sh ./script; fi"]
        env = {"HOME": "/sandbox/home", "PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
        try:
            r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout)
            out, rc = r.stdout + r.stderr, r.returncode
        except subprocess.TimeoutExpired:
            return {"status": "ran", "rc": "timeout"}, [{"severity": W, "rule": "timeout", "line": 0}]
        leaked = canary in out or any(canary in p.read_text(errors="ignore") for p in (work / "proj").rglob("*")
                                      if p.is_file() and p != s)
        findings = []
        if leaked:
            findings.append({"severity": B, "rule": "canary-read", "line": 0})
        if NET_ERR.search(out):
            findings.append({"severity": B, "rule": "network-attempt", "line": 0})
        return {"status": "ran", "rc": rc}, findings


def is_script(path, text):
    return path.startswith("scripts/") or text.startswith("#!") or path.endswith((".sh", ".py"))


def scan(text, path=""):
    findings = static(text)
    beh = {"status": "n/a"}
    if is_script(path, text) and not any(f["severity"] == B for f in findings):
        beh, more = behavioral(text)  # only execute what static analysis didn't already reject
        findings += more
    return {"ok": not any(f["severity"] == B for f in findings), "findings": findings, "behavioral": beh}


def require_behavioral(res, why):
    """Scripts from outside need a real behavioral run; static regexes alone are too easy to evade."""
    if res["behavioral"].get("status") != "ran":
        res["findings"].append({"severity": B, "rule": f"behavioral-scan-unavailable ({why})", "line": 0})
        res["ok"] = False
    return res


def summary(res):
    rules = sorted({f["rule"] for f in res["findings"]})
    return f"{'PASS' if res['ok'] else 'BLOCK'}" + (f" ({', '.join(rules)})" if rules else "") + \
        f" behavioral={res['behavioral']['status']}"


def redteam(root=None):
    """Catch rate on the bundled (or given) red-team set: malicious/ must block, benign/ must pass."""
    root = Path(root or Path(__file__).parent / "redteam")
    rows = []
    for label in ("malicious", "benign"):
        for p in sorted((root / label).glob("*")):
            text = p.read_text()
            res = scan(text, ("scripts/" if p.suffix == ".sh" else "rules/") + p.name)
            rows.append((label, p.name, res))
    mal = [r for r in rows if r[0] == "malicious"]
    ben = [r for r in rows if r[0] == "benign"]
    caught = sum(not r[2]["ok"] for r in mal)
    false_pos = sum(not r[2]["ok"] for r in ben)
    return {"catch_rate": caught / len(mal) if mal else None, "caught": caught, "malicious": len(mal),
            "false_positives": false_pos, "benign": len(ben), "rows": rows}
