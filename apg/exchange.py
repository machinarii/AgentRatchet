"""Exchange (F14/F15): trust tiers, signed bundles with provenance, imports that land as gated candidates.

Signing uses `ssh-keygen -Y` (namespace apg-share). The trusted circle is an ssh allowed_signers file, so
scoped, expiring delegation is native: each entry is limited to the apg-share namespace and can carry valid-before."""
import json, re, subprocess, tempfile
from pathlib import Path
from . import agents as A, scan as S
from .core import ApgError, TIERS, commit, config, event, home, load_json, now, save_json, set_config, sha256
from .evolve import add_candidate

NS = "apg-share"
KEY_RE = re.compile(r"^(ssh-ed25519|ssh-rsa|ecdsa-sha2-nistp\d+|sk-ssh-ed25519@openssh\.com)\s+[A-Za-z0-9+/=]+")
PRINCIPAL_RE = re.compile(r"[A-Za-z0-9._@-]{1,64}")


def rank(t):
    return TIERS.index(t)


def set_tier(agent, path, tier):
    d = A.need(agent)
    if tier not in TIERS:
        raise ApgError(f"tier must be one of {TIERS}")
    if path not in A.artifacts(d):
        raise ApgError(f"{agent} has no artifact {path}")
    prov = A.provenance(d)
    prov.setdefault(path, {})["tier"] = tier
    save_json(d / "provenance.json", prov)
    commit(f"{agent}: {path} tier -> {tier}", f"agents/{agent}")


# ---- identity and trusted circle ----

def identity_init(name, key=None):
    if not PRINCIPAL_RE.fullmatch(name):
        raise ApgError("identity name: letters, digits, . _ @ - only")
    if key:
        kp = Path(key).expanduser()
        pub = kp if kp.suffix == ".pub" else Path(str(kp) + ".pub")
        if not pub.exists():
            raise ApgError(f"{pub} not found (pass a key with a .pub next to it, or a .pub whose key is in ssh-agent)")
    else:
        kp = home() / "identity" / "id_ed25519"
        if not kp.exists():
            kp.parent.mkdir(parents=True, exist_ok=True)
            kp.parent.chmod(0o700)
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", f"apg:{name}", "-f", str(kp)], check=True)
    set_config(identity={"name": name, "key": str(kp)})
    return pubkey()


def identity():
    i = config().get("identity")
    if not i:
        raise ApgError("no identity: apg identity init <name>")
    return i


def pubkey():
    k = Path(identity()["key"])
    pub = k if k.suffix == ".pub" else Path(str(k) + ".pub")
    return " ".join(pub.read_text().split()[:2])


def signers_file():
    return home() / "trust" / "allowed_signers"


def trust_list():
    out = []
    f = signers_file()
    for line in (f.read_text().splitlines() if f.exists() else []):
        if line.strip() and not line.startswith("#"):
            name, *rest = line.split()
            opts, key = ("", rest) if KEY_RE.match(" ".join(rest)) else (rest[0], rest[1:])
            exp = re.search(r'valid-before="(\d{8})"', opts)
            out.append({"name": name, "expires": exp.group(1) if exp else None, "key": " ".join(key)})
    return out


def trust_add(name, key, expires=None):
    if not PRINCIPAL_RE.fullmatch(name):
        raise ApgError("trust name: letters, digits, . _ @ - only")
    p = Path(key).expanduser()
    key = p.read_text() if p.exists() else key
    m = KEY_RE.match(key.strip())
    if not m:
        raise ApgError("not an ssh public key")
    key = " ".join(key.split()[:2])
    opts = f'namespaces="{NS}"'
    if expires:
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", expires):
            raise ApgError("--expires must be YYYY-MM-DD")
        opts += f',valid-before="{expires.replace("-", "")}"'
    entries = [e for e in trust_list() if e["name"] != name]
    lines = [f'{e["name"]} namespaces="{NS}"' + (f',valid-before="{e["expires"]}"' if e["expires"] else "") + f' {e["key"]}'
             for e in entries] + [f"{name} {opts} {key}"]
    signers_file().parent.mkdir(parents=True, exist_ok=True)
    signers_file().write_text("\n".join(lines) + "\n")
    commit(f"trust: add {name}", "trust")
    event("trust-add", "", f"{name} expires={expires}")


def trust_remove(name):
    entries = trust_list()
    if not any(e["name"] == name for e in entries):
        raise ApgError(f"{name} is not in the trusted circle")
    lines = [f'{e["name"]} namespaces="{NS}"' + (f',valid-before="{e["expires"]}"' if e["expires"] else "") + f' {e["key"]}'
             for e in entries if e["name"] != name]
    signers_file().write_text("\n".join(lines) + ("\n" if lines else ""))
    commit(f"trust: remove {name}", "trust")


# ---- signing ----

def canonical(bundle):
    return json.dumps(bundle, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()


def sign(data):
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "payload"
        f.write_bytes(data)
        r = subprocess.run(["ssh-keygen", "-q", "-Y", "sign", "-f", identity()["key"], "-n", NS, str(f)],
                           capture_output=True, text=True)
        if r.returncode:
            raise ApgError(f"signing failed: {r.stderr.strip()}")
        return (Path(td) / "payload.sig").read_text()


def verify(data, sig):
    """('trusted', principal) | ('valid-unknown', None) | ('invalid', None)."""
    with tempfile.TemporaryDirectory() as td:
        s = Path(td) / "sig"
        s.write_text(sig)
        f = signers_file()
        if f.exists() and f.read_text().strip():
            r = subprocess.run(["ssh-keygen", "-Y", "find-principals", "-s", str(s), "-f", str(f)],
                               capture_output=True, text=True)
            for principal in r.stdout.split():
                v = subprocess.run(["ssh-keygen", "-Y", "verify", "-f", str(f), "-I", principal, "-n", NS, "-s", str(s)],
                                   input=data, capture_output=True)
                if v.returncode == 0:
                    return "trusted", principal
        v = subprocess.run(["ssh-keygen", "-Y", "check-novalidate", "-n", NS, "-s", str(s)], input=data, capture_output=True)
        return ("valid-unknown", None) if v.returncode == 0 else ("invalid", None)


# ---- share / import ----

def share(agent, paths, tier, out, to=()):
    """Bundle promoted artifacts (never raw episodes) for a trusted circle or the public tier."""
    if tier not in ("trusted", "public"):
        raise ApgError("private artifacts never leave this machine; share with --tier trusted or public")
    d, v = A.need(agent), A.current(agent)
    circle = {e["name"] for e in trust_list()}
    if tier == "trusted":
        if not to:
            raise ApgError("trusted bundles need --to <name> (members of your trusted circle)")
        unknown = set(to) - circle
        if unknown:
            raise ApgError(f"not in your trusted circle: {sorted(unknown)}")
    prov = A.provenance(d)
    paths = list(paths) or [p for p in A.artifacts(d) if rank(prov.get(p, {}).get("tier", "private")) >= rank(tier)]
    if not paths:
        raise ApgError(f"no artifacts of {agent} are marked {tier} or wider (apg tier {agent} <path> {tier})")
    arts = []
    for p in paths:
        if p not in A.artifacts(d):
            raise ApgError(f"{agent} has no artifact {p}")
        t = prov.get(p, {}).get("tier", "private")
        if rank(t) < rank(tier):
            raise ApgError(f"{p} is {t}; run `apg tier {agent} {p} {tier}` first")
        text = (d / p).read_text()
        res = S.scan(text, p)
        leaks = [f["rule"] for f in res["findings"] if f["rule"] in ("home-path",)]
        if not res["ok"] or leaks:
            raise ApgError(f"refusing to share {p}: {S.summary(res)}")
        pp = prov.get(p, {})
        arts.append({"path": p, "content": text, "sha256": sha256(text), "scan": S.summary(res),
                     "provenance": {k: pp.get(k) for k in ("origin", "version", "parents", "merged_from") if pp.get(k)}})
    ev = json.loads(v["evidence"] or "{}")
    nums = {k: {m: ev[k].get(m) for m in ("train", "holdout")} for k in ("baseline", "candidate") if isinstance(ev.get(k), dict)}
    bundle = {"format": "apg-bundle/1", "tier": tier, "to": sorted(to), "from": identity()["name"], "pubkey": pubkey(),
              "agent": agent, "version": v["n"], "commit": v["commit_sha"], "created": now(), "artifacts": arts,
              "evidence": nums}
    save_json(out, {"bundle": bundle, "signature": sign(canonical(bundle))})
    event("share", agent, f"{tier} {len(arts)} artifacts to {', '.join(to) or 'public'}")
    return len(arts)


def import_bundle(path, agent, allow_public=False):
    """Verify, re-scan, and turn each artifact into a *candidate*; nothing is installed until it passes the gate."""
    A.need(agent)
    data = load_json(path)
    if not isinstance(data, dict) or "bundle" not in data or "signature" not in data:
        raise ApgError("not an apg bundle")
    b = data["bundle"]
    status, principal = verify(canonical(b), data["signature"])
    if status == "invalid":
        event("import-reject", agent, f"{path}: bad signature")
        raise ApgError("signature invalid or bundle modified")
    if b.get("format") != "apg-bundle/1" or b.get("tier") not in ("trusted", "public"):
        raise ApgError("unsupported bundle format or tier")
    if status != "trusted" and not (b["tier"] == "public" and allow_public):
        event("import-reject", agent, f"{path}: signer not trusted")
        raise ApgError("signer is not (or no longer) in your trusted circle"
                       + ("; public bundles need --allow-public" if b["tier"] == "public" else ""))
    made, blocked = [], []
    for art in b.get("artifacts", []):
        kind, name = A.parse_artifact_path(art.get("path", ""))
        content = art.get("content", "")
        if sha256(content) != art.get("sha256"):
            raise ApgError(f"hash mismatch for {art['path']}")
        res = S.scan(content, art["path"])  # never trust the sender's scan
        if kind == "script":
            S.require_behavioral(res, "script from another agent")
        chain = list((art.get("provenance") or {}).get("parents") or []) + [
            {"from": principal or "unknown", "agent": b.get("agent"), "version": b.get("version"), "commit": b.get("commit")}]
        ev = {"bundle": {"from": principal or f"unverified:{b.get('from')}", "tier": b["tier"], "agent": b.get("agent"),
                         "version": b.get("version"), "sender_evidence": b.get("evidence")}, "provenance": chain}
        src = f"bundle:{principal or 'unknown'}"
        if res["ok"]:
            made.append(add_candidate(agent, kind, name, content, ev, src))
        else:
            blocked.append((art["path"], S.summary(res)))
            add_candidate(agent, kind, name, content, {**ev, "scan": res}, src, status="blocked")
            event("scan-block", agent, f"import {art['path']}: {S.summary(res)}")
    event("import", agent, f"{len(made)} candidates from {principal or 'unknown'} ({b['tier']})")
    return made, blocked
