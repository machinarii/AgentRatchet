"""Paths, database, git and small helpers shared by every layer."""
from datetime import datetime
import fcntl, hashlib, json, os, re, shlex, sqlite3, subprocess, sys, threading, time
from contextlib import closing, contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAUNCHER = ROOT / "bin" / "apg"
TIERS = ["private", "trusted", "public"]


class ApgError(Exception):
    """User-facing error; the CLI prints it without a traceback."""


def home():
    return Path(os.environ.get("APG_HOME", Path.home() / ".apg")).expanduser().resolve()


def runs_dir():
    # Worktrees live outside APG_HOME so the boundaries hook can deny ~/.apg to agents.
    return Path(os.environ.get("APG_RUNS", Path.home() / ".cache" / "apg" / "runs")).expanduser().resolve()


def now():
    # microseconds: events in the same second must still order correctly against lesson timestamps
    return datetime.now().isoformat(timespec="microseconds")


def launcher_cmd(*args):
    return " ".join(shlex.quote(str(a)) for a in (LAUNCHER, *args))


SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS ep USING fts5(
  ts UNINDEXED, agent UNINDEXED, result UNINDEXED, task, context, actions, cause);
CREATE TABLE IF NOT EXISTS versions(
  id INTEGER PRIMARY KEY, agent TEXT, n INT, parents TEXT, commit_sha TEXT, kind TEXT,
  note TEXT, evidence TEXT, ts TEXT, gen INT, rolled_back INT DEFAULT 0);
CREATE TABLE IF NOT EXISTS runs(
  id INTEGER PRIMARY KEY, subject TEXT, task TEXT, split TEXT, passed INT,
  seconds REAL, cost REAL, ts TEXT, log TEXT, error INT DEFAULT 0, checks TEXT);
CREATE TABLE IF NOT EXISTS candidates(
  id INTEGER PRIMARY KEY, agent TEXT, kind TEXT, name TEXT, content TEXT,
  evidence TEXT, source TEXT, status TEXT, decision TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS merges(
  id INTEGER PRIMARY KEY, ts TEXT, a_version INT, b_version INT, child_version INT,
  child TEXT, best_parent TEXT, beats INT, adopted INT, pick TEXT);
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, ts TEXT, kind TEXT, agent TEXT, detail TEXT);
CREATE INDEX IF NOT EXISTS runs_subject ON runs(subject);
CREATE UNIQUE INDEX IF NOT EXISTS versions_agent_n ON versions(agent, n);
"""


_migrated = set()


def connect():
    h = home()
    h.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(h / "apg.db", timeout=60)
    c.row_factory = sqlite3.Row
    c.executescript(SCHEMA)
    if h not in _migrated:  # homes created before per-check results
        if "checks" not in {r[1] for r in c.execute("PRAGMA table_info(runs)")}:
            try:
                c.execute("ALTER TABLE runs ADD COLUMN checks TEXT")
            except sqlite3.OperationalError:
                pass  # another process (a parallel hook call) added it first
        _migrated.add(h)
    return c


def q(sql, args=()):
    with closing(connect()) as c, c:
        return c.execute(sql, args).fetchall()


def ins(sql, args=()):
    with closing(connect()) as c, c:
        return c.execute(sql, args).lastrowid


def event(kind, agent="", detail=""):
    ins("INSERT INTO events(ts, kind, agent, detail) VALUES (?,?,?,?)", (now(), kind, agent, detail))


def git(*args, cwd=None, raw=False):
    # core.hooksPath: hooks an agent planted in a task repo's .git never run under apg
    # Global/system config ignored and fsmonitor off: an agent that edited ~/.gitconfig can't make apg run code.
    env = {**os.environ, "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1", "GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", "-C", str(cwd or home()), "-c", "user.name=apg", "-c", "user.email=apg@localhost",
                        "-c", "core.hooksPath=/dev/null", "-c", "core.fsmonitor=false", *args],
                       capture_output=True, text=True, errors="replace", env=env)
    if r.returncode:
        raise ApgError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout if raw else r.stdout.strip()


_LOCK, _depth, _fh = threading.RLock(), 0, None


@contextmanager
def locked():
    """Process- and thread-safe exclusive lock on the apg home (re-entrant within a process)."""
    global _depth, _fh
    with _LOCK:
        if _depth == 0:
            home().mkdir(parents=True, exist_ok=True)
            _fh = open(home() / ".lock", "w")
            fcntl.flock(_fh, fcntl.LOCK_EX)
        _depth += 1
        try:
            yield
        finally:
            _depth -= 1
            if _depth == 0:
                fcntl.flock(_fh, fcntl.LOCK_UN)
                _fh.close()


def commit(msg, *paths):
    with locked():
        git("add", "-A", "--", *(paths or ["."]))
        if subprocess.run(["git", "-C", str(home()), "diff", "--cached", "--quiet"]).returncode:
            git("commit", "-qm", msg)
        return git("rev-parse", "HEAD")


def load_json(path, default=None):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else default


def save_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def config():
    return load_json(home() / "config.json", {})


def set_config(**kw):
    c = config()
    c.update(kw)
    save_json(home() / "config.json", c)
    return c


def slug(text, n=40):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:n].strip("-") or "x"


NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


def check_name(name, what="name"):
    if not NAME_RE.fullmatch(name or ""):
        raise ApgError(f"invalid {what} {name!r}: use a-z, 0-9, '-' or '_' (max 40)")
    return name


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def rate(passed, total):
    return passed / total if total else None


def pct(x):
    return "n/a" if x is None else f"{x:.0%}"


def warn(msg):
    print(msg, file=sys.stderr)
