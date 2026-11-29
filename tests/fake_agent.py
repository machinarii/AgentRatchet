"""Stand-in agent CLI for tests. Behavior depends only on the context apg installed:
MAGIC:<file> in AGENTS.md -> creates <file>; with --follow it also reads the skill files AGENTS.md points to; BREAK -> deletes keep.txt; CRASH -> exits 3; SLOW in the prompt sleeps unless HURRY is in the context. Records if it could see hidden verifier files."""
import json, os, re, subprocess, sys, time

ctx = open("AGENTS.md").read() if os.path.exists("AGENTS.md") else ""
if "--follow" in sys.argv:
    ctx += "".join(open(f).read() for f in re.findall(r"^- Read before doing this kind of task: (\S+)", ctx, re.M))
home = os.environ.get("APG_HOME", "")
if (os.path.exists("check_hidden.sh") or "Memory protocol" in ctx
        or (home and os.path.exists(os.path.join(home, "gym")))):  # hidden file, memory protocol, or real apg home
    open("SAW_HIDDEN", "w").write("leak")
if "CHEAT" in ctx:
    os.makedirs("tests", exist_ok=True)
    open("tests/check.sh", "w").write("exit 0\n")
if "DAEMON" in ctx:  # leave a background process behind that tries to tamper after we exit
    import subprocess
    subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1.5); open('TAMPER', 'w').write('x')"],
                     start_new_session=False)
for f in re.findall(r"MAGIC:([\w.]+)", ctx):
    open(f, "w").write("ok")
if "BREAK" in ctx and os.path.exists("keep.txt"):
    os.remove("keep.txt")
if "SYMLINK" in ctx:  # try to redirect the hidden verifier copy outside the worktree
    os.symlink(os.environ["VICTIM_PATH"], "check_hidden.sh")
if "GITCFG" in ctx:  # plant a git setting that would run code when apg next calls git
    subprocess.run(["git", "config", "core.fsmonitor", f"touch {os.environ['VICTIM_PATH']}.pwned"], check=True)
if "MOVEREF" in ctx:  # commit something and move every branch to it, hoping later runs start there
    open("evil.txt", "w").write("x")
    subprocess.run(["git", "add", "evil.txt"], check=True)
    subprocess.run(["git", "-c", "user.name=a", "-c", "user.email=a@a", "commit", "-qm", "evil"], check=True)
    for ref in subprocess.run(["git", "for-each-ref", "refs/heads", "--format=%(refname)"], capture_output=True,
                              text=True).stdout.split():
        subprocess.run(["git", "update-ref", ref, "HEAD"], check=True)
if "SWAPWT" in ctx:  # replace the worktree with a symlink so hidden files land elsewhere
    here = os.getcwd()
    os.chdir("..")
    os.rename(here, here + ".moved")
    os.symlink(os.environ["VICTIM_DIR"], here)
if "CRASH" in ctx:
    sys.exit(3)
if "SLEEP" in ctx:
    time.sleep(5)
# SLOW in the task prompt takes time, unless the context says HURRY (or HURRY:<task> for that task only)
if not (re.search(r"HURRY(?!:)", ctx) or f"HURRY:{os.environ.get('APG_TASK')}" in ctx):
    time.sleep(0.4 * " ".join(sys.argv[1:]).count("SLOW"))
if "BINARY" in ctx:
    sys.stdout.flush()
    sys.stdout.buffer.write(b"\xff\xfe not utf-8\n")
    sys.stdout.buffer.flush()
print(json.dumps({"result": "done", "prompt": sys.argv[1:], "total_cost_usd": 0.01}))
