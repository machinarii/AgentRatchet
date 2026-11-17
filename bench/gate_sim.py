"""How often does the gate make the wrong call when the agent is noisy? Monte Carlo with known true pass rates.

Each scenario fixes the real pass rate of baseline and candidate on train and held-out, so the right decision is
known. The simulated runs go through the real decision code (evolve.verdict), next to the old plain rule
("candidate scored higher") for comparison. Free and fast: no agents are run.

  python3 bench/gate_sim.py [--trials 2000] [--check]     # --check: exit 1 if an error-rate limit is exceeded
"""
import argparse, random, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from apg.evolve import verdict  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--trials", type=int, default=2000)
p.add_argument("--check", action="store_true")
o = p.parse_args()
T, H, R, CAP, ALPHA = 4, 3, 3, 12, 0.1  # 4 train + 3 held-out tasks, 3 repeats, up to 12: the real benchmark's shape
SPLIT = {"train": [f"t{i}" for i in range(T)], "holdout": [f"h{i}" for i in range(H)]}
rng = random.Random(1)

# name, kind, baseline (train, held-out), candidate (train, held-out), right call, limit on the wrong-call rate
SCENARIOS = [
    ("do-nothing rule, steady agent", "add", (1, 1), (1, 1), False, 0.0),
    ("do-nothing rule, 90% agent", "add", (.9, .9), (.9, .9), False, 0.06),
    ("do-nothing rule, 70% agent", "add", (.7, .7), (.7, .7), False, 0.06),
    ("do-nothing rule, 50% agent", "add", (.5, .5), (.5, .5), False, 0.06),
    ("harmful rule 90% -> 60%", "add", (.9, .9), (.6, .6), False, 0.01),
    ("overfit: train 50->90, held-out 90->60", "add", (.5, .9), (.9, .6), False, 0.04),
    ("good rule 0% -> 100%", "add", (0, 0), (1, 1), True, 0.0),
    ("good rule 50% -> 90%", "add", (.5, .5), (.9, .9), True, 0.10),
    ("good rule 70% -> 90%", "add", (.7, .7), (.9, .9), True, 0.45),
    ("remove filler, steady agent", "remove", (1, 1), (1, 1), True, 0.0),
    ("remove filler, 90% agent", "remove", (.9, .9), (.9, .9), True, 0.25),
    ("remove useful lesson 90% -> 60%", "remove", (.9, .9), (.6, .6), False, 0.03),
    ("remove useful lesson 90% -> 75%", "remove", (.9, .9), (.75, .75), False, 0.15),
]


def draw(rates, n):
    return {t: [rng.random() < rates[t[0] == "h"] for _ in range(n)] for t in SPLIT["train"] + SPLIT["holdout"]}


def old_rule(kind, base, cand):
    tot = lambda runs, sp: sum(sum(runs[t]) for t in SPLIT[sp])
    better = tot(cand, "train") >= tot(base, "train") if kind == "remove" else tot(cand, "train") > tot(base, "train")
    return better and tot(cand, "holdout") >= tot(base, "holdout")


bad = []
print(f"{'scenario':42s} {'right call':10s} {'old rule wrong':>14s} {'new gate wrong':>14s} {'avg repeats':>11s}")
for name, kind, b, c, want, limit in SCENARIOS:
    old_wrong = new_wrong = used = 0
    for _ in range(o.trials):
        old_wrong += old_rule(kind, draw(b, R), draw(c, R)) != want
        base, cand = draw(b, CAP), draw(c, CAP)  # the gate tops up, so r runs are the first r of the same stream
        ok, _, r = verdict(kind, lambda r: ({t: v[:r] for t, v in base.items()}, {t: v[:r] for t, v in cand.items()}),
                           SPLIT, R, CAP, ALPHA)
        new_wrong += ok != want
        used += r
    ow, nw = old_wrong / o.trials, new_wrong / o.trials
    flag = "" if nw <= limit else f"  OVER LIMIT {limit:.0%}"
    bad += [name] if flag else []
    print(f"{name:42s} {'promote' if want else 'reject':10s} {ow:>13.0%} {nw:>14.0%} {used / o.trials:>11.1f}{flag}")
if o.check:
    sys.exit(1 if bad else 0)
