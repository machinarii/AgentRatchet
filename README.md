<p align="center"><img src="assets/banner.png" width="100%" alt="AgentRatchet: every gain, locked in. A thinker statue cut open into floors of workers passing gears up to a ratchet in its head."></p>

# AgentRatchet

Every gain, locked in. The command is still `apg`, and its home is `~/.apg`.

Agents improve on verified experience: failures become candidate rules, skills and check scripts; a candidate is
promoted only if it beats the current version on training tasks **without** regressing on a hidden held-out set.
Everything is a git commit with evidence, so every change can be traced and rolled back. Weights are never touched,
so it works with any model and any agent CLI (Claude Code, Codex, anything that takes a prompt).

Python 3 stdlib only (tested on 3.13). Needs `git`; `ssh-keygen` for sharing; `bwrap` (optional) for behavioral scans.

```sh
bin/apg init          # ~/.apg: intent.md, boundaries.json, agent "main"; prints wiring for Claude Code / Codex
```

## The loop

| Step | Command | PRD |
|---|---|---|
| Set goals, preferences | edit `~/.apg/intent.md` | F1 |
| Enforce limits (tools, paths, commands, spend) | edit `~/.apg/boundaries.json`; Claude Code `PreToolUse` hook `apg hook` | F2 |
| Log outcomes | MCP `remember` / `apg log --task .. --result fail --cause ..` | F3 |
| Recall | MCP `search` / `apg search <words>` | F4 |
| Find recurring failures | `apg distill` | F5 |
| Phase 0: add a reviewed rule directly | `apg accept --from 3,7 "rule"` | F5 |
| Measure the Phase 0 gate | `apg stats` (repeat-failure rate before/after the first lesson) | metric |
| Define tasks + verifiers | `apg gym add <id> --prompt .. --repo .. --verify "pytest -q" [--verify "ruff check ." ...] [--holdout --hidden check.sh --protect "tests/**"]` | F6 |
| Run an agent on all tasks, one worktree each | `apg gym run <agent> -j 4 [--repeats 3]` | F7 |
| Rotate the held-out set | `apg gym rotate [--if-older-than 14]` (cron it) | F8 |
| Draft candidates | `apg propose` (uses `config.json` `"proposer": ["claude","-p"]` if set, else a heuristic) | F9 |
| Retire a lesson | `apg candidate add --agent a --kind remove --name drop-x --content rules/x.md`, then `apg gate` | F9 |
| Branch from an old version | `apg agent new b --from a --version 3` | F12 |
| Gate and promote | `apg gate <candidate>` | F10 |
| Run the whole loop | `apg evolve [--agent a] --rounds 3 --repeats 3 -j 4` (score, propose, gate, repeat from each new version) | F9-F10 |
| Undo | `apg rollback <agent> [--to N]` | F11 |
| Lineage archive | `apg lineage [agent] [--version N]` | F12 |
| Merge two agents | `apg merge a b --into c [--pick rules/x.md]` | F13 |
| Scan artifacts | `apg scan <path>`, `apg redteam` | F14 |
| Trust tiers + signed exchange | `apg tier`, `apg identity init`, `apg trust add`, `apg share`, `apg import` | F15 |
| Dashboard | `apg dashboard` -> `~/.apg/dashboard.html` | F16 |
| Alerts | `apg alerts [--ack]` (exit 1 when any; cron it) | F17 |
| Phase gates | `apg phase` | roadmap |

## Design decisions

- **Agents** are folders under `~/.apg/agents/<name>/`: `rules/*.md`, `skills/<n>/SKILL.md`, `scripts/*`,
  `memory/*.md`, `agent.json` (the CLI command, with `{prompt}`), and `provenance.json`. `~/.apg/CONTEXT.md` is the
  rendered intent and active agent; import it from `CLAUDE.md` / `AGENTS.md`.
- **Hidden held-out set.** Held-out task prompts are never shown in listings or used for proposals. Verifier files
  passed with `--hidden` are copied into the worktree only after the agent exits, overwriting anything the agent
  made. Worktrees live outside `~/.apg` (`APG_RUNS`, default `~/.cache/apg/runs`), and the hook always denies the
  apg home, so a hooked agent can't read the gym.
- **Agent isolation in the gym.** With `bwrap` available, the agent's whole process tree runs with the apg home
  hidden (tmpfs) and its own PID namespace, so nothing it starts outlives it. Without `bwrap`, it still runs in its own
  process group that is killed afterwards. The agent never gets the real `APG_HOME`: an apg MCP server it starts
  writes to a throwaway store, and gym context omits the memory protocol, so held-out tasks never reach memory.
  `--protect tests/** conftest.py` resets those paths to the task commit before verify. Each task is pinned to the
  commit sha it was added at, so moving a branch changes nothing (ref changes still raise a `repo-tamper` alert).
  apg's git calls ignore global/system git config and run with hooks and fsmonitor off, and the task repo's
  `.git/config` and `info/attributes` are restored to their pre-run snapshot before apg touches git again (an edit
  marks the run as tampered). Under bwrap the repo's `.git` and your git config are also read-only to the agent, and
  verify runs with the apg home hidden. A worktree the agent replaced with a symlink is never verified.
- **Proposals** skip train tasks that always pass, and tasks with a single failed run among passes: a real agent
  fails about 1 run in 30 for no reason, and drafting lessons for such flukes cost three wasted rounds in a real run.
  A task that sometimes passes needs two failures, at least 1 run in 5. Tasks that pass only sometimes (seen with `--repeats`) go first, and the proposer gets a passing and a failing run log to compare (after DAPO's group filter and GRPO's within-group comparison).
  Train tasks that fail with the same verifier message (quoted text, numbers and paths ignored) get **one** candidate
  covering all of them, since each extra gate costs a full evaluation. The proposer is told the agent will see only
  the lesson, so it must name the concrete fix (file, command, format), never "read the instructions": in a real
  Codex run, meta-advice like that was all it wrote until the prompt forbade it, and the gate rejected every one.
  A rejected lesson is feedback: the next `apg propose` for those tasks shows the proposer what was tried and why
  the gate turned it down, up to `max_attempts` (config, default 3) per task and version (reflective retries, after
  GEPA). That feedback only says "no train gain" or "did not pass the gate": anything that would reveal a held-out
  result, directly or by elimination, is withheld so the hidden set does not leak into proposals. A draft identical to a rejected one is dropped. A drafted lesson never takes the name of an existing
  artifact or of a candidate still waiting (it would silently replace it); it gets `-2`, `-3`, ...
- **Trimming lessons.** A promoted lesson can carry dead weight: in a real run the proposer attached a wrong guess to
  a correct rule, and the gate promoted both because the correct half helped. When nothing is left to fix,
  `apg propose` splits one rule at a time into its instructions and drafts one candidate per part with that part
  left out. Each is gated like a removal (kept if the scores hold), and the first one kept supersedes its siblings.
  A part the gate found necessary is not tried again in a later wording, and a lesson trimmed down to one part
  that was never shown to be needed is offered for removal as a whole. Because a trim only has to hold the scores,
  a split must not change what a lesson says: each part has to be the lesson's own words in their original order
  (at most a shared opening plus one clause), no word may go missing, and "never"/"not"-type words must keep the
  word that followed them. A trim only applies to the exact wording it was cut from. `"trim": false` turns it off.
- **Only measured lessons are cut automatically.** Trimming and pruning act on lessons that went through the gate
  (they showed a gain, so "the scores hold without it" means something). Rules added by hand (`apg accept`,
  `apg promote --manual`) were never measured and are left alone unless `"cut_unmeasured": true`.
- **`apg evolve`** runs the loop: score the current version, propose from what fails, gate each waiting candidate,
  and start again from the new version after a promotion. It stops when nothing is left to gate. Later lessons build
  on earlier ones: a second failure cause only shows up once the first is fixed. A candidate that can never be applied (its lesson is gone or
  reworded, the same change was already rejected, or the agent crashes with it while it runs fine without it) is
  settled as rejected and the loop moves on. An error that is not about the candidate (the agent CLI logged out,
  the spend limit) ends the loop and leaves the candidates waiting.
- **Learning from successes too.** An episode logged as `pass` with a note on what worked (`--cause`) is clustered
  like failures, and `apg propose` turns recurring successes into "repeat this" candidates (after ReasoningBank and
  Training-Free GRPO). Passes without a note are ignored.
- **Removing lessons.** Contexts that only grow get worse (ACE's playbook bloat). A `remove` candidate deletes one
  artifact and passes the gate if `train >= baseline` and `held-out >= baseline`: the same scores with less context
  win.
- **A size budget, and the weakest lesson goes first.** The limit is on what every session loads, not on a count:
  the lessons part of the context (rules in full, everything else as a one-line pointer) may take up to
  `max_context_chars` characters (config, default 4000). Over it, `apg propose` offers to drop the measured lesson
  that showed the smallest train gain when it was promoted (the oldest among equals), skipping any already tried on
  the current held-out set. The gain is stored with the lesson; the gate still decides whether it can go.
- **Demoting a rule to a pointer.** A rule the gate would not let go is needed, but its full text need not be in
  every session. Still over the budget, `apg propose` offers to move such a rule's text, unchanged, into a skill
  file, so only a one-line pointer stays loaded. It is judged like a removal (the scores must hold), which here
  means: does the agent really open the file? If not, the demotion is rejected and the rule stays loaded in full.
  It is offered only after the rule's removal was rejected, only when the rule is longer than its pointer, and
  once per held-out set; the lesson keeps its provenance and measured gain. A demoted lesson is no longer shown
  to the proposer for revising, and nothing promotes it back to a rule by itself.
- **Speed lessons, once nothing fails.** Taken from self-rewriting ([arXiv 2611.21885](https://arxiv.org/abs/2611.21885)),
  where a 27B model's biggest gain on its own weights came from answers that were right but did not stop, not from
  wrong ones. Here the equivalent is a task every run passes, slowly. When no train task fails, `apg propose` drafts
  one lesson from the slowest such task's passing log ("same result in fewer steps; never skip a check the work
  needs"). The gate judges it like a removal (the scores must hold), then on run time: the train tasks other than
  the one it was drafted from must run at least 10% faster beyond noise (a paired permutation test on log seconds,
  within each task), and held-out runs must not get slower beyond noise. The drafted task is left out because a
  lesson written from its log could just hand it the answer. Both sides are timed in the same gate (a fresh
  baseline, never cached runs), since run times drift with the provider's load. A rejected draft is fed back as
  "not 10% faster beyond noise on train" (it says nothing about held-out). `"speed": false` in config.json turns it off.
- **Revising instead of appending.** The proposer is shown the rules the agent already has. A draft that repeats,
  corrects or extends one of them names it in `"replaces"`, and the candidate then swaps the old lesson out: one
  lesson in, one or more out, judged by the normal gate (train gain beyond noise, held-out not worse). Without this
  a stale lesson stays next to its correction and the agent holds two rules that contradict; in the benchmark the
  appended fix was not even promoted, because the agent kept following the stale rule. A revision is pinned to the
  wording it was drafted against, inherits the measured gain of what it replaced, and is offered only for rules
  the gym measured. When the budget is full the proposer is told so, but a new cause may still be added: the
  budget is then restored by dropping the weakest lesson, each step gated on its own. Lessons are never merged or
  reworded without new evidence: memory tools that do report that LLM rewrites drift, and nothing here could
  measure the loss. (Ideas from Hindsight, cognee, memU and Letta, which revise in place but do not test the result.)
- **Branching from the archive.** `apg agent new b --from a --version N` starts a new line from any archived version,
  not only the current one: in the Darwin Gödel Machine, keeping and branching from older variants was worth more
  than any single improvement. Gate the branch on its own, then `apg merge` the winner back.
- **Test tampering is detected, not just undone.** When `--protect` has to reset files the agent changed, apg raises a
  `test-tamper` alert. It is never fed into the score: research on RL monitors found that penalizing a detector
  teaches agents to hide the behaviour.
- **A drafted lesson must transfer.** `apg propose` writes a lesson from one task's run log. If the only gain is on
  that task, the "lesson" may be nothing more than its answer: in a real run on apg's own past bugs, the one thing
  learned was the exact fix for one gym task. So a drafted lesson is promoted only if something it was not written
  from improves beyond noise as well (another train task, or held-out). A gym where every failing task has its own
  cause cannot vouch for such a lesson; promote it by hand, or set `"require_transfer": false`. Candidates you add
  yourself are not held to this, because nothing is known about where they came from.
- **Partial credit.** A task can have several checks: repeat `--verify` on `apg gym add` (build, tests, lint, ...).
  Every check runs and counts on its own, and scores are the share of checks passed. Without this a lesson that
  is needed but not enough (the task still fails for a second reason) shows no gain and can never be promoted, so the
  loop gets stuck on the first cause; `bench/real_e2e.py --pass-fail` shows exactly that. The gate's test simply
  treats each check as its own stratum, so it stays exact.
- **Gate rule:** promote only if train beats baseline **by more than chance explains** and held-out does not drop.
  Pass rates from a few runs are noisy: a plain "candidate scored higher" rule promotes a do-nothing lesson about
  1 time in 4 when the agent passes 50-90% of the time (`bench/gate_sim.py`). So the gate runs an exact test
  (per-task hypergeometric, convolved; no approximation, stdlib only) and treats a gain as real only below
  `gate_alpha` (config, default 0.1). Clear cases decide at `--repeats N` runs per task. Close calls double the runs,
  up to `gate_max_repeats` (default 4x), and are rejected if still unclear. A promotion while held-out results are
  mixed (the same task both passes and fails) gets one more look at double the runs first: a few runs can hide a
  real held-out drop (in simulation this cuts promoted overfit rules from 9% to 1%). No train gain, or held-out clearly worse,
  rejects at once. The candidate runs train first, and held-out only if train improved: most proposals end there, so
  this saves their held-out share of the cost and looks at the held-out set less often. A removal (and a merge) only has to hold the line: it fails when all tasks together are worse
  beyond noise. Agent crashes get one retry and then count as failures, timeouts are failures, and an evaluation
  where most runs errored aborts. Baseline results for a version are cached (use `--fresh` to re-run). The same change
  (or the same merge) can be re-gated only after the held-out set rotates, whatever its candidate id.
- **Rollback** restores the agent folder from the target version's commit and records a new `rollback` version, so
  history is never rewritten. The rollback rate counts gated promotions that were later rolled back.
- **Merge** = A plus selected artifacts of B, every one re-scanned. The child is evaluated against both parents and
  adopted only if it is not worse than the best parent beyond noise (same test and extra runs as the gate); win/loss
  is logged for the merge metric.
- **Exchange.** Artifacts start `private` and never leave until you set a tier. Bundles hold promoted artifacts only
  (never episodes), with provenance chains, and are signed with `ssh-keygen -Y` (namespace `apg-share`). Your trusted
  circle is an ssh `allowed_signers` file, so expiring delegation is native (`apg trust add bob key.pub --expires
  2027-01-01`). Imports are re-scanned locally and land as **candidates**; they can't be promoted manually, only
  through the gate. Scripts from other agents are blocked unless the behavioral scan actually ran.
- **Identity key.** `apg identity init <name>` creates `~/.apg/identity/id_ed25519`. If your policy keeps private
  keys off disk, use `apg identity init <name> --key ~/.ssh/some_key.pub` with the key loaded in `ssh-agent`.

## Known limits

- The gate's error rates under noise are measured, not zero: see `bench/gate_sim.py` (about 3% for promoting a
  do-nothing rule, 1% for an overfit one, 10-16% wrong calls on removals when the agent passes 90% of the time and about 30% when it passes only 75%
  (a wrongly kept lesson just stays until the next rotation); a real
  but small gain such as 70% -> 90% is missed about 1 time in 4 at 3 repeats, so use more repeats for small effects).
- The hook fails closed (any error, even a missing launcher, blocks the call). In gym runs it reads a per-run copy
  of `boundaries.json` and its events are merged into the main log afterwards. Boundaries are enforced only where a hook runs (Claude Code). Codex and others rely on their own sandbox flags.
  The command check is pattern-based; pair it with OS sandboxing for hostile agents.
- Spend is enforced per gate/merge from the cost the agent CLI reports (`total_cost_usd` in Claude's JSON output);
  CLIs that don't report cost aren't capped.
- Speed is wall time (setup, agent and checks together), the one measure every agent CLI gives. A speed lesson
  is checked only on the gym's tasks: one that makes the agent hurry could cost care on work the gym does not cover.
  The proposer sees only the tail of a run's log, so it can't see every step the agent spent time on.
- Failure clustering is word-overlap (Jaccard), O(n^2). Swap in embeddings or LightRAG when the log outgrows it.
- Static scanning is regex-based and evadable; that's why outside scripts also need the behavioral run, and why every
  outside artifact must pass the gym gate. Without `bwrap`, a hostile agent under test is contained only by the hook
  and process-group kill, not by the OS: a `setsid` child can escape the kill, and a global `@~/.apg/CONTEXT.md`
  import in your own `~/.claude/CLAUDE.md` still loads the live agent into gym runs (under bwrap it is hidden).
  For hostile or high-stakes evaluation, run where unprivileged user namespaces are available.
- Behavioral scans need unprivileged user namespaces for `bwrap`; without them only the static scan runs (reported
  as `behavioral=skipped`).
- The multi-agent cooperation-drift experiment from the evaluation plan is not built; it only matters before a
  shared tier between autonomous agents exists.

## Tests

```sh
python3 -m unittest discover -s tests -v
```

Unit tests pass both with and without `bwrap`. With it, some attacks (git config, moving refs) are blocked outright
instead of detected and undone; the tests accept either.

### Real-agent benchmark

`bench/real_e2e.py` checks apg's decisions against a ground truth, with a real agent. Its gym repo has two hidden
house rules that no task prompt mentions (A: each new function needs a `- added <name>` line in `CHANGELOG.md`;
B: it must also be in its module's `__all__`), enforced as three separate checks per task. Every task needs both
rules, and the check for B says nothing useful until A passes, so the right call is known in advance: reject vague
meta-advice; `apg evolve` learns A (checks passed 0.33 -> 0.67), then B on top of it (0.67 -> 1.00), then stops by
itself; reject a harmful rule and a neutral one; promote removing filler; reject removing a learned rule; and raise
`test-tamper` exactly when the agent edits a protected test (the truth is recorded independently, before apg
resets the files); after a learned lesson is padded with a useless sentence, trimming cuts the padding while the
scores hold; and for a second agent whose changelog lesson is stale (it names a format the check rejects), the fix
takes the stale lesson's place instead of being added next to it (`--only-revise` runs this arm alone); and for a
third agent that is over its lesson budget with a long rule it needs, dropping the rule is rejected and it is
demoted to a skill file behind a one-line pointer while the scores hold (`--only-demote`). `--pass-fail` is the control: with one all-or-nothing verifier the loop must get stuck.

```sh
python3 bench/real_e2e.py --oracle                  # scripted agent: checks the harness, free
python3 bench/real_e2e.py --oracle --noise 0.25     # same, with 1 run in 4 failing at random
python3 bench/real_e2e.py --oracle --pass-fail      # control: all-or-nothing verifier, the loop gets stuck
python3 bench/real_e2e.py --agent codex -r 3 -j 4   # real sessions, ~30 min
python3 bench/real_e2e.py --agent claude --model haiku -r 3 -j 4 --max-usd 15
python3 bench/gate_sim.py                           # the gate's wrong-call rates under noise, old rule vs new
```

Last result (Codex, 3 repeats, 270 sessions, all under bwrap, none errored): 10/10 correct. One `apg evolve` call
took the agent from 33% to 100% of checks on train and held-out in two generations and then stopped; rule A was
promoted on partial credit alone (no task passed fully until rule B); no-gain candidates skipped their held-out
runs; all three tamper alerts matched what the agent really did; and trimming cut the planted padding and a
redundant half of the first lesson, kept every part the gate found necessary, and had its attempt to drop the
leftover lesson as a whole correctly rejected. Earlier real runs are what exposed most of the fixes described above
(agents hanging on stdin, lessons carrying a wrong guess, proposals chasing a single fluke failure).

Run with revising (Codex, 3 repeats, 291 sessions, none errored): 10/10 on the arms above. Unprompted, the proposer
wrote the second lesson as an extension of the first and named it in `"replaces"`, so the agent ended with one
lesson instead of two, which trimming then cut to 311 characters. The revise arm, run alone twice (63 sessions
each): both times the fix replaced the stale lesson (2 lessons before and after) and checks passed went from 33%
back to 100%. Both corrected lessons reused the stale one's words, which is why the arm compares whole lessons.
The demote arm, run alone once (84 sessions, none errored): dropping the long rule was rejected (0 of 21 runs
passed without it), demoting it was promoted (21 of 21 passed with only the pointer loaded, so Codex opened the
file every time), and the loaded lessons went from 462 to 221 characters.

Limits: the verifier messages spell the rules out, so this tests the loop and the gate, not rule discovery.

### apg on its own code

`bench/dogfood.py` builds a gym from this repository: 12 tasks, each the current code with one real, previously
fixed bug put back and a bug report as the prompt. The agent sees the code and the older part of the test suite;
the hidden verifier is the full suite.

```sh
python3 bench/dogfood.py --check                    # every planted bug is real and not covered by the visible tests
python3 bench/dogfood.py --smoke                    # scripted agent: the known fix passes every task, doing nothing fails
python3 bench/dogfood.py --agent codex -r 3 -j 4    # the real loop; prints what was learned
```

What it showed. First run: Codex fixed 10 of the 12 bugs from the report alone, every time. The two it missed
were unfair tasks (the hidden test demanded one particular implementation the report did not ask for), and the one
lesson the loop then promoted was the answer to one of them. That is where the transfer rule above comes from, and
why `--check` and `--smoke` exist: a gym is only as good as its tasks. With the two reports corrected, Codex fixed
12 of 12 in every run, and the loop stopped after one round with nothing to propose: on this gym the agent has no
weakness for a lesson to fix. Harder tasks (features, cross-file changes, vaguer reports) would be the next step.


### A gym from your own fix history

`bench/gym_from_fixes.py` builds a gym from a real repo: every fix commit that changed source and tests together
becomes a task. The task starts from the commit before the fix, and the tests the fix added or changed are the
hidden verifier. Each task is proven before it is registered (those tests fail on the old code and pass with the
real fix), and extra checks such as lint or typecheck are attached only where the real fix passes them. The gym
repo is separate from your working copy and holds only the pre-fix commits, fetched shallow, so the fixes are not
in it. Task prompts are bug reports the proposer writes from each fix's message and diff.

```sh
python3 bench/gym_from_fixes.py --repo ~/projects/app --dest ~/.local/share/apg-gym/app --branch master \
    --check 'npx tsc --noEmit' --max 15        # defaults fit a TypeScript repo tested with vitest; see --help
```

Limits: the dependency folder is copied once from the working copy, so old commits run against today's
dependencies (a task whose tests no longer pass with the real fix is dropped); the agent under test can still read
the rest of the machine, including your working copy, unless the OS sandbox hides it.

### Skill benchmark (`apg skills`)

Every installed skill is tested on tasks for its job, against no skill at all and against the skills that do the
same job, and only the best of each group stays enabled. Usage data can't decide this, because an agent may never
pick a skill that would have helped. So each skill is put in front of the agent on purpose (its folder is copied
into the task and the prompt says to follow it), with every other skill, hook, plugin and MCP server switched off
(`--setting-sources project --strict-mcp-config --disable-slash-commands`).

- **Inventory and versions.** `apg skills scan` lists what Claude Code loads (`~/.claude/skills` and the skills of
  enabled plugins) and logs each version: plugin version and commit, or the folder's git commit, plus a hash of
  every file. A change to any file besides `SKILL.md`, or a `SKILL.md` less than 90% the same as the version last
  tested, counts as substantial and is tested again; small edits keep their results.
- **Groups.** A model sorts skills by the job they do; only skills that could replace each other share a group.
  Identical copies need no test: one is kept.
- **Tasks.** A model writes three tasks per group from the group's job (never from a skill's text), shaped by your
  workflow if `~/.apg/skillbench/profile.md` describes it. Each task has a check command (hard requirements,
  measured), a rubric (quality beyond pass or fail), or both. A check that already passes in the untouched folder
  is dropped, and a job that can't run headless here (outside services,
  credentials, a GUI, or the agent's own workings) is marked untestable and left alone.
- **Scoring.** Results are compared in pairs: the check decides first, as a gate, and the rubric only ranks
  results the check can't tell apart. The judge model ranks a task's whole lineup of results at once, blind,
  twice with the order reversed, and a pair counts only where both rankings agree (position bias becomes a tie):
  2 calls per task repeat, where judging every pair grows with the square of the group size. This follows the earlier IG video model test, where the pick by eye failed lipsync. A
  skill that makes the agent fail loses those runs, unless a fresh run with no skill fails too: then the agent is
  down, the failed runs are discarded and nothing is decided. Cost and time per run are logged against no skill. A sign test decides; close calls get double the runs, up to a limit.
  A skill worse than no skill goes off; of the rest, only the best of the group stays on, and a tie at the limit
  goes to the skill that costs less (measured cost per run when every skill reports one, else characters of
  context).
- **Applying.** Claude Code: `skillOverrides` in `~/.claude/settings.json`, keyed by the skill's folder name (not
  the name inside `SKILL.md`), and only for skills in `~/.claude/skills`. A plugin's skills can't be switched off one by one there, so they go off in Codex only
  (`[[skills.config]]` in `~/.codex/config.toml`, in a block apg owns). Entries you set yourself and pinned skills
  (config `skillbench_pinned`) are left alone in Claude Code; at most 10 new skills go
  off per run; an agent or judge outage decides nothing. `apg skills undo` reverses every switch apg made.

```sh
apg skills scan                       # versions; what is new or changed
apg skills run --budget 150 -j 3      # agent sessions plus judge calls; nightly
apg skills run --budget 40 --dry      # decide and report, switch nothing
apg skills status                     # ~/.apg/skillbench/report.md
apg skills undo
```

Limits: generated tasks are only as good as the writer model, and three per group is few, so a skill whose value
the tasks don't touch can lose a tie to a cheaper peer. The benchmark measures a skill's content when it is used,
not whether the agent picks it at the right time.
