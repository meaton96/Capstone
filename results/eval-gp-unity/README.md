# eval-gp-unity: do the GP-evolved rules keep their twin gains in Unity? (2026-11-17, user: "Yes, plan it now")

Status: **done 2026-11-17 21:06 (94 / 94 tasks, player 5166fff3), K1-K4 PASS. Seeded pick: U1 PASS, U2 "GP better"
at tight, base and loose c, U3 holds (kept 0.92 at base) = rule N case 1. b2 pick: U1 FAIL at base, U3 does not hold
at base. Results in §Results below.**
Criteria pre-declared 2026-11-17, before any Unity result of the GP rules counted here. Decisions 1-9 were approved as
proposed by the user on 2026-11-17 ("Approve as proposed"): core arms only, no het pick. Base-gp decision 10 and
rule N name this experiment (`../base-gp/README.md`).

## Why
- base-gp found evolved rules that beat MDD-PTECT and, for the seeded arm, the final policy in the twin.
  - **Arm b2-seed (seeded with the 9 built-in pairs).** Its family passes the G1 test (−4.57% vs MDD-PTECT at base
    c). Its C1 is "GP better" than the final policy family at tight and base c (pre-declared).
  - Rule N's seeded branch: "The seeded pick goes to Unity only if it beats the final policy (C1)". It does, so its
    pick (run 1) is this check's **primary arm**.
  - **Arm b2.** G1 FAILs (family at parity), but its validation pick (run 4) is −4.45% vs MDD-PTECT and −2.40% vs
    the final family on 200 seeds, post hoc. The user asked for its Unity check on 11-17.
  - On the clean test seeds 0-39, both picks and cmix s3 are out of sample (s3 was picked on 2000-2159). The seeded
    pick is −4.28% vs cmix s3 at base (p 0.02) and the b2 pick −2.35% (p 0.11).
- Every base-gp number is from the twin. Paper A's claims are about the Unity floor, so they need this check before
  either GP result is written into paper A.
- Earlier Unity checks moved twin gains both ways. MDD-PTECT's tardiness moved +4% between simulators under some
  conditions (`../eval-v5-cmix-unity`). cmix s3's gains held or grew in Unity (`../rq3-gen-v5-unity-cmix`).

## Design (`task.py`, `launch.sh`, `analyze.py`, `smoke.sh`, `rules/`)
- **Conditions:** B2 at due-tight (c 1.25-1.75), base (1.75-2.5) and due-loose (2.5-3.5). These are the definitions
  of `../rq3-gen-v5/run_task.py` CONDITIONS. They equal the `conds.json` of the reused Unity rows: checked 11-17,
  params identical, D7 floor, no layout or fleet change.
  - **B2 has machine failures off** (failure_probability 0), so the preempt-resume player plays as the 5e6e0f87
    player of the reused rows. `../eval-alpha-unity` K2 showed this on base c, and K2 below checks every condition.
- **Seeds:** test seeds 0-39 only. They are out of sample for every pick; s3's own pick seeds 2000-2159 are excluded.
- **Policies, one Unity task per (condition, policy, 5-seed chunk):**

  | key | what | how |
  |---|---|---|
  | `gpseed` | base-gp b2-seed pick, run 1 (validation 0.947): MDD + machine rule p⁸ · w · (w + 2p), w = max(tr, q) | Python rule mode: `evaluate.py --py-rules rules/gp_b2seed_r1.py --pdr GPJB2SEEDR1-GPMB2SEEDR1`, player `-pyrules` |
  | `gpb2` | base-gp b2 pick, run 4 (validation 0.956): MDD + machine rule p³ · (2q + min(p, p̄)) | same, `rules/gp_b2_r4.py` |
  | `ref` | C# MDD-PTECT | `--pdr MDD-PTECT`, no `--py-rules` |
  | `k1` | MDD-PTECT written as a GP expression (base-gp dry run's export), base seeds 0-9 | Python rule mode (check K1) |
  | `s3t` | cmix s3 + C# MDD-PTECT at due-tight seeds 20-39 (no Unity row yet) | the checkpoints' frozen v5 harness, as `../eval-v5-cmix-unity/task.sh` |
  | `gphet` | optional, decision 2: base-gp het pick, run 4 | Python rule mode, `rules/gp_het_r4.py` |
  | `s3x` | only if K2 fails: cmix s3 + C# MDD-PTECT on every other (condition, seed) | as `s3t` |

  - That makes 94 core tasks and 410 episodes. Each `ref` / `gp*` task has 5 episodes, each `s3t` task 2.
- **Code.**
  - GP and reference tasks run on base-gp's snapshot `../base-gp/code/env` (e31a7519): the GP rows' own code, with
    the Python rule mode and the rules_api views.
  - s3 runs on `../rq2-rebase-v5/code/env` (6d13412a, the checkpoints' code) through
    `../rq4-agvfail-v5-rules/eval_wrap.py`, exactly as the reused rows were made.
  - mlagents' Unity wait is raised to 3,600 s (long random warm-ups run inside Unity), as in eval-alpha-unity.
  - Settings everywhere: random warm-up, 21,600 s window, 900 s slots, deterministic. The discount horizon is
    10,800 s, as in eval-v5-cmix-unity; it only affects the discounted-return column.
- **Rules:** `rules/` holds frozen copies of base-gp's exported modules (`rules/MD5SUMS`), and every task records
  their md5. They import only math, numpy and rules_api.
- **Reuse of the final policy's Unity rows** (only if K2 passes for the condition):
  - base and due-loose seeds 0-39: `../eval-v5-cmix-unity/runs/<cond>/pc`;
  - due-tight seeds 0-19: `../rq3-gen-v5-unity-cmix/runs/due-tight/pc`;
  - due-tight seeds 20-39: this run's `s3t`.
- **Player:** `linux_server/` with Simulation.dll either `22891261` (resume player, installed now) or `5166fff3`
  (twin-sync player, if that branch is merged first; `-twinsync` is not passed, so its regression checks say it
  plays identically).
  - The first launch pins the md5 in `PLAYER_MD5`, and every task refuses a different one. K2 then checks the
    reproduction against whichever player was pinned.
- **Ports:** each task has its own worker id, 900 + its index in `ALL_TASKS`. The twin-sync PoC uses 600+, and
  eval-alpha-unity used 300-607.
  - Each task refuses a port in use (bind test). gRPC binds with SO_REUSEPORT, so two evaluate.py on one port both
    start and their players cross-connect (memory: Unity gRPC port reuse).
  - The smoke uses 2900 + pid % 1000.
- **Twin side (same seeds, already on disk):**
  - `../base-gp/out/test/{b2-seed_run1, b2_run4, het_run4}/{b2-tight, b2, b2-loose}.jsonl`;
  - MDD-PTECT: `../base-gp/out/test/mddptect/`;
  - cmix s3: `../eval-v5-cmix/test/<cond>/cmix/episodes.csv`.

## Criteria (pre-declared 2026-11-17, before any counted Unity result; `analyze.py`)
- **Metric:** window tardiness, % vs the reference in the same simulator, pooled over test seeds 0-39, with a 95%
  seed-bootstrap CI (10,000), better / worse and Wilcoxon p. "Significant" means the CI excludes 0 and p < 0.05.
- **Checks.** All must pass before the criteria are read. A failing check is fixed and the affected tasks rerun.
  - **K1, the rule path:** MDD-PTECT as a GP expression in Python equals C# MDD-PTECT on base seeds 0-9 (window
    tardiness, jobs exited, decisions, makespan and instance hash, 10 / 10).
  - **K2, instances and player, per condition:** this run's C# MDD-PTECT equals, on all 40 seeds, the MDD-PTECT rows
    that come with the s3 rows. Those are the earlier Unity runs (player 5e6e0f87) and this run's `s3t`.
    - If K2 fails for a condition, its s3 rows are not reused. `launch.sh 20 s3all` reruns s3 on this player, and
      U2 reads those rows.
  - **K3:** every Python-rule task made Python picks. `task.py` also refuses to mark a task done without any.
  - **K4:** no deadlock, time-out or tick-error episode.
- **Per GP arm** (the seeded pick is primary; the b2 pick is the second arm; the het pick only if decision 2 adds
  it):
  - **U1, the gain over MDD-PTECT holds in Unity.** At base c the pick is significantly better than C# MDD-PTECT
    in Unity: PASS / FAIL. Tight and loose c are reported with the words GP better / MDD-PTECT better / parity.
  - **U2, against the final policy in Unity.** At each c, the pick vs cmix s3 gives one of GP better / s3 better /
    parity, by the same rule. Base c is the lead condition.
  - **U3, size of the transfer.** At each c, compare the pick's Unity % vs MDD-PTECT with its twin % on the same 40
    seeds. Report Unity − twin with a paired seed-bootstrap CI and the kept fraction.
    - At base c the gain **holds** if the Unity % keeps at least half of the twin % (the rule of eval-alpha-unity's
      U4).
    - Also reported: the same for the pick vs cmix s3, which shows whether the lead over the final policy shrinks in
      Unity.
- **N, consequences for paper A (seeded pick, base c):**
  1. **U1 PASS and U2 "GP better":** the seeded rule beats MDD-PTECT and the final policy in both simulators (twin
     C1 "GP better", pre-declared).
     - Paper A must report this. On B2 the evolved rule, not the DRL policy, is the best method in both simulators.
     - Paper A's DRL claim is then made against that rule: what the policy adds, or where it wins (for example
       loose c, if U2 says parity there).
  2. **U1 PASS and U2 parity:** the gain over MDD-PTECT transfers, but Unity cannot separate the rule from the
     final policy on 40 seeds.
     - Paper A reports the twin's pre-declared "GP better" with the Unity parity beside it.
     - It claims neither that the DRL policy is best on B2 nor that the GP rule beats it in Unity.
  3. **U1 FAIL:** the rule's twin gain does not survive Unity.
     - Paper A reports the GP rule as a twin result that does not transfer.
     - The final policy's Unity results stand as the floor-level result.
     - The twin C1 is reported with that caveat.
  4. **U2 "s3 better":** paper A keeps the final policy as the lead in Unity, and says that the GP rule's twin
     advantage reverses there.
  - With U1 PASS, a U3 "does not hold" is reported as the evolved rule's sim-to-real loss, beside s3's.
  - **The b2 pick** is a second arm whose twin family result is parity (C1, pre-declared), and its pick is post
    hoc.
    - Its Unity results are reported but do not change paper A's claim on their own.
    - If it passes where the seeded pick fails, that is reported with the post hoc caveat.
- **Power.** Base c rests on 40 seeds. In the twin on these seeds, the seeded pick vs s3 is −4.28% [−6.84, −1.28]
  and the b2 pick −2.35% [−4.85, +0.18]. A Unity "parity" on 40 seeds is not evidence that the two are equal.

## Results (2026-11-17, `analysis.out`, `summary.csv`)
The run took 3 h 42 min at 20 slots, with no failed task. Window tardiness is shown as % vs the reference, with the
95% seed-bootstrap CI, better / worse seeds, and Wilcoxon p, on test seeds 0-39.

**Checks: all pass.**
- **K1:** the GP expression of MDD-PTECT equals C# MDD-PTECT, 10 / 10.
- **K2:** this run's C# MDD-PTECT equals the s3 rows' MDD-PTECT on 40 / 40 seeds at every c. So the s3 rows are reused
  and `s3all` was not needed.
- **K3:** 50 / 50 Python-rule tasks made Python picks.
- **K4:** no deadlock, time-out, or tick error.

**Seeded pick (b2-seed run 1, primary arm):**

| c | vs MDD-PTECT, Unity | vs MDD-PTECT, twin | vs cmix s3, Unity | vs cmix s3, twin |
|---|---|---|---|---|
| tight | −6.23 [−7.63, −4.66] 31/9 p 2e-6 | −5.55 | −5.33 [−7.04, −3.40] 31/9 p 8e-5 | −4.46 |
| **base** | **−5.42 [−7.77, −2.60] 26/14 p 0.003** | −5.92 | **−5.89 [−8.46, −3.16] 24/16 p 0.004** | −4.28 |
| loose | −10.57 [−13.86, −7.70] 28/12 p 4e-5 | −10.38 | −7.96 [−11.46, −3.96] 19/21 p 0.031 | −3.93 (n.s.) |

- **U1 PASS:** −5.42% vs C# MDD-PTECT at base c. Tight and loose: GP better.
- **U2 "GP better" at every c.**
  - At loose c the verdict rests on the mean. 21 of 40 seeds are worse, so a few seeds carry a large gain. Read it
    as weaker than tight and base.
- **U3 holds.** Unity keeps 1.12, 0.92, and 1.02 of the twin gain over MDD-PTECT at tight, base, and loose c. The
  Unity − twin differences are −0.69, +0.50, and −0.19 points, and every CI includes 0.
  - The lead over cmix s3 is larger in Unity than in the twin at every c (Unity − twin −0.86, −1.61, and −4.03
    points, CIs include 0).
- **The gain is not from finishing fewer jobs.** In Unity the seeded pick finishes 307-308 jobs per window against
  MDD-PTECT's 306, and it has fewer late jobs at every c.

**b2 pick (b2 run 4, second arm, post hoc):**
- **U1 FAIL at base:** −1.22 [−3.57, +1.42], p 0.26, against −4.02% in the twin.
  - **U3 does not hold at base:** it keeps 0.30 of the twin gain.
  - Tight and loose: GP better (−4.84% and −5.75%), keeping 1.59 and 0.76 of the twin gain.
- **U2:** GP better at tight c (−3.92%), parity at base (−1.71%, p 0.69) and loose (−3.00%, p 0.32).

**The final policy beside them.** These are the reused rows. cmix s3 vs MDD-PTECT in Unity is −0.96% (tight, n.s.),
+0.50% (base, n.s.), and −2.83% (loose, p 0.051). In the twin it is −1.13%, −1.71%, and −6.71%.

**What it means for paper A (rule N, case 1).**
- The seeded rule beats MDD-PTECT and the final policy in both simulators. On B2 the evolved rule, not the DRL
  policy, is the best method in both, and its twin gain transfers to Unity in full.
- Paper A must report this. Its DRL claim then has to be made against this rule: what the policy adds over it, or
  where the policy wins. On B2 there is no condition where it wins, since U2 is "GP better" at every c.
- The b2 pick (travel-blind, post hoc) transfers at tight and loose c but not at base. That is reported as a second
  arm and does not change the claim.
  - The seeded rule reads TECT's travel wait, and the b2 rule has no travel term. One reading is that the travel
    term is what carries the transfer. This is a reading, not a test: the two picks also differ in their other
    terms.
- The next experiment, rq2-gp-heads (PPO over the GP rules), is the test of what DRL adds on top of this rule.

## Smoke (2026-11-17, `smoke.sh`; outputs in `smoke/`, not counted)
Five tasks on base seed 0 and due-tight seed 20, 4 players at a time, player 22891261:
- **C# MDD-PTECT through this harness** gives 94,388.418 job-s on base seed 0. That equals the reused
  eval-v5-cmix-unity row exactly: window tardiness, jobs 337, decisions 1,712, makespan, instance hash
  6711812f52868218. This is K2 on one seed.
- **K1 on one seed:** the GP expression of MDD-PTECT in Python equals that row on all five fields. It made 862
  routing and 850 dispatch picks in Python.
- **The seeded pick ran in Unity:** 88,768.8 job-s, −6.0% vs C# MDD-PTECT on that seed (twin −7.1%). It made 867 +
  856 Python picks. One seed is plumbing, not a result.
- **The s3t path** (v5 harness, cmix s3 + MDD-PTECT, due-tight seed 20) ran 2 episodes in 269 s. Its MDD-PTECT equals
  this harness's C# MDD-PTECT on that seed (193,223.0 job-s, same instance hash 5bcc01eb57e9f1f0), a cross-harness K2.
- **Episode time** with 4-5 players: 151-187 s for a B2 episode. Under eval-alpha-unity's load (16 players), B2
  episodes took 350-570 s.
- **Repeated on the twin-sync player.** The twin-sync branch was merged into main at 14:36, after the smoke above,
  and `linux_server/` became Simulation.dll 5166fff3. C# MDD-PTECT and the seeded pick on base seed 0 were rerun on
  that player (`smoke_5166fff3/`). Both equal the 22891261 smoke on all five fields (94,388.418 and 88,768.809
  job-s), and the seeded pick made 1,723 Python picks. So a launch now pins 5166fff3, and K2 compares it with the
  earlier rows.

## Compute
- **Core:** 94 tasks, 410 episodes (120 each for ref / gpseed / gpb2, 10 for k1, 40 for s3t).
  - About 410 × 450 s / 20 players ≈ 2.6 h, so **≈ 3 h wall at 20 slots**, roughly 50 core-h.
  - The s3 tasks go first.
- **+ het on B2** (`launch.sh 20 core,het`): 24 tasks, 120 episodes, about +45 min.
- **+ s3all** (only if K2 fails): up to 100 tasks of 2 episodes, about +1.5 h.
- **Memory:** eval-alpha-unity ran 16 players at a time on this machine. Twenty B2 players were not tried in the
  smoke, which ran 4-5.

## Lab fields (for the coordinating session)
- **launch:** `bash results/eval-gp-unity/launch.sh 20 core` (add `,het` if decision 2 takes the het pick on B2).
- **done-check:** `results/eval-gp-unity/ALL_DONE`, count 1. Equivalently `results/eval-gp-unity/out/*/*/DONE`,
  count 94 (118 with het).
- **workers:** 20.
- **analysis:** `.venv/bin/python results/eval-gp-unity/analyze.py`. It writes `analysis.out` and `summary.csv`, and
  `launch.sh` also runs it after ALL_DONE.
- **ETA:** about 3 h (core); about 3.75 h with het.
- **note:** "base-gp picks in Unity (-pyrules): seeded pick (primary, rule N) and b2 pick vs C# MDD-PTECT and cmix s3,
  B2 tight / base / loose, test seeds 0-39; criteria U1-U3 pre-declared 11-17 (README)".

## Decisions (all 9 approved as proposed by the user, 2026-11-17)
1. **Arms.** *Proposal:* the seeded pick as the primary arm (rule N) plus the b2 pick (the user's 11-17 request).
   - The two picks differ in kind. The b2 pick has no travel term; the seeded pick reads TECT's wait.
   - So the b2 pick tests whether a travel-blind evolved rule transfers.
2. **The het pick.** *Proposal:* neither B2 nor m100_r052 in this experiment.
   - Its pre-declared result (C2) is on spread floors, which have no Unity reference yet. Its B2 result is parity
     with the final policy family (−0.89%, n.s.). Its m100_r052 result is post hoc, and costs about 60 core-h:
     40 episodes at a median 89 min (eval-alpha-unity).
   - If paper B is reframed around the het result, a separate Ch. 4 check should be designed then: one spread floor
     plus m100_r052, with the law in Unity. It first needs a check that the player honours hetero.py's speed spread.
   - *Alternative:* the het pick on B2 now (`core,het`, +45 min, code ready), for Ch. 5's Unity column.
3. **Conditions and lead.** *Proposal:* tight, base and loose c, with U1's verdict and N at base c. Tight and loose
   use the same tests and are reported beside it.
4. **The reference.** *Proposal:* rerun C# MDD-PTECT through this harness on all 120 (condition, seed). It is U1's
   reference, and K2 checks it against the earlier rows. The alternative, reusing the earlier rows as the reference,
   saves 40 min but leaves the player change unchecked.
5. **cmix s3.** *Proposal:* reuse its Unity rows where K2 passes, and run it new only at due-tight seeds 20-39 (20
   tasks). If K2 fails, rerun s3 for that condition (`s3all`).
6. **K1 size.** *Proposal:* base seeds 0-9. The Python ports already equal C# bit for bit (`../dev-pyrules`), and
   the GP expressions equal the built-ins decision for decision in the twin (base-gp D2).
7. **Player.** *Proposal:* accept 22891261 or 5166fff3, whichever is installed at launch. Pin it for the whole run,
   and read K2 against the earlier rows. Since 14:36 on 11-17, `linux_server/` is 5166fff3 (the twin-sync merge),
   and the smoke reproduced seed 0 on it. A mid-run player swap is refused per task.
8. **Workers and order.** *Proposal:* 20 local slots, queued after the `twin-sync-poc` gate. That gate started
   11-17 at about 14:40, holds 16 slots for 2-3 h, and uses worker ids 600-609.
   - The ports cannot collide: this run uses worker ids 900-1117, and its smoke uses 2900-3899.
   - Alongside the gate, only the 4 remaining slots would be free (`launch.sh 4 core`). The run would then take
     about 6-7 h instead of 3, so waiting for the gate finishes sooner.
   - The second smoke (2 players, 14:58) ran beside the gate, on worker ids above 2900.
9. **Names.** The lab entry is `eval-gp-unity` (already registered as a future), with one INDEX row; the
   coordinating session's call.

## Files
- `task.py`: task list (`list core,het,s3all`) and one task. Outputs go to `out/<cond>/<policy>_s<seeds>/`
  (episodes.csv, cond.json with player md5, worker id, command, rules md5 and Python pick counts; eval.out; DONE).
- `launch.sh`: the lab launcher. It pins the player, records PROVENANCE.txt and tasks.txt, writes ALL_DONE, then
  runs the analysis.
- `analyze.py`: checks K1-K4 and criteria U1-U3, writing `analysis.out` and `summary.csv`.
- `smoke.sh`, `smoke/`, `smoke_5166fff3/`: the plumbing smoke (not counted).
- `rules/`: frozen copies of base-gp's exported rules and `MD5SUMS`.
