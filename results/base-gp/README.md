# base-gp: a GP-evolved dispatching-rule baseline for Ch. 4 and Ch. 5 (2026-11-16, user: "GP-evolved rule baseline: yes")

Status: **all three arms done (Results).**
- Arm b2 (11-16 22:21): G1 FAIL, C1 parity.
- Arm b2-seed (11-17 04:09): passes the G1 test, and C1 is "GP better" at tight and base c.
- Arm het (11-17 11:37): C2 "GP better" than the α law on every spread cell.

The Unity check of the picks is designed in `results/eval-gp-unity`. The user approved the design and decisions 1-12 as proposed on 11-16. Criteria were
pre-declared 2026-11-16, before any GP result. Plan: `docs/Plans/REMAINING_WORK_PLAN_2026-10-23.md`
§10.1; gate N3-B of `docs/Plans/CLAIMS_AND_PUBLISHABILITY_2026-10-14.md`; paper B item 4 of
`docs/Plans/PAPER_PLAN_2026-10-21.md`.

## Results

### Arm b2 (unseeded; tuned on c 1.25-3.5): done 2026-11-16 22:21, lab 8 h 05 min
All numbers are from `analysis.out`. Arm b2's lines are the same in the 11-16 22:21 run and in the 11-17 11:38 run
that added the other two arms. They are window tardiness, pooled % vs MDD-PTECT over the
cell's seeds, with a 95% seed-bootstrap CI, better / worse instances and Wilcoxon p. The five GP runs played
365,500 tuning and validation episodes and took 5.3-7.3 h each, against an estimate of 5-5.5 h. An episode took
about 1.2 s under full load, against 0.9 s in the dry run.

**Checks.**
- **Reference.** The built-in MDD-PTECT played by this harness equals the source experiment's frozen value on all
  1,080 (cell, seed) rows of the 15 cells (largest relative difference 5e-7).
- **No cut episodes.** None of the 13,000 test rows (5 runs × 2,600) was cut at the wall limit, and none of the
  365,500 GP episodes was aborted.
- **The pick's halves.** Every B2 and spread instance (760) was checked:
  - the pick's job tree with PTECT gives exactly MDD-PTECT's tardiness;
  - MDD with the pick's machine tree gives exactly the pick's own.

  So all of the pick's gain is in its machine tree (see the rule below).

**Pre-declared criteria (the Criteria block of `analysis.out`).**
- **G1 FAIL.** Arm b2's family is +0.08% [−1.02, +1.21] vs MDD-PTECT at base c (93/107, p 0.75, n 200).
  - Per run: −3.74 / +0.55 / +13.56 / −5.49 / −4.45% (runs 0-4).
  - One-sample t over the 5 runs: p 0.98.
- **C1: parity at tight, base and loose c** under the pre-declared two-level rule.
  - At the instance level the final policy family is better. The GP family is +0.77 [+0.07, +1.46] / +2.24
    [+1.20, +3.32] / +4.72 [+2.86, +6.85]% vs the cmix family at tight / base / loose (p 0.006 / 2e-7 / 1e-10).
  - At the run level, Mann-Whitney gives p 0.69 at every c, because the GP runs lie on both sides of the PPO seeds.
    At tight and base c, runs 0, 3 and 4 are below every PPO seed and runs 1 and 2 are above every one. At loose c
    the split is the mirror image, which gives the same p.
- **C2: the B2-tuned family loses to the α law on every spread and size cell**, as the expectation said it would.
  - Spread s 0.5-1, pooled over 120 instances: +32.9% [+28.7, +37.7] vs the law alone (1/119) and +33.6% vs the
    α policy (0/120).
  - Size cells: +26.5 / +52.2 / +33.2% vs law + gate at m100_r052 / m200_r052 / m100_r035 (0/40 each). Against
    MDD-PTECT the family is +21.1 / +23.2 / +14.1% there.
- **T, transfer (family vs MDD-PTECT).**
  - Spread s 0.25-1: +6.2 / +12.8 / +17.5 / +20.4%.
  - m50-m200 at r052: +16.1 / +17.7 / +21.1 / +23.2%.
  - m100_r035, m100_r080, m75_r035, m150_r080: +14.1 / +30.9 / +12.8 / +33.9%.
  - Runs 1 and 2 cause most of the loss. Run 2 is +35 to +149% on every size cell, and run 1 is +57 to +83% at
    s 0.5-1.
  - Run 3 is below MDD-PTECT on 7 of 8 size cells (−3.7 to −8.4%), and −0.45% (n.s.) at m75_r035. No other run
    is below it on more than two. Run 3's machine tree reads TR; the pick's does not.
- **H, halves (families).**
  - GP job trees + PTECT: −1.41 / −0.74 / −1.11% at base / tight / loose; −0.5 to −3.1% at s 0.25-1.
  - MDD + GP machine trees: +2.23 / +1.41 / +3.57%; +7.8 to +24.4% at s 0.25-1.
  - At the family level the job half helps a little and the machine half hurts, mostly through runs 1 and 2. For
    the pick it is the other way round (Checks).
- **S:** the b2-seed family is −4.65% [−5.46, −3.86] vs the b2 family at base c (172/28). It is written up with
  arm b2-seed.

**Post hoc (not pre-declared).** These rows were added after the per-run results were seen, at the coordinating
session's request. They are the `post hoc` section of `analysis.out` and `posthoc.csv`. They carry no verdict and do
not change G1 or C1. Caveats:
- The pick (run 4) was tuned on seeds 100000+ and chosen on the validation seeds 90000-90099. Both sets are
  disjoint from the 200 test seeds, so its test numbers are out of sample.
- cmix s3 was picked on the fitting seeds 2000-2159 (`eval-v5-cmix/final_policy.txt`, THESIS_RESULTS_INDEX "Final
  policy"). Those are 160 of the 200 seeds here, so on that set s3 is partly in-sample and the 200-seed s3 column
  favours s3. **The clean pick-vs-pick comparison is the test seeds 0-39 only** (second table).
- Leaving out run 2 is a choice made after seeing the results, although run 2 also has the worst validation ratio.
- The pick is the best of five, while the final family is a mean of five. The like-for-like comparison is C1
  (family vs family), and the s3 columns (pick vs pick).

| c | pick vs MDD-PTECT | pick vs final family | pick vs cmix s3, 200 seeds | pick vs cmix s3, seeds 0-39 | family without run 2 vs MDD-PTECT | family without run 2 vs final family |
|---|---|---|---|---|---|---|
| tight | −3.88 [−4.60, −3.18], p 8e-20 | −3.27 [−3.89, −2.65], p 8e-18 | −2.30 [−3.16, −1.44], p 1e-7 | −1.94 [−4.05, +0.09], p 0.11 | −2.87 [−3.65, −2.10], p 3e-12 | −2.26 [−2.92, −1.61], p 7e-10 |
| base | −4.45 [−5.58, −3.33], p 2e-14 | −2.40 [−3.41, −1.36], p 8e-5 | −1.29 [−2.47, −0.08], p 0.12 | −2.35 [−4.85, +0.18], p 0.11 | −3.28 [−4.41, −2.16], p 6e-10 | −1.21 [−2.19, −0.22], p 0.08 |
| loose | −6.02 [−7.85, −4.16], p 3e-10 | −2.57 [−4.05, −0.96], p 0.04 | +0.07 [−1.92, +2.29], p 0.065 | −0.94 [−5.26, +3.65], p 0.93 | −3.93 [−5.74, −2.15], p 8e-4 | −0.41 [−1.97, +1.28], p 0.11 |

Test seeds 0-39 only, where both picks are out of sample (n 40 each):

| c | pick vs MDD-PTECT | cmix s3 vs MDD-PTECT | pick vs cmix s3 | pick vs final family |
|---|---|---|---|---|
| tight | −3.05 [−5.01, −1.30], 30/10, p 4.5e-4 | −1.13 [−2.95, +0.80], p 0.019 | −1.94 [−4.05, +0.09], p 0.11 | −2.40 [−3.94, −0.82], p 0.001 |
| base | −4.02 [−6.56, −1.41], 28/12, p 6.4e-4 | −1.71 [−3.95, +0.41], p 0.18 | −2.35 [−4.85, +0.18], p 0.11 | −2.37 [−4.84, +0.19], p 0.009 |
| loose | −7.59 [−14.04, −2.06], 30/10, p 3.2e-4 | −6.71 [−12.10, −2.43], p 2.6e-4 | −0.94 [−5.26, +3.65], p 0.93 | −2.25 [−6.59, +1.89], p 0.079 |

- On the clean seeds the pick beats MDD-PTECT at all three c, with the CI below 0 and p < 0.001 each.
- Against s3 it cannot be separated on 40 seeds: the CI includes 0 and p ≥ 0.11 at every c.

- **Validation predicted test.**
  - The validation ratios are 0.967 / 1.011 / 1.154 / 0.964 / 0.956 (runs 0-4).
  - The three runs below 1 (0, 3 and 4) are the three that beat MDD-PTECT on the test seeds.
  - Their family is −3.84 / −4.56 / −4.97% vs MDD-PTECT and −3.23 / −2.51 / −1.49% (n.s.) vs the final family at
    tight / base / loose.
- **The pick also loses to the α law (C2's cells).**
  - Spread s 0.5-1, pooled: +9.0% [+6.0, +12.6] vs the law alone (28/92) and +9.6% vs the α policy.
  - Size: +8.4 / +45.1 / +25.3% vs law + gate at m100_r052 / m200_r052 / m100_r035.
  - Against MDD-PTECT, the pick is −5.2 / −6.0 / −4.6% at s 0.25-0.75 and −1.5% (n.s.) at s 1. On size cells it
    is −4.7% at m50 and −1.9% at m100_r080, and +0.7% (n.s.) to +17.5% on the other six (worst at m200_r052).

**The pick's rule (run 4: validation ratio 0.956, 22 nodes, best of generation 28; `rules/gp_b2_r4.py`).**
- **Job tree:** `max(RDD, max(RDD, WKR))` = max(d − t, w).
  - RDD is due − now, and WKR is the remaining work: the sum of the remaining operations' minimum processing
    times, SRT's w (`rules_api/views.py`).
  - MDD is max(d, t + w) (`rules_api/builtin.py`), so the tree is MDD − t.
  - t is the same for every candidate of a decision, so the tree ranks exactly as MDD. The halves check confirms
    this on 760 of 760 instances. The coordinating session's reading is right.
- **Machine tree:** `(PT/PMEAN) · PT · (PT/PMEAN) · (Q + Q + min(PMEAN, PT))` = p³/p̄² · (2q + min(p, p̄)).
  - The terms:
    - p is the job's processing time on the candidate;
    - q is the candidate's load: queued and committed work, including what is left of the job in process, in
      seconds;
    - p̄ is the mean p over the job's candidates (PECT's p̄).
  - p̄ is the same for every candidate of a routing decision, so 1/p̄² does not change the choice. The rule picks
    the lowest **p³ · (2q + min(p, p̄))**.
  - It is a product, where PTECT is a sum: max(tr, q) + p + 3p²/p̄.
    - At equal speeds it picks the least-loaded machine (ECT).
    - When every candidate is idle it picks the fastest.
    - In between the trade is relative. A machine x% slower is chosen only if its bracket 2q + min(p, p̄) is
      about 3x% smaller. So the extra load a faster machine may carry grows with the load level.
  - Example: two candidates at 300 and 330 s (p̄ 315).
    - With the slow machine idle, the fast one keeps the job while its q < 60 s.
    - With 1,000 s on the slow machine, the fast one keeps it while its q < 1,391 s, which is 391 s more.
    - PTECT's margin is a fixed 210 s at both levels, while travel is below the load.
  - min(p, p̄) caps the bracket's processing-time part at p̄, so a slow machine's slowness counts only through p³.
  - **There is no travel term**, where PTECT has max(tr, q). This fits the pick's losses on the transport-bound
    size cells (+17.5% at m200_r052, +7.3% at m100_r035) and its gain where AGVs are plentiful (−1.9% at
    m100_r080). That reading has not been tested.

**Why run 2 failed: premature convergence, not a bug.**
- **Its search locked in early.** By generation 4, gen 0's best machine tree `min(max(PT,TR), sub(Q,U))` made up
  83 of the 200 machine trees. Runs 0, 3 and 4 had 22-35 copies of their most common tree at that point.
- **The machine trees then collapsed onto `min(PT,Q)`.** That tree held 45 / 103 / 132 / 181 of 200 at generations
  24 / 30 / 33 / 36. Distinct (job, machine) pairs fell to 35-57 at generations 35-39. The other runs kept 107-198.
- **In this basin the queue counts only up to the machine's own processing time** (min(PT, Q)). So the rule cannot
  trade load against speed as ECT and PECT do. None of the machine trees in generations 20-39 has a Q + PT term,
  and only 2 contain Q under any addition.
- **Crossover cannot leave the basin.** min(PT, Q) has one internal node. A swap between two copies, at the root
  (probability 0.9) or at a leaf, returns copies or near-copies. Only machine mutation adds new machine trees, and
  it makes up 7.5% of offspring. Ties go to the smaller tree (lexicographic parsimony), which also favours the
  three-node tree.
- **Not a bug.**
  - The same code and parameters produced runs 0, 3 and 4, which found ECT-type machine trees. Run 2 differs only
    in its RNG seed (1002).
  - The harness agrees with itself on run 2. No episode was aborted. Its fitness over the last 20 generations
    (1.02-1.24), its validation ratio (1.154) and its test result (+13.6% at base) agree.
  - Its lower episode count (57,830, against 69,930-82,260 for the other runs) is the collapse itself, because
    duplicates within a generation are played once.
- **Run 1 sat in a neighbouring basin.** Its machine tree reduces to max(min(PT, Q), PT/1.36), since U ≤ 1 is far below
  PT/1.36: SPT with a queue term capped at PT. It is +0.55% on B2 and +57 to +83% at s 0.5-1, where speeds differ and the load term matters.
- **What it means for the method.** As configured, the GP is unreliable across seeds: 2 of 5 runs ended in a
  queue-capped basin. The validation ratio flagged both (≥ 1.01). The usual remedies were not in the pre-declared
  design and are not applied: more runs, a larger population, or removing duplicates when breeding. The b2-seed
  and het arms run the same code.

**Rule N: the pre-declared wording does not fit this result.**
- **Under N, G1 FAIL means no Unity check**, in either FAIL branch.
- **Both FAIL branches describe the GP family as below MDD-PTECT.** They say "from scratch the GP does not reach
  MDD-PTECT" and "the GP row stays as a baseline below MDD-PTECT", but the family is at parity (+0.08%
  [−1.02, +1.21]).
- **"A GP search over the same terminals does not beat the hand-designed rule"** holds for the family but not for
  single runs. Three of five runs, and the validation pick, beat MDD-PTECT by 3.7-5.5% at base c.
- **The branch that applies is "G1 FAIL but b2-seed passes the same test".** The b2-seed family is −4.57%
  [−5.44, −3.72] vs MDD-PTECT at base c (157/43, p 5e-19).
- **Proposed wording for that branch.** It keeps the verdict and reports the spread: "From scratch, the GP family
  does not beat MDD-PTECT (G1 FAIL, +0.1% [−1.0, +1.2]). Its runs split: three are 3.7-5.5% better and two are
  not. Started from the built-in rules, it improves MDD-PTECT by 4.6% [3.7, 5.4] (family, base c)."
- **C1 for the seeded family.** N sends the seeded pick to Unity "only if it beats the final policy (C1)". The
  first `criteria()` coded C1 for arm b2 only. Since 2026-11-17 it also prints C1's tests for arm b2-seed: GP
  better at tight and base c, parity at loose c (Arm b2-seed below). So the seeded pick goes to Unity
  (`eval-gp-unity`).
- **Paper B.** For arm b2, the rule-design claim stands on the spread and size floors (C2, family and pick). On
  the B2 floor itself, paper B should not say that a GP search does no better than the hand-designed rule.
  - **Arm het does not support the claim on the spread floors.** Its family is −9.9% [−11.6, −8.3] vs the law
    alone, pooled over s 0.5-1 (110/10, C2 in `analysis.out`). This is written up with arm het.
- **Unity: the user's decision.** Under N the Unity check is not triggered. Post hoc, though, the pick beats the
  final policy family at all three c (−3.3 / −2.4 / −2.6% at tight / base / loose), and that is the case where a
  Unity check would matter for paper A. On the 40 test seeds, where both picks are out of sample, the pick against
  cmix s3 is −1.9 / −2.4 / −0.9% (p ≥ 0.11 each). If the pick holds up, paper A's comparison reads as Xu et al. 2024's did, with evolved
  rules ahead of DRL. The pre-declared family comparison says parity. Asked whether to plan a Unity
  check of the pick, the user answered "Yes, plan it now" (11-17). It is `results/eval-gp-unity`, with the seeded
  pick as the primary arm under N.

### Arm b2-seed (the 9 built-in pairs in the first population; tuned on c 1.25-3.5): done 2026-11-17 04:09, lab 5 h 48 min
**Checks.**
- No episode was aborted: 0 of 284,170 tuning and validation episodes.
- No test row was cut: 0 of 13,000.
- Validation ratios are 0.957 / 0.947 / 0.957 / 0.948 / 0.952 (runs 0-4). Unlike arm b2, no run ended in a poor
  basin.

**Pre-declared criteria.** These are N's seeded branch, printed by `criteria()` from 2026-11-17 with the tests of G1
and C1.
- **The G1 test passes.**
  - The family is −4.57% [−5.44, −3.72] vs MDD-PTECT at base c (157/43, p 5e-19, n 200).
  - Every run beats MDD-PTECT: −3.53 / −5.69 / −3.90 / −6.00 / −3.75%. The one-sample t over the 5 runs gives
    p 0.001.
- **C1 (N's seeded branch).**
  - **GP better at tight c:** the seed family is −2.89% [−3.42, −2.37] vs the cmix family (p 5e-18). Run level MW
    p 0.008.
  - **GP better at base c:** −2.52% [−3.24, −1.78] (p 2e-8), MW p 0.008.
  - **Parity at loose c:** −2.85% [−4.08, −1.49], but Wilcoxon p 0.13 (97/102), MW p 0.056.
  - MW p 0.008 is the smallest p that 5 against 5 can give: every GP run is below every PPO seed. The GP runs are
    −4.62 to −2.58% vs MDD-PTECT at tight and −6.00 to −3.53% at base. The PPO seeds are −1.61 to −0.03% and
    −3.20 to −0.41%.
- **Consequence under N.** The seeded branch says "report 'from scratch the GP does not reach MDD-PTECT; started
  from it, it improves it by x%'. The seeded pick goes to Unity only if it beats the final policy (C1)."
  - C1 says GP better, so the seeded pick (run 1) goes to Unity.
  - Arm b2's section has the corrected wording for "from scratch": parity, not below.
  - The sentence "if C1 says 'GP better' at base, paper A must say so" belongs to the G1 PASS branch. The same
    logic holds here, though. A pre-declared "GP better" against the final policy at base c is a result paper A
    has to report, and the Unity check says whether it holds in the simulator the thesis targets.
- **S:** the seed family is −4.65% [−5.46, −3.86] vs the b2 family at base c (172/28).
- **H: all of the gain is in the machine rule.**
  - Every run's job tree is `max(RDD,WKR)`, which is MDD. So gp-job is +0.00% everywhere and gp-mach equals the
    family.
- **C2 (verdicts as printed).**
  - Spread floors: the law is better. Pooled over s 0.5-1 the family is +12.2% [+9.2, +15.9] vs the law alone.
    Per cell it is +2.8 / +11.2 / +21.8% vs the law alone and +3.7 / +11.7 / +22.3% vs the α policy at
    s 0.5 / 0.75 / 1.
  - Size cells vs law + gate:
    - **GP better at m100_r052:** −3.33% [−5.05, −1.58], p 0.007.
    - Law better at m200_r052 (+14.4%) and m100_r035 (+9.0%).
- **T (family vs MDD-PTECT).**
  - Spread s 0.25-1: −4.3 / −3.9 / −2.1 (n.s.) / +2.2% (n.s.).
  - **Size: −5.2 to −7.9% on all eight cells.** Every run is below MDD-PTECT on every size cell.
  - B2 tight / loose: −3.50 / −6.28%.

**The pick (run 1: validation ratio 0.947, 30 nodes, best of generation 35; `rules/gp_b2seed_r1.py`).**
- **Job tree:** MDD.
- **Machine tree:** p⁸ · w · (w + 2p), with w = max(tr, q), TECT's wait.
  - Each candidate's score is the product of p⁸, w and w + 2p (expanded from the tree).
  - It is a product again, as for arm b2's pick, but with travel and a far steeper speed term. A machine 10%
    slower is chosen only if its w · (w + 2p) is about 2.1× smaller (1.1⁸ = 2.14).
  - A candidate with w = 0 (no travel and no load) scores 0 and wins whatever its speed. That happened in 25 of 867
    routing decisions on B2 seed 0, with no ties at 0.
  - **Float32:** the largest score was 1e34 on s 1 seed 0, against a float32 maximum of 3.4e38. No score overflowed
    on B2, s 1 or m100_r035 seed 0 (scratch check, not saved).
- **The other runs** kept the seeded material:
  - run 0 is q + p + (max(tr, q) + p) · p²/p̄;
  - runs 2-4 combine max(tr, q) + p with p²/p̄ terms.
- **Post hoc (not pre-declared), test seeds 0-39, where both picks are out of sample.**
  - vs MDD-PTECT: −5.55 / −5.92 / −10.38% at tight / base / loose.
  - vs cmix s3: −4.46% (p 0.0008) / −4.28% (p 0.02) / −3.93% (p 0.82).
  - vs the final family: −4.91 / −4.30 / −5.20% (p 0.36 at loose).
  - On all 200 seeds the pick is −3.94 / −3.66 / −4.32% vs the final family.
  - On size cells it is −7.2 to −15.1% vs MDD-PTECT. Against law + gate it is −10.3% at m100_r052, +4.9% at
    m200_r052 and −0.4% (n.s.) at m100_r035. On the spread floors it is +13.3% vs the law alone (pooled).

### Arm het (tuned on het-cmix: spread s ~ U[0, 1], c 1.25-3.5): done 2026-11-17 11:37, lab 7 h 28 min
**Checks.**
- No episode was aborted: 0 of 383,420.
- No test row was cut: 0 of 13,000.
- Validation ratios (on het-cmix, vs MDD-PTECT): 0.841 / 0.830 / 0.844 / 0.863 / 0.828 (runs 0-4).

**Pre-declared criterion C2 (Ch. 4).**
- **GP better than the law on every spread cell.**
  - Pooled over s 0.5-1 the het family is −9.88% [−11.57, −8.30] vs the law alone (110/10, p 1e-19). Against the
    α policy (off-het family) it is −9.40% [−10.73, −8.14].
  - Per cell vs the law alone: −9.84 / −10.18 / −9.64% at s 0.5 / 0.75 / 1 (37/3, 38/2, 35/5). Against the
    α policy: −9.06 / −9.82 / −9.29%.
- **Size cells vs law + gate.**
  - Parity at m100_r052: −1.34% [−3.50, +1.03], p 0.91.
  - Law better at m200_r052 (+22.7%) and m100_r035 (+15.3%).

**Reported without a verdict.**
- **T (family vs MDD-PTECT).**
  - Spread s 0.25 / 0.5 / 0.75 / 1: **−7.1 / −15.8 / −20.9 / −24.2%**. The law alone gets −0.5 / −6.6 / −12.0 /
    −16.1%. So the family's gap to the law is about 10 points at every s ≥ 0.5.
  - B2: −2.98 / −2.27 / −2.55% (n.s., p 0.052) at base / tight / loose.
  - Size cells: −5.9 / −6.1 / −5.5% at m50 / m75 / m100_r052 and −4.7% at m150_r080. At m200_r052, m100_r035,
    m100_r080 and m75_r035 it is −0.6, −1.2, −2.5 and +0.3%, all n.s.
  - Run 2 is the size outlier: +12.1 / +47.5 / +22.3 / +18.7 / +15.3% at m100_r052 / m200_r052 / m100_r035 /
    m75_r035 / m150_r080. Its machine tree has no travel term.
- **Against the final policy** (the main table's family rows):
  - B2 base: −0.89% [−1.84, +0.08] (n.s.);
  - tight: −1.66%;
  - loose: +1.02% (Wilcoxon p 0.001, 62/137);
  - spread s 0.5-1: −13.7 to −21.9%.
- **H (halves).**
  - On spread floors the gain is mostly in the machine rule. gp-mach is −6.1 / −13.1 / −18.4 / −21.2% and gp-job
    −0.1 (n.s.) / −2.6 / −3.7 / −4.9% at s 0.25-1.
  - On B2 base it is mostly in the job rule: gp-job −2.11%, gp-mach −0.85% (n.s.).

**The pick (run 4: validation ratio 0.828, 82 nodes, best of generation 26; `rules/gp_het_r4.py`).**
- **Job tree:** (MDD − t) + min(MDD − t, p) + p. That is MDD + 2p wherever MDD − t ≥ p, which is the usual case.
- **Machine tree:** 71 nodes; it reads PT, Q, TR, PMIN, NC, SL, WPA and U.
  - A reading: it is about (tr + p) · max(q, tr) · max(p, tr)². This reading picks the same machine in 98.3% /
    97.1% of multi-candidate routing decisions on B2 / s 1 seeds 0-2 (check not saved).
  - So it too is a product of TECT's wait, a travel-inclusive completion term and a speed power.
  - A product makes the speed-vs-wait trade relative, so it scales with the load without a spread terminal. Why
    it works on spread floors is a hypothesis, not a tested result.
- **Post hoc (not pre-declared).**
  - Spread s 0.5-1 pooled: −11.3% vs the law alone and −10.8% vs the α policy.
  - Size vs law + gate: **−14.3 / −7.6 / −5.8%** at m100_r052 / m200_r052 / m100_r035 (p ≤ 0.0005).
  - B2 base: −4.05% vs MDD-PTECT.
  - Test seeds 0-39 vs cmix s3: −0.78 / −1.87 / −5.70% at tight / base / loose, p ≥ 0.65.
  - This one rule, picked on het validation seeds, beats the law on every C2 cell. The family varies a lot across
    runs at size (run 2), so the family leads and the pick stays post hoc.

**What this means for paper B (Ch. 4), in the spirit of N.**
- **Paper B cannot claim the α law as the best rule for heterogeneous floors.** Under the pre-declared C2, a GP
  search over the same rules_api terminals, tuned on the heterogeneous distribution, beats the law by about 10% on
  every spread cell. The search has no explicit spread terminal: it sees spread only through PT, PMIN and PMEAN.
  - It also beats the α policy (law + learned offset, trained on the same het-cmix distribution) by 9.4%. So the
    gain is not just a training-distribution advantage over the law.
- **What still stands:**
  - The law + gate is not beaten by the het family on the size cells. It ties at m100_r052 and is 15-23% better
    at m200_r052 and m100_r035, where the GP family's runs vary (run 2).
  - The law is a closed form with a mechanism: α falls with speed spread, and the gate covers transport. It costs
    no tuning. The het arm took 5 runs of 5.6-6.8 h on 4 workers each.
  - The law beats every B2-tuned GP family on the spread floors (arms b2 and b2-seed, C2). So rule design that
    reads the floor matters, whether by hand or by search on the right distribution.
- **Proposed framing.** The law is an interpretable, zero-tuning rule that recovers part of the spread gain. A GP
  tuned on heterogeneous floors finds about 10 more points on spread floors, the bound that hand design leaves.
  - On large floors the law + gate holds against the GP family, though not against the het pick (post hoc).
  - A follow-up could test whether the het rules' product form (a relative speed-vs-wait trade) can be written as
    a law that closes the gap. That is a possible paper B extension; the user's call.
- **For Ch. 5:** the het family is at parity with the final policy at B2 base (−0.89%, n.s.). The seeded arm is
  the one that beats it.

## Why
- Reviewers of DRL dispatching papers expect an evolved-rule baseline. Xu, Mei, Zhang & Zhang (2024) found that
  multi-tree GP rules beat a double-DQN dispatching method on dynamic flexible job shop scheduling with total tardiness
  as the objective, in the scenarios they examined.
  - *Verified 11-16:* M. Xu, Y. Mei, F. Zhang, M. Zhang, "Genetic programming and reinforcement learning on learning
    heuristics for dynamic scheduling: a preliminary comparison," *IEEE Comput. Intell. Mag.* 19(2):18-33, 2024,
    doi 10.1109/MCI.2024.3363970.
- **The N3-B gate:** does a quick GP search over PECT-like priority expressions (rules_api terminals, twin fitness on
  tuning seeds) beat MDD-PTECT on held-out seeds?
- **One table for two chapters:**
  - Ch. 5 (paper A) compares the GP rule with the final policy (train-v5-cmix family) on `eval-v5-cmix`'s instances.
  - Ch. 4 (paper B) compares it with the α law and the α policy on the spread and size / fleet floors.

## Design

### What the GP evolves
- **Both halves, as one individual of two trees** (multi-tree GP, as for DFJSS routing + sequencing rules; Zhang, Mei
  & Zhang 2018).
  - The **job tree** scores a candidate job, lowest first. The same tree is used at routing (the pool) and at
    dispatch (an idle machine's queue), as the built-in job rules are.
  - The **machine tree** scores a candidate machine for the routed job, lowest first.
- Crossover and mutation change one tree at a time and copy the other.
- Scoring also plays each half with its built-in partner: GP job + PTECT, and MDD + GP machine. This shows which
  half carries any gain.

### Terminals and functions (`gp.py`)
Every terminal is a field of the `rules_api` decision view that both the twin and Unity's `-pyrules` view fill. So
an evolved rule runs in both simulators unchanged. Operation due dates and per-AGV state are not in Unity's view and
are left out.

| tree | terminal | meaning (view field) |
|---|---|---|
| job | PT | processing time (`job.p`: on this machine at dispatch, fastest eligible at routing) |
| | WKR | remaining work incl. the current operation (`job.remaining_work`) |
| | NOR | operations left (`job.ops_left`) |
| | TIQ, TIS | time in the current queue; time in system (now − arrival) |
| | RDD, SL | due − now; slack = due − now − WKR (clamped to ±10⁹ s) |
| | WINQ | least load among the next operation's machines |
| | PAVG, NJ | mean PT over the candidates (`ctx.p_mean`); number of candidates |
| | WPA | WIP per on-duty AGV (`ctx.wip / ctx.fleet`) |
| machine | PT, Q, TR, U | the job's time on the candidate; its load; loaded travel time to it; its utilization |
| | PMIN, PMEAN | fastest and mean PT over the job's candidates (PECT's p̄) |
| | NC | number of candidate machines |
| | WKR, SL, WPA | the routed job's remaining work and slack; WIP per on-duty AGV |

- **Functions:** + − × ÷ max min. Division is protected and returns 1 when the denominator is ~0, as in Xu et al.
  2024.
- **Constants:** ephemeral random constants, uniform in [0, 5] with 2 decimals.
- **The built-in rules are in the space.**
  - MDD is `max(RDD,WKR)`.
  - PTECT (α 3, quad) is `add(add(max(TR,Q),PT),mul(3,div(mul(PT,PT),PMEAN)))`.
  - The machine score is rounded to float32 and the job score is kept in float64, as the built-in rules do.
  - The expression therefore reproduces MDD-PTECT decision for decision (D2 below).

### GP parameters (`evolve.py` PARAMS)
| | value | source / note |
|---|---|---|
| population, generations | 200, 40 | Xu et al. 2024 used 50 and 50; here 4× the population, for 80,000 rule evaluations per run |
| instances per generation | K 10, rotated every generation, the same 10 for every individual of a generation | rotation as Zhang et al. 2018 |
| initialization | ramped half-and-half, depth 2-6; maximum depth 8 | Xu et al. 2024 |
| selection, elitism | tournament 7 (ties to the smaller rule); 10 elites | Zhang et al. 2018; Xu et al. 2024 |
| crossover / mutation / reproduction | 0.80 / 0.15 / 0.05; internal crossover point with probability 0.9 | both papers |
| mutation | subtree (grown, depth ≤ 4); 20% of mutations perturb a constant instead (× e^N(0, 0.3)) | |
| independent runs per arm | 5 (seeds 0-4) | as the 5 PPO seeds of a family |
| episode guard | an episode over 30 s wall (≈ 30× MDD-PTECT) is cut and scored 10× MDD-PTECT's tardiness | none was cut in the dry run |

- *Verified 11-16:*
  - F. Zhang, Y. Mei, M. Zhang, "Genetic programming with multi-tree representation for dynamic flexible job shop
    scheduling," *AI 2018: Advances in Artificial Intelligence* (AJCAI), LNCS 11320, doi 10.1007/978-3-030-03991-2_43.
  - Xu et al. 2024, Table II.
- The method follows the GP hyper-heuristic setup reviewed by Branke, Nguyen, Pickardt & Zhang (2016), *IEEE Trans.
  Evol. Comput.* 20(1):110-124, doi 10.1109/TEVC.2015.2429314.
- The GP is hand-written (`gp.py`, about 400 lines). It needs no new package; DEAP is not installed.

### Fitness
- **Quantity:** window tardiness in the twin, exactly as every comparison row measures it.
  - It is the overlap of [due date, exit or window end] with the 6 h window, summed over jobs.
  - Unfinished jobs count, so the quantity is not censored (CLAUDE.md, "Measuring headroom").
- **Fitness of an individual:** the sum of its tardiness over the generation's K seeds, divided by the same sum for
  MDD-PTECT on those instances. Lower is better; 1 = MDD-PTECT.
  - This is the pooled ratio that every table reports.
  - It removes most instance-to-instance variance, since all individuals of a generation share the seeds.
- **Episode:** B2's protocol. A random warm-up runs under the scenario's warm rule, then the rule runs at every
  decision of the 21,600 s window.

### Arms and the instances they tune on
| arm | tuning cell | initial population | compares with |
|---|---|---|---|
| **b2** (main, the gate) | `b2-cmix`: B2 floor, 7 AGVs, B2 load mix, c ~ U[1.25, 3.5] per 1.5 h block (the final policy's training distribution) | random | final policy (Ch. 5) |
| **b2-seed** | same | random + 9 built-in pairs {MDD, SRT, EDD} × {PTECT, PECT, TECT} | final policy; b2 |
| **het** | `het-cmix`: the same, with machine-speed spread s ~ U[0, 1] per instance (`dev-alpha-action/code/hetero.py`; train-alpha-off-het's training distribution) | random | α law and α policy on spread floors (Ch. 4) |

- **Seeds:**
  - Tuning: run k, generation g uses 100000 + 10000 k + 100 g + i, for i < 10.
  - Validation: 90000-90099, shared by all runs and arms.
  - The test seeds (0-39, 2000-2159) are never used for tuning or picking.
- **The size floors (50-200 machines) are not in any fitness.** An episode there costs 4-30× a B2 episode (Compute).
  The GP rules are scored there as held-out transfer, as the final policy T15 was.

### Picking the rule
- **Per run:** the candidates are the best individual of every generation plus the final population's top 10. Each
  is re-scored on the 100 validation seeds of its tuning distribution. The lowest pooled ratio to MDD-PTECT is the
  run's rule (`final.json`).
- **Per arm:**
  - The **family** is the per-instance mean of the 5 runs' rules. It is the lead number, as for the PPO families.
  - The **pick** is the run with the lowest validation ratio. It is the single rule for any Unity check.

### Held-out evaluation (`score.py` PLAN): the instances the comparison rows already have
| cells | seeds | GP rows played | comparison rows (per seed, already on disk) |
|---|---|---|---|
| `b2`, `b2-tight`, `b2-loose` (c 1.75-2.5 / 1.25-1.75 / 2.5-3.5) | 0-39 + 2000-2159 (200, eval-v5-cmix's) | gp, gp-job, gp-mach | final policy family + s3 (`eval-v5-cmix`); α policy on B2, seeds 0-39 (`eval-alpha-offset`); the law alone on B2 = MDD-PTECT (α 3) |
| `s0.25`, `s0.5`, `s0.75`, `s1` (spread floors, c 1.75-2.5) | 0-39 | gp, gp-job, gp-mach | final policy (`eval-alpha-spread`); law alone and α policy (`eval-alpha-offset`) |
| `m50_r052`, `m75_r052`, `m100_r052`, `m200_r052` | 0-39 | gp | final policy T15 (`rq3-size-v5`, `rq3-size-grid`); law alone (`rq3-alpha-transport` law/); law + gate (`eval-alpha-transport-size` lg) |
| `m100_r035`, `m100_r080`; held-out law cells `m75_r035`, `m150_r080` | 0-39 | gp | law alone; law + gate (not at the held-out cells) |

- **Built-in MDD-PTECT is played once per (cell, seed)** (`score.py --ref`). It is the run-to-run check against
  the frozen-code value of the experiment the row comes from.
- **`analyze.py` joins everything.** It reports % vs MDD-PTECT pooled per cell, a 10,000-fold seed-bootstrap CI,
  better / worse counts and Wilcoxon p, and writes `analysis.out` and `summary.csv`.
  - With no GP rows yet, it already reproduces the comparison numbers from their own files:
    - final policy family −2.10 / −0.62 / −3.53% at base / tight / loose c;
    - law alone −0.48 / −6.58 / −11.97 / −16.09% at s 0.25-1;
    - law + gate +0.21 / −2.30 / −4.25 / −19.03% at m50-m200;
    - T15 +2.60 / +9.54% at m100 / m200.

## Criteria (pre-declared 2026-11-16, before any GP result; `analyze.py` criteria())
- **G1, the N3-B gate.** Arm b2's family beats MDD-PTECT on B2 at base c over the 200 held-out seeds. Pooled % < 0,
  with the bootstrap CI's upper end below 0 and Wilcoxon p < 0.05.
  - Also reported: the pick, each run's pooled %, and a one-sample t-test over the 5 runs (the training-seed check
    of `eval-v5-cmix`).
- **C1, against the final policy (Ch. 5).** Arm b2's family vs the cmix family on the same 200 seeds, at each of
  tight / base / loose c.
  - Instance level: paired pooled %, CI and Wilcoxon.
  - Run level: Mann-Whitney on the 5 GP runs' pooled % vs the 5 PPO seeds' pooled %.
  - Verdict per condition:
    - **"GP better"** if both levels say so (CI excludes 0, p < 0.05, MW p < 0.05);
    - **"final policy better"** likewise;
    - **"parity"** otherwise.
- **C2, against the α law (Ch. 4).**
  - Spread floors (s 0.5, 0.75, 1; pooled, 120 instances, and per cell): arm het's family (and b2's) vs the law
    alone and vs the α policy (off-het family).
  - Size cells (m100_r052, m200_r052, m100_r035): vs law + gate.
  - The verdict words are as in C1, at the instance level.
- **Reported without a verdict:**
  - **T:** every arm on every cell vs MDD-PTECT (transfer).
  - **H:** the gp-job and gp-mach families (which half helps).
  - **S:** the b2-seed family vs the b2 family at base.
- **N, the next step.**
  - **G1 PASS:** the GP family is the evolved-rule row in both chapters' table.
    - If C1 says "GP better" at base, paper A must say so.
    - In that case a Unity check of the b2 pick (`eval-gp-unity`, B2, seeds 0-39, `-pyrules`, criteria set then)
      comes before paper A's claims are written.
  - **G1 FAIL but b2-seed passes the same test:** report "from scratch the GP does not reach MDD-PTECT; started from
    it, it improves it by x%". The seeded pick goes to Unity only if it beats the final policy (C1).
  - **Both FAIL:** report "a GP search over the same terminals does not beat the hand-designed rule". This supports
    paper B's rule-design claim. The GP row stays as a baseline below MDD-PTECT, with no Unity work.
- **Expectation, stated before the run (a guess, not a criterion).**
  - The unseeded GP should find an ECT-type machine rule with a convex processing-time term within 10-20
    generations. That term is where PECT's −15% over H15 came from. It should also find a due-date job rule, and end
    near MDD-PTECT (within ±2%).
  - Beating the final policy's −2.1% at base seems unlikely.
  - On spread floors a B2-tuned rule should lose to the law, since it can read the spread only through PMIN / PMEAN.
    The het arm may close part of that gap.
  - On 100-200 machines every B2-tuned rule should lose to the law + gate, as T15 does.

## Compute (local lab, 20 slots; from the dry run's episode times)
- **Episode times** (built-in MDD-PTECT, 10-way parallel load):
  - B2 and spread cells: 0.8-1.0 s;
  - m50: 3.5 s;
  - m75: 7 s;
  - m100: 8-8.5 s;
  - m150: 20 s;
  - m200: 29 s.
  - Evolved rules cost the same. Random rules ran at 0.75 s, and full depth-8 trees (511 nodes each) at 0.7-1.0 s.
- **One GP run:** 200 × 10 × 40 = 80,000 tuning episodes + ≤ 50 candidates × 100 validation seeds. That is about
  85,000 episodes, ≈ 21 core-h; duplicate individuals are cached within a generation, so somewhat less.
- **One arm:** 5 runs × 4 workers in parallel fill 20 slots, ≈ 105 core-h, **≈ 5-5.5 h wall**.
- **Scoring:** ≈ 1.6 core-h per rule (B2 + spread with halves; size gp only). For 15 rules that is ≈ 24 core-h; the
  MDD-PTECT reference adds ≈ 1.2 core-h. About **1.3 h wall** in total.
- **All three arms:** ≈ 345 core-h, **≈ 17-18 h of the 20 local slots**.
  - Cheaper option: arms b2 + b2-seed at 25 generations, ≈ 155 core-h, ≈ 8 h.
  - Memory: a worker is capped at 4 GB address space; a B2 episode uses ~0.1 GB.
- **Launch** (for the coordinating session; `launch.sh`, resumable):
  - `bash results/base-gp/launch.sh ref` (done-check `out/test/mddptect/DONE`);
  - `bash results/base-gp/launch.sh <arm> 4` for b2 / b2-seed / het (done-check `out/<arm>/DONE`);
  - then `.venv/bin/python results/base-gp/analyze.py`.

## Dry run (`dry_run.py`, `dry_run.out`, 2026-11-16 13:50, 103 s on 10 workers, code md5 746debe851c2): ALL PASS, 75 checks
- **D1, instances.** Built-in MDD-PTECT in this harness (snapshot `code/env`, e31a7519) equals the comparison
  experiments' frozen-code value seed for seed, on 23 (cell, seed) pairs across every cell family of the plan:
  - B2 base (`rq2-rebase-v5`), tight and loose (`eval-v5-cmix`), on test and fitting seeds;
  - s 0.25-1 (`eval-alpha-spread`);
  - m50-m200 at r052, r035 and r080, including both held-out law cells (`rq3-alpha-size`, `rq3-alpha-transport`).
- **D2, expressions.** The GP trees of 8 built-in pairs make the built-in rules' decisions, decision for decision,
  over every routing and dispatch decision of the window. That is 40 / 40 cases on B2 seeds 0-1, B2 loose, s 1 and
  m50. The pairs are MDD-PTECT, MDD-PECT, MDD-TECT, SRT-PTECT, SRT-PECT, EDD-ECT, SLACK-TECT and SPT-SMPT.
- **D3, export.**
  - MDD-PTECT's expression written as a rules_api module (`export.py`), loaded with `rules_api.load_rules` and
    resolved by name, makes the built-in decisions on B2 s0 and s1 s0.
  - Through the snapshot's `evaluate.py --twin --py-rules` it gives the frozen value on B2 seeds 0-1 (95.842 /
    29.594). This is the Python side of a Unity `-pyrules` run.
- **D4, the GP.**
  - Tiny runs of all three arms run end to end (population 12, 1-3 generations of 2 seeds, 4 validation seeds).
  - The seeded arm's MDD-PTECT individual has fitness exactly 1.000.
  - The het arm's instances are spread floors.
  - A run resumed after generation 1 reproduces the uninterrupted run's generation 2 and pick exactly.
  - The tiny pick, exported and re-loaded, makes the same decisions as the GP's own compile.
  - `score.py` writes the rule rows and the reference rows (= frozen) and marks every cell done.
- Artifacts are in `dry/`: tiny GP runs, exported modules, the `evaluate.py` run, score rows and episode times.

## Unity: can the evolved rule run there?
**Yes, through `-pyrules`, with no C# change.**
- Every terminal is a field of the v1 view the player sends: `p`, `rw`, `winq`, `due`, `since`, `arrival`, `ops`,
  the candidate list (p, load, util, travel), `wip` and `fleet`.
- `export.py` writes the rule as a standalone rules_api module that imports only math, numpy and rules_api. A Unity
  run is `evaluate.py --py-rules results/base-gp/rules/gp_b2_r<k>.py --pdr GPJB2R<k>-GPMB2R<k>` against the current
  player in `linux_server/`, which `eval-alpha-unity` ran with `-pyrules` on 11-01.
- D3 checks that module through `evaluate.py --py-rules` in the twin.
- **Limits** (from `dev-pyrules`):
  - The Unity warm-up uses the C# scenario rule. That matches the twin, whose warm-up also runs the scenario's rule.
  - Each decision costs ~0.2 ms plus the rule's own Python time.
- Not run here.

## Files
- `gp.py`: trees, terminals, compilation to rules_api Rules, variation and selection.
- `cells.py`: every cell's instances (rq3-gen-v5 / hetero / size-grid generator settings) in the snapshot, one
  episode, and the frozen references.
- `evolve.py`: one resumable GP run of an arm (`out/<arm>/run<k>/`: meta.json, gen_NNN.json, final.json).
- `score.py`: held-out scoring (`out/test/<arm>_run<k>/<cell>.jsonl`, `out/test/mddptect/`).
- `export.py`: final.json to a rules_api module (`rules/`).
- `analyze.py`: the table and the criteria (`analysis.out`, `summary.csv`), then the post hoc rows (`posthoc.csv`).
- `launch.sh`: the lab launcher.
- `dry_run.py`: the checks above.
- `make_snapshot.sh`, `code/`: env/ frozen at e31a7519 (STAMP). Every output records the code md5, and a resumed
  run refuses changed code.

## Decisions for the user (each with my proposal; all 12 approved as proposed on 2026-11-16)
1. **Arms and order.** b2 (random start, the gate and the standard baseline), then b2-seed, then het.
   *Proposal:* all three, about 5 h each on the 20 local slots. If compute is short, run b2 and b2-seed only: het
   matters only for Ch. 4's spread columns, where the law is already −6.6 to −16.1%.
2. **Tuning distribution of the b2 arms.** *Proposal:* c ~ U[1.25, 3.5], the final policy's own training range, so
   both methods learn from the same instances. The alternative is B2's c 1.75-2.5.
3. **Seeding.** *Proposal:* the 9 built-in pairs seed only the b2-seed arm, not the main one. A seeded GP is a local
   improver of the thesis's own rule; the baseline reviewers mean is the unseeded one. Report both.
4. **What is evolved.** *Proposal:* both halves (multi-tree), with the halves played separately in scoring. The
   alternative is the machine rule only, with MDD fixed: cheaper search, but a weaker baseline.
5. **GP parameters.** *Proposal:* as in the table (200 × 40 generations × 10 instances, 5 runs, 100 validation
   seeds). Cheaper option: 25 generations (−35%).
6. **Terminal set.** *Proposal:* as in the table, Unity-safe. It has no exp / if functions, no operation due dates,
   no per-AGV state, and no explicit spread or floor-size terminal (PMIN / PMEAN and WPA are the only floor-reading
   ones).
7. **Size floors in fitness.** *Proposal:* no. They are scored as held-out transfer. A size-trained arm
   (`base-gp-size`, fitness on m15 + m50 + m100, ~5× the cost) only if C2 leaves a gap the user wants closed.
8. **Lead number and pick.** *Proposal:* the family mean of the 5 runs leads, as for PPO. The pick (lowest
   validation ratio) is the single rule for Unity.
9. **Where to run.** *Proposal:* the local lab: `ref` once (~1 core-h), then one lab experiment per arm at 20 slots.
   The cluster is not needed.
10. **Unity check.** *Proposal:* only on rule N's conditions (G1 PASS and C1 "GP better", or the seeded case), as a
    separate experiment `eval-gp-unity` with its own criteria.
11. **Code snapshot.** *Proposal:* keep `code/env` at e31a7519. If env/ changes in a way the runs must see (e.g. the
    §10.2 twin sync touches `des_twin`), re-freeze with `make_snapshot.sh` and rerun `dry_run.py` before launch.
12. **Lab names.** *Proposal:* one results folder `results/base-gp` (one INDEX row) with the arms inside. The lab
    entries are `base-gp-ref`, `base-gp-b2`, `base-gp-seed` and `base-gp-het`, each with its `launch.sh` line and
    done-check above. The coordinating session's call.
