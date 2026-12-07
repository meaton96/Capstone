# twin-sync-poc: the twin planner with Unity as the plant (2026-11-16)

Status: **done 2026-11-17 16:34 (lab, 1 h 55 min): G1 PASS, G2 FAIL (retention 0.48 < 0.50), G3 FAIL, so partial
transfer (§13).** The first analysis failed K3 on a comparator artifact. That was diagnosed, the comparator corrected
and the round trip recomputed on every saved snapshot (§13), and K3 then passes. The criteria are unchanged by the
correction, because the planner never reads the comparison. The design was approved by the user 11-16 ("Approve both":
all 9 decisions of §11 as proposed), and built and checked 11-16 (`../dev-twin-sync`). Plan
`docs/Plans/REMAINING_WORK_PLAN_2026-10-23.md` §10.2 (= §5 steps 1-2), kept on 11-16 as a proof of concept ("I think
the twin sync is still interesting PoC"), lower priority than the December chapters. Merged into main 11-17 (120efabe).

## Why
- Paper C's planner forks the running twin every Δ and picks the v5 pair for the next interval. Every result so far
  has the twin as both the planner's model and the plant (`../rq2-replan`, `../rq2-replan-axes`). On B2 with an exact
  forecast its window tardiness is 11.24% (Δ 300 s) and 11.37% (Δ 120 s) below MDD-PTECT's on seeds 0-39.
- Paper C's message is a twin kept in sync with a real floor, re-planning from the floor's present state. The PoC puts
  the Unity player in the floor's place: Unity is the plant, the twin is synced to it at every re-plan, and the
  planner's pair is what Unity plays next.
- The question for the gate: **does the planner keep most of its twin gain when the plant is Unity?**

## What already exists
- **Planner v2** (`env/des_twin/planner.py`): `pause_at(t)` stops the world twin at the re-plan time (the state after
  every tick before t), `branch.fork_map` forks one child per pair, each child plays the rest of the slot with the
  previous pair and then its pair to the window end, and the lowest window tardiness wins. Re-plans happen at
  warm-up + jΔ, switches at t0 + jΔ (t0 = the first agent decision).
- **Lockstep parity** (`env/des_twin/parity.py`): drives the player in RL mode and the twin with the same answers. At 1
  AGV every event and observation matches; with more AGVs the two drift apart after the first AGV conflict, so a
  lockstep twin alone cannot stay in sync at 7 AGVs.
- **Unity checks on B2** (`../eval-alpha-unity`, `../eval-v5-cmix-unity`): the same B2 instances as the twin runs
  (seed 0: twin MDD-PTECT 95,842 job-s in both `../rq2-replan` and `../eval-alpha-offset`). Unity's MDD-PTECT is
  +1.26% [−0.99, +3.18] above the twin's (n.s.). An episode takes about 3.5 min.
- **Twin-vs-Unity gap** (`../twin-gap-reg`): up to 15 AGVs the free-flow twin is within 2-4% of Unity's mean flow.
  On the transport-bound compound instance at 20-25 AGVs it is off by 38.9% on average (up to 924%). At 100 machines
  (`../eval-alpha-unity`, m100_r052) Unity's MDD-PTECT tardiness is +50% above the twin's (time in system +11.5%).

## 1. Sync: how Unity's state reaches the twin

### Options

| | A. Snapshot at each re-plan (proposed) | B. Event-driven shadow | C. Shadow + periodic resync |
|---|---|---|---|
| Unity side | exports its full state at each re-plan boundary tick | streams events (arrival, routing, AGV milestones, op start / end) | both |
| Twin side | builds a twin from the snapshot (a new resume path in the engine) | a "follow" mode in the engine: discrete events applied from outside, no own scheduling between them | both, plus reconciling drift |
| State at a re-plan | Unity's own, discrete fields exact, AGV poses exact | discrete fields exact; AGV progress mid-leg and handshake timers unknown (events carry no poses) | as A |
| Verification | at 1 AGV the snapshot twin must continue Unity to the tick (V2) | no reference to check the follow mode against | as A |
| Real-plant analogue | an MES and fleet-manager status query every Δ | an MES event bus | both |
| Build | about 1.5-2 weeks | about 3 weeks (engine follow mode), still needs poses from Unity | the most |

**Proposal: A, a full resync at every re-plan and no shadow in between.**
- The planner reads the twin only at re-plan times. A shadow kept between re-plans would change no decision.
- B cannot recover continuous state (an AGV halfway down an aisle, a handshake half done) from events. At a re-plan it
  would need A's snapshot anyway.
- Event-triggered re-planning, the one thing B enables, never beat periodic re-planning (`../rq2-replan` 1c).
- Every snapshot field is something a real floor reports: WIP status per job, machine status with the operation's
  start, AGV position and task. The exact remaining processing time is known, as at the planner's exact forecast
  level.
- For paper C's framing ("synced from floor events") the snapshot schema can later serve as the event payload
  (an event = the snapshot fields it changes). That is not part of the PoC.

### Timing
- Unity takes snapshot j at the first tick k_j = ⌈(warm-up + jΔ) / dt⌉ (integer ticks on both sides), at the top of
  `FactoryOrchestrator.TickEpisode`: after the tick counter moves and the episode-cap check, **before** any harvest.
  Machines and AGVs run after the orchestrator in a FixedUpdate, so this is the state after every tick before k_j,
  which is exactly the state `pause_at` gives the twin planner.
- j = 0 … n − 1 with n = round(window / Δ), as the twin planner re-plans.
- Unity does not wait at the boundary. The snapshot is queued and reaches Python with the next decision request (tick
  k' ≥ k_j). Python plans from the boundary state, and Unity waits for that decision's answer. Between k_j and k' no
  decision is made, so the pair is still decided before it is first used, as in the twin. If two boundaries pass
  without a decision, both snapshots arrive together and are planned in order.
- Compute latency is zero in sim time (Unity waits for the plan), as in every exact-forecast twin run. Axis 7
  (`../rq2-replan-axes` §19-20) covers latency.

### Transport
- A new side channel, `TwinSyncChannel` (Unity → Python), registered only with the launch flag `-twinsync <Δ>`. It
  follows the `-pyrules` `DecisionViewChannel` pattern: ML-Agents sends queued side-channel messages with the next
  step, so Python reads the snapshot with the decision it arrives with.
- Snapshot 0 of each episode also carries the floor (des_floor/1) and the job list (des_jobs/1), built by the existing
  `DesTwinExport` code. The twin then uses Unity's own floor and jobs, with no file written mid-episode. Python checks
  the jobs against `resolve_jobs(scenario)`, as parity does.
- Python appends every snapshot to the task output (`snapshots.jsonl.gz`) for the checks and the analysis.
- Sizes: B2 about 30-60 kB per snapshot (snapshot 0 about 200 kB); m100 about 0.3-1 MB. The 4 MiB gRPC limit holds.

### What a snapshot holds (schema des_state/1)

| block | fields (Unity source) | twin side |
|---|---|---|
| header | instance, seed index, j, tick k_j, sim time, warm-up end, t_sync | `Twin.k = k_j − 1`, `now` |
| arrived jobs | ids of exited jobs (with exit times) | the rest of des_jobs not live or exited = the pending (future) jobs |
| live jobs | id, state (the 5 JobStates), current op, completed ops, location, target, assigned AGV, pre-dispatched AGV, state entry time, routed / queued / start times of the current op | `Job` with its index entries; arrival order = `Job.seq` |
| machines | id, idle, active job, start tick, duration and `remainingTime` (float32), almost-done fired / raised, finished raised, job ids per incoming belt, busy seconds, health | `MachineRT`: finish and almost-done ticks from the float32 countdown, belts |
| AGVs | id, state (5 AGVStates), job, pre-dispatched job, source, target, drop-off position, pose (x, z, yaw), zone, remaining route and index, waiting for a zone, at the dock, handshake timer, picked-up / delivered raised, on duty, snap-penalty time left | `AgvRT` with a leg planned from the pose |

How the twin rebuilds what it schedules ahead (`des_twin/sync.py`, `twin_from_snapshot`):
- **A machine in process:** the finish and almost-done ticks continue Unity's float32 countdown from `remainingTime`
  (`f32_countdown`), so they are tick-exact. A flag raised at tick k − 1 and not yet harvested becomes an event at
  tick k.
- **An AGV on a leg:** `plan_leg` from the current pose along Unity's remaining route to the same dock or bay, then
  `handshake_done`. This is the free-flow continuation from where the AGV really is.
- **An AGV mid-handshake:** the remaining timer counts down while aligned (a small `handshake_resume` helper in
  `motion.py`).
- **An AGV waiting at a pre-pickup dock:** `to_prepickup` with its arrival tick in the past and its current yaw.
- **Picked-up / delivered raised at k − 1:** the milestone is at tick k, from the dock pose.
- **States the twin cannot represent:**
  - an AGV waiting for a zone continues free-flow from its pose (the congestion gap, §2);
  - an AGV serving a stall-snap penalty becomes a returning AGV that reaches its bay when the penalty ends.

  Both are counted in every snapshot and reported.
- **Refused (the PoC stops):** machine or AGV failures, finite buffers, multi-tile floors. B2 and m100_r052 have
  none of them.
- **Resume path in the engine:** a twin built from a snapshot starts its event loop at tick k_j, without the
  `_wake(1)` start and with every pending wake rebuilt. Fresh runs do not take this path and stay bit-identical.

## 2. What the twin does not model, and how the PoC treats it
- **Not modelled:**
  - AGV congestion (zone reservations, waits, the release protocol);
  - stall recovery and teleports;
  - Unity's visual job positions (observation only, irrelevant here).

  Failures are modelled but off on these floors.
- **Size of the gap:**
  - small on B2: MDD-PTECT +1.26% (n.s.). On floors of up to 50 machines trips run 2-8% longer than free flow, with
    zone waits under 3 s per leg (`../agv-ratio-unity`);
  - large where transport is dense: m100_r052 +50% tardiness, the compound floor at 20-25 AGVs +39% mean flow.
- **What the sync removes:** the twin never carries its own drift past a re-plan. Each plan starts from Unity's
  state, so the gap enters only through the children's forecast of the rest of the window.
- **What matters is a pair-dependent bias.** A uniform slowdown leaves the argmin over pairs unchanged. What can hurt
  is congestion that falls unevenly on the pairs (e.g. PTECT and PECT send jobs on different trips).
- **No correction in the PoC.** N1 (per-leg congestion delays fitted from Unity logs, §5 step 4) is the follow-up if
  the transport-bound step (§7) shows the gain collapsing.
- **The gap is measured** (reported, not gating):
  - **one-interval prediction error:** the chosen child records its state at the next boundary, compared field by
    field with Unity's snapshot j + 1 (jobs whose state, op and location agree; operations finished in the interval;
    AGV position error);
  - **planned vs realised:** the chosen tail's predicted window tardiness vs Unity's.

## 3. How the planner's pair reaches Unity
- **As the RL agent's two-head action.** The v5 pairs are exactly the RL heads ({SRT, MDD, ATC} × {PECT, PTECT}), so
  the planner answers each decision with `config.fixed_action(pair)`, the path every `--pdr` evaluation of a head pair
  takes. C# applies the rule.
- **The Python rule mode (`-pyrules`) is not used.** It is for rules outside the heads or a changed α, and it costs a
  view message per decision.
- **Episodes run through `evaluate.run_evaluation`** (frozen `code/` copy, as `../eval-alpha-unity`). The planner is a
  policy object holding the env, so episode rows, window tardiness and instance hashes are computed exactly as in
  every earlier Unity check.

## 4. The planner loop in Unity
At every Unity decision (sim time τ, on the tick grid):
1. **Read the queued snapshots.** For each one: build the twin, check it round-trips (V1), fork the 6 pairs from it.
   Each child plays the previous pair to the next switch time, then its pair to the window end, and reports window
   tardiness plus its state at the next boundary. Keep the best pair. Same prefix and switch semantics as
   `plan_episode`.
2. **Answer the decision** with schedule[⌊(τ − t0) / Δ⌋], t0 = Unity's first agent decision.

**Process layout.** Python hosts the ML-Agents gRPC server, and forking a process that runs gRPC threads is unsafe. The
planner therefore runs in its own worker process, started before the Unity env. It receives snapshots over a pipe,
forks the children itself and sends back the pair. Children run 6 at a time (`max_parallel` 6). The forks are
deterministic, so the choice is the same as a serial run.

## 5. Verification of the build (`../dev-twin-sync`, short runs)
- **V0, engine regression:** the test suite passes and fresh twin runs are bit-identical to the current engine (a
  dev-twin-speed-style exact check on stored outputs).
- **V1, round trip:** for every snapshot of the dev runs, the twin built from it exports the same snapshot (discrete
  fields equal, poses within 1e-4 m).
- **V2, completeness at 1 AGV:** at 1 AGV the twin reproduces Unity event for event (`twin-dock`). On a B2 instance at
  1 AGV under MDD-PTECT, the twin built from snapshot j and run to boundary j + 1 must equal Unity's snapshot j + 1
  (discrete fields equal, poses within 1e-3 m), for every j. A field missing from the snapshot fails here, to the
  tick.
- **V3, twin as the plant:** the sync planner driving a twin world through the same export / import path reproduces
  `../rq2-replan` exact-d300 and exact-d120 exactly (window tardiness and pair schedule) on seeds 0-2. This checks the
  import and the planner loop without Unity.
- **V4, delivery order:** each snapshot's tick ≤ the tick of the decision it arrives with, and j runs 0 … n − 1
  without gaps.
- **V5, player regression:** the new player with `-twinsync` off and on equals the current player
  (`22891261`) on B2 MDD-PTECT seeds 0-1 (window tardiness, decisions, jobs exited, makespan, instance hash) and on
  one failure-on cell. The export is read-only.
- **V6, end to end:** one planner-driven B2 episode (seed 0, Δ 300 s) completes: 72 re-plans, every decision answered
  from the schedule, episode row written, no deadlock / time-out / tick error.

## 6. The gate (`twin-sync-poc`, B2, 7 AGVs, exact forecast)
**Arms** (Unity, one task per arm × 10-seed chunk, each with its own player port):

| key | what plays |
|---|---|
| `pdr` | MDD-PTECT (C#, the reference every % is against) |
| `sync-d300` | the synced planner, Δ 300 s (B2's setting) |
| `sync-d120` | the synced planner, Δ 120 s (the guidance interval: 0.36 p̄ ≈ 130 s, on rq2-replan's grid) |
| `open-d300`, `open-d120` | no sync: the twin-only planner's pair schedule from `../rq2-replan` exact-d300 / exact-d120, played by slot from Unity's t0 |

- **Seeds:** 0-19 (proposed, §11 item 3; the plan said 10).
- **One player and flag set for every arm:** the new build with `-twinsync` on. Only the `sync` arms plan from the
  snapshots; the others ignore them.
- **Twin side (existing, same seeds):** `../rq2-replan` exact-d300 / exact-d120 and their MDD-PTECT.
  - Seeds 0-9: −15.17% / −16.49% pooled, better on 10 / 10.
  - Seeds 0-19: −11.93% / −13.31%, better on 20 / 20.
- **Metric:** window tardiness, % vs MDD-PTECT in the same simulator, pooled, 95% seed-bootstrap CI, better / worse,
  Wilcoxon ("significant" = two-sided p < 0.05). Retention = Unity % / twin % on the same seeds, joint seed-bootstrap
  CI.

**Checks** (all must pass before the criteria are read; otherwise fix and rerun):
- **K1:** `pdr` (new player, `-twinsync` on) equals `../eval-alpha-unity`'s `pdr` rows on every seed (window
  tardiness, decisions, jobs exited, makespan, instance hash).
- **K2:** V1-V5 passed on this build (`../dev-twin-sync`).
- **K3:** every planner episode made all n re-plans (72 / 180), every snapshot imported and round-tripped, the floor
  and jobs matched, and no episode had a deadlock, time-out or tick error.

**Criteria** (pre-declared, before any Unity result of the planner):
- **G1, the gain exists in Unity:** `sync-d300` is significantly better than MDD-PTECT in Unity.
- **G2, it keeps most of the twin gain:** `sync-d300` Unity % ≤ 0.5 × twin % on the same seeds (retention ≥ 50%,
  point estimate).
- **G3, at the guidance interval:** G1 and G2 hold for `sync-d120`.

**Reading:**
- **G1-G3 PASS:** the planner keeps most of its gain with Unity as the plant on B2. Paper C reports it as the
  proof-of-concept result. The transport-bound step (§7) is the user's call.
- **G1 PASS, G2 or G3 FAIL:** the gain carries but shrinks. Diagnose with the prediction error and the open-loop arms
  and report it as partial transfer. No further Unity work without the user.
- **G1 FAIL:** the gain does not carry. K2 has ruled out the sync code by then, so it is the plant gap or the
  per-simulator warm-up. Diagnose before anything else.

**Reported, not gating:**
- retention per interval with its CI;
- **the value of sync** (`sync` − `open`, paired, per Δ);
- Δ 120 vs Δ 300 in Unity;
- pair agreement per slot between Unity's planner and the twin-only planner;
- the one-interval prediction error and planned vs realised (§2);
- plan seconds per re-plan;
- MDD-PTECT Unity vs twin.

**Expectation** (a guess, not a criterion):
- Unity keeps 80-100% of the gain at both intervals, since B2's plant gap is about 1%.
- The open-loop arms may keep much of it too: the planner switches 6-8 times per window, following the load and
  fleet regimes, which are exogenous and the same in both simulators.
- If so, the value of sync on B2 is a few points. That is the honest reading for paper C, and it is why the
  transport-bound step is where sync should matter.

## 7. Optional, after the gate: one transport-bound floor (`twin-sync-m100`)
- **Floor:** m100_r052 (100 machines, 52 AGVs on duty, short blocks 26; the size grid's floor):
  - Unity's MDD-PTECT premium there is +50% tardiness (`../eval-alpha-unity`);
  - the twin-only planner's curve is known (`../rq2-replan-axes` axis 6: best at Δ 120 s, +4.55 points over
    plan-once, which is +0.7% over MDD-PTECT);
  - Unity already ran it for paper B.
- **Arms:** `sync-d120` and `open-d120` (schedules from `../rq2-replan-axes/out/size-m100-d120`); `pdr` reused from
  `../eval-alpha-unity` if the new player reproduces its seed 0, else rerun. 10 seeds.
- **Why not the 39% floor:** the compound instance at 20-25 AGVs has no due dates, no regimes and no twin planner
  baseline.
- **Criterion:** the same as G1 / G2 (vs the twin's gain on the same seeds, over MDD-PTECT). A FAIL there is the
  trigger for N1.
- **Runs only on the user's go after the gate.**

## 8. Code changes
**C#** (one player build, recorded in `linux_server/BUILD_NOTES.md`):
- `Simulation/Logging/TwinStateExport.cs` (new): the des_state/1 JSON (§1), reusing `DesTwinExport`'s floor and job
  builders (made internal).
- `Simulation/Channels/TwinSyncChannel.cs` (new), registered in `SideChannelRegistrar` only with `-twinsync`.
- `FactoryOrchestrator.cs`:
  - parse `-twinsync <Δ>`;
  - at the top of `TickEpisode` (after the cap check, before `HarvestFailureFlags`), export when the tick is the next
    boundary tick.

  Read-only.
- `AGVController.cs`, `PhysicalMachine.cs`: read-only accessors for the private fields the snapshot needs (route,
  route index, zone wait, dock flags, handshake timers, drop-off position, snap penalty; `remainingTime`,
  almost-done fired, belt contents).

**Python:**
- `env/des_twin/sync.py` (new): `twin_from_snapshot`, `snapshot_of(twin)` (the same schema from a twin, for V1 / V3),
  `compare_snapshots`.
- `env/des_twin/engine.py`: the resume entry (event loop from tick k_j, wakes rebuilt). `motion.py`:
  `handshake_resume`.
- `env/des_twin/sync_planner.py` (new): the planner worker process (§4) and `twin_plant_episode` (V3).
- `env/channels/channels.py`: `TwinSyncChannel`. `env/env_wrappers/unity_env.py`: `twin_sync=Δ` (flag, channel,
  `take_snapshots()`).
- `env/tests/test_twin_sync.py`: round trip and twin-plant equality on a small instance.
- `results/dev-twin-sync/` (V0-V6 scripts and outputs); `results/twin-sync-poc/` (`task.py`, `launch.sh`,
  `analyze.py`, `code/` = the frozen env with `STAMP`).

**Player rebuild:**
- Headless, from a copy of this worktree's `Capstone/` without `Library/` (`~/Documents/Github/CapstoneBuild-twinsync`),
  with the DOTNET polling variables and `LinuxServerBuild.BuildDev`, into this worktree's `linux_server/`.
- Grep the log for "Succeeded" and Player.log for "is missing", then a 300 s smoke episode.
- The build replaces `linux_server/` in the main checkout only when the coordinating session lands it, after V5, at a
  time no lab run uses the player. It runs locally; no cluster sync is needed.

## 9. Compute and wall time
**Build:** about 7-11 working days, i.e. 1.5-2 weeks.
- C# export and channel: 2-3 days.
- Python import, resume path and tests: 3-4 days.
- Rebuild and V0-V6: 1-2 days.
- Harness and dry run: 1-2 days.

**Measured inputs:**
- a B2 Unity episode ≈ 205-210 s;
- planning per B2 instance (serial) 213 s at Δ 300 and 548 s at Δ 120 (`../rq2-replan`, seeds 0-9);
- the forks run 6 at a time while Unity waits.

**Gate (B2):**

| | per seed | 10 seeds | 20 seeds (proposed) |
|---|---|---|---|
| player time, 5 arms | ≈ 18 min (+ ≈ 2 min of parallel planning) | ≈ 3.3 h | ≈ 6.7 h |
| core-hours (player ≈ 1.7 cores, planning serial-equivalent) | ≈ 0.8 | ≈ 8 | ≈ 16 |
| wall, one task per arm × chunk in parallel | | ≈ 1 h | ≈ 1-1.5 h |

Lab slots: 2 per `pdr` / `open` task and 4 per `sync` task (player + up to 6 short-lived forks). The gate fits in the
20 local slots.

**Optional m100_r052 (10 seeds):**
- Unity episode about 50-90 min; planning about 6,700 s serial per episode at Δ 120 (axis 6, seed 0), about 20-25 min
  with 6 forks;
- `sync-d120` about 45 core-h, `open-d120` about 17, `pdr` reused (or about 17);
- about 60-80 core-h, 5-8 h wall at 4 tasks in parallel.

## 10. Risks
- **Fork and gRPC in one process:** the planner runs in a separate worker process (§4).
- **A missed sub-state** (an AGV or machine detail the snapshot lacks): V2 catches it to the tick at 1 AGV before any
  gate run.
- **Unity sub-states the twin cannot represent** (zone waits, stall penalties): mapped as in §1, counted per snapshot.
  Frequent stall penalties on B2 would be a finding in themselves.
- **The new player changing other experiments:** V5 regression, and landing only after it passes.
- **Seed subsets:** the twin gain on seeds 0-9 (−15%) is larger than on 0-39 (−11%), so Unity is compared with the
  twin on the same seeds only.

## 11. Decisions for the user
1. **Sync method.** Proposed: a full snapshot at every re-plan boundary over a side channel, no shadow twin between
   re-plans (§1). Alternatives: B, an event-driven shadow (closer to paper C's "floor events" framing, about a week
   more, and it still needs snapshots for AGV positions); or C, a hybrid.
2. **Pair delivery.** Proposed: the RL two-head action (the v5 pairs are the heads); no Python rule mode (§3).
3. **Gate seeds.** Proposed: seeds 0-19 instead of the plan's 10. It costs about 8 more core-hours and about half an
   hour more wall time, and narrows the bootstrap CI on the retention ratio by about 30%. Seeds 0-9 are the fallback.
4. **Gate arms and criteria.** Proposed: arms `pdr`, `sync-d300`, `sync-d120`, `open-d300`, `open-d120`; criteria G1-G3
   with "most of the gain" = retention ≥ 50% (point estimate). The open-loop arms are reported, not gating.
   Alternatives: retention ≥ 2/3, or the CI's upper end ≥ 50%.
5. **Forecast error.** Proposed: no forecast-error arm in the gate. The twin gain at ±10 min arrivals is −2.7%,
   which 20 seeds cannot resolve into a retention. Alternative: add `sync-jit10-d300` (+~3 core-h at 20 seeds).
6. **Optional step.** Proposed: m100_r052 at Δ 120 s, 10 seeds, about 60-80 core-h, only after the gate passes and on
   your go (§7). Alternative: the compound floor at 20-25 AGVs (it has no due dates and no twin planner baseline, so
   it needs new twin runs first).
7. **Names.** Proposed: `dev-twin-sync` (build checks V0-V6), `twin-sync-poc` (the gate), `twin-sync-m100` (the
   optional step).
8. **Player.** Proposed: the `-twinsync` build replaces `linux_server/` after V5 shows it unchanged with the flag off
   and on. Local runs only; no cluster copy.
9. **Latency.** Proposed: zero compute latency (Unity waits for each plan), as in the twin-only exact runs; latency
   stays axis 7's question.

## 12. Built and set up (11-16)
**Build.** The design is built as written in §1-§4 and §8 (`../dev-twin-sync/README.md` lists every file). The player is
`linux_server/` Simulation.dll `5166fff3f2eada7ac7885e548338c6e8`; its notes are in `linux_server/BUILD_NOTES.md`.
Departures from the design:
- Unity sends each machine's float32 duration and remaining time; Python derives the operation's start tick from the
  countdown (exact, V1).
- A decision on the plant's first-decision tick counts as slot 0. Unity's float32 times can put the plant's t0 a hair
  after the twin's clock on that tick.
- The pdr and open arms run the player with `-twinsync 300` and ignore the snapshots. Every arm then runs the same
  build and flags (§6).
- The planner worker forks 3 children at a time by default (`--max-parallel`); the forks are deterministic.

**Checks (`../dev-twin-sync`).**
- V1 round trip: 1,003 Unity snapshots, all identical.
- V2 at 1 AGV: 927 / 927 intervals reproduce Unity's next snapshot.
- V3: the snapshot planner equals rq2-replan exactly on 3 / 3 runs.
- V4: delivery order, every run.
- V5: the B2 rows are identical with the flag off and on, and identical to the resume player; so is a failure-on cell.
- V6: one planner-driven B2 episode completes.

K2 of §6 is therefore met.

**Lab (for the coordinating session).** The gate needs this player in the main checkout's `linux_server/`. `launch.sh`
exports its md5, so `task.py` refuses any other player.
- launch: `results/twin-sync-poc/launch.sh 5 3` (from the repo root).
  - 5 tasks at a time, 3 planner forks per sync task.
  - The 10 tasks (5 arms × seeds 0-9 / 10-19) go costliest first.
  - Finished tasks are skipped, so a relaunch resumes.
  - The first launch freezes `env/` into `code/` (STAMP: git HEAD).
- done check: `results/twin-sync-poc/ALL_DONE` (written when all 10 `out/<arm>_s<seeds>/DONE` exist).
- analysis: `.venv/bin/python results/twin-sync-poc/analyze.py > results/twin-sync-poc/analysis.out` (checks K1 and
  K3, criteria G1-G3, the reported comparisons; `summary.csv`).
- slots: about 4 per sync task (player ≈ 1.7 cores + forks) and 2 per pdr / open task, so about 16 at W = 5.
- wall time:
  - unloaded about 1.5 h; the longest task, sync-d120 over 10 seeds, is about 10 × (3.5 + ~3) min;
  - under the 11-16 GP load (load ~45 on 32 cores) a B2 episode took 12-20 min, so allow 4-6 h.
- core-hours: about 16 (§9).

## 13. Results (2026-11-17)
Lab run 14:39-16:34, player 5166fff3, code frozen at 120efabe (`code/STAMP`), all 100 Unity episodes (5 arms × 20
seeds) finished. Output `analysis.out`, `summary.csv`, `k3_recheck.out`.

**Checks.**
- **K1 PASS:** `pdr` on the new player with `-twinsync` on equals `../eval-alpha-unity`'s rows on 20 / 20 seeds.
- **K2:** met (`../dev-twin-sync`, §12).
- **K3, first analysis FAIL; PASS after the comparator correction.**
  - The episodes were clean (no deadlock, time-out or tick error), all re-plans were made (72 / 180), the jobs and
    floor matched and there were no snapshot gaps.
  - The round trip differed on 6 of 5,040 re-plan snapshots, one in each of six episodes (`sync-d300` s2,
    `sync-d120` s9, s11-s14). Every difference is the same field: one AGV's `route` is set in Unity's snapshot and
    empty in the twin's re-export.
  - All six AGVs had a milestone flag raised at tick K − 1: three `picked_flag` in MovingToDropoff, and three
    `delivered_flag` in ReturningToParking. The import puts that milestone at tick K and plans the next leg there
    (`des_twin/sync.py` docstring), so the twin's state at K has no route yet. Unity had already planned the leg in
    the same frame. This is the one-tick offset the comparator already allows for on belts.
  - They are the only six AGV-snapshots with a flag raised among the 5,040, which is why V1's 1,003 dev snapshots
    never hit it.
- **Correction.** `k3_recheck.py` reruns the round trip on every saved snapshot.
  - It uses the frozen import and export that ran. The comparator leaves out `route` for an AGV with either flag
    raised, the same rule as the belts.
  - It also checks each left-out leg. In five cases the twin rebuilt from the snapshot and run one tick holds exactly
    Unity's route. In the sixth (`sync-d300` s2 j10, a returning AGV) both Unity and the twin make an agent decision
    at tick K, and the twin's AGV leaves on a new pickup. Unity's decisions.csv has the decision at that tick, but it
    does not record the AGV.
  - Result: 0 differences, and 6 / 6 left-out legs confirmed.
  - The recomputed original comparator reproduces the run's logged counts on every snapshot. The planner never reads
    the comparison, so a Unity rerun would repeat the episodes exactly; the recheck stands in for it.
  - The same rule is now in `env/des_twin/sync.py`'s `compare_snapshots` for later runs, and
    `env/tests/test_twin_sync.py` passes. This is a correction to a check made after the run; it is reported as such.

**Criteria** (% window tardiness vs MDD-PTECT in the same simulator, seeds 0-19):

| arm | Unity | twin (`../rq2-replan`, same seeds) | retention |
|---|---|---|---|
| sync-d300 | −5.69% [−9.87, −2.59], 18/2, p 0.001 | −11.93% [−15.46, −8.53], 20/0 | 0.48 [0.24, 0.80] |
| sync-d120 | −6.22% [−11.14, −2.70], 17/3, p 0.003 | −13.31% [−17.31, −9.58], 20/0 | 0.47 [0.22, 0.82] |

- **G1 PASS:** the synced planner is significantly better than MDD-PTECT in Unity at 300 s.
- **G2 FAIL:** retention 0.48 is just below the pre-declared 0.50 (point estimate). The CI [0.24, 0.80] spans the bar,
  so the data cannot tell 0.48 from 0.50.
- **G3 FAIL:** at 120 s the gain is significant (−6.22%, p 0.003), but retention is 0.47.
- **Reading (§6): G1 PASS, G2 or G3 FAIL, so the gain carries but shrinks: partial transfer.** No further Unity work
  (including `twin-sync-m100`, §7) without the user.

**Diagnosis** (the reading asks for the prediction error and the open-loop arms):
- **Sync is what carries the gain.** The open-loop arms play the twin-only planner's schedule in Unity without sync.
  They get −0.68% (300 s) and −0.90% (120 s), neither significant (p 0.43, 0.37). The value of sync, paired, is
  −5.05% [−7.64, −3.06] (18/2, p 6e-5) at 300 s and −5.36% [−9.42, −2.23] (17/3, p 7e-4) at 120 s. A schedule
  planned in the twin does not transfer; the planner closed on Unity's state does.
- **The reference rule transfers.** MDD-PTECT in Unity vs in the twin: −0.87% [−4.50, +2.14], 9/11, p 0.99. The plant
  gap on the rule is small, so the lost half is in the planner's choices, not in a biased baseline.
- **The forecast is accurate in aggregate.** One interval ahead, 98.6% (300 s) and 99.2% (120 s) of live jobs are in
  the predicted state. Mean AGV position error is 3.35 m and 2.25 m. Pooled realised / planned window tardiness is
  0.99 at the first re-plan, 0.98 a quarter in, and 1.00 at the last, for both intervals.
- **The choices differ.** The chosen pair agrees with the twin-only planner's in 52.2% (300 s) and 49.2% (120 s) of
  slots. The planner ranks six pairs whose forecast tails differ by a few percent. In Unity the trajectory after each
  snapshot drifts from the free-flow continuation (zone waits mapped approximately 115 and 260 times), so part of the
  ranking does not hold. This is a reading, not a measured decomposition.
- **Interval.** Unity 120 s vs 300 s: −0.55% [−3.25, +1.74], p 0.4. Re-planning more often does not buy a significant
  further gain in Unity on B2.
- **Compute.** 1.2 s mean per re-plan (max 3.1 s) with 3 forks, well inside a 120 s interval.

**What it means for paper C.** The planner keeps about half its twin gain with Unity as the plant: −5.7 to −6.2% vs
MDD-PTECT, significant at both intervals. That is stated as partial transfer, as pre-declared. The robust finding is
the value of sync: an open-loop twin schedule gains nothing in Unity (n.s.), while the same planner re-synced to
Unity's state every interval gains about 5 points. That supports the closed-loop design over plan-once.

