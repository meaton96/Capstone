# dev-twin-sync: build and checks of the Unity → twin state sync (2026-11-16)

Status: **built and checked 11-16** on branch `claude/twin-sync-poc-0231de` (results below). It is the build half of
`../twin-sync-poc` (design approved by the user 11-16, "Approve both"; README §1-§5 and §8 there). This is a dev check,
not a reported experiment.

## What was built
**C# (player `linux_server/`, Simulation.dll `5166fff3f2eada7ac7885e548338c6e8`, BUILD_NOTES.md there):**
- `Logging/TwinStateExport.cs` (new): the des_state/1 snapshot JSON.
  - It covers jobs, machines (float32 countdown and the value it started from, almost-done fired, flags, belt
    contents) and AGVs (state, task, pose, remaining route, dock flags, handshake timers, picked-up / delivered flags,
    zone wait, snap penalty).
  - Snapshot 0 of an episode also carries the floor and the job list, built by `DesTwinExport`.
  - It also holds `BoundaryTick`, computed as `des_twin.sync.boundary_tick` does.
- `Channels/TwinSyncChannel.cs` (new): Unity → Python. It is registered only with `-twinsync <seconds>`.
- `FactoryOrchestrator.cs`: `ArmTwinSync` at episode start sets the boundary ticks at warm-up + j × interval, for
  j < round(window / interval). `WriteTwinSnapshot` runs at the top of `TickEpisode`, after the episode-cap check and
  before any harvest. Both are read-only.
- `AGVController.GetSyncState()`, `PhysicalMachine.RemainingTimeRaw / TotalDuration / AlmostDoneFired`: read-only
  accessors. `DesTwinExport.BuildFloor / BuildJobs` are now internal (unchanged).

**Python (env/):**
- `des_twin/sync.py` (new): `snapshot_of(twin, tick)`, `twin_from_snapshot(floor, jobs, cfg, snap)`,
  `compare_snapshots`, `prediction_error` and `boundary_tick`.
- `des_twin/engine.py`:
  - `Twin._start_tick`: the event loop of a resumed twin starts at the snapshot's tick. It is 1 for fresh twins.
  - The dock-handshake record `AgvRT.hs` is kept always (before, it was kept with failures only; it never changes an
    outcome).
- `des_twin/motion.py`: `handshake_progress` (export) and `handshake_resume` (import).
- `des_twin/sync_planner.py` (new):
  - `plan_snapshot`: one re-plan from a snapshot, plan_episode's slot rule.
  - `PlannerWorker`: the planner in a process forked before the Unity env exists, so no fork runs next to gRPC threads.
  - `twin_plant_episode`: the twin as the plant, every re-plan through a snapshot.
- `channels/channels.py`: `TwinSyncChannel`. `env_wrappers/unity_env.py`: `twin_sync=<seconds>` and
  `take_snapshots()`.
- `tests/test_twin_sync.py`: 6 tests on the convoy fixture.

**Harness:** `../twin-sync-poc/task.py` (arms pdr / sync-d<D> / open-d<D>, through `evaluate.run_evaluation`),
`launch.sh`, `analyze.py`.

## Checks
Scripts: `check_twin.py` (twin only), `check_unity.py` (on the snapshots of `../twin-sync-poc/task.py` runs),
`build.sh`. Outputs: `out/` (Unity runs, logs), `checks.out` (the lines quoted below).

All checks pass. Player Simulation.dll `5166fff3` (built from c18c2b2e); Python at the branch head, which adds fixes 2
and 3 below to c18c2b2e (Python only, no C# change).

| check | what | result |
|---|---|---|
| V0 engine | test suite; fresh twin runs unchanged | `pytest env/tests`: 449 passed (incl. `test_twin_sync.py` 6/6). Fresh B2 twins reproduce rq2-replan's frozen-code runs exactly (V3 world twin) |
| resume (twin) | pause a B2 twin, snapshot, rebuild, run both to the end with one pair | 440 / 440 pauses exact on seeds 0-4 (3 pairs; 200 at random times, 240 on event ticks): the rebuilt twin re-exports the identical snapshot, then runs event for event as the original (decision rows, job exit times, end time). The event-tick pauses cover picked-up and delivered flags and machine finished / almost-done flags |
| V3 twin as plant | `twin_plant_episode` (every re-plan through a snapshot) vs `../rq2-replan` exact | seed 0 d300: 81.378671 = 81.378671, 72-pair schedule equal; seed 0 d120: equal, 180 re-plans; seed 1 d300: 22.219750 = 22.219750, equal. 0 round-trip differences |
| V1 round trip (Unity) | every Unity snapshot → twin → snapshot_of | 1,003 / 1,003 identical (the V2, V2b and V6 runs). Machine start ticks derived from Unity's float32 countdown reproduce it exactly (0 mismatches) |
| V2 completeness, 1 AGV | twin from Unity's snapshot j, run with MDD-PTECT to boundary j + 1, compared with Unity's snapshot j + 1 | B2 jobs, 1 AGV, 2 h window, 300 s: 46 / 46 intervals (seeds 0-1). Dense: load × 0.25, 1 h, every 7.3 s: 881 / 881. Discrete fields equal; poses within 4.7e-5 m and 0.0044°; timers and remaining times exact |
| V4 delivery order | per episode j = 0 .. n - 1 without gaps, none after the decision it arrived with, jobs = the scenario's | pass in every run (72 / 72 at 300 s on full B2 windows; 24, 390 and 493 in the 1-AGV runs) |
| V5 player regression | MDD-PTECT rows vs the resume player (`22891261`, `../eval-alpha-unity` pdr rows) | B2 seeds 0-1, full window: identical with `-twinsync` off and on (window tardiness, decisions, jobs exited, makespan, instance hash); on vs off decisions.csv byte-identical. Failure-on cell (B2 jobs, failures on, 2 h, seed 0, 23 machine failures): new = old player, rows and decisions.csv identical |
| V6 end to end | one planner-driven B2 episode, `sync-d300`, seed 0 | completes: 1,713 decisions, 72 re-plans, every decision answered from the plan, 0 round-trip differences, no deadlock / time-out / tick error; 1.9 s per re-plan (3 forks), 139 s of planning, 661 s wall for the episode |

**Sub-states covered by Unity's snapshots.**
- The dense V2 and V6 runs cover idle, returning, both docks with the handshake running, pre-pickup driving and
  waiting at its dock, and zone waits (V6: 6, at 7 AGVs).
- A flag raised exactly on a boundary tick (picked up, delivered, machine finished, almost done) never occurred in
  Unity's snapshots: it needs an event on that one tick.
  - Its import is checked only through the twin's own snapshots (resume runs on event ticks, above), which use
    Unity's conventions: DoPickup / DoDropoff set the flag and the next state in the AGV's tick K − 1, and the
    orchestrator harvests at K.

**Found and fixed by the checks.**
1. *Twin export label* (resume runs). After a delivery Unity clears the AGV's source and target machine; the twin's
   own snapshot kept them. Fixed in `snapshot_of`. The continuations were already exact.
2. *Slot of the first decision* (V6, first attempt crashed).
   - Unity reports decision times as float32, so its t0 can lie up to about 1 ms after the twin's time for the
     same tick.
   - A twin child's decision on that tick got slot −1. It now counts as slot 0 (`sync_planner._tail`).
   - Twin-only runs never reach the clamp (t0 is the twin's own), so V3 is unchanged.
3. *Comparison tolerances.*
   - Unity writes float32 values in their shortest form, so remaining times and timers are compared as float32.
   - The step check's yaw tolerance is 0.01°. The twin heads toward floor geometry that `des_floor.json` rounds to
     1e-4 m, which on a short parking segment moves the heading by up to ~0.005°. Positions keep 1e-4 m; a tick is
     0.07 m.

**V6, read as orientation only (one seed, not a result).**
- Window tardiness: 80,669 job-s vs Unity MDD-PTECT's 94,388 on the same instance, −14.5% (the twin-only planner:
  −15.1% on this seed).
- The planner played 13 switches; its pair agrees with the twin-only planner's in 34 of 72 slots.
- One-interval prediction:
  - 98.8% of live jobs are in the predicted state, operation, location and target 300 s later (minimum 83%);
  - the AGV position error averages 4.2 m (max 40 m), since at 7 AGVs the free-flow AGVs drift within an interval;
  - the last re-plan's predicted window tardiness is 80,666 job-s, against 80,669 realised.

**Run times under load.** The GP baseline held the machine at load 40-48 on 32 cores. A B2 Unity episode took
12-20 min instead of the usual 3.5 min.

## Files
- `check_twin.py`, `check_unity.py`, `v2_detail.py`, `build.sh`.
- `out/`: the Unity runs (`v2_agv1`, `v2b_agv1_dense`, `v5_flag_on`, `v5_flag_off`, `v5_fail_old`, `v5_fail_new`,
  `v6_sync`), their logs, and `resume_final.out`.
- `run_checks.sh` → `checks.out`: reruns every offline check on the stored outputs and prints its summary lines.
