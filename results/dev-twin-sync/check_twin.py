"""
@file check_twin.py
@brief dev-twin-sync, the twin-only checks of the state snapshot (des_twin.sync) and the snapshot planner
       (des_twin.sync_planner); no Unity. See README.md.

  resume  <seed> <n> <pair> [random|events]
          Plays a B2 twin with <pair>, pauses n times (random times in the window, or exactly on upcoming AGV milestone /
          machine finish / almost-done ticks, where the raised-flag sub-states occur), and at each pause:
            V1  snapshot -> twin_from_snapshot -> snapshot again: identical (no tolerance);
            V0' the resumed twin and the original (forked) run to the end with <pair>: identical decision rows, job exit
                times and end time.
  plant   <seed> <interval> [max_parallel]
          V3: des_twin.sync_planner.twin_plant_episode (every re-plan through a snapshot and a rebuilt twin) on B2 with
          the exact forecast; must equal results/rq2-replan out/exact-d<interval>/s<seed>.json (window tardiness and the
          pair schedule).
Outputs go to stdout (the README quotes them); `run_all.sh` writes check_twin.out.
"""
import importlib.util
import json
import os
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("sim", REPO / "results/rq2-oracle-steady/sim.py")
sim = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(sim)                               # puts this checkout's env/ first on sys.path
import des_twin                                             # noqa: E402
assert str(REPO / "env") in des_twin.__file__, des_twin.__file__
from des_twin import TwinConfig, branch                     # noqa: E402
from des_twin.engine import Twin                            # noqa: E402
from des_twin.sync import boundary_tick, compare_snapshots, snapshot_of, twin_from_snapshot   # noqa: E402
from des_twin.sync_planner import twin_plant_episode        # noqa: E402

V5 = [f"{j}-{m}" for j in ("SRT", "MDD", "ATC") for m in ("PECT", "PTECT")]
## rq2-replan's outputs (results/ is not in git; a worktree reads them from the main checkout)
REPLAN = Path(os.environ.get("RQ2_REPLAN_OUT", str(REPO / "results/rq2-replan/out")))
if not REPLAN.exists():
    REPLAN = Path.home() / "Documents/Github/Capstone/results/rq2-replan/out"


def episode(seed):
    ep = sim.Episode("B2", seed)
    floor = sim.sig.floor()
    cfg = lambda: TwinConfig(rule=ep.warm_rule, transport="kinematic", warmup_seconds=ep.warmup,   # noqa: E731
                             episode_duration_seconds=ep.cfg["window"],
                             max_sim_seconds=ep.warmup + ep.cfg["window"] + 200000.0, agv_schedule=ep.sched)
    return ep, floor, cfg


def resume(seed, npts, pair, mode="random"):
    ep, floor, cfg = episode(seed)
    pair = tuple(pair.split("-"))

    def finish(tw, gen):
        try:
            gen.send(None)
            while True:
                gen.send(pair)
        except StopIteration:
            pass
        return {"exits": {j.id: j.exit_time for j in tw.jobs.values() if j.exit_time is not None},
                "rows": list(tw.decision_rows), "now": tw.now}

    rng = random.Random(seed)
    world = Twin(floor, ep.jobs, cfg())
    gen = world.agent_decisions()
    cover, bad, y = {}, 0, None
    times = sorted(ep.warmup + rng.uniform(0, ep.cfg["window"] - 600) for _ in range(npts))
    for i in range(npts):
        if mode == "events" and i > 0:
            ev = [a.milestone[0] for a in world.agvs if a.milestone] + \
                 [m.finish_tick for m in world.machines if m.finish_tick] + \
                 [m.almost_tick for m in world.machines if m.almost_tick]
            ev = [e for e in ev if e > world.k + 1]
            if not ev:
                break
            t = rng.choice(ev) * world.dt
        else:
            t = times[i]
        world.pause_at(t)
        y = gen.send(None if y is None or y.kind == "pause" else pair)
        while y.kind != "pause":
            y = gen.send(pair)
        K = boundary_tick(t, world.dt)
        snap = snapshot_of(world, K)
        for a in snap["agvs"]:
            flags = [k for k in ("at_pickup", "at_dropoff", "picked_flag", "delivered_flag") if a[k]]
            key = a["state"] + (":" + flags[0] if flags else "")
            cover[key] = cover.get(key, 0) + 1
        for m in snap["machines"]:
            for k in ("almost_flag", "finished_flag"):
                if m[k]:
                    cover["machine:" + k] = cover.get("machine:" + k, 0) + 1
        tw2 = twin_from_snapshot(floor, ep.jobs, cfg(), snap)
        d = compare_snapshots(snap, snapshot_of(tw2, K), pos_tol=0, yaw_tol=0, time_tol=0)
        n = len(world.decision_rows)
        rw = branch.fork_map(lambda _: finish(world, gen), [0])[0]
        r2 = finish(tw2, tw2.agent_decisions())
        good = not d and rw["exits"] == r2["exits"] and rw["rows"][n:] == r2["rows"] and rw["now"] == r2["now"]
        if not good:
            bad += 1
            print(f"  FAIL t={t:.2f} K={K}: round-trip {d[:3]}; exits equal {rw['exits'] == r2['exits']}; "
                  f"rows equal {rw['rows'][n:] == r2['rows']}")
    done = i + 1
    print(f"resume seed {seed} {'-'.join(pair)} {mode}: {done - bad}/{done} pauses exact (round trip and continuation); "
          f"sub-states covered {dict(sorted(cover.items()))}", flush=True)
    return bad == 0


def plant(seed, interval, max_parallel=1):
    ep, floor, cfg = episode(seed)
    t = time.time()
    res = twin_plant_episode(floor, ep.jobs, cfg(), V5, float(interval), ep.warmup, ep.cfg["window"],
                             max_parallel=max_parallel)
    ref = json.loads((REPLAN / f"exact-d{interval}" / f"s{seed}.json").read_text())
    same_real = res["real"] == ref["real"]
    same_sched = res["schedule"] == ref["schedule"]
    print(f"plant seed {seed} d{interval}: real {res['real']:.6f} vs rq2-replan {ref['real']:.6f} "
          f"({'equal' if same_real else 'DIFFERENT'}); schedule {'equal' if same_sched else 'DIFFERENT'} "
          f"({res['replans']} re-plans); round-trip differences {sum(res['roundtrip_diffs'])}; "
          f"{time.time() - t:.0f} s", flush=True)
    return same_real and same_sched and sum(res["roundtrip_diffs"]) == 0


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    if cmd == "resume":
        ok = resume(int(args[0]), int(args[1]), args[2], *(args[3:4] or ["random"]))
    elif cmd == "plant":
        ok = plant(int(args[0]), int(args[1]), *(int(a) for a in args[2:3]))
    else:
        raise SystemExit(f"unknown command {cmd}")
    sys.exit(0 if ok else 1)
