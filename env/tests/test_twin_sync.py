"""des_twin.sync (state snapshots) and des_twin.sync_planner (2026-11-16, twin-sync-poc). The B2 checks, including the
planner against results/rq2-replan and Unity's own snapshots, are results/dev-twin-sync (check_twin.py,
check_unity.py)."""
import json
import os
import random

import numpy as np
import pytest

from des_twin import Floor, TwinConfig
from des_twin import branch
from des_twin.engine import Twin
from des_twin.motion import Kinematics, f32_countdown, handshake_done, handshake_progress, handshake_resume
from des_twin.planner import plan_episode
from des_twin.sync import boundary_tick, compare_snapshots, snapshot_of, twin_from_snapshot
from des_twin.sync_planner import twin_plant_episode

pytestmark = pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
RUN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "des_twin", "convoy_agv3")
PAIR = ("SPT", "ECT")


def _inputs():
    with open(os.path.join(RUN, "des_floor.json")) as f:
        floor = Floor(json.load(f))
    with open(os.path.join(RUN, "des_jobs.json")) as f:
        jobs = json.load(f)
    return floor, jobs


def _cfg():
    return TwinConfig("SPT_ECT", warmup_seconds=50.0)


def _finish(tw, gen):
    try:
        gen.send(None)
        while True:
            gen.send(PAIR)
    except StopIteration:
        pass
    return {"exits": {j.id: j.exit_time for j in tw.jobs.values() if j.exit_time is not None},
            "rows": list(tw.decision_rows), "now": tw.now}


def test_boundary_tick_is_where_pause_at_stops():
    dt = 0.0199999921
    for t in (50.0, 1234.5678, 5700.0, 21600.0 + 3558.69):
        k = boundary_tick(t, dt)
        assert k * dt >= t - 1e-9 > (k - 1) * dt


def test_handshake_progress_and_resume_continue_handshake_done():
    floor, _ = _inputs()
    kin = Kinematics(floor.agv, floor.dt)
    hs = float(np.float32(floor.agv["handshake"]))
    for yaw, goal in ((10.0, 90.0), (0.0, 0.0), (350.0, 5.0)):
        done, end_yaw = handshake_done(kin, yaw, goal, 100, True)
        for last in range(100, done):
            y, count = handshake_progress(kin, yaw, goal, 100, True, last)
            timer = f32_countdown(hs, floor.dt, steps=count)[1]
            assert handshake_resume(kin, y, goal, last + 1, timer, floor.dt) == (done, end_yaw)


@pytest.mark.parametrize("mode", ["random", "events"])
def test_resumed_twin_continues_event_for_event(mode):
    floor, jobs = _inputs()
    world = Twin(floor, jobs, _cfg())
    gen = world.agent_decisions()
    rng = random.Random(1)
    y = None
    t = 60.0
    for i in range(25):
        if mode == "events" and i:
            ev = [a.milestone[0] for a in world.agvs if a.milestone] + \
                 [m.finish_tick for m in world.machines if m.finish_tick] + \
                 [m.almost_tick for m in world.machines if m.almost_tick]
            ev = [e for e in ev if e > world.k + 1]
            if not ev:
                break
            t = rng.choice(ev) * world.dt
        elif i:
            t = world.now + rng.uniform(5.0, 60.0)
        world.pause_at(t)
        try:
            y = gen.send(None if y is None or y.kind == "pause" else PAIR)
            while y.kind != "pause":
                y = gen.send(PAIR)
        except StopIteration:
            break
        K = boundary_tick(t, world.dt)
        snap = snapshot_of(world, K)
        tw2 = twin_from_snapshot(floor, jobs, _cfg(), snap)
        assert compare_snapshots(snap, snapshot_of(tw2, K), pos_tol=0, yaw_tol=0, time_tol=0) == []
        n = len(world.decision_rows)
        ref = branch.fork_map(lambda _: _finish(world, gen), [0])[0]
        got = _finish(tw2, tw2.agent_decisions())
        assert got["exits"] == ref["exits"] and got["rows"] == ref["rows"][n:] and got["now"] == ref["now"]


def test_snapshot_survives_json():
    floor, jobs = _inputs()
    world = Twin(floor, jobs, _cfg())
    gen = world.agent_decisions()
    world.pause_at(120.0)
    y = gen.send(None)
    while y.kind != "pause":
        y = gen.send(PAIR)
    K = boundary_tick(120.0, world.dt)
    snap = json.loads(json.dumps(snapshot_of(world, K)))
    tw2 = twin_from_snapshot(floor, jobs, _cfg(), snap)
    assert compare_snapshots(snap, snapshot_of(tw2, K)) == []


def test_twin_plant_equals_plan_episode():
    floor, jobs = _inputs()
    pairs = ["SPT-ECT", "LPT-ECT", "SRT-SMPT"]
    ref = plan_episode(Twin(floor, jobs, _cfg()), pairs, slot=60.0, warmup=50.0, window=300.0, plan_source=None)
    got = twin_plant_episode(floor, jobs, _cfg(), pairs, 60.0, 50.0, 300.0)
    assert got["schedule"] == ref["schedule"] and got["real"] == ref["real"] and got["planned"] == ref["planned"]
    assert sum(got["roundtrip_diffs"]) == 0
