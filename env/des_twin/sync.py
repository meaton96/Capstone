"""State snapshots (des_state/1): a twin built from the Unity player's state at a re-plan boundary, and the same
snapshot taken from a twin (2026-11-16, twin-sync-poc; results/twin-sync-poc/README.md §1).

A snapshot is the plant's state at the top of orchestrator tick K, before any harvest: the state after every tick
before K, which is the state Twin.pause_at gives the planner. The player writes it with "-twinsync <seconds>"
(Logging/TwinStateExport.cs) at K_j = boundary_tick(warm-up + j x interval); `snapshot_of` takes it from a twin paused
at the same tick. Fields are Unity's own (JobData, PhysicalMachine, AGVController), so both sources share one schema:

  header    schema, instance, seed_index, j, tick K, time, warmup_end, t_sync
  exited    [[job id, exit time], ...]
  jobs      live jobs in arrival order: id, state (JobState name), op (CurrentOpIndex), done (CompletedOps), loc, target,
            agv (AssignedAgvId), pre_agv (PreDispatchedAgvId), since (StateEntryTime)
  machines  id, idle, job, start_tick, dur and remaining (float32), almost_fired, almost_flag, finished_flag, belts (job
            ids per incoming belt, IncomingBeltsInOrder), busy, down
  agvs      id, state (AGVState name), job (CurrentJobId), pre_job, source, target (-1: belt / none), drop_pos, pos, yaw,
            zone (currentZoneId), route (currentRoute[routeIndex:]), waiting (for a zone), at_pickup, at_dropoff,
            pickup_timer, dropoff_timer (float32), picked_flag, delivered_flag, delivered_job, delivered_machine,
            snap_penalty

`twin_from_snapshot` rebuilds what the twin schedules ahead from these fields:
  - a machine in process finishes K + f32_countdown(remaining) ticks on (its float32 countdown continued), almost-done
    the same way; a flag raised at tick K - 1 (finished, almost done) is an event at tick K;
  - an AGV on a leg drives from its pose along its remaining route (motion.plan_leg, free flow from where it is), then
    docks (handshake_done); one at its dock continues its handshake from the timer (motion.handshake_resume); one
    waiting at a pre-pickup dock has arrived (pre_arrive K - 1) with its current heading;
  - picked up / delivered at tick K - 1 (the flag raised): the milestone is at tick K, from the dock pose;
  - unrepresentable sub-states map to the nearest twin state and are counted (`twin.sync_stats`): an AGV waiting for a
    zone just drives on (free flow), one serving a stall-snap penalty becomes a returning AGV that reaches its bay
    when the penalty ends.
Machine and AGV failures, finite buffers and multi-tile floors are refused.

From a twin's own snapshot the rebuild is exact: the resumed twin continues event for event as the original
(env/tests/test_twin_sync.py, results/dev-twin-sync). From Unity's it is exact at 1 AGV (no contention) and the
free-flow continuation from the true state otherwise.
"""
import math

import numpy as np

from .engine import (EXITED, IN_TRANSIT, NEEDS_ROUTING, PROCESSING, QUEUED, WAITING_PICKUP, Twin, _OrdIdx)
from .motion import Leg, f32_countdown, handshake_done, handshake_progress, handshake_resume, heading, plan_leg

SCHEMA = "des_state/1"
JOB_STATES = ("NeedsRouting", "WaitingForPickup", "InTransit", "Queued", "Processing", "Exited")
AGV_STATES = ("Idle", "MovingToPickup", "MovingToDropoff", "ReturningToParking", "MovingToPrePickup")
f32 = np.float32


def boundary_tick(t, dt):
    """The tick Twin.pause_at(t) stops before: the first k with k x dt >= t - 1e-9 (the player computes the same,
    TwinStateExport.BoundaryTick)."""
    k = max(1, math.ceil((t - 1e-9) / dt))
    while k > 1 and (k - 1) * dt >= t - 1e-9:
        k -= 1
    while k * dt < t - 1e-9:
        k += 1
    return k


def _arrival_tick(job, dt):
    return max(1, math.ceil(job.arrival / dt - 1e-9))


# ── Export: the snapshot of a paused twin ─────────────────────────────────────────────────────────────────

def snapshot_of(tw, tick, **header):
    """@brief The des_state/1 snapshot of twin `tw` at the top of tick `tick` (no event of tw before it is pending).

    Use it at a pause (agent mode, Twin.pause_at(t) with tick = boundary_tick(t, dt)) or between ticks. Read-only."""
    K = int(tick)
    if tw.k >= K:
        raise ValueError(f"the twin has already processed tick {tw.k} >= {K}")
    if tw._heap and min(tw._heap) < K:
        raise ValueError(f"tick {min(tw._heap)} < {K} is still pending in the twin")
    if tw.fail is not None or tw.unc is not None:
        raise NotImplementedError("snapshots of twins with failures or the uncertainty layer are not supported")
    last = K - 1
    kin, dt = tw.kin, tw.dt
    snap = {"schema": SCHEMA, "tick": K, "time": K * dt, "source": "twin"}
    snap.update(header)
    snap["exited"] = [[j.id, j.exit_time] for j in tw.order if j.state == EXITED]
    snap["jobs"] = [{"id": j.id, "state": JOB_STATES[j.state], "op": j.cur_op, "done": j.completed_ops,
                     "loc": j.location, "target": j.target, "agv": j.assigned_agv, "pre_agv": j.pre_agv,
                     "since": j.since} for j in tw._live_d.values()]
    machines = []
    for m in tw.machines:
        d = {"id": m.id, "idle": bool(m.idle), "job": m.job, "start_tick": -1, "dur": 0.0, "remaining": 0.0,
             "almost_fired": False, "almost_flag": False, "finished_flag": False,
             "belts": [sorted(b[1]) for b in m.belts], "busy": m.busy, "down": bool(m.down)}
        if not m.idle:
            rem = f32_countdown(m.dur, dt, steps=K - m.start_tick)[1]
            d.update(start_tick=m.start_tick, dur=float(m.dur), remaining=float(rem),
                     almost_fired=m.almost_tick is None or m.almost_tick <= K, almost_flag=m.almost_tick == K,
                     finished_flag=m.finish_tick == K)
        machines.append(d)
    snap["machines"] = machines
    snap["agvs"] = [_agv_snapshot(tw, a, K, last, kin) for a in tw.agvs]
    return snap


def _agv_snapshot(tw, a, K, last, kin):
    handshake = float(f32(tw.floor.agv["handshake"]))
    d = {"id": a.id, "state": "Idle", "job": -1, "pre_job": -1, "source": -1, "target": -1, "drop_pos": None,
         "pos": list(a.pos), "yaw": float(a.yaw), "zone": a.zone, "route": [], "waiting": False,
         "at_pickup": False, "at_dropoff": False, "pickup_timer": handshake, "dropoff_timer": handshake,
         "picked_flag": False, "delivered_flag": False, "delivered_job": -1, "delivered_machine": -1,
         "snap_penalty": 0.0}

    def on_leg():
        x, z, yaw, zone, ri = a.leg.state_after(last, kin)
        d.update(pos=[x, z], yaw=float(yaw), zone=zone, route=list(a.leg.route[ri:]))

    def timer(hs):
        # hs = (yaw in, goal, first tick, align first[, timer at the first tick]); the 5th entry is set by a resumed
        # handshake (twin_from_snapshot), whose timer had already run down before the first tick
        yaw, count = handshake_progress(kin, *hs[:4], last)
        start = hs[4] if len(hs) > 4 else handshake
        return float(yaw), float(f32_countdown(start, tw.dt, steps=count)[1])

    st = a.state
    if st == "returning" and a.leg.arrive_tick <= last:          # reached its bay: idle (Twin._status, read-only)
        d.update(pos=list(a.leg.end_pos), yaw=float(a.leg.end_yaw),
                 zone=a.park_zone if tw.floor.data.get("parking_bayed") else -1)
        return d
    if st == "idle":
        return d
    if st == "returning":
        d["state"] = "ReturningToParking"
        on_leg()
        return d
    if st == "to_prepickup":
        d.update(state="MovingToPrePickup", pre_job=a.job, source=a.source)
        if a.pre_arrive <= last:
            d.update(at_pickup=True, pos=list(a.pos), yaw=float(a.pre_yaw), zone=a.zone)
        else:
            on_leg()
        return d
    tick, kind = a.milestone
    d.update(job=a.job, source=a.source, target=a.target, drop_pos=list(a.drop_pos) if a.drop_pos else None)
    if st == "to_pickup":
        if tick == K:                       # DoPickup at K - 1: MovingToDropoff with PickedUpFlag up
            d.update(state="MovingToDropoff", picked_flag=True, pos=list(a.pos), yaw=float(a.yaw), zone=a.zone)
        elif a.leg.arrive_tick <= last:     # at the pickup dock (handshake running, or re-armed at a finalize)
            yaw, t = timer(a.hs)
            d.update(state="MovingToPickup", at_pickup=True, pos=list(a.pos), yaw=yaw, pickup_timer=t, zone=a.zone)
        else:
            d["state"] = "MovingToPickup"
            on_leg()
        return d
    if st == "to_dropoff":
        if tick == K:                       # DoDropoff at K - 1: ReturningToParking with DeliveredFlag up (source and
            # target machine cleared, as DoDropoff does)
            d.update(state="ReturningToParking", job=-1, source=-1, target=-1, delivered_flag=True, delivered_job=a.job,
                     delivered_machine=a.target, pos=list(a.pos), yaw=float(a.yaw), zone=a.zone)
        elif a.leg.arrive_tick <= last:
            yaw, t = timer(a.hs)
            d.update(state="MovingToDropoff", at_dropoff=True, pos=list(a.pos), yaw=yaw, dropoff_timer=t, zone=a.zone)
        else:
            d["state"] = "MovingToDropoff"
            on_leg()
        return d
    raise ValueError(f"AGV {a.id}: unknown state {st!r}")


# ── Import: a twin resumed from a snapshot ────────────────────────────────────────────────────────────────

def twin_from_snapshot(floor, jobs_data, cfg, snap):
    """@brief A Twin (agent mode ready: call agent_decisions()) that resumes at the snapshot's tick.

    @param floor, jobs_data, cfg  as for Twin: the episode's floor, its full job list (des_jobs/1, the exact future)
                                  and configuration (warm-up, window, fleet schedule, rule parameters)
    @param snap                   a des_state/1 snapshot (player or snapshot_of)
    The twin's `sync_stats` counts what was mapped approximately (zone waits, snap penalties, timer mismatches)."""
    if snap.get("schema") != SCHEMA:
        raise ValueError(f"unsupported snapshot schema {snap.get('schema')!r}")
    if cfg.failures is not None or cfg.uncertainty is not None:
        raise NotImplementedError("twin_from_snapshot: failures and the uncertainty layer are not supported")
    if cfg.transport == "instant":
        raise NotImplementedError("twin_from_snapshot needs AGVs (transport geometric or kinematic)")
    tw = Twin(floor, jobs_data, cfg)
    K = int(snap["tick"])
    dt, kin = tw.dt, tw.kin
    stats = {"zone_waits": 0, "snap_penalties": 0, "timer_mismatch": 0, "down": 0}
    tw.sync_stats = stats

    # Jobs: the twin's arrival order (initial jobs in list order, then by (arrival, id)), arrived ones first.
    order = [j for j in tw.order] + list(tw.pending)
    live = {int(j["id"]): j for j in snap["jobs"]}
    exited = {int(e[0]): e[1] for e in snap["exited"]}
    arrived = set(live) | set(exited)
    n_arr = len(arrived)
    if {j.id for j in order[:n_arr]} != arrived:
        missing = sorted(arrived - {j.id for j in order})
        raise ValueError(f"snapshot tick {K}: the arrived jobs are not the first {n_arr} of the job list"
                         + (f" (unknown ids {missing[:5]})" if missing else ""))
    for j in order[n_arr:]:
        if _arrival_tick(j, dt) < K:
            raise ValueError(f"job {j.id} arrives at tick {_arrival_tick(j, dt)} < {K} but is not in the snapshot")
    tw.order, tw._live_d = [], {}
    tw._by_state = [_OrdIdx() for _ in range(6)]
    tw._queued_at = {m.id: _OrdIdx() for m in tw.machines}
    tw._load_at = {m.id: _OrdIdx() for m in tw.machines}
    tw._dispatchable = set()
    for job in order[:n_arr]:
        job.seq = len(tw.order)
        tw.order.append(job)
        job.ix_load = job.ix_queue = -1
        if job.id in exited:
            job.state, job.exit_time, job.location = EXITED, float(exited[job.id]), -1
            job.cur_op = job.completed_ops = job.total_ops
            continue
        s = live[job.id]
        job.state = JOB_STATES.index(s["state"])
        if job.state == EXITED:
            raise ValueError(f"job {job.id} is listed live in state Exited")
        job.cur_op, job.completed_ops = int(s["op"]), int(s["done"])
        job.location, job.target = int(s["loc"]), int(s["target"])
        job.assigned_agv, job.pre_agv = int(s["agv"]), int(s["pre_agv"])
        job.since = float(s["since"])
        job.exit_time = None
        if job.state in (QUEUED, PROCESSING) or (job.state in (WAITING_PICKUP, IN_TRANSIT) and job.target >= 0):
            job.op_rows = [{"job": job.id, "op": job.cur_op, "machine": job.location if job.state >= QUEUED
                            else job.target, "routed": None, "from": None, "queued": None, "start": None, "end": None}]
        tw._live_d[job.seq] = job
        tw._by_state[job.state].add(job)
        if job.state == QUEUED:
            job.ix_queue = job.location
            tw._queued_at[job.location].add(job)
        tw._index_load(job)
    tw.pending, tw.pending_i = order[n_arr:], 0

    # Clock: the last processed tick is K - 1; the event loop starts at K (Unity runs every tick, so a tick with
    # nothing to do is harmless, and K may hold a routing / assignment that only the arrivals or flags of K - 1 opened).
    tw.k, tw.now = K - 1, (K - 1) * dt
    tw._start_tick = K

    delivered = {int(a["delivered_job"]) for a in snap["agvs"] if a.get("delivered_flag")}
    lead = tw.lead
    for s in snap["machines"]:
        m = tw.mach[int(s["id"])]
        if s.get("down"):
            raise NotImplementedError(f"machine {m.id} is down: failures are not supported")
        for belt, ids in zip(m.belts, s["belts"]):
            belt[1].clear()
            belt[1].update(int(i) for i in ids if int(i) not in delivered)
        m.busy = float(s.get("busy", 0.0))
        if s["idle"]:
            continue
        rem = f32(s["remaining"])
        m.idle, m.job, m.dur = False, int(s["job"]), f32(s["dur"])
        m.start_tick = int(s["start_tick"])
        if m.start_tick < 0:
            # the player sends dur and remaining only: the decrements so far are the float32 countdown's steps from
            # dur down to remaining (the walk is strictly decreasing, so the first value <= remaining is it)
            m.start_tick = K - f32_countdown(m.dur, dt, until=float(rem))[0]
        m.proc_start = m.start_tick * dt
        if f32_countdown(m.dur, dt, steps=K - m.start_tick)[1] != rem:
            stats["timer_mismatch"] += 1                    # start tick / duration do not give the countdown
        m.finish_tick = K if s["finished_flag"] else K + max(1, f32_countdown(rem, dt, until=0.0)[0])
        if s["almost_flag"]:
            m.almost_tick = K
        elif s["almost_fired"]:
            m.almost_tick = None
        else:
            m.almost_tick = K + max(1, f32_countdown(rem, dt, until=lead)[0])
        for t in (m.finish_tick, m.almost_tick):
            if t is not None:
                tw._wake(t)
    for m in tw.machines:
        if m.idle and tw._queued_at[m.id].keys:
            tw._dispatchable.add(tw._mpos[m.id])

    by_id = {a.id: a for a in tw.agvs}
    for s in snap["agvs"]:
        a = by_id.get(int(s["id"]))
        if a is None:
            raise ValueError(f"AGV {s['id']} is not in the twin's fleet")
        _import_agv(tw, a, s, K, kin, stats)
    tw._wake(K)
    return tw


def _stub_leg(K, pos, yaw, zone, arrive_tick):
    leg = Leg(K, [], tuple(pos), float(yaw), zone, 0)
    leg.arrive_tick, leg.end_pos, leg.end_yaw, leg.end_zone = arrive_tick, tuple(pos), float(yaw), zone
    return leg


def _import_agv(tw, a, s, K, kin, stats):
    floor, dt = tw.floor, tw.dt
    pos, yaw, zone = (float(s["pos"][0]), float(s["pos"][1])), float(s["yaw"]), int(s["zone"])
    route = [int(z) for z in s["route"]]
    a.job = a.source = a.target = -1
    a.drop_pos = a.dock = a.milestone = a.leg = None
    a.pre_arrive, a.pre_yaw, a.hs = None, 0.0, None
    a.pos, a.yaw, a.zone = pos, yaw, zone
    a.idle_since = 0.0
    if s.get("waiting"):
        stats["zone_waits"] += 1
    st = s["state"]
    src = None if int(s["source"]) < 0 else tw.mach[int(s["source"])]

    def leg_to(final_pos, kind):
        if route:
            return plan_leg(kin, floor, K, pos, yaw, zone, route, final_pos, kind)
        return plan_leg(kin, floor, K, pos, yaw, zone, [], final_pos, kind)

    def drop_dock():
        if a.target >= 0:
            return floor.machine_dock(a.target, a.drop_pos)
        return floor.special_dock(floor.outgoing_key)

    if st == "Idle":
        a.state = "idle"
        return
    if st == "ReturningToParking" and s.get("delivered_flag"):
        jid = int(s["delivered_job"])
        a.state, a.job, a.target = "to_dropoff", jid, int(s["delivered_machine"])
        a.drop_pos = tuple(s["drop_pos"]) if s.get("drop_pos") else (tw._dropoff_pos(tw.mach[a.target]) if a.target >= 0
                                                                         else floor.outgoing_pos)
        a.dock = drop_dock()[1]
        a.milestone = (K, "dropoff")
        a.leg = _stub_leg(K, pos, yaw, zone, K - 1)
        tw.jobs[jid].assigned_agv = a.id
        tw._wake(K)
        return
    if st == "ReturningToParking":
        a.state = "returning"
        pen = float(s.get("snap_penalty", 0.0))
        if pen > 0.0:
            stats["snap_penalties"] += 1
            n = f32_countdown(pen, dt, until=0.0)[0]
            a.leg = _stub_leg(K, pos, yaw, zone, K + max(0, n - 1))
        else:
            a.leg = leg_to(a.park_pos, "park")
        return
    if st == "MovingToPrePickup":
        a.state, a.job, a.source, a.target = "to_prepickup", int(s["pre_job"]), int(s["source"]), -2
        _, a.dock = tw._pickup_dock(src)
        goal = heading(*a.dock.facing)
        if s.get("at_pickup"):
            a.pre_arrive, a.pre_yaw = K - 1, yaw
            a.leg = _stub_leg(K, pos, yaw, zone, K - 1)
        else:
            a.leg = leg_to(a.dock.approach, "dock")
            a.pre_arrive = a.leg.arrive_tick
            a.pre_yaw = kin.rotate(a.leg.end_yaw, goal)
            a.pos, a.zone = a.leg.end_pos, a.leg.end_zone
        tw.jobs[a.job].pre_agv = a.id
        return
    a.job, a.source, a.target = int(s["job"]), int(s["source"]), int(s["target"])
    a.drop_pos = tuple(s["drop_pos"]) if s.get("drop_pos") else (tw._dropoff_pos(tw.mach[a.target]) if a.target >= 0
                                                                     else floor.outgoing_pos)
    tw.jobs[a.job].assigned_agv = a.id
    if st == "MovingToDropoff" and s.get("picked_flag"):
        a.state = "to_pickup"
        _, a.dock = tw._pickup_dock(src)
        a.milestone = (K, "pickup")
        a.leg = _stub_leg(K, pos, yaw, zone, K - 1)
        tw._wake(K)
        return
    if st == "MovingToPickup":
        a.state = "to_pickup"
        _, a.dock = tw._pickup_dock(src)
        at, timer = s.get("at_pickup"), s.get("pickup_timer")
    elif st == "MovingToDropoff":
        a.state = "to_dropoff"
        a.dock = drop_dock()[1]
        at, timer = s.get("at_dropoff"), s.get("dropoff_timer")
    else:
        raise ValueError(f"AGV {a.id}: unknown state {st!r}")
    goal = heading(*a.dock.facing)
    if at:
        done, yaw2 = handshake_resume(kin, yaw, goal, K, f32(timer), dt)
        a.hs = (yaw, goal, K, False, f32(timer))
        a.leg = _stub_leg(K, pos, yaw, zone, K - 1)
    else:
        a.leg = leg_to(a.dock.approach, "dock")
        done, yaw2 = handshake_done(kin, a.leg.end_yaw, goal, a.leg.arrive_tick, True)
        a.hs = (a.leg.end_yaw, goal, a.leg.arrive_tick, True)
        a.pos, a.zone = a.leg.end_pos, a.leg.end_zone
    a.yaw = yaw2
    a.milestone = (done + 1, "pickup" if a.state == "to_pickup" else "dropoff")
    tw._wake(done + 1)


# ── Comparison ────────────────────────────────────────────────────────────────────────────────────────────

AGV_KEYS = ("state", "job", "pre_job", "source", "target", "zone", "route", "at_pickup", "at_dropoff",
            "picked_flag", "delivered_flag", "delivered_job", "delivered_machine")
MACHINE_KEYS = ("idle", "job", "almost_fired", "almost_flag", "finished_flag")
JOB_KEYS = ("state", "op", "done", "loc", "target", "agv", "pre_agv")


def compare_snapshots(a, b, pos_tol=1e-4, yaw_tol=1e-3, time_tol=1e-6, timers=True):
    """@brief Differences between two snapshots of one tick: a list of (what, a value, b value); [] = equal.

    Discrete fields must be equal; AGV poses within pos_tol (m) / yaw_tol (deg); machine remaining times and AGV
    timers within time_tol (s); belts as sets of job ids (a delivered-flag job is on Unity's belt but not yet the twin's,
    so it is left out of both), and no route for an AGV with a milestone flag raised (the twin plans that leg at K)."""
    out = []
    if a["tick"] != b["tick"]:
        return [("tick", a["tick"], b["tick"])]
    ea, eb = {e[0] for e in a["exited"]}, {e[0] for e in b["exited"]}
    if ea != eb:
        out.append(("exited", sorted(ea - eb)[:10], sorted(eb - ea)[:10]))
    ja, jb = {j["id"]: j for j in a["jobs"]}, {j["id"]: j for j in b["jobs"]}
    if set(ja) != set(jb):
        out.append(("live jobs", sorted(set(ja) - set(jb))[:10], sorted(set(jb) - set(ja))[:10]))
    for jid in sorted(set(ja) & set(jb)):
        for k in JOB_KEYS:
            if ja[jid][k] != jb[jid][k]:
                out.append((f"job {jid} {k}", ja[jid][k], jb[jid][k]))
    delivered = {x["delivered_job"] for s in (a, b) for x in s["agvs"] if x.get("delivered_flag")}
    ma, mb = {m["id"]: m for m in a["machines"]}, {m["id"]: m for m in b["machines"]}
    for mid in sorted(ma):
        x, y = ma[mid], mb.get(mid)
        if y is None:
            out.append((f"machine {mid}", "present", "missing"))
            continue
        for k in MACHINE_KEYS:
            if x[k] != y[k]:
                out.append((f"machine {mid} {k}", x[k], y[k]))
        if not x["idle"] and not y["idle"]:          # float32 values (the player writes them in shortest form)
            if abs(float(f32(x["remaining"])) - float(f32(y["remaining"]))) > time_tol:
                out.append((f"machine {mid} remaining", x["remaining"], y["remaining"]))
        bx = [set(v) - delivered for v in x["belts"]]
        by = [set(v) - delivered for v in y["belts"]]
        if bx != by:
            out.append((f"machine {mid} belts", [sorted(v) for v in bx], [sorted(v) for v in by]))
    va, vb = {v["id"]: v for v in a["agvs"]}, {v["id"]: v for v in b["agvs"]}
    for aid in sorted(va):
        x, y = va[aid], vb.get(aid)
        if y is None:
            out.append((f"agv {aid}", "present", "missing"))
            continue
        # a milestone flag raised at K - 1 (picked up / delivered): the twin plans the next leg at tick K, Unity has
        # sometimes planned it already, so the route is left out (the belts' one-tick offset; twin-sync-poc README §13)
        flag = any(v.get(f) for v in (x, y) for f in ("picked_flag", "delivered_flag"))
        for k in AGV_KEYS:
            if k == "route" and flag:
                continue
            if x.get(k) != y.get(k):
                out.append((f"agv {aid} {k}", x.get(k), y.get(k)))
        if math.dist(x["pos"], y["pos"]) > pos_tol:
            out.append((f"agv {aid} pos", x["pos"], y["pos"]))
        dyaw = abs((x["yaw"] - y["yaw"] + 180.0) % 360.0 - 180.0)
        if dyaw > yaw_tol:
            out.append((f"agv {aid} yaw", x["yaw"], y["yaw"]))
        if timers:                         # a timer only means something at its dock (Unity keeps stale values)
            for k, at in (("pickup_timer", "at_pickup"), ("dropoff_timer", "at_dropoff")):
                if (x.get(at) or y.get(at)) and abs(float(f32(x[k])) - float(f32(y[k]))) > time_tol:
                    out.append((f"agv {aid} {k}", x[k], y[k]))
    return out


def prediction_error(pred, real):
    """@brief How far a predicted snapshot (the twin's, one interval on) is from the plant's at the same tick: shares
    of live jobs whose (state, op, location, target) agree, operations completed in each, mean and max AGV position
    error, AGVs in the same state (twin-sync-poc README §2's one-interval prediction error)."""
    jp, jr = {j["id"]: j for j in pred["jobs"]}, {j["id"]: j for j in real["jobs"]}
    common = set(jp) & set(jr)
    same = sum(all(jp[i][k] == jr[i][k] for k in ("state", "op", "loc", "target")) for i in common)
    done_p = sum(j["done"] for j in pred["jobs"]) + sum(1 for _ in pred["exited"])
    done_r = sum(j["done"] for j in real["jobs"]) + sum(1 for _ in real["exited"])
    ap, ar = {v["id"]: v for v in pred["agvs"]}, {v["id"]: v for v in real["agvs"]}
    errs = [math.dist(ap[i]["pos"], ar[i]["pos"]) for i in ap if i in ar]
    return {"tick": real["tick"], "live_pred": len(jp), "live_real": len(jr), "live_common": len(common),
            "jobs_same": same, "jobs_same_share": same / len(common) if common else 1.0,
            "exited_pred": len(pred["exited"]), "exited_real": len(real["exited"]),
            "progress_pred": done_p, "progress_real": done_r,
            "agv_pos_err_mean": float(np.mean(errs)) if errs else 0.0, "agv_pos_err_max": max(errs, default=0.0),
            "agv_state_same": sum(ap[i]["state"] == ar[i]["state"] for i in ap if i in ar)}


__all__ = ["AGV_STATES", "JOB_STATES", "SCHEMA", "boundary_tick", "compare_snapshots", "prediction_error",
           "snapshot_of", "twin_from_snapshot"]
