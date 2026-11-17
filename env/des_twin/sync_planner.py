"""Planner v2 re-planning from state snapshots (2026-11-16, twin-sync-poc; results/twin-sync-poc/README.md §4).

At re-plan j the plant (the Unity player, or a twin for the checks) hands over a des_state/1 snapshot of the state at
the boundary tick K_j = boundary_tick(warm-up + j x interval). `plan_snapshot` builds a twin from it
(des_twin.sync.twin_from_snapshot), forks one child per candidate pair (des_twin.branch), and scores each as
des_twin.planner.plan_episode does: the rest of the current slot with the pairs already chosen (switches at
t0 + k x interval), then the candidate to the window end, scored by window tardiness. The best pair is the plan for
slot j. The chosen child also returns its own snapshot at the next boundary, the twin's one-interval prediction of
the plant (des_twin.sync.prediction_error).

`PlannerWorker` runs this in a separate process. The Python side of the ML-Agents link hosts a gRPC server with its own
threads, and os.fork in a process with running gRPC threads is unsafe; the worker is forked before the Unity
environment is created and only ever forks its own children.

`twin_plant_episode` drives a twin world with this planner through the same snapshot path (snapshot_of -> import ->
plan). With an exact import it equals plan_episode / results/rq2-replan exactly (check V3, results/dev-twin-sync).
"""
import multiprocessing as mp
import time
import traceback

import numpy as np

from . import branch
from .engine import Twin
from .floor import Floor
from .planner import window_tardiness
from .sync import boundary_tick, compare_snapshots, snapshot_of, twin_from_snapshot


def _tail(tw, gen, prefix, pair, t0, slot, warmup, next_tick=None):
    """In a resumed twin (generator not started): the prefix's pair to the end of its slot, then `pair` to the window
    end. Returns (window tardiness, snapshot at next_tick or None). planner._play_tail's slot rule; a fork that reaches
    the window end without an agent decision scores the end state (rq2-replan's edge-case fix)."""
    pred = None
    if next_tick is not None:
        tw.pause_at(next_tick * tw.dt)
    try:
        y = gen.send(None)
        while True:
            if y.kind == "pause":
                if pred is None and next_tick is not None:
                    pred = snapshot_of(tw, next_tick)
                y = gen.send(None)
                continue
            if t0 is None:
                t0 = tw.now
            # slot of this decision; a decision on the plant's first-decision tick can come out a hair before the
            # plant's t0 (Unity reports times as float32), and belongs to slot 0
            kk = max(0, int((tw.now - t0) // slot))
            p = prefix[kk] if kk < len(prefix) else pair
            y = gen.send(tuple(p.split("-")))
    except StopIteration:
        pass
    return window_tardiness(tw, warmup if t0 is None else t0), pred


def plan_snapshot(floor, jobs_data, cfg, snap, pairs, prefix, t0, slot, warmup, next_tick=None, max_parallel=1,
                  timeout=None, roundtrip=True):
    """@brief One re-plan from a snapshot: (best pair, info).

    @param prefix     pairs chosen at re-plans 0 .. j - 1 (slot k plays prefix[k])
    @param t0         the plant's first agent decision time (None: the child's own, as plan_episode before it is known)
    @param next_tick  the next boundary tick (the chosen child's prediction is taken there); None: none
    info: tails (per pair), planned, plan_seconds, import_seconds, sync_stats, roundtrip (differences between the
    snapshot and the imported twin's own snapshot), pred (the chosen child's snapshot at next_tick)."""
    t_a = time.time()
    tw = twin_from_snapshot(floor, jobs_data, cfg, snap)
    diffs = compare_snapshots(snap, snapshot_of(tw, snap["tick"])) if roundtrip else None
    gen = tw.agent_decisions()
    t_b = time.time()

    def child(pair):
        return _tail(tw, gen, prefix, pair, t0, slot, warmup, next_tick)
    res = branch.fork_map(child, list(pairs), max_parallel=max_parallel, timeout=timeout)
    tails = [float(r[0]) for r in res]
    i = int(np.argmin(tails))
    return pairs[i], {"tails": tails, "planned": tails[i], "plan_seconds": time.time() - t_b,
                      "import_seconds": t_b - t_a, "sync_stats": dict(tw.sync_stats), "roundtrip": diffs,
                      "pred": res[i][1]}


# ── The twin as the plant (check V3) ─────────────────────────────────────────────────────────────────────

def twin_plant_episode(floor, jobs_data, cfg, pairs, slot, warmup, window, max_parallel=1):
    """@brief des_twin.planner.plan_episode with exact forecast, but every re-plan goes through a snapshot of the world
    twin and a twin rebuilt from it. Returns plan_episode's dict plus per re-plan round-trip differences."""
    tw = Twin(floor, jobs_data, cfg)
    n = int(round(window / slot))
    gen = tw.agent_decisions()
    schedule, planned, plan_s, roundtrips = [], [], [], []
    t0, k_next = None, 0
    tw.pause_at(warmup)
    try:
        y = gen.send(None)
        while True:
            if y.kind == "pause":
                t_plan = warmup + k_next * slot
                K = boundary_tick(t_plan, tw.dt)
                snap = snapshot_of(tw, K)
                pair, info = plan_snapshot(floor, jobs_data, cfg, snap, pairs, list(schedule), t0, slot, warmup,
                                           max_parallel=max_parallel)
                schedule.append(pair)
                planned.append(info["planned"])
                plan_s.append(info["plan_seconds"])
                roundtrips.append(len(info["roundtrip"]))
                k_next += 1
                if k_next < n:
                    tw.pause_at(warmup + k_next * slot)
                y = gen.send(None)
            else:
                if t0 is None:
                    t0 = tw.now
                kk = int((tw.now - t0) // slot)
                p = schedule[min(kk, len(schedule) - 1)]
                y = gen.send(tuple(p.split("-")))
    except StopIteration:
        pass
    return {"schedule": schedule, "planned": planned, "real": window_tardiness(tw, warmup if t0 is None else t0),
            "plan_seconds": plan_s, "t0": t0, "decisions": tw.decisions, "replans": len(schedule),
            "roundtrip_diffs": roundtrips}


# ── Worker process (Unity as the plant) ──────────────────────────────────────────────────────────────────

def _worker(conn):
    from .engine import TwinConfig
    floor = jobs = cfg = None
    while True:
        msg = conn.recv()
        try:
            kind = msg[0]
            if kind == "stop":
                conn.send(("ok", None))
                return
            if kind == "episode":
                _, floor_data, jobs, cfg_kw = msg
                floor = Floor(floor_data)
                cfg = TwinConfig(**cfg_kw)
                conn.send(("ok", None))
            elif kind == "plan":
                _, snap, kw = msg
                conn.send(("ok", plan_snapshot(floor, jobs, cfg, snap, **kw)))
            else:
                raise ValueError(f"unknown message {kind!r}")
        except Exception:                                     # noqa: BLE001 (reported to the caller)
            conn.send(("error", traceback.format_exc()))


class PlannerWorker:
    """@brief The planner in its own process (forked now, before any gRPC thread exists in this one).

    @code{.py}
    pw = PlannerWorker()                       # before UnitySchedulingEnv(...)
    pw.episode(floor_data, jobs_data, dict(rule=..., warmup_seconds=..., ...))
    pair, info = pw.plan(snap, pairs=..., prefix=..., t0=..., slot=..., warmup=..., next_tick=..., max_parallel=6)
    pw.close()
    @endcode"""

    def __init__(self):
        ctx = mp.get_context("fork")
        self._conn, child = ctx.Pipe()
        self._proc = ctx.Process(target=_worker, args=(child,), daemon=True)
        self._proc.start()
        child.close()

    def _call(self, msg):
        self._conn.send(msg)
        status, value = self._conn.recv()
        if status != "ok":
            raise RuntimeError(f"planner worker failed:\n{value}")
        return value

    def episode(self, floor_data, jobs_data, cfg_kwargs):
        return self._call(("episode", floor_data, jobs_data, cfg_kwargs))

    def plan(self, snap, **kw):
        return self._call(("plan", snap, kw))

    def close(self):
        if self._proc.is_alive():
            try:
                self._call(("stop",))
            except (EOFError, OSError, RuntimeError):
                pass
            self._proc.join(10)
            if self._proc.is_alive():
                self._proc.kill()


__all__ = ["PlannerWorker", "plan_snapshot", "twin_plant_episode"]
