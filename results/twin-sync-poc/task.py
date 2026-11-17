"""
@file task.py
@brief twin-sync-poc (2026-11-16, approved by the user 11-16 "Approve both"): one Unity task of the twin sync proof of
       concept (README.md). The Unity player is the plant. It exports its state at every re-plan boundary
       (-twinsync <interval>, des_state/1 snapshots over TwinSyncChannel), and the twin planner (planner v2: fork,
       roll each v5 pair out to the window end, keep the best) re-plans from that state. The chosen pair goes to
       Unity as the RL two-head action.

Arms (one policy per task, B2, 7 AGVs, exact forecast; every arm runs the -twinsync player with the flag on):
  pdr              MDD-PTECT (C#), the reference
  sync-d<D>        the synced planner, interval D s
  open-d<D>        no sync: results/rq2-replan exact-d<D>'s twin-only pair schedule, played by slot from Unity's t0
Episodes run through evaluate.run_evaluation (the frozen code/ copy, or this checkout's env/ for dev runs), so the
episode rows equal every earlier Unity check's. The planner runs in a worker process forked before the Unity
environment exists (des_twin.sync_planner.PlannerWorker: no os.fork in a process with gRPC threads).
Output: out/<arm>_s<a>-<b>/ (episodes.csv, decisions.csv, eval.out, Player.log, cond.json, plan_s<seed>.json,
snapshots_s<seed>.jsonl.gz for sync arms, DONE). A task whose DONE exists is skipped; an unfinished one is wiped
and rerun. Each task has its own player port (worker id from its index in tasks()).
@par Usage (from the repo root)
@code{.sh}
.venv/bin/python results/twin-sync-poc/task.py list
.venv/bin/python results/twin-sync-poc/task.py sync-d300 0-9
# dev checks (results/dev-twin-sync): scratch output, any seeds, other fleets / windows, snapshots kept for every arm
.venv/bin/python results/twin-sync-poc/task.py pdr 0-0 --out-root <dir> --agvs 1 --window 3600 --keep-snapshots
@endcode
"""
import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent
REPO = HERE.parents[1]
PLAYER = REPO / "linux_server" / "capstone.x86_64"
## @brief The -twinsync player (dev-twin-sync); refused otherwise (set after the build, see BUILD_NOTES.md).
PLAYER_MD5 = os.environ.get("TWIN_SYNC_PLAYER_MD5", "")
## B2 exactly as results/rq3-gen-v5/run_task.py CONDITIONS["base"] (checked in main())
B2 = {"failure_probability": 0.0, "due_date_allowance_range": [1.75, 2.5], "regime_block_seconds": 5400,
      "horizon_seconds": 30600,
      "load_mix": [{"name": "normal", "utilization": [0.6, 1.2], "weight": 2},
                   {"name": "surge", "utilization": [1.0, 1.6]},
                   {"name": "short", "utilization": [0.6, 1.2], "agv_count": 2}]}
WINDOW = 21600.0
V5 = [f"{j}-{m}" for j in ("SRT", "MDD", "ATC") for m in ("PECT", "PTECT")]
ARMS = ["pdr", "sync-d300", "sync-d120", "open-d300", "open-d120"]
CHUNKS = ["0-9", "10-19"]
BASE_WORKER_ID = 600
TIMEOUT_WAIT = 3600               # mlagents' wait for the player: random warm-ups run with no exchange
REPLAN = REPO / "results" / "rq2-replan" / "out"
if not REPLAN.exists():           # a worktree (results/ is not in git): the main checkout's
    REPLAN = Path.home() / "Documents/Github/Capstone/results/rq2-replan/out"


def b2_reference():
    """results/rq3-gen-v5/run_task.py's B2 dict (the instances of every B2 Unity check), read without importing it."""
    import ast
    path = R / "rq3-gen-v5" / "run_task.py"
    if not path.exists():
        return None
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "B2" for t in node.targets):
            return ast.literal_eval(node.value)
    return None


def tasks():
    """Every (arm, seeds), costliest first. The index fixes the task's player port."""
    order = ["sync-d120", "sync-d300", "open-d120", "open-d300", "pdr"]
    return [(a, ch) for a in order for ch in CHUNKS]


def worker_id(arm, seeds):
    return BASE_WORKER_ID + tasks().index((arm, seeds))


def port_free(port):
    """True if nothing listens on @p port (gRPC binds with SO_REUSEPORT: two processes on one port both start and
    their players can cross-connect; memory unity-grpc-port-reuse)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def parse_arm(arm):
    if arm == "pdr":
        return "pdr", None
    mode, d = arm.split("-d")
    if mode not in ("sync", "open"):
        raise ValueError(arm)
    return mode, float(d)


class SyncPolicy:
    """@brief evaluate.py policy: (job head, machine head) per decision for one arm. Bound to the env, the scenario
    generator and the schedule by the run_evaluation wrapper in main(); reads the snapshots that arrive with each
    decision and plans from them (sync), plays a stored schedule (open), or MDD-PTECT (pdr)."""

    kind = "planner"
    last_probs = None

    def __init__(self, arm, out, worker=None, max_parallel=3, keep_snapshots=False, window=WINDOW):
        from config import fixed_action
        from des_twin.sync import boundary_tick
        self._fixed_action, self._boundary_tick = fixed_action, boundary_tick
        self.arm, self.out, self.worker, self.max_parallel = arm, Path(out), worker, max_parallel
        self.mode, self.interval = parse_arm(arm)
        self.name = "MDD-PTECT" if arm == "pdr" else arm
        self.keep = keep_snapshots or self.mode == "sync"
        self.window = window
        self.env = self.gen = self.schedule_list = None
        self.ep = None
        self.n_interval = None if self.interval is None else int(round(window / self.interval))

    def bind(self, env, scenario_generator, schedule):
        self.env, self.gen, self.schedule_list = env, scenario_generator, schedule

    # ── episodes ──
    def _open(self, idx):
        from des_twin.scenario import agv_schedule, episode_settings, ptime_settings
        seed = self.schedule_list[idx][1]
        sc = self.gen(seed)
        warmup, cap, warm_rule = episode_settings(sc)
        self.ep = {"seed": seed, "index": idx, "warmup": warmup, "cap": cap, "warm_rule": warm_rule, "t0": None,
                   "schedule": [], "replans": [], "snap_ticks": [], "stale": 0, "decisions": 0, "gaps": [],
                   "jobs_match": None, "floor_check": None, "pred_err": [], "wall_start": time.time(),
                   "plan_seconds": 0.0}
        self._sc = sc
        self._cfg_kw = dict(rule=warm_rule, transport="kinematic", warmup_seconds=warmup,
                            episode_duration_seconds=cap, max_sim_seconds=warmup + cap + 200000.0,
                            agv_schedule=agv_schedule(sc), routing_trigger=sc.get("routingTrigger"),
                            **ptime_settings(sc))
        self.ep["cfg"] = json.loads(json.dumps(self._cfg_kw))    # the twin's TwinConfig (checks rebuild twins from it)
        self._pred = None
        self._snap_file = gzip.open(self.out / f"snapshots_s{seed}.jsonl.gz", "wt") if self.keep else None
        self._open_sched = None
        if self.mode == "open":
            ref = json.loads((REPLAN / f"exact-d{int(self.interval)}" / f"s{seed}.json").read_text())
            self._open_sched = ref["schedule"]

    def close(self):
        if self.ep is None:
            return
        ep, self.ep = self.ep, None
        if self._snap_file is not None:
            self._snap_file.close()
        ep["wall_seconds"] = time.time() - ep.pop("wall_start")
        (self.out / f"plan_s{ep['seed']}.json").write_text(json.dumps(ep))

    # ── decisions ──
    def __call__(self, obs):
        m = self.env.current_metrics
        idx, tau = int(m.episode_seed_index), float(m.sim_time)
        snaps = self.env.take_snapshots()
        if self.ep is None or idx != self.ep["index"]:
            self.close()
            self._open(idx)
        ep = self.ep
        ep["decisions"] += 1
        if ep["t0"] is None:
            ep["t0"] = tau                      # the first agent decision of the episode
        for s in snaps:
            if s.get("seed_index") != idx:
                ep["stale"] += 1                # the start-up episode's, or the last boundary of the one before
                continue
            self._snapshot(s, tau)
        if self.mode == "pdr":
            pair = "MDD-PTECT"
        else:
            kk = int((tau - ep["t0"]) // self.interval)
            sched = ep["schedule"] if self.mode == "sync" else self._open_sched
            if not sched:
                raise RuntimeError(f"seed {ep['seed']}: a decision at {tau:.2f} s with no plan yet")
            pair = sched[min(kk, len(sched) - 1)]
        return self._fixed_action(pair)

    def _snapshot(self, s, tau):
        ep = self.ep
        j = int(s["j"])
        if self._snap_file is not None:
            self._snap_file.write(json.dumps(s) + "\n")
        ep["snap_ticks"].append([j, int(s["tick"]), tau])
        if j != len(ep["snap_ticks"]) - 1:
            ep["gaps"].append(j)
        if j == 0:
            self._check_floor_and_jobs(s)
        if self.mode != "sync":
            return
        if j == 0:
            self.worker.episode(s["floor"], s["jobs_data"], self._cfg_kw)
        if j != len(ep["schedule"]):
            raise RuntimeError(f"seed {ep['seed']}: snapshot {j} arrived with {len(ep['schedule'])} re-plans done")
        if self._pred is not None:
            from des_twin.sync import prediction_error
            ep["pred_err"].append(prediction_error(self._pred, s))
        nxt = None
        if j + 1 < self.n_interval:
            nxt = self._boundary_tick(ep["warmup"] + (j + 1) * self.interval, self._dt)
        pair, info = self.worker.plan(s, pairs=V5, prefix=list(ep["schedule"]), t0=ep["t0"], slot=self.interval,
                                      warmup=ep["warmup"], next_tick=nxt, max_parallel=self.max_parallel)
        self._pred = info.pop("pred")
        rt = info.pop("roundtrip")
        info["roundtrip_n"] = len(rt)
        info["roundtrip_first"] = [list(map(str, d)) for d in rt[:5]]
        info.update(j=j, tick=int(s["tick"]), pair=pair)
        ep["schedule"].append(pair)
        ep["replans"].append(info)
        ep["plan_seconds"] += info["plan_seconds"] + info["import_seconds"]

    def _check_floor_and_jobs(self, s):
        """Snapshot 0 carries Unity's floor and job list: the jobs must be the scenario's (as des_twin.parity checks)."""
        import numpy as np
        from des_twin.floor import Floor
        from des_twin.scenario import resolve_jobs
        floor = Floor(s["floor"])
        self._dt = floor.dt

        def key(j):
            due = j.get("due")
            return (j["id"], np.float32(j["arrival"]), None if due is None else np.float32(due),
                    [[(m, np.float32(d)) for m, d in o["eligible"]] for o in j["ops"]])
        mine = resolve_jobs(self._sc, floor)
        self.ep["jobs_match"] = [key(j) for j in mine["jobs"]] == [key(j) for j in s["jobs_data"]["jobs"]]
        self.ep["floor_check"] = {"agvs": len(floor.agvs), "machines": len(floor.machines), "dt": floor.dt,
                                  "instance": s["floor"].get("instance")}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("seeds")
    ap.add_argument("--out-root", default=str(HERE / "out"), help="parent of <arm>_s<seeds>/ (dry runs elsewhere)")
    ap.add_argument("--code", default=None, help="env/ to run (default: code/env if present, else the checkout's)")
    ap.add_argument("--player", default=str(PLAYER))
    ap.add_argument("--max-parallel", type=int, default=3, help="planner forks at once")
    ap.add_argument("--agvs", type=int, default=None, help="dev checks: fleet override (evaluate --agvs)")
    ap.add_argument("--window", type=float, default=WINDOW, help="dev checks: window (s)")
    ap.add_argument("--keep-snapshots", action="store_true", help="keep snapshots for every arm (dev checks)")
    ap.add_argument("--no-fleet-schedule", action="store_true",
                    help="dev checks: drop the scenario's agvSchedule (B2's short-fleet blocks), e.g. with --agvs 1")
    ap.add_argument("--no-sync-flag", action="store_true", help="dev check V5: launch without -twinsync (pdr only)")
    ap.add_argument("--sync-interval", type=float, default=None,
                    help="dev checks: the -twinsync interval of a pdr / open arm (default 300 s)")
    ap.add_argument("--load-scale", type=float, default=None,
                    help="dev checks: B2 with every utilization range x this (as rq3-gen-v5's scaled_load)")
    ap.add_argument("--worker-id", type=int, default=None)
    a = ap.parse_args(argv)
    mode, interval = parse_arm(a.arm)
    out = Path(a.out_root).resolve() / f"{a.arm}_s{a.seeds}"
    gate = Path(a.out_root).resolve() == (HERE / "out").resolve()
    if gate and ((a.arm, a.seeds) not in tasks() or a.agvs is not None or a.window != WINDOW or a.no_sync_flag
                 or a.no_fleet_schedule or a.sync_interval is not None or a.load_scale is not None):
        ap.error("the gate output (out/) takes only the task list's (arm, seeds) at the B2 settings")
    if (out / "DONE").exists():
        print(f"{out.name}: done, skipped")
        return
    player = Path(a.player)
    md5 = hashlib.md5((player.parent / "capstone_Data" / "Managed" / "Simulation.dll").read_bytes()).hexdigest()
    if PLAYER_MD5 and md5 != PLAYER_MD5:
        raise SystemExit(f"{player.parent}/ Simulation.dll is {md5}, not {PLAYER_MD5}")
    if a.no_sync_flag and mode != "pdr":
        ap.error("--no-sync-flag is for the pdr arm only")
    code = Path(a.code) if a.code else (HERE / "code" / "env" if (HERE / "code" / "env").exists() else REPO / "env")
    sys.path.insert(0, str(code))
    import config  # noqa: F401
    import des_twin
    import evaluate
    import env_wrappers.unity_env as ue
    from des_twin.sync_planner import PlannerWorker
    for mod in (config, des_twin, evaluate, ue):
        if not Path(mod.__file__).resolve().is_relative_to(code.resolve()):
            raise SystemExit(f"imported the wrong code: {mod.__file__} (expected under {code})")
    if b2_reference() not in (None, B2):
        raise SystemExit("B2 here no longer matches results/rq3-gen-v5/run_task.py")
    wid = a.worker_id if a.worker_id is not None else (worker_id(a.arm, a.seeds) if gate
                                                        else BASE_WORKER_ID + 100 + os.getpid() % 3000)
    if not port_free(5005 + wid):
        raise SystemExit(f"port {5005 + wid} (worker id {wid}) is in use: another evaluation holds it")
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    worker = PlannerWorker() if mode == "sync" else None          # forked before any gRPC thread exists
    policy = SyncPolicy(a.arm, out, worker, a.max_parallel, a.keep_snapshots, a.window)

    if a.sync_interval is not None and mode == "sync":
        ap.error("--sync-interval is for pdr / open arms (a sync arm snapshots at its own interval)")
    sync_interval = None if a.no_sync_flag else (interval or a.sync_interval or 300.0)
    params = json.loads(json.dumps(B2))
    if a.load_scale is not None:
        for prof in params["load_mix"]:
            prof["utilization"] = [round(u * a.load_scale, 4) for u in prof["utilization"]]
            prof["lull_utilization"] = [round(u * a.load_scale, 4) for u in (0.2, 0.4)]
    orig_env = ue.UnitySchedulingEnv

    class SyncEnv(orig_env):
        def __init__(self, *args, **kw):
            kw["twin_sync"] = sync_interval
            super().__init__(*args, **kw)

    def _take(self):
        return [] if self.sync_channel is None else orig_env.take_snapshots(self)
    SyncEnv.take_snapshots = _take
    evaluate.UnitySchedulingEnv = SyncEnv
    evaluate.build_policies = lambda *args, **kw: [policy]
    orig_run = evaluate.run_evaluation

    def run_evaluation(env, policies, schedule, **kw):
        if a.no_fleet_schedule:
            gen = kw["scenario_generator"]
            kw["scenario_generator"] = lambda seed: {k: v for k, v in gen(seed).items() if k != "agvSchedule"}
        policy.bind(env, kw["scenario_generator"], schedule)
        try:
            return orig_run(env, policies, schedule, **kw)
        finally:
            policy.close()
    evaluate.run_evaluation = run_evaluation
    import mlagents_envs.environment as me
    orig_me_init = me.UnityEnvironment.__init__

    def me_init(self, *args, **kw):
        kw["timeout_wait"] = max(int(kw.get("timeout_wait") or 0), TIMEOUT_WAIT)
        orig_me_init(self, *args, **kw)
    me.UnityEnvironment.__init__ = me_init

    ev = ["--unity-path", str(player), "--no-graphics", "--base-worker-id", str(wid),
          "--reward-spec", str(code / "config" / "rewards" / "tardiness.json"),
          "--scenario-generator", "randomized", "--random-warmup", "--episode-duration-seconds", repr(a.window),
          "--params", json.dumps(params), "--seeds", a.seeds, "--slot-seconds", "0",
          "--device", "cpu", "--pdr", "MDD-PTECT", "--out", str(out), "--decision-log"]
    if a.agvs is not None:
        ev += ["--agvs", str(a.agvs)]
    stamp = (code.parent / "STAMP").read_text() if (code.parent / "STAMP").exists() else "live env (dev run)"
    cond = {"arm": a.arm, "seeds": a.seeds, "mode": mode, "interval": interval, "sync_flag": sync_interval,
            "agvs": a.agvs, "window": a.window, "no_fleet_schedule": a.no_fleet_schedule,
            "sync_interval": a.sync_interval, "load_scale": a.load_scale, "max_parallel": a.max_parallel, "player": str(player),
            "player_md5": md5, "worker_id": wid, "code": str(code), "stamp": stamp, "evaluate_args": ev}
    (out / "cond.json").write_text(json.dumps(cond, indent=1))
    t0 = time.time()
    try:
        with open(out / "eval.out", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            evaluate.main(ev)
    finally:
        if worker is not None:
            worker.close()
    with open(out / "episodes.csv") as f:
        rows = list(csv.DictReader(f))
    seeds = evaluate.parse_seeds(a.seeds)
    if len(rows) != len(seeds):
        raise SystemExit(f"{out.name}: {len(rows)} episodes, expected {len(seeds)} (see {out}/eval.out)")
    (out / "DONE").write_text(f"{time.time() - t0:.0f}\n")
    print(f"{out.name}: {len(rows)} episodes in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        for t in tasks():
            print(*t)
    else:
        main()
