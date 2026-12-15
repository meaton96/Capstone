"""
@file cells.py
@brief base-gp (2026-11-16): the instances a GP rule is tuned and scored on, built in the frozen env snapshot
       (code/env, make_snapshot.sh), and one twin episode of a rule on them (window tardiness, as the references).

Every cell reuses the generator settings of the experiment whose numbers it is compared with, so a seed is the same
instance as there (dry_run.py checks MDD-PTECT against those experiments' frozen-code values, seed for seed):
  B2 conditions (../rq3-gen-v5 CONDITIONS, D7 floor, 7 AGVs; ../eval-v5-cmix, the final policy's table)
    b2          c ~ U[1.75, 2.5] per 1.5 h block (B2 itself)
    b2-tight    c ~ U[1.25, 1.75]
    b2-loose    c ~ U[2.5, 3.5]
    b2-cmix     c ~ U[1.25, 3.5]   (the final policy's training distribution: GP arm "b2" tunes here)
  speed-spread floors (B2 + ../dev-alpha-action/code/hetero.py; ../eval-alpha-spread, ../eval-alpha-offset)
    s0.25 .. s1 B2 (c 1.75-2.5) with spread s fixed
    het-cmix    c ~ U[1.25, 3.5] and s ~ U[0, 1] per instance (train-alpha-off-het's training distribution: GP arm
                "het" tunes here)
  floor size / fleet (../rq3-size-grid conditions through ../rq3-gen-v5's fleet wrapper, as ../rq3-size-headroom;
  ../eval-alpha-transport-size, ../rq3-alpha-transport, ../rq3-alpha-size)
    m<M>_r<ratio>  M machines (M / 5 per type), round(ratio x M) AGVs on duty, short-fleet blocks half, B2 load x 0.9
Episode: random warm-up under the scenario's warm rule, then the rule for the 21,600 s window (agent mode, the rule
sent at every decision); window tardiness = sum over jobs with a due date of the overlap of [due, exit or end] with the
window, in 1000 job-s (../rq2-rebase-v5/sim.py, = evaluate.py's window_tardiness).
"""
import copy
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent
REPO = HERE.parents[1]
CODE = HERE / "code"
WINDOW = 21600.0

_state = {"setup": None}


def _module(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setup(live=False):
    """Put the env snapshot (or with live=True the main checkout's env/) first on sys.path and check that the twin,
    the generator and rules_api come from it. Idempotent; returns the env directory used."""
    if _state["setup"] is not None:
        if _state["setup"][1] != live:
            raise RuntimeError("cells.setup called with a different live flag")
        return _state["setup"][0]
    env = (REPO / "env") if live else (CODE / "env")
    if not env.is_dir():
        raise SystemExit(f"{env} missing: run results/base-gp/make_snapshot.sh (or pass --live for checks)")
    sys.path.insert(0, str(env))
    import des_twin                                 # noqa: F401
    import rules_api                                # noqa: F401
    import scenarios                                # noqa: F401
    for mod in (des_twin, rules_api, scenarios):
        if not str(mod.__file__).startswith(str(env) + "/"):
            raise RuntimeError(f"{mod.__name__} imported from {mod.__file__}, not from {env}")
    _state["setup"] = (env, live)
    return env


def stamp():
    """Code identity of this process's twin: the snapshot's STAMP and md5 of the files a result depends on."""
    import hashlib
    env, live = _state["setup"]
    files = sorted((env / "des_twin").glob("*.py")) + sorted((env / "rules_api").glob("*.py")) + [
        env / "scenarios" / "randomized.py", HERE / "gp.py", HERE / "cells.py"]
    h = hashlib.md5()
    for f in files:
        h.update(f.read_bytes())
    st = (CODE / "STAMP").read_text().split("\n")[:3] if not live else ["live env/"]
    return {"code": st, "md5": h.hexdigest()[:12]}


# ── cells ────────────────────────────────────────────────────────────────────────────────────────────────────────────

def _rt():
    """../rq3-gen-v5/run_task.py (B2 params, conditions, fleet wrapper); stdlib-only at import."""
    return _module("gp_rq3_gen_v5_run_task", R / "rq3-gen-v5" / "run_task.py")


def _grid():
    """../rq3-size-grid/task.py (size conditions m15..m200 on rq3-gen-v5's harness); it imports rq3-size-v5/task.py,
    which imports rq3-gen-v5/run_task.py as 'run_task' (so both see the same CONDITIONS)."""
    if str(R / "rq3-gen-v5") not in sys.path:
        sys.path.append(str(R / "rq3-gen-v5"))
    return _module("gp_rq3_size_grid_task", R / "rq3-size-grid" / "task.py")


def _hetero():
    return _module("gp_hetero", R / "dev-alpha-action" / "code" / "hetero.py")


B2_CONDS = {"b2": "base", "b2-tight": "due-tight", "b2-loose": "due-loose"}
SPREADS = {"s0.25": 0.25, "s0.5": 0.5, "s0.75": 0.75, "s1": 1.0}
RATIOS = {"r035": 0.35, "r052": 0.52, "r080": 0.80}


def spec(cell):
    """(params, floor path, fleet (on, bays) or None, spread (lo, hi) or None) of a cell."""
    rt = _rt()
    if cell in B2_CONDS:
        p, floor, _, fleet = rt.CONDITIONS[B2_CONDS[cell]]
        return p, floor, fleet, None
    if cell == "b2-cmix":
        return rt.with_due(1.25, 3.5), rt.CONDITIONS["base"][1], None, None
    if cell == "het-cmix":
        return rt.with_due(1.25, 3.5), rt.CONDITIONS["base"][1], None, (0.0, 1.0)
    if cell in SPREADS:
        s = SPREADS[cell]
        return rt.CONDITIONS["base"][0], rt.CONDITIONS["base"][1], None, (s, s)
    if cell.startswith("m") and "_r" in cell:
        m, ratio = cell.split("_")
        size = int(m[1:])
        gt = _grid()
        params, floor, layout, _ = gt.rt.CONDITIONS[f"m{size}"]
        on = round(RATIOS[ratio] * size)
        short = round(on / 2)
        assert layout is None
        return gt.st.size_params(size // 5, on, short), floor, (on, size), None
    raise KeyError(f"unknown cell {cell!r}")


_gens, _floors = {}, {}


def generator(cell):
    """seed -> scenario dict for the cell (the generator call of evaluate.py / the frozen harnesses; cached)."""
    g = _gens.get(cell)
    if g is not None:
        return g
    setup_env = _state["setup"]
    if setup_env is None:
        raise RuntimeError("call cells.setup() first")
    import scenarios
    params, _, fleet, spread = spec(cell)
    orig = scenarios.REGISTRY["randomized"]
    try:
        if fleet is not None:
            _rt().fleet_wrapper(*fleet)          # wraps scenarios.REGISTRY["randomized"] in place
        if spread is not None:
            _hetero().wrap(*spread)              # likewise (spread cells have no fleet wrapper)
        factory = scenarios.REGISTRY["randomized"]
    finally:
        scenarios.REGISTRY["randomized"] = orig
    g = factory(WINDOW, random_warmup=True, warmup_dispatching_rule=None, agv_move_speed=None,
                agv_handshake_duration=None, params_overrides=copy.deepcopy(params))
    _gens[cell] = g
    return g


def floor(cell):
    _, path, _, _ = spec(cell)
    key = str(path)
    fl = _floors.get(key)
    if fl is None:
        from des_twin import Floor
        fl = _floors[key] = Floor.load(str(path))
    return fl


class Episode:
    """One instance of a cell, ready to play many times."""

    def __init__(self, cell, seed):
        from des_twin.scenario import agv_schedule, episode_settings, resolve_jobs
        self.cell, self.seed = cell, seed
        sc = generator(cell)(seed)
        self.floor = floor(cell)
        self.sched = agv_schedule(sc)
        self.warmup, _, self.warm_rule = episode_settings(sc)
        self.jobs = resolve_jobs(sc, self.floor)
        self.meta = {"blocks": sc["_meta"].get("blocks"), "spread": (sc["_meta"].get("hetero") or {}).get("spread")}

    def play(self, rule, wall_limit=None, log_decisions=False):
        """Window tardiness (1000 job-s) of `rule` (a rules_api RulePair, or a built-in (job, machine) tuple), plus
        run info. wall_limit (s): abort a runaway episode (a bad evolved rule can grow the WIP until decisions get
        slow); an aborted run returns tardiness None."""
        from des_twin import TwinConfig
        from des_twin.engine import Twin
        tw = Twin(self.floor, self.jobs, TwinConfig(
            rule=self.warm_rule, transport="kinematic", warmup_seconds=self.warmup,
            episode_duration_seconds=WINDOW, max_sim_seconds=self.warmup + WINDOW + 200000.0,
            agv_schedule=self.sched))
        gen = tw.agent_decisions()
        t0, n, w0 = None, 0, time.monotonic()
        aborted = False
        try:
            gen.send(None)
            while True:
                if t0 is None:
                    t0 = tw.now
                n += 1
                if wall_limit is not None and (n & 255) == 0 and time.monotonic() - w0 > wall_limit:
                    aborted = True
                    gen.close()
                    break
                gen.send(rule)
        except StopIteration:
            pass
        wall = time.monotonic() - w0
        info = {"decisions": n, "wall": round(wall, 3), "aborted": aborted, "wip_end": len(tw._live_d)}
        if log_decisions:
            info["rows"] = list(tw.decision_rows)
        if aborted:
            return None, info
        t0 = self.warmup if t0 is None else t0
        t1 = tw.now
        tard = sum(_overlap(j.due, j.exit_time if j.exit_time is not None else t1, t0, t1)
                   for j in tw.jobs.values() if j.due is not None)
        info["window"] = [t0, t1]
        info["exited"] = sum(1 for j in tw.jobs.values() if j.exit_time is not None and j.exit_time >= t0)
        return tard / 1000.0, info


def _overlap(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


# ── frozen references (MDD-PTECT, the comparison experiments' own runs) ──────────────────────────────────────────────

def _csv_value(path, policy, seed):
    import csv
    if not path.exists():
        return None
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["policy"] == policy and int(row["seed"]) == seed:
                return float(row["window_tardiness"]) / 1000.0
    return None


def reference(cell, seed):
    """MDD-PTECT window tardiness (1000 job-s) of (cell, seed) from the comparison experiment's frozen-code run, or
    None where that experiment has no such seed. Source path returned too."""
    if cell == "b2":
        p = R / "rq2-rebase-v5" / "out" / "policies" / f"s{seed}.json"
        if p.exists():
            return json.loads(p.read_text())["tard"]["fixed:MDD-PTECT"], p
        return None, None
    if cell in ("b2-tight", "b2-loose"):
        cond = B2_CONDS[cell]
        split = "test" if seed < 40 else f"fit{2000 + 40 * ((seed - 2000) // 40)}"
        p = R / "eval-v5-cmix" / split / cond / "cmix" / "episodes.csv"
        return _csv_value(p, "MDD-PTECT", seed), p
    if cell in SPREADS:
        p = R / "eval-alpha-spread" / "out" / f"{SPREADS[cell]:g}" / "final" / "episodes.csv"
        return _csv_value(p, "MDD-PTECT", seed), p
    if cell.startswith("m") and "_r" in cell:
        size = cell.split("_")[0]
        for p in (R / "rq3-alpha-transport" / "out" / cell / f"s{seed}.json",
                  R / "rq3-alpha-size" / "out" / f"{size}_s0" / f"s{seed}.json"):
            if p.exists() and (cell.endswith("r052") or "rq3-alpha-transport" in str(p)):
                d = json.loads(p.read_text())
                if "MDD-PTECT@3" in d:
                    return d["MDD-PTECT@3"]["total"], p
        return None, None
    return None, None


def parse_seeds(text):
    out = []
    for part in str(text).split(","):
        lo, _, hi = part.partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    return out


def isclose(a, b, tol=2e-3):
    """Tardiness equality at the references' precision (evaluate.py stores float32 window tardiness: ~1e-3 k job-s)."""
    return a is not None and b is not None and math.isclose(a, b, rel_tol=1e-6, abs_tol=tol)
