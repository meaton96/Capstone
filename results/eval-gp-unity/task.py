"""
@file task.py
@brief eval-gp-unity (2026-11-17, user: "Yes, plan it now"): base-gp's evolved rules in Unity through the Python rule
       mode, beside C# MDD-PTECT and the final policy (train-v5-cmix s3), on B2 tight / base / loose c, test seeds 0-39.
@details One task = one (condition, policy, seeds) on one player:
         - ref     C# MDD-PTECT (no --py-rules), base-gp's snapshot code: the reference of U1 and the reproduction check
                   K2 against the earlier Unity rows;
         - gpseed  base-gp arm b2-seed's pick (run 1), Python rule mode (player -pyrules), the primary arm (rule N);
         - gpb2    base-gp arm b2's pick (run 4), the arm the user asked for (11-17);
         - gphet   base-gp arm het's pick (run 4), optional (decision 2; `launch.sh W het`);
         - k1      MDD-PTECT written as a GP expression (base-gp dry run's export), Python rule mode: check K1;
         - s3t     cmix s3 + C# MDD-PTECT on due-tight seeds 20-39 through the checkpoints' frozen v5 harness
                   (../eval-v5-cmix-unity/task.sh's call), the only (condition, seed) without a Unity s3 row;
         - s3x     the same on every other (condition, seed), only if K2 fails there (`launch.sh W s3all`).
         Rules are this folder's frozen copies (rules/MD5SUMS) of ../base-gp/rules/ (and ../base-gp/dry/rules/). Code:
         ../base-gp/code/env (e31a7519, the GP rows' own snapshot); s3: ../rq2-rebase-v5/code/env (6d13412a) via
         ../rq4-agvfail-v5-rules/eval_wrap.py. Instances: ../rq3-gen-v5/run_task.py CONDITIONS (D7 floor, no layout or
         fleet change; equal to the reused rows' conds.json, checked 11-17). Random warm-up, 21,600 s window, 900 s
         slots, discount horizon 10,800 s (as eval-v5-cmix-unity; only the discounted-return column depends on it).
         Each task has its own player port (worker id 900 + its index in ALL_TASKS) and refuses a port in use: gRPC
         binds with SO_REUSEPORT, so two evaluate.py on one port both start and their players can cross-connect.
         The player must be one of PLAYERS, and the same one for every task (launch.sh pins it in PLAYER_MD5).
@par Usage
@code{.sh}
.venv/bin/python results/eval-gp-unity/task.py list [GROUPS]      # GROUPS: comma list of core,het,s3all (default core)
.venv/bin/python results/eval-gp-unity/task.py COND POLICY SEEDS   # one task, e.g. base gpseed 0-4
.venv/bin/python results/eval-gp-unity/task.py COND POLICY SEEDS --out-root DIR   # smoke / dry (any seeds)
@endcode
"""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
R = HERE.parent
REPO = HERE.parents[1]
CODE = R / "base-gp" / "code" / "env"
V5_CODE = R / "rq2-rebase-v5" / "code" / "env"
EVAL_WRAP = R / "rq4-agvfail-v5-rules" / "eval_wrap.py"
PLAYER = REPO / "linux_server" / "capstone.x86_64"
DLL = REPO / "linux_server" / "capstone_Data" / "Managed" / "Simulation.dll"
## @brief Accepted players. B2 has machine failures off (failure_probability 0), so both play as the 5e6e0f87 player of
##        the reused Unity rows; K2 checks that against whichever is installed at launch.
PLAYERS = {"22891261e82b72d3bb3dc0fbc3764e38": "resume player (09f53cbb, installed 10-28)",
           "5166fff3f2eada7ac7885e548338c6e8": "twin-sync player (-twinsync not passed)"}
CMIX = "results/train-v5-cmix_s3/checkpoint.pt"
TIMEOUT_WAIT = 3600            # mlagents' wait for the player (s): a long random warm-up runs inside Unity
BASE_WORKER_ID = 900           # eval-alpha-unity used 300-607 (dry 1300+), twin-sync-poc 600+
SMOKE_WORKER_ID = 2900         # + pid % 1000 for --out-root runs
CONDS = {"tight": "due-tight", "base": "base", "loose": "due-loose"}
CHUNKS5 = [f"{a}-{a + 4}" for a in range(0, 40, 5)]
## policy -> (rules/ module, pair name) for the Python-rule policies
RULES = {"gpseed": ("gp_b2seed_r1.py", "GPJB2SEEDR1-GPMB2SEEDR1"),
         "gpb2": ("gp_b2_r4.py", "GPJB2R4-GPMB2R4"),
         "gphet": ("gp_het_r4.py", "GPJHETR4-GPMHETR4"),
         "k1": ("gp_mddptect.py", "GPJMDDPTECT-GPMMDDPTECT")}
EXPECTED = {"ref": 1, "gpseed": 1, "gpb2": 1, "gphet": 1, "k1": 1, "s3t": 2, "s3x": 2}   # episodes per seed


def _groups():
    """{group: [(cond, policy, seeds)]}; ALL_TASKS is their concatenation in this order, so worker ids never move."""
    core = [(c, p, ch) for c in CONDS for ch in CHUNKS5 for p in ("ref", "gpseed", "gpb2")]
    core += [("base", "k1", ch) for ch in CHUNKS5[:2]]
    core += [("tight", "s3t", str(s)) for s in range(20, 40)]
    het = [(c, "gphet", ch) for c in CONDS for ch in CHUNKS5]
    s3all = [(c, "s3x", str(s)) for c in CONDS for s in range(40) if not (c == "tight" and s >= 20)]
    return {"core": core, "het": het, "s3all": s3all}


GROUPS = _groups()
ALL_TASKS = [t for g in ("core", "het", "s3all") for t in GROUPS[g]]


def tasks(groups=("core",)):
    """The tasks of the chosen groups, s3 (two episodes, PPO) first, then the rest in ALL_TASKS order."""
    out = [t for g in groups for t in GROUPS[g]]
    return sorted(out, key=lambda t: (t[1] not in ("s3t", "s3x"), ALL_TASKS.index(t)))


def worker_id(task):
    return BASE_WORKER_ID + ALL_TASKS.index(task)


def port_free(port):
    """True if nothing listens on @p port (bind without SO_REUSEPORT; see the module docstring)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def params_of(cond):
    """The condition's scenario params (rq3-gen-v5 CONDITIONS), asserting the plain B2 floor."""
    rt = _module("gen_v5_run_task", R / "rq3-gen-v5" / "run_task.py")
    params, floor, layout, fleet = rt.CONDITIONS[CONDS[cond]]
    assert floor.parent.name == "D7" and layout is None and fleet is None, (cond, floor, layout, fleet)
    return params


def parse_seeds(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def player_md5():
    md5 = hashlib.md5(DLL.read_bytes()).hexdigest()
    if md5 not in PLAYERS:
        raise SystemExit(f"linux_server/ Simulation.dll is {md5}, not one of {sorted(PLAYERS)}")
    pinned = HERE / "PLAYER_MD5"
    if pinned.exists() and pinned.read_text().split()[0] != md5:
        raise SystemExit(f"linux_server/ Simulation.dll is {md5}, but this run is pinned to {pinned.read_text().split()[0]}"
                         " (PLAYER_MD5): every task must use one player")
    return md5


def run_s3(cond, seeds, out, wid, params):
    """cmix s3 + C# MDD-PTECT through the checkpoints' frozen v5 harness (eval-v5-cmix-unity/task.sh's call)."""
    cmd = [sys.executable, str(EVAL_WRAP), str(V5_CODE), "--unity-path", str(PLAYER), "--no-graphics",
           "--base-worker-id", str(wid), "--reward-spec", str(V5_CODE / "config" / "rewards" / "tardiness.json"),
           "--scenario-generator", "randomized", "--random-warmup", "--episode-duration-seconds", "21600",
           "--params", json.dumps(params), "--seeds", seeds, "--slot-seconds", "900", "--discount-horizon-s", "10800",
           "--device", "cpu", "--pdr", "MDD-PTECT", "--checkpoint", CMIX, "--out", str(out)]
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with open(out / "eval.out", "w") as log:
        rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return cmd, rc


def run_snapshot(policy, seeds, out, wid, params, record):
    """C# MDD-PTECT or a Python rule through base-gp's snapshot evaluate.py, in this process."""
    ev = ["--unity-path", str(PLAYER), "--no-graphics", "--base-worker-id", str(wid),
          "--reward-spec", str(CODE / "config" / "rewards" / "tardiness.json"),
          "--scenario-generator", "randomized", "--random-warmup", "--episode-duration-seconds", "21600",
          "--params", json.dumps(params), "--seeds", seeds, "--slot-seconds", "900", "--discount-horizon-s", "10800",
          "--device", "cpu", "--out", str(out)]
    if policy == "ref":
        ev += ["--pdr", "MDD-PTECT"]
    else:
        module, pair = RULES[policy]
        ev += ["--py-rules", str(HERE / "rules" / module), "--pdr", pair]
    sys.path.insert(0, str(CODE))
    import evaluate
    import rules_api
    import env_wrappers.unity_env as ue
    for mod in (evaluate, rules_api, ue):
        if not Path(mod.__file__).resolve().is_relative_to(CODE):
            raise SystemExit(f"imported the wrong code: {mod.__file__}")
    from rules_api.registry import RulePair
    orig_pick = RulePair.pick

    def pick(self, ctx):                           # counts the Python picks (check K3)
        key = f"{self.job.name}-{self.machine.name}|{ctx.kind}"
        record[key] = record.get(key, 0) + 1
        return orig_pick(self, ctx)

    RulePair.pick = pick
    import mlagents_envs.environment as me
    orig_me_init = me.UnityEnvironment.__init__

    def me_init(self, *args, **kw):
        kw["timeout_wait"] = max(int(kw.get("timeout_wait") or 0), TIMEOUT_WAIT)
        orig_me_init(self, *args, **kw)

    me.UnityEnvironment.__init__ = me_init
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    with open(out / "eval.out", "w") as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            evaluate.main(ev)
            rc = 0
        except SystemExit as e:
            rc = e.code if isinstance(e.code, int) else 1
    return ev, rc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cond", choices=list(CONDS))
    ap.add_argument("policy", choices=list(EXPECTED))
    ap.add_argument("seeds")
    ap.add_argument("--out-root", default=str(HERE / "out"), help="parent of <cond>/<policy>_s<seeds>/ (smoke runs)")
    a = ap.parse_args(argv)
    smoke = a.out_root != str(HERE / "out")
    task = (a.cond, a.policy, a.seeds)
    if not smoke and task not in ALL_TASKS:
        ap.error(f"{task} is not a task of this experiment (task.py list core,het,s3all)")
    out = Path(a.out_root).resolve() / a.cond / f"{a.policy}_s{a.seeds}"
    if (out / "DONE").exists():
        print(f"{a.cond}/{out.name}: done, skipped")
        return
    md5 = player_md5()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    os.chdir(REPO)                                 # checkpoint and reward paths are repo-relative
    wid = SMOKE_WORKER_ID + os.getpid() % 1000 if smoke else worker_id(task)
    if not port_free(5005 + wid):                  # mlagents' default base port 5005
        raise SystemExit(f"port {5005 + wid} (worker id {wid}) is in use: another evaluation holds it")
    params = params_of(a.cond)
    rules_md5 = {f: hashlib.md5((HERE / "rules" / f).read_bytes()).hexdigest() for f, _ in RULES.values()}
    cond = {"cond": a.cond, "condition": CONDS[a.cond], "policy": a.policy, "seeds": a.seeds, "params": params,
            "player_md5": md5, "player": PLAYERS[md5], "worker_id": wid,
            "code": str((V5_CODE if a.policy.startswith("s3") else CODE).relative_to(REPO)),
            "stamp": ((V5_CODE if a.policy.startswith("s3") else CODE).parent / "STAMP").read_text()
            if ((V5_CODE if a.policy.startswith("s3") else CODE).parent / "STAMP").exists() else None,
            "rule": RULES.get(a.policy), "rules_md5": rules_md5}
    (out / "cond.json").write_text(json.dumps(cond, indent=1))
    t0 = time.time()
    record = {}
    if a.policy.startswith("s3"):
        cmd, rc = run_s3(a.cond, a.seeds, out, wid, params)
    else:
        cmd, rc = run_snapshot(a.policy, a.seeds, out, wid, params, record)
    cond.update({"command": cmd, "rc": rc, "python_picks": record, "seconds": round(time.time() - t0)})
    (out / "cond.json").write_text(json.dumps(cond, indent=1))
    rows = list(csv.DictReader(open(out / "episodes.csv"))) if (out / "episodes.csv").exists() else []
    want = EXPECTED[a.policy] * len(parse_seeds(a.seeds))
    if rc != 0 or len(rows) != want:
        raise SystemExit(f"{a.cond}/{out.name}: rc {rc}, {len(rows)} episodes, expected {want} (see {out}/eval.out)")
    if a.policy in RULES and not record:
        raise SystemExit(f"{a.cond}/{out.name}: no Python pick was made (player not in the Python rule mode?)")
    bad = [r["seed"] for r in rows if "True" in (r["deadlock"], r["timed_out"], r["tick_error"])]
    if bad:
        print(f"{a.cond}/{out.name}: deadlock / time-out / tick error on seeds {bad} (kept; the analysis reports them)")
    (out / "DONE").write_text(f"{time.time() - t0:.0f}\n")
    print(f"{a.cond}/{out.name}: {len(rows)} episodes in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if sys.argv[1:2] == ["list"]:
        for t in tasks(tuple((sys.argv[2] if len(sys.argv) > 2 else "core").split(","))):
            print(*t)
    else:
        main()
