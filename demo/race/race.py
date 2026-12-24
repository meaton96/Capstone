#!/usr/bin/env python3
"""
@file race.py
@brief The side-by-side race for the final demo: FIFO against the evolved GP rule, two Unity players, same jobs.

@details Starts two copies of the race player (Unity menu Capstone > Demo > Build Race), one per rule, on the same
         B2 scenario and seed, each driven by the experiments' own evaluate.py (base-gp's frozen code snapshot), so
         the GP rule runs exactly as in results/eval-gp-unity: Python rule mode, picks made by rules/gp_b2seed_r1.py
         (md5 029869f4..., base-gp arm b2-seed, run 1). FIFO is the catalog's FIFO-SRWT, run inside Unity.

         Each player's RaceDirector takes half the screen, runs the warm-up (none on the default seed), holds at the
         start of the scored window, and on Enter here both run at --speed x real time, kept level with each other,
         for --window-hours of the shift. Numbers are those of the tardiness reward the rule was scored on.

         The players talk to this script only through files in a temporary race folder (ready_*, go, live_*, done_*).

@par Usage
@code{.sh}
python race.py path/to/Race.app                  # macOS
python race.py builds/demo/linux_race/Race.x86_64 # Linux
python race.py APP --seed 3 --window-hours 3 --speed 90
@endcode
Needs Python 3.10 with mlagents==1.1.0 (the bundled code/ is the snapshot evaluate.py and its packages).
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
## The experiments' evaluate.py: bundled next to this file for the Mac, else base-gp's snapshot in the repo.
DEFAULT_CODE = HERE / "code" / "env" if (HERE / "code" / "env").exists() \
    else HERE.parents[1] / "results" / "base-gp" / "code" / "env"
GP_RULES = HERE / "rules" / "gp_b2seed_r1.py"

SIDES = {
    "fifo": {"side": "left", "label": "FIFO", "subtitle": "first come, first served: the usual default",
             "color": "e0524a", "pdr": "FIFO-SRWT", "rules": None},
    "gp": {"side": "right", "label": "Evolved rule (GP)", "subtitle": "found by genetic programming: our best method",
           "color": "5ccf7f", "pdr": "GPJB2SEEDR1-GPMB2SEEDR1", "rules": GP_RULES},
}
EPISODE_SECONDS = 21600    # the evaluated window (eval-gp-unity); the race stops earlier, so the episode never ends
BASE_WORKER_ID = 4200      # ports 5005 + id; away from the experiments' ids


def run_side(a):
    """Child process: one rule on one player, through evaluate.py exactly as the experiments call it."""
    spec = SIDES[a.side_run]
    code = Path(a.code).resolve()
    sys.path.insert(0, str(code))
    import mlagents_envs.environment as me

    # -screen-fullscreen 0: start windowed whatever the shared player prefs say (the Which-AGV app has the same
    # company/product, so going fullscreen there made the next race open one window fullscreen)
    extra = ["-screen-fullscreen", "0", "-kenneyvisuals", "-race", spec["label"], "-racesubtitle", spec["subtitle"], "-raceside", spec["side"],
             "-racecolor", spec["color"], "-racespeed", str(a.speed), "-racewindow", str(a.window_hours * 3600.0),
             "-racedir", str(a.race_dir)] + (["-raceplace", "off"] if a.no_place else [])
    orig_init = me.UnityEnvironment.__init__

    def init(self, *args, **kw):
        kw["timeout_wait"] = max(int(kw.get("timeout_wait") or 0), 3600)   # the race may sit at the start line
        kw["additional_args"] = list(kw.get("additional_args") or []) + extra
        orig_init(self, *args, **kw)

    me.UnityEnvironment.__init__ = init
    import evaluate

    params = json.loads((HERE / "conditions.json").read_text())[a.cond]["params"]
    ev = ["--unity-path", a.app, "--base-worker-id", str(a.worker_id),
          "--reward-spec", str(code / "config" / "rewards" / "tardiness.json"),
          "--scenario-generator", "randomized", "--random-warmup", "--episode-duration-seconds", str(EPISODE_SECONDS),
          "--params", json.dumps(params), "--seeds", str(a.seed), "--slot-seconds", "900", "--device", "cpu",
          "--out", str(Path(a.race_dir) / a.side_run), "--time-scale", "100"]
    ev += ["--py-rules", str(spec["rules"]), "--pdr", spec["pdr"]] if spec["rules"] else ["--pdr", spec["pdr"]]
    evaluate.main(ev)


def _wait_for(paths, procs, logs, what):
    """Waits until every path exists; stops with the log tail if a side's process dies first."""
    while not all(p.exists() for p in paths):
        for key, p in procs.items():
            if p.poll() is not None:
                tail = logs[key].read_text(errors="replace").splitlines()[-25:]
                sys.exit(f"\nThe {key} side stopped while waiting for {what} (exit {p.returncode}). "
                         f"Its log ({logs[key]}):\n" + "\n".join(tail))
        time.sleep(0.5)


def _close(procs, race_dir):
    """Stops both players (their pids are in the ready files) and both evaluate.py processes."""
    pids = []
    for side in ("left", "right"):
        f = race_dir / f"ready_{side}"
        if f.exists() and f.read_text().strip().isdigit():
            pids.append(int(f.read_text().strip()))
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    for p in procs.values():
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except OSError:
                p.terminate()
    time.sleep(2)
    for pid in pids:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    for p in procs.values():
        if p.poll() is None:
            p.kill()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("@details")[0].replace("@file race.py", "").strip())
    ap.add_argument("app", help="the race player (Race.app on macOS, Race.x86_64 on Linux)")
    ap.add_argument("--seed", type=int, default=0,
                    help="test seed (0: a 1 h warm-up, identical on both floors, then the race starts mid-surge)")
    ap.add_argument("--cond", default="base", choices=["tight", "base", "loose"], help="due-date tightness (B2)")
    ap.add_argument("--window-hours", type=float, default=1.0, help="how much of the shift to race")
    ap.add_argument("--speed", type=float, default=60.0, help="sim seconds per real second (max 100)")
    ap.add_argument("--code", default=str(DEFAULT_CODE), help="the experiments' env/ (evaluate.py)")
    ap.add_argument("--no-place", action="store_true", help="do not move the windows to the screen halves")
    ap.add_argument("--auto", action="store_true",
                    help="no prompts: start as soon as both are ready, close 15 s after the finish (rehearsal, video)")
    ap.add_argument("--side-run", choices=list(SIDES), help=argparse.SUPPRESS)
    ap.add_argument("--race-dir", help=argparse.SUPPRESS)
    ap.add_argument("--worker-id", type=int, default=BASE_WORKER_ID, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.side_run:
        return run_side(a)

    if not Path(a.app).exists():
        sys.exit(f"No player at {a.app}")
    if a.window_hours * 3600 >= EPISODE_SECONDS - 60:
        sys.exit(f"--window-hours must stay below {EPISODE_SECONDS / 3600:.0f}")
    race_dir = Path(tempfile.mkdtemp(prefix="capstone_race_"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    procs, logs = {}, {}
    print(f"Race folder: {race_dir}\nStarting FIFO (left) and the evolved GP rule (right) on seed {a.seed}, "
          f"{a.cond} due dates, {a.window_hours:g} h of the shift at {a.speed:g}x ...")
    for i, key in enumerate(SIDES):
        logs[key] = race_dir / f"{key}.log"
        cmd = [sys.executable, str(Path(__file__).resolve()), a.app, "--side-run", key, "--race-dir", str(race_dir),
               "--worker-id", str(BASE_WORKER_ID + i), "--seed", str(a.seed), "--cond", a.cond,
               "--window-hours", str(a.window_hours), "--speed", str(a.speed), "--code", a.code]
        if a.no_place:
            cmd.append("--no-place")
        procs[key] = subprocess.Popen(cmd, stdout=open(logs[key], "w"), stderr=subprocess.STDOUT, env=env,
                                      start_new_session=True)
    try:
        _wait_for([race_dir / "ready_left", race_dir / "ready_right"], procs, logs, "the start line")
        if a.auto:
            print("\nBoth floors are at the start line. Starting (--auto).")
        else:
            input("\nBoth floors are at the start line. Press Enter to start the race. ")
        (race_dir / "go").touch()
        print("Racing ...")
        _wait_for([race_dir / "done_left.json", race_dir / "done_right.json"], procs, logs, "the finish")
        res = {s: json.loads((race_dir / f"done_{s}.json").read_text()) for s in ("left", "right")}
        print(f"\nAfter {a.window_hours:g} h of the shift (seed {a.seed}, {a.cond} due dates):")
        print(f"  {'':22s}{'hours late':>12s}{'late finishes':>15s}{'jobs finished':>15s}{'on the floor':>14s}")
        for s in ("left", "right"):
            r = res[s]
            print(f"  {r['label']:22s}{r['latenessHours']:12.1f}{r['lateFinishes']:15d}{r['finished']:15d}{r['wip']:14d}")
        f, g = res["left"]["latenessHours"], res["right"]["latenessHours"]
        if f > 0:
            print(f"  The evolved rule is {(f - g) / f * 100:.0f}% less late than FIFO.")
        if a.auto:
            time.sleep(15)
        else:
            input("\nPress Enter to close the race windows. ")
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        _close(procs, race_dir)


if __name__ == "__main__":
    sys.exit(main())
