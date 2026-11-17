"""
@file check_unity.py
@brief dev-twin-sync, the checks on Unity's snapshots (results/twin-sync-poc/task.py output dirs). See README.md.

  roundtrip <dir>        V1: every snapshot -> twin_from_snapshot -> snapshot_of: discrete fields equal, poses within
                         1e-4 m, timers / remaining times within 1e-6 s; prints the import's sync_stats
  step <dir> <pair>      V2: twin from snapshot j, run with <pair> to the next boundary tick, compared with Unity's
                         snapshot j + 1 (discrete fields equal, poses 1e-4 m, yaw 0.01 deg, timers 1e-6 s); passes at
                         1 AGV (no contention)
  order <dir>            V4: per episode, snapshots j = 0 .. n - 1 without gaps and each at or before the decision it
                         arrived with
  regress <dir> <ref>    V5: episode rows equal to a reference episodes.csv on the shared seeds (window tardiness,
                         decisions, jobs exited, makespan, instance hash)
"""
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "env"))
import des_twin                                           # noqa: E402
assert str(REPO / "env") in des_twin.__file__, des_twin.__file__
from des_twin.engine import TwinConfig                    # noqa: E402
from des_twin.floor import Floor                          # noqa: E402
from des_twin.sync import compare_snapshots, snapshot_of, twin_from_snapshot   # noqa: E402


def episodes(d):
    d = Path(d)
    for plan in sorted(d.glob("plan_s*.json"), key=lambda p: int(p.stem[6:])):
        log = json.loads(plan.read_text())
        f = d / f"snapshots_s{log['seed']}.jsonl.gz"
        snaps = [json.loads(line) for line in gzip.open(f, "rt")] if f.exists() else []
        yield log, snaps


def twin_inputs(log, snaps):
    s0 = snaps[0]
    cfg = dict(log["cfg"])
    cfg["agv_schedule"] = tuple(tuple(x) for x in cfg["agv_schedule"])
    return Floor(s0["floor"]), s0["jobs_data"], cfg


def roundtrip(d):
    ok, total, stats = True, 0, Counter()
    for log, snaps in episodes(d):
        if not snaps:
            continue
        floor, jobs, cfg = twin_inputs(log, snaps)
        bad = 0
        for s in snaps:
            tw = twin_from_snapshot(floor, jobs, TwinConfig(**cfg), s)
            stats.update(tw.sync_stats)
            diffs = compare_snapshots(s, snapshot_of(tw, s["tick"]))
            total += 1
            if diffs:
                bad += 1
                if bad <= 3:
                    print(f"  seed {log['seed']} j {s['j']}: {diffs[:4]}")
        print(f"roundtrip seed {log['seed']}: {len(snaps) - bad}/{len(snaps)} snapshots identical")
        ok &= bad == 0
    print(f"V1 roundtrip {d}: {'PASS' if ok else 'FAIL'} ({total} snapshots); import mapped approximately: "
          f"{dict(stats)}")
    return ok


def step(d, pair):
    halves = tuple(pair.split("-"))
    ok, n_all, n_bad = True, 0, 0
    first = {}
    for log, snaps in episodes(d):
        floor, jobs, cfg = twin_inputs(log, snaps)
        bad = 0
        for s, nxt in zip(snaps, snaps[1:]):
            tw = twin_from_snapshot(floor, jobs, TwinConfig(**cfg), s)
            K = nxt["tick"]
            tw.pause_at(K * tw.dt)
            gen = tw.agent_decisions()
            reached = False
            try:
                y = gen.send(None)
                while True:
                    if y.kind == "pause":
                        reached = True
                        break
                    y = gen.send(halves)
            except StopIteration:
                pass
            # yaw within 0.01 deg: the twin turns toward floor geometry that des_floor.json rounds to 1e-4 m, which on a
            # short final segment (parking) moves the heading by up to ~0.005 deg; positions keep 1e-4 m (a tick is 0.07 m)
            diffs = compare_snapshots(snapshot_of(tw, K), nxt, yaw_tol=0.01) if reached else [("pause", "not reached", K)]
            n_all += 1
            if diffs:
                bad += 1
                first.setdefault(log["seed"], (s["j"], diffs[:5]))
        n_bad += bad
        print(f"step seed {log['seed']} {pair}: {len(snaps) - 1 - bad}/{len(snaps) - 1} intervals: the twin from "
              f"snapshot j reproduces Unity's snapshot j + 1")
        ok &= bad == 0
    for seed, (j, diffs) in first.items():
        print(f"  seed {seed}: first mismatch from j {j}: {diffs}")
    print(f"V2 step {d}: {'PASS' if ok else 'FAIL'} ({n_all - n_bad}/{n_all})")
    return ok


def order(d):
    ok = True
    for log, _ in episodes(d):
        ticks = log["snap_ticks"]
        js = [t[0] for t in ticks]
        dt = log.get("floor_check", {}).get("dt") or 0.0199999921
        late = [t for t in ticks if t[1] > t[2] / dt + 1]      # a snapshot taken after the decision it came with
        gaps = js != list(range(len(js)))
        print(f"order seed {log['seed']}: {len(js)} snapshots, j contiguous {not gaps}, after their decision "
              f"{len(late)}, stale (other episodes) {log['stale']}, jobs match {log['jobs_match']}")
        ok &= not gaps and not late and log["jobs_match"]
    print(f"V4 order {d}: {'PASS' if ok else 'FAIL'}")
    return ok


KEYS = ("window_tardiness", "decisions", "jobs_exited", "makespan", "instance_hash")


def regress(d, ref):
    def rows(p):
        with open(p) as f:
            return {r["seed"]: r for r in csv.DictReader(f)}
    new, old = rows(Path(d) / "episodes.csv"), rows(ref)
    ok = True
    for seed in sorted(set(new) & set(old), key=int):
        diff = {k: (new[seed][k], old[seed][k]) for k in KEYS if new[seed][k] != old[seed][k]}
        print(f"regress seed {seed}: {'identical' if not diff else diff}")
        ok &= not diff
    print(f"V5 regress {d} vs {ref}: {'PASS' if ok and set(new) & set(old) else 'FAIL'}")
    return ok and bool(set(new) & set(old))


if __name__ == "__main__":
    cmd, args = sys.argv[1], sys.argv[2:]
    fn = {"roundtrip": roundtrip, "step": step, "order": order, "regress": regress}[cmd]
    sys.exit(0 if fn(*args) else 1)
