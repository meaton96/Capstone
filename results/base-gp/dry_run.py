"""
@file dry_run.py
@brief base-gp (2026-11-16): the checks before any long run (README "Dry run"). Writes dry_run.out and dry/.
  D1  instances: built-in MDD-PTECT in this harness (the env snapshot) equals the comparison experiments' frozen-code
      MDD-PTECT, seed for seed, on every cell family of the held-out plan (B2 conditions, spread floors, size / fleet
      cells), and the per-episode time per cell (for the compute estimate)
  D2  expressions: the GP trees of the built-in rules (MDD-PTECT and 7 other pairs) make the built-in rules' decisions,
      decision for decision (every routing and dispatch decision of the window)
  D3  export: MDD-PTECT's expression written as a rules_api module (export.py), loaded with rules_api.load_rules and
      resolved by name, makes the same decisions; and through the snapshot's evaluate.py --twin --py-rules (the path a
      Unity -pyrules run takes on the Python side) it gives the same window tardiness
  D4  the GP: tiny runs of every arm (pop 12) end to end; the seeded arm's MDD-PTECT individual has fitness exactly 1;
      a resumed run reproduces the uninterrupted one; the picked rule exported and scored (score.py) with its ref
      rows equal to the frozen references
@par Usage (from the repo root; about 10-15 min on 8 workers)
@code{.sh}
.venv/bin/python results/base-gp/dry_run.py --workers 8 2>&1 | tee results/base-gp/dry_run.out
@endcode
"""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import cells                                                       # noqa: E402
import evolve                                                      # noqa: E402
import export                                                      # noqa: E402
import gp                                                          # noqa: E402

DRY = HERE / "dry"
D1_PLAN = [("b2", [0, 1, 2, 2000, 2159]), ("b2-tight", [0, 2000]), ("b2-loose", [0, 2120]),
           ("s0.25", [0]), ("s0.5", [0, 1]), ("s0.75", [0]), ("s1", [0, 39]),
           ("m50_r052", [0]), ("m75_r052", [0]), ("m100_r052", [0]), ("m100_r035", [0]), ("m100_r080", [0]),
           ("m75_r035", [0]), ("m150_r080", [0]), ("m200_r052", [0])]
D2_PAIRS = [("MDD", "PTECT"), ("MDD", "PECT"), ("MDD", "TECT"), ("SRT", "PTECT"), ("EDD", "ECT"), ("SLACK", "TECT"),
            ("SPT", "SMPT"), ("SRT", "PECT")]
D2_CASES = [("b2", 0), ("b2", 1), ("b2-loose", 0), ("s1", 0), ("m50_r052", 0)]
FAIL = []


def check(ok, msg):
    print(("  PASS  " if ok else "  FAIL  ") + msg, flush=True)
    if not ok:
        FAIL.append(msg)


def _d1(task):
    cell, seed = task
    ep = cells.Episode(cell, seed)
    t = time.time()
    tard, info = ep.play(("MDD", "PTECT"))
    return cell, seed, tard, time.time() - t, info["decisions"]


def _d2(task):
    cell, seed, j, m = task
    ep = cells.Episode(cell, seed)
    a, ia = ep.play((j, m), log_decisions=True)
    rule = gp.rule_pair(gp.KNOWN["job"][j], gp.KNOWN["machine"][m])
    t = time.time()
    b, ib = ep.play(rule, log_decisions=True)
    return cell, seed, j, m, a, b, ia["rows"] == ib["rows"], len(ia["rows"]), time.time() - t


def d1_d2(pool):
    print("D1  built-in MDD-PTECT in this harness vs the frozen-code references", flush=True)
    tasks = [(c, s) for c, seeds in D1_PLAN for s in seeds]
    tasks.sort(key=lambda t: -evolve_cost(t[0]))
    timing = {}
    for cell, seed, tard, sec, n in pool.imap_unordered(_d1, tasks):
        ref, src = cells.reference(cell, seed)
        rel = src.relative_to(REPO) if src else None
        check(cells.isclose(tard, ref), f"{cell:10s} s{seed:<5d} {tard:10.3f} vs {ref if ref is None else round(ref, 3)} "
              f"({rel}); {sec:6.1f} s, {n} decisions")
        timing.setdefault(cell, []).append(sec)
    print("D2  GP trees of built-in pairs: decision for decision", flush=True)
    tasks = [(c, s, j, m) for c, s in D2_CASES for j, m in D2_PAIRS]
    for cell, seed, j, m, a, b, same, n, sec in pool.imap_unordered(_d2, tasks):
        check(same and a == b, f"{cell:10s} s{seed:<3d} {j}-{m:6s} {n} decisions identical: {same}; tardiness "
              f"{a:.3f} / {b:.3f}")
    return timing


def evolve_cost(cell):
    return {"m200": 6, "m150": 5, "m100": 4, "m75": 3, "m50": 2}.get(cell.split("_")[0], 1)


def d3():
    print("D3  export to a rules_api module", flush=True)
    import rules_api
    path = DRY / "rules" / "gp_mddptect.py"
    _, pair = export.main(["--job", gp.KNOWN["job"]["MDD"], "--machine", gp.KNOWN["machine"]["PTECT"],
                           "--name", "MDDPTECT", "--out", str(path)])
    rules_api.load_rules(str(path))
    rule = rules_api.resolve(pair)
    for cell, seed in (("b2", 0), ("s1", 0)):
        ep = cells.Episode(cell, seed)
        a, ia = ep.play(("MDD", "PTECT"), log_decisions=True)
        b, ib = ep.play(rule, log_decisions=True)
        check(ia["rows"] == ib["rows"], f"module {pair} on {cell} s{seed}: {len(ib['rows'])} decisions identical, "
              f"tardiness {a:.3f} / {b:.3f}")
    # the snapshot's evaluate.py, twin, --py-rules (the Python side of a Unity -pyrules run)
    out = DRY / "evaluate_twin"
    if out.exists():
        shutil.rmtree(out)
    rt = cells._rt()
    params, fl, _, _ = rt.CONDITIONS["base"]
    env = cells._state["setup"][0]
    cmd = [sys.executable, str(env / "evaluate.py"), "--twin", str(fl),
           "--reward-spec", str(env / "config" / "rewards" / "tardiness.json"), "--scenario-generator", "randomized",
           "--random-warmup", "--episode-duration-seconds", "21600", "--params", json.dumps(params), "--seeds", "0-1",
           "--slot-seconds", "900", "--discount-horizon-s", "5400", "--device", "cpu",
           "--py-rules", str(path), "--pdr", f"py:{pair},MDD-PTECT", "--out", str(out)]
    t = time.time()
    r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", PYTHONPATH=str(env)))
    (DRY / "evaluate_twin.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        check(False, f"evaluate.py --twin --py-rules failed (see dry/evaluate_twin.log)")
        return
    rows = list(csv.DictReader(open(out / "episodes.csv")))
    by = {(row["policy"], int(row["seed"])): float(row["window_tardiness"]) / 1000.0 for row in rows}
    print(f"    evaluate.py policies: {sorted({p for p, _ in by})} ({time.time() - t:.0f} s)")
    # with --py-rules every --pdr entry runs as a Python rule ("MDD-PTECT" as rules_api.builtin's port, py:MDD-PTECT)
    for seed in (0, 1):
        ref, _ = cells.reference("b2", seed)
        mod = by.get((f"py:{pair}", seed))
        port = by.get(("py:MDD-PTECT", seed))
        check(cells.isclose(mod, ref) and cells.isclose(port, ref),
              f"evaluate.py --twin seed {seed}: exported module {mod:.3f} = built-in port py:MDD-PTECT {port:.3f} "
              f"= frozen {ref:.3f}")


def d4(workers):
    print("D4  tiny GP runs (pop 12, 3 generations of 2 seeds, 4 validation seeds)", flush=True)
    tiny = ["--workers", str(workers), "--pop", "12", "--k", "2", "--val", "4", "--elite", "2"]
    root = DRY / "gp"
    if root.exists():
        shutil.rmtree(root)
    for arm, gens in (("b2", 3), ("b2-seed", 1), ("het", 1)):
        t = time.time()
        evolve.main(["--arm", arm, "--run", "0", "--gens", str(gens), "--out", str(root / arm), *tiny])
        fin = json.loads((root / arm / "final.json").read_text())
        check(True, f"arm {arm}: {gens} generation(s) + validation in {time.time() - t:.0f} s, picked "
              f"{fin['job']} | {fin['machine']} (val ratio {fin['val_ratio']:.3f})")
    g0 = json.loads((root / "b2-seed" / "gen_000.json").read_text())
    mp = [i for i in g0["pop"] if i["job"] == gp.KNOWN["job"]["MDD"] and i["machine"] == gp.KNOWN["machine"]["PTECT"]]
    check(len(mp) == 1 and mp[0]["fit"] == 1.0, f"seeded MDD-PTECT individual has fitness {mp[0]['fit'] if mp else None}"
          " (exactly 1 expected)")
    het = json.loads((root / "het" / "gen_000.json").read_text())
    check(len(set(het["refs"])) == len(het["refs"]), f"het arm tuning refs {['%.1f' % r for r in het['refs']]}")
    # resume: drop the last generation and the pick, rerun, compare
    b2 = root / "b2"
    before = {f.name: json.loads(f.read_text()) for f in (b2 / "gen_002.json", b2 / "final.json")}
    (b2 / "gen_002.json").unlink()
    (b2 / "final.json").unlink()
    evolve.main(["--arm", "b2", "--run", "0", "--gens", "3", "--out", str(b2), *tiny])
    after = {f: json.loads((b2 / f).read_text()) for f in before}
    same_pop = [i["job"] + i["machine"] + repr(i["fit"]) for i in before["gen_002.json"]["pop"]] == \
               [i["job"] + i["machine"] + repr(i["fit"]) for i in after["gen_002.json"]["pop"]]
    same_pick = (before["final.json"]["job"], before["final.json"]["machine"], before["final.json"]["val_ratio"]) == \
                (after["final.json"]["job"], after["final.json"]["machine"], after["final.json"]["val_ratio"])
    check(same_pop and same_pick, f"resumed run: generation 2 population identical {same_pop}, pick identical {same_pick}")
    # export the pick and score it on two cells
    path, pair = export.main([str(b2 / "final.json"), "--out", str(DRY / "rules" / "gp_b2_r0_tiny.py")])
    import rules_api
    rules_api.load_rules(str(path))
    fin = after["final.json"]
    ep = cells.Episode("b2", 0)
    a, ia = ep.play(gp.rule_pair(fin["job"], fin["machine"]), log_decisions=True)
    b, ib = ep.play(rules_api.resolve(pair), log_decisions=True)
    check(ia["rows"] == ib["rows"], f"exported pick {pair}: same decisions as the GP's own compile on b2 s0 "
          f"({a:.3f} / {b:.3f})")
    import score
    plan = {"b2": "0-1", "s1": "0", "m50_r052": "0"}
    for name in ("dry_tiny", "dry_ref"):
        if (HERE / "out" / "test" / name).exists():
            shutil.rmtree(HERE / "out" / "test" / name)
    score.score(dict(fin, source=str(b2 / "final.json")), "dry_tiny", plan, workers)
    score.score(None, "dry_ref", plan, workers)
    sroot, rroot = HERE / "out" / "test" / "dry_tiny", HERE / "out" / "test" / "dry_ref"
    rows = [json.loads(ln) for c in plan for ln in (sroot / f"{c}.jsonl").read_text().splitlines()]
    refs = [json.loads(ln) for c in plan for ln in (rroot / f"{c}.jsonl").read_text().splitlines()]
    done = all((d / f"DONE_{c}").exists() for d in (sroot, rroot) for c in plan)
    check(len(rows) == 10 and len(refs) == 4 and done and all(cells.isclose(r["tard"], r["frozen_ref"]) for r in refs),
          f"score.py: {len(rows)} rule rows (gp, gp-job, gp-mach on b2 / s1; gp only on m50), {len(refs)} ref rows "
          f"= frozen references, every cell DONE")
    gpv = {(r["seed"], r["variant"]): r["tard"] for r in map(json.loads, (sroot / "b2.jsonl").read_text().splitlines())}
    ref0 = [r["tard"] for r in map(json.loads, (rroot / "b2.jsonl").read_text().splitlines()) if r["seed"] == 0][0]
    print(f"    tiny pick on b2 s0: gp {gpv[(0, 'gp')]:.1f}, gp-job {gpv[(0, 'gp-job')]:.1f}, "
          f"gp-mach {gpv[(0, 'gp-mach')]:.1f}, MDD-PTECT {ref0:.1f} (1000 job-s)")
    for d, name in ((sroot, "score_tiny"), (rroot, "score_ref")):
        if (DRY / name).exists():
            shutil.rmtree(DRY / name)
        shutil.move(str(d), str(DRY / name))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--skip", default="", help="comma list of D1..D4 to skip")
    a = ap.parse_args()
    cells.setup()
    print(f"base-gp dry run {time.strftime('%Y-%m-%d %H:%M')}, code {cells.stamp()}", flush=True)
    DRY.mkdir(exist_ok=True)
    skip = set(a.skip.split(","))
    t = time.time()
    if not {"D1", "D2"} <= skip:
        with get_context("fork").Pool(a.workers, initializer=evolve._init, initargs=(False,)) as pool:
            timing = d1_d2(pool)
        (DRY / "timing.json").write_text(json.dumps(timing, indent=1))
        print("    seconds per MDD-PTECT episode (built-in rule, under a parallel load): " +
              ", ".join(f"{c} {sum(v) / len(v):.1f}" for c, v in timing.items()))
    if "D3" not in skip:
        d3()
    if "D4" not in skip:
        d4(a.workers)
    print(f"done in {time.time() - t:.0f} s: {'ALL PASS' if not FAIL else f'{len(FAIL)} FAIL'}")
    for f in FAIL:
        print("  FAIL " + f)


if __name__ == "__main__":
    main()
