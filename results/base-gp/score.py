"""
@file score.py
@brief base-gp (2026-11-16): held-out scoring on the comparison cells, on the test seeds of the experiments the table
       joins (README "Held-out evaluation"). Per (cell, seed) of the plan it plays
         gp       the evolved pair
         gp-job   the evolved job rule with the built-in PTECT machine rule   (B2 and spread cells; which half helps)
         gp-mach  MDD with the evolved machine rule                          (B2 and spread cells)
       or, with --ref, built-in MDD-PTECT once per (cell, seed) into out/test/mddptect/ (the run-to-run check against
       the comparison experiments' frozen-code values, which analyze.py also reads).
       One JSON line per episode goes to out/test/<name>/<cell>.jsonl; finished (variant, seed) lines are skipped, so a
       rerun resumes; out/test/<name>/DONE_<cell> marks a complete cell.
@par Usage (from the repo root)
@code{.sh}
.venv/bin/python results/base-gp/score.py --ref --plan all --workers 20
.venv/bin/python results/base-gp/score.py --final results/base-gp/out/b2/run0/final.json --plan all --workers 4
.venv/bin/python results/base-gp/score.py --final <final.json> --cells b2 --seeds 0-3 --name <id>
@endcode
"""
import argparse
import json
import sys
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evolve                                                      # noqa: E402  (worker init, AS cap, work())
import gp                                                          # noqa: E402

B2_SEEDS = "0-39,2000-2159"          # eval-v5-cmix: test 0-39 + fitting 2000-2159 (held out for every PPO family)
TEST = "0-39"
## @brief The held-out plan: cell -> seeds (README "Held-out evaluation").
PLAN = {
    "b2": B2_SEEDS, "b2-tight": B2_SEEDS, "b2-loose": B2_SEEDS,
    "s0.25": TEST, "s0.5": TEST, "s0.75": TEST, "s1": TEST,
    "m50_r052": TEST, "m75_r052": TEST, "m100_r052": TEST, "m200_r052": TEST, "m100_r035": TEST, "m100_r080": TEST,
    "m75_r035": TEST, "m150_r080": TEST,
}
MACHINE_PTECT = gp.KNOWN["machine"]["PTECT"]
JOB_MDD = gp.KNOWN["job"]["MDD"]
## @brief Wall limit per episode by floor size (s): ~30x MDD-PTECT's time (dry run), so only a runaway rule is cut.
WALL = {"m50": 120.0, "m75": 240.0, "m100": 300.0, "m150": 700.0, "m200": 900.0}
REF_NAME = "mddptect"


def wall_for(cell):
    return WALL.get(cell.split("_")[0], 30.0)


def small(cell):
    return not cell.startswith("m")


def variants(final, cell, halves_size=False):
    if final is None:
        return {"ref": (None, None)}
    job, machine = final["job"], final["machine"]
    out = {"gp": (job, machine)}
    if small(cell) or halves_size:
        out["gp-job"] = (job, MACHINE_PTECT)
        out["gp-mach"] = (JOB_MDD, machine)
    return out


def _work(vt):
    """(variant, evolve task) -> (variant, task, tardiness, info): the variant rides along, since two variants can be
    the same rule (e.g. scoring MDD-PTECT's own expression)."""
    v, task = vt
    task, tard, info = evolve.work(task)
    return v, task, tard, info


def score(final, name, plan, workers, halves_size=False, live=False):
    """final: a run's final.json dict (None = built-in MDD-PTECT, the reference)."""
    import cells
    root = HERE / "out" / "test" / name
    root.mkdir(parents=True, exist_ok=True)
    if final is not None:
        (root / "rule.json").write_text(json.dumps({"job": final["job"], "machine": final["machine"],
                                                    "source": final.get("source")}, indent=1))
    tasks, files = [], {}
    for cell, seeds in plan.items():
        if (root / f"DONE_{cell}").exists():
            continue
        path = root / f"{cell}.jsonl"
        have = set()
        if path.exists():
            have = {(d["variant"], d["seed"]) for d in map(json.loads, path.read_text().splitlines())}
        files[cell] = path
        for s in cells.parse_seeds(seeds):
            for v, (j, m) in variants(final, cell, halves_size).items():
                if (v, s) not in have:
                    tasks.append((v, (cell, s, j, m, wall_for(cell))))
    if tasks:
        tasks.sort(key=lambda t: -wall_for(t[1][0]))          # big floors first: the pool's tail is short episodes
        with get_context("fork").Pool(workers, initializer=evolve._init, initargs=(live,)) as pool:
            handles = {c: open(p, "a") for c, p in files.items()}
            try:
                for v, task, tard, info in pool.imap_unordered(_work, tasks, chunksize=1):
                    cell, s = task[0], task[1]
                    rec = {"variant": v, "seed": s, "tard": tard, **info}
                    if v == "ref":
                        rec["frozen_ref"] = cells.reference(cell, s)[0]
                    handles[cell].write(json.dumps(rec) + "\n")
                    handles[cell].flush()
            finally:
                for h in handles.values():
                    h.close()
    for cell, seeds in plan.items():
        path = root / f"{cell}.jsonl"
        if (root / f"DONE_{cell}").exists() or not path.exists():
            continue
        got = {(d["variant"], d["seed"]) for d in map(json.loads, path.read_text().splitlines())}
        want = {(v, s) for s in cells.parse_seeds(seeds) for v in variants(final, cell, halves_size)}
        if want <= got:
            (root / f"DONE_{cell}").write_text(json.dumps({"rows": len(got), "stamp": cells.stamp()}))
    print(f"{name}: {len(tasks)} episodes run", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", help="a run's final.json (or any JSON with 'arm', 'run', 'job' and 'machine')")
    ap.add_argument("--ref", action="store_true", help="score built-in MDD-PTECT into out/test/mddptect/")
    ap.add_argument("--name", help="output folder under out/test/ (default <arm>_run<k>, or mddptect with --ref)")
    ap.add_argument("--plan", choices=("all", "b2", "spread", "size"), help="cells of PLAN to score")
    ap.add_argument("--cells", help="comma list of cells (with --seeds) instead of --plan")
    ap.add_argument("--seeds")
    ap.add_argument("--halves-size", action="store_true", help="also gp-job / gp-mach on the size cells")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--live", action="store_true")
    a = ap.parse_args(argv)
    if a.ref == bool(a.final):
        ap.error("give exactly one of --final and --ref")
    final = None
    if a.final:
        final = json.loads(Path(a.final).read_text())
        final["source"] = str(a.final)
    name = a.name or (REF_NAME if a.ref else f"{final['arm']}_run{final['run']}")
    if a.cells:
        plan = {c: a.seeds or PLAN[c] for c in a.cells.split(",")}
    elif a.plan:
        pick = {"all": lambda c: True, "b2": lambda c: c.startswith("b2"), "spread": lambda c: c.startswith("s"),
                "size": lambda c: c.startswith("m")}[a.plan]
        plan = {c: s for c, s in PLAN.items() if pick(c)}
    else:
        ap.error("give --plan or --cells")
    import cells
    cells.setup(a.live)
    score(final, name, plan, a.workers, halves_size=a.halves_size, live=a.live)


if __name__ == "__main__":
    main()
