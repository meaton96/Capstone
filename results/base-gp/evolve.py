"""
@file evolve.py
@brief base-gp (2026-11-16): one GP run of an arm: evolve a (job rule, machine rule) pair on the arm's tuning cell
       (window tardiness in the twin, pooled ratio to MDD-PTECT on the same instances), then pick the run's rule on
       the validation seeds. Resumable: every generation is written to out/<arm>/run<k>/gen_<g>.json (population,
       fitness, RNG state); a rerun continues after the last one, and a run whose final.json exists is skipped.

Arms (README "Design"):
  b2         tunes on b2-cmix (B2, c ~ U[1.25, 3.5]: the final policy's training distribution), random initial population
  b2-seed    the same, with the built-in pairs MDD/SRT/EDD x PTECT/PECT/TECT seeded into the initial population
  het        tunes on het-cmix (B2, c ~ U[1.25, 3.5], speed spread s ~ U[0, 1]: the alpha policy's training
             distribution), random initial population
Seeds: generation g of run k uses tuning seeds 100000 + 10000 k + 100 g + i (i < K, the same K seeds for every
individual of the generation, a new set each generation); validation seeds 90000-90099 (all runs and arms); the test
seeds (0-39, 2000-2159) are never touched here.
Fitness: sum over the generation's seeds of the individual's window tardiness / the same sum for MDD-PTECT (lower is
better; 1 = MDD-PTECT). A seed whose episode passes the wall limit counts PENALTY x MDD-PTECT's tardiness there.
@par Usage (from the repo root)
@code{.sh}
.venv/bin/python results/base-gp/evolve.py --arm b2 --run 0 --workers 4
.venv/bin/python results/base-gp/evolve.py --arm b2 --run 0 --workers 4 --pop 12 --gens 2 --k 2 --val 4 --out <dir>   # tiny check
@endcode
"""
import argparse
import json
import os
import random
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gp                                                          # noqa: E402

ARMS = {
    "b2": {"cell": "b2-cmix", "seeded": False},
    "b2-seed": {"cell": "b2-cmix", "seeded": True},
    "het": {"cell": "het-cmix", "seeded": False},
}
SEED_PAIRS = [(gp.KNOWN["job"][j], gp.KNOWN["machine"][m]) for j in ("MDD", "SRT", "EDD")
              for m in ("PTECT", "PECT", "TECT")]
PARAMS = {
    "pop": 200, "gens": 40, "k": 10, "val": 100, "elite": 10, "tournament": 7,
    "p_xo": 0.80, "p_mut": 0.15, "p_repro": 0.05, "max_depth": 8, "init_min_depth": 2, "init_max_depth": 6,
    "p_erc": 1.0 / 12.0, "wall_limit": 30.0, "penalty": 10.0, "hof_final": 10,
}
VAL_SEEDS = list(range(90000, 90100))
## @brief Address-space cap per worker (a B2 episode is ~0.1 GB; a runaway rule fails alone).
AS_BYTES = 4 << 30


def tune_seeds(run, g, k):
    return [100000 + 10000 * run + 100 * g + i for i in range(k)]


# ── workers ──────────────────────────────────────────────────────────────────────────────────────────────────────────

_W = {}


def _init(live):
    try:
        resource.setrlimit(resource.RLIMIT_AS, (AS_BYTES, AS_BYTES))
    except (ValueError, OSError):
        pass
    import cells
    cells.setup(live)
    _W["cells"] = cells
    _W["eps"] = {}


def _episode(cell, seed):
    eps = _W["eps"]
    ep = eps.get((cell, seed))
    if ep is None:
        if len(eps) > 64:
            eps.clear()
        ep = eps[(cell, seed)] = _W["cells"].Episode(cell, seed)
    return ep


def work(task):
    """task = (cell, seed, job text or None for MDD-PTECT, machine text, wall limit) -> (task, tardiness, info)."""
    cell, seed, job, mach, wall = task
    ep = _episode(cell, seed)
    rule = ("MDD", "PTECT") if job is None else gp.rule_pair(job, mach)
    tard, info = ep.play(rule, wall_limit=wall)
    return task, tard, {"wall": info["wall"], "aborted": info["aborted"], "decisions": info["decisions"]}


# ── the run ──────────────────────────────────────────────────────────────────────────────────────────────────────────

class Evaluator:
    """Fitness on a seed set with a cache over (individual, cell, seed) and MDD-PTECT references per (cell, seed)."""

    def __init__(self, pool, cell, P):
        self.pool, self.cell, self.P = pool, cell, P
        self.refs, self.cache = {}, {}
        self.stats = {"episodes": 0, "cached": 0, "aborted": 0, "wall": 0.0}

    def _run(self, tasks):
        out = {}
        for task, tard, info in self.pool.imap_unordered(work, tasks, chunksize=1):
            out[task] = tard
            self.stats["episodes"] += 1
            self.stats["wall"] += info["wall"]
            self.stats["aborted"] += int(info["aborted"])
        return out

    def references(self, seeds):
        todo = [(self.cell, s, None, None, None) for s in seeds if s not in self.refs]
        for (cell, s, _, _, _), tard in self._run(todo).items():
            if tard is None:
                raise RuntimeError(f"MDD-PTECT aborted on {cell} seed {s}")
            self.refs[s] = tard
        return [self.refs[s] for s in seeds]

    def evaluate(self, inds, seeds):
        """Sets ind.fit (pooled ratio to MDD-PTECT over seeds) for every individual; returns per-seed tardiness of each
        unique key."""
        refs = self.references(seeds)
        uniq = {}
        for ind in inds:
            uniq.setdefault(ind.key, ind)
        tasks = []
        for key, ind in uniq.items():
            for s in seeds:
                if (key, s) in self.cache:
                    self.stats["cached"] += 1
                else:
                    tasks.append((self.cell, s, gp.to_str(ind.job), gp.to_str(ind.mach), self.P["wall_limit"]))
        tasks.sort(key=lambda t: t[1])
        for (cell, s, job, mach, _), tard in self._run(tasks).items():
            self.cache[(f"{job} | {mach}", s)] = tard
        per = {key: [self.cache[(key, s)] for s in seeds] for key in uniq}
        for ind in inds:
            tards = per[ind.key]
            num = sum(t if t is not None else self.P["penalty"] * r for t, r in zip(tards, refs))
            ind.fit = num / sum(refs)
        return per

    def trim(self, keep_seeds):
        """Drop cached episodes of seeds no longer needed (tuning seeds rotate every generation)."""
        keep = set(keep_seeds)
        self.cache = {k: v for k, v in self.cache.items() if k[1] in keep}


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=None))
    os.replace(tmp, path)


def rng_state(rng):
    v, st, g = rng.getstate()
    return [v, list(st), g]


def set_rng(rng, s):
    rng.setstate((s[0], tuple(s[1]), s[2]))


def run(args):
    import cells
    arm = ARMS[args.arm]
    P = dict(PARAMS)
    for k in ("pop", "gens", "k", "val", "elite"):
        if getattr(args, k) is not None:
            P[k] = getattr(args, k)
    out = Path(args.out) if args.out else HERE / "out" / args.arm / f"run{args.run}"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "final.json").exists():
        print(f"{out}: final.json exists, skipped")
        return
    cells.setup(args.live)
    meta = {"arm": args.arm, "run": args.run, "cell": arm["cell"], "seeded": arm["seeded"], "params": P,
            "val_seeds": VAL_SEEDS[:P["val"]], "stamp": cells.stamp(), "workers": args.workers}
    if (out / "meta.json").exists():
        old = json.loads((out / "meta.json").read_text())
        if old["params"] != P or old["cell"] != meta["cell"] or old["seeded"] != meta["seeded"]:
            raise SystemExit(f"{out}: meta.json has other settings ({old['params']}); use another --out")
        if old["stamp"] != meta["stamp"]:
            raise SystemExit(f"{out}: code changed since the run started ({old['stamp']} vs {meta['stamp']})")
    else:
        write_json(out / "meta.json", meta)
    rng = random.Random(1000 + args.run if not arm["seeded"] else 2000 + args.run)
    done = sorted(out.glob("gen_*.json"))
    ctx = get_context("fork")
    t_start = time.time()
    with ctx.Pool(args.workers, initializer=_init, initargs=(args.live,)) as pool:
        ev = Evaluator(pool, arm["cell"], P)
        if done:
            last = json.loads(done[-1].read_text())
            g0 = last["gen"] + 1
            pop = [gp.Ind.from_json(d) for d in last["pop"]]
            set_rng(rng, last["rng"])
            hof = [gp.Ind.from_json(d) for d in last["hof"]]
            print(f"resuming after generation {last['gen']}", flush=True)
        else:
            g0, hof = 0, []
            pop = gp.init_population(rng, P, SEED_PAIRS if arm["seeded"] else ())
        for g in range(g0, P["gens"]):
            t = time.time()
            if g > 0:
                # breed generation g from generation g-1 (pop holds g-1, evaluated on its seeds)
                pop.sort(key=lambda i: (i.fit, i.size))
                elite = [gp.Ind(i.job, i.mach, "elite") for i in pop[: P["elite"]]]
                pop = elite + gp.breed(rng, pop, P["pop"] - len(elite), P)
            seeds = tune_seeds(args.run, g, P["k"])
            ev.trim(seeds)
            ev.evaluate(pop, seeds)
            pop.sort(key=lambda i: (i.fit, i.size))
            best = pop[0]
            hof.append(gp.Ind(best.job, best.mach, f"best-gen{g}"))
            hof[-1].fit = best.fit
            fits = sorted(i.fit for i in pop)
            rec = {"gen": g, "seeds": seeds, "refs": [ev.refs[s] for s in seeds], "best": best.to_json(),
                   "median_fit": fits[len(fits) // 2], "unique": len({i.key for i in pop}),
                   "seconds": round(time.time() - t, 1), "stats": dict(ev.stats),
                   "pop": [i.to_json() for i in pop], "hof": [h.to_json() for h in hof], "rng": rng_state(rng)}
            write_json(out / f"gen_{g:03d}.json", rec)
            print(f"gen {g:3d}: best {best.fit:.4f} (size {best.size}) median {rec['median_fit']:.4f} "
                  f"unique {rec['unique']} {rec['seconds']:.0f} s | {gp.to_str(best.job)} | {gp.to_str(best.mach)}",
                  flush=True)
        # validation: the best of every generation and the final population's top hof_final, on the validation seeds
        last_top = [gp.Ind(i.job, i.mach, "final-top") for i in pop[: P["hof_final"]]]
        cands, seen = [], set()
        for c in hof + last_top:
            if c.key not in seen:
                seen.add(c.key)
                cands.append(gp.Ind(c.job, c.mach, c.origin))
        vseeds = VAL_SEEDS[: P["val"]]
        ev.trim([])
        t = time.time()
        per = ev.evaluate(cands, vseeds)
        cands.sort(key=lambda i: (i.fit, i.size))
        pick = cands[0]
        refs = [ev.refs[s] for s in vseeds]
        final = {"arm": args.arm, "run": args.run, "cell": arm["cell"], "job": gp.to_str(pick.job),
                 "machine": gp.to_str(pick.mach), "val_ratio": pick.fit, "val_seeds": vseeds, "val_refs": refs,
                 "val_tard": per[pick.key], "origin": pick.origin, "size": pick.size,
                 "candidates": [dict(c.to_json(), val_tard=per[c.key]) for c in cands],
                 "val_seconds": round(time.time() - t, 1), "total_seconds": round(time.time() - t_start, 1),
                 "stats": dict(ev.stats), "stamp": cells.stamp()}
        write_json(out / "final.json", final)
        print(f"picked ({pick.origin}) val ratio {pick.fit:.4f} on {len(vseeds)} seeds | {final['job']} | "
              f"{final['machine']}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--pop", type=int)
    ap.add_argument("--gens", type=int)
    ap.add_argument("--k", type=int)
    ap.add_argument("--val", type=int)
    ap.add_argument("--elite", type=int)
    ap.add_argument("--out")
    ap.add_argument("--live", action="store_true", help="use the main checkout's env/ (checks only)")
    run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
