"""
@file analyze.py
@brief twin-sync-poc analysis (criteria pre-declared in README.md §6, approved 11-16 before any Unity result of the
       planner): checks K1-K3, criteria G1-G3, and the reported comparisons.
Sources (B2 test seeds 0-19, window tardiness):
  Unity  out/<arm>_s*/ (finished tasks only): episodes.csv, plan_s<seed>.json
  twin   ../rq2-replan/out/exact-d<D>/s<seed>.json (real = the planner, mdd_ptect = the reference; same instances)
  K1     ../eval-alpha-unity/out/b2/pdr_s*/episodes.csv (Unity MDD-PTECT on the previous player, 22891261)
Metric: % vs MDD-PTECT in the same simulator, pooled over seeds (sum / sum - 1), 95% seed-bootstrap CI (10,000
resamples), better / worse seeds, two-sided Wilcoxon on the per-seed differences. Retention = Unity % / twin % with a
joint bootstrap (the same resampled seeds in both).
Outputs: analysis.out (stdout), summary.csv.
@par Usage
@code{.sh}
.venv/bin/python results/twin-sync-poc/analyze.py > results/twin-sync-poc/analysis.out
@endcode
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(HERE))
import task  # noqa: E402

KEYS = ("window_tardiness", "decisions", "jobs_exited", "makespan", "instance_hash")
SEEDS = list(range(20))
N_BOOT = 10_000
REF_K1 = R / "eval-alpha-unity" / "out" / "b2"
if not REF_K1.exists():
    REF_K1 = Path.home() / "Documents/Github/Capstone/results/eval-alpha-unity/out/b2"


def unity_rows(arm):
    rows, plans = {}, {}
    for d in sorted((HERE / "out").glob(f"{arm}_s*")):
        if not (d / "DONE").exists():
            continue
        with open(d / "episodes.csv") as f:
            for r in csv.DictReader(f):
                rows[int(r["seed"])] = r
        for p in d.glob("plan_s*.json"):
            log = json.loads(p.read_text())
            plans[int(log["seed"])] = log
    return rows, plans


def twin(interval, seed):
    d = json.loads((task.REPLAN / f"exact-d{interval}" / f"s{seed}.json").read_text())
    return d["real"], d["mdd_ptect"], d["schedule"]


def compare(a, b, seeds, rng_seed=0):
    """% of a vs b pooled over seeds, CI, better / worse, Wilcoxon p; None if no seeds."""
    if not seeds:
        return None
    x, y = np.array([a[s] for s in seeds], float), np.array([b[s] for s in seeds], float)
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(seeds), size=(N_BOOT, len(seeds)))
    boot = 100.0 * (x[idx].sum(1) / y[idx].sum(1) - 1.0)
    diff = x - y
    p = wilcoxon(diff).pvalue if np.any(diff != 0) else 1.0
    return {"pct": 100.0 * (x.sum() / y.sum() - 1.0), "lo": float(np.percentile(boot, 2.5)),
            "hi": float(np.percentile(boot, 97.5)), "better": int((diff < 0).sum()), "worse": int((diff > 0).sum()),
            "p": float(p), "n": len(seeds), "idx": idx, "x": x, "y": y}


def retention(cu, ct):
    """Unity % / twin % on the same seeds, with the joint bootstrap (both use compare's resample indices)."""
    if cu is None or ct is None:
        return None
    idx = cu["idx"]
    bu = 100.0 * (cu["x"][idx].sum(1) / cu["y"][idx].sum(1) - 1.0)
    bt = 100.0 * (ct["x"][idx].sum(1) / ct["y"][idx].sum(1) - 1.0)
    r = bu / bt
    return {"ratio": cu["pct"] / ct["pct"], "lo": float(np.percentile(r, 2.5)), "hi": float(np.percentile(r, 97.5))}


def fmt(c):
    if c is None:
        return "n/a"
    return (f"{c['pct']:+.2f}% [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['better']}/{c['worse']} p {c['p']:.2g} "
            f"(n {c['n']})")


def main():
    arms = {a: unity_rows(a) for a in task.ARMS}
    wt = {a: {s: float(r["window_tardiness"]) for s, r in rows.items()} for a, (rows, _) in arms.items()}
    pdr_rows = arms["pdr"][0]
    print("twin-sync-poc analysis (README §6). Unity tasks finished:",
          {a: len(r) for a, (r, _) in arms.items()})

    # ── checks ──
    print("\nChecks")
    ref = {}
    for f in sorted(REF_K1.glob("pdr_s*/episodes.csv")):
        with open(f) as fh:
            for r in csv.DictReader(fh):
                ref[int(r["seed"])] = r
    k1_bad = [s for s in pdr_rows if s in ref and any(pdr_rows[s][k] != ref[s][k] for k in KEYS)]
    k1_n = len([s for s in pdr_rows if s in ref])
    k1 = k1_n > 0 and not k1_bad
    print(f"  K1 pdr (new player, -twinsync on) = eval-alpha-unity pdr rows: {k1_n - len(k1_bad)}/{k1_n} seeds "
          f"identical -> {'PASS' if k1 else 'FAIL'} {k1_bad[:5]}")
    print("  K2 the build checks (../dev-twin-sync README): read there")
    k3_issues = []
    for a in task.ARMS:
        rows, plans = arms[a]
        for s, r in rows.items():
            if r["deadlock"] == "True" or r["timed_out"] == "True" or r["tick_error"] == "True":
                k3_issues.append((a, s, "deadlock/time-out/tick error"))
            log = plans.get(s)
            if log is None:
                k3_issues.append((a, s, "no plan log"))
                continue
            if not log["jobs_match"] or log["gaps"]:
                k3_issues.append((a, s, "jobs or snapshot gaps"))
            mode, interval = task.parse_arm(a)
            if mode == "sync":
                n = int(round(task.WINDOW / interval))
                if len(log["replans"]) != n:
                    k3_issues.append((a, s, f"{len(log['replans'])} re-plans, expected {n}"))
                if any(x["roundtrip_n"] for x in log["replans"]):
                    k3_issues.append((a, s, "round-trip differences"))
    k3 = not k3_issues
    print(f"  K3 episodes clean, all re-plans made, snapshots imported and round-tripped: "
          f"{'PASS' if k3 else 'FAIL'} {k3_issues[:8]}")
    # 11-17 correction (README §13): the round trip recomputed with the corrected comparator (k3_recheck.py) replaces
    # the run-time one; every other K3 item is unchanged
    rc = HERE / "k3_recheck.json"
    if rc.exists() and json.loads(rc.read_text())["k3_roundtrip_pass"]:
        k3_issues = [x for x in k3_issues if x[2] != "round-trip differences"]
        k3 = not k3_issues
        print(f"  K3 with the corrected round trip (k3_recheck.out, README §13): {'PASS' if k3 else 'FAIL'} "
              f"{k3_issues[:8]}")

    # ── criteria ──
    out_rows = []
    res = {}
    for interval in (300, 120):
        arm = f"sync-d{interval}"
        seeds = sorted(set(wt[arm]) & set(wt["pdr"]))
        tw = {s: twin(interval, s) for s in seeds}
        cu = compare(wt[arm], wt["pdr"], seeds)
        ct = compare({s: tw[s][0] for s in seeds}, {s: tw[s][1] for s in seeds}, seeds)
        ret = retention(cu, ct)
        g1 = cu is not None and cu["pct"] < 0 and cu["p"] < 0.05
        g2 = cu is not None and ct is not None and cu["pct"] <= 0.5 * ct["pct"]
        res[interval] = (cu, ct, ret, g1, g2)
        out_rows.append({"arm": arm, "unity_pct": cu and cu["pct"], "unity_lo": cu and cu["lo"],
                         "unity_hi": cu and cu["hi"], "unity_p": cu and cu["p"], "twin_pct": ct and ct["pct"],
                         "retention": ret and ret["ratio"], "ret_lo": ret and ret["lo"], "ret_hi": ret and ret["hi"],
                         "seeds": len(seeds)})
    print("\nCriteria (Unity, % vs MDD-PTECT in Unity; twin = rq2-replan on the same seeds)")
    for interval in (300, 120):
        cu, ct, ret, g1, g2 = res[interval]
        print(f"  sync-d{interval}: Unity {fmt(cu)}")
        print(f"               twin  {fmt(ct)}")
        if ret:
            print(f"               retention {ret['ratio']:.2f} [{ret['lo']:.2f}, {ret['hi']:.2f}]")
    g1, g2 = res[300][3], res[300][4]
    g3 = res[120][3] and res[120][4]
    print(f"  G1 (sync-d300 significantly better than MDD-PTECT in Unity): {'PASS' if g1 else 'FAIL'}")
    print(f"  G2 (sync-d300 keeps >= 50% of the twin gain): {'PASS' if g2 else 'FAIL'}")
    print(f"  G3 (G1 and G2 at 120 s): {'PASS' if g3 else 'FAIL'}")
    short = {a: len(wt[a]) for a in task.ARMS if len(wt[a]) < len(SEEDS)}
    if short:
        print(f"  -> INCOMPLETE ({short} of {len(SEEDS)} seeds): the criteria are read on seeds 0-19 only")
    elif not (k1 and k3):
        print("  -> a check failed: the criteria are not read (fix and rerun)")
    elif g1 and g2 and g3:
        print("  -> G1-G3 PASS: the planner keeps most of its gain with Unity as the plant on B2")
    elif g1:
        print("  -> G1 PASS, G2 or G3 FAIL: the gain carries but shrinks (partial transfer)")
    else:
        print("  -> G1 FAIL: the gain does not carry to Unity")

    # ── reported ──
    print("\nReported (not gating)")
    for interval in (300, 120):
        arm, opn = f"sync-d{interval}", f"open-d{interval}"
        seeds = sorted(set(wt[opn]) & set(wt["pdr"]))
        print(f"  open-d{interval} (no sync) vs MDD-PTECT: {fmt(compare(wt[opn], wt['pdr'], seeds))}")
        both = sorted(set(wt[arm]) & set(wt[opn]))
        print(f"  value of sync at {interval} s (sync vs open, paired): {fmt(compare(wt[arm], wt[opn], both, 1))}")
    both = sorted(set(wt["sync-d120"]) & set(wt["sync-d300"]))
    print(f"  Unity 120 s vs 300 s (sync): {fmt(compare(wt['sync-d120'], wt['sync-d300'], both, 2))}")
    seeds = sorted(wt["pdr"])
    print(f"  MDD-PTECT Unity vs twin: {fmt(compare(wt['pdr'], {s: twin(300, s)[1] * 1000.0 for s in seeds}, seeds, 3))}")
    for interval in (300, 120):
        _, plans = arms[f"sync-d{interval}"]
        agree, n_slots, ps, pe_jobs, pe_pos, stats = 0, 0, [], [], [], {}
        for s, log in plans.items():
            sched = log["schedule"]
            ts = twin(interval, s)[2]
            agree += sum(a == b for a, b in zip(sched, ts))
            n_slots += min(len(sched), len(ts))
            ps += [x["plan_seconds"] + x["import_seconds"] for x in log["replans"]]
            pe_jobs += [e["jobs_same_share"] for e in log["pred_err"]]
            pe_pos += [e["agv_pos_err_mean"] for e in log["pred_err"]]
            for x in log["replans"]:
                for k, v in x["sync_stats"].items():
                    stats[k] = stats.get(k, 0) + v
        if n_slots:
            print(f"  sync-d{interval}: pair agrees with the twin-only planner in {100 * agree / n_slots:.1f}% of "
                  f"{n_slots} slots; plan seconds per re-plan mean {np.mean(ps):.1f} max {np.max(ps):.1f}; "
                  f"one-interval prediction: jobs in the predicted state {100 * np.mean(pe_jobs):.1f}%, AGV position "
                  f"error {np.mean(pe_pos):.2f} m; import mapped approximately {stats}")
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)


if __name__ == "__main__":
    main()
