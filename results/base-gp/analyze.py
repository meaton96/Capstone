"""
@file analyze.py
@brief base-gp (2026-11-16): the one table for Ch. 4 and Ch. 5 and the pre-declared criteria (README "Criteria").
       Joins the GP test rows (out/test/<arm>_run<k>/, out/test/mddptect/) with the comparison experiments' own per-seed
       outputs on the same instances:
         final policy (train-v5-cmix family of 5, and the s3 pick)  ../eval-v5-cmix (B2 conditions),
                                                                   ../eval-alpha-spread (spread), ../rq3-size-v5 and
                                                                   ../rq3-size-grid (m50 / m75 / m100 / m200 at r052)
         alpha law alone (MDD-PTECT at the law's alpha)            B2: = MDD-PTECT (law alpha 3); ../eval-alpha-offset
                                                                   (spread, MDD-PTECT@x1); ../rq3-alpha-transport law/
         alpha policy (train-alpha-off-het family; size: + gate)   ../eval-alpha-offset (B2, spread),
                                                                   ../eval-alpha-transport-size lg (size / fleet)
       Metric: window tardiness pooled over the cell's seeds, % vs MDD-PTECT; 95% seed-bootstrap CI (10,000), better /
       worse instances, Wilcoxon signed-rank p. A family is the per-instance mean of its members (5 GP runs or 5 PPO
       seeds), as in eval-v5-cmix. Writes analysis.out and summary.csv.
       After the pre-declared Criteria block, a "post hoc (not pre-declared)" section (added 2026-11-16 after arm b2's
       result; posthoc()) compares each arm's pick with the final policy family and s3, and the family without the
       run with the worst validation ratio. Its rows go to posthoc.csv; summary.csv and the lines above it are as
       pre-declared.
@par Usage
@code{.sh}
.venv/bin/python results/base-gp/analyze.py [--arms b2,b2-seed,het] [--min-runs 5]
@endcode
"""
import argparse
import csv
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(HERE))
import cells                                                       # noqa: E402  (reference(), parse_seeds; no setup)
import score                                                       # noqa: E402  (PLAN)

TEST = HERE / "out" / "test"
SPREAD_DIR = {"b2": "0", "s0.25": "0.25", "s0.5": "0.5", "s0.75": "0.75", "s1": "1"}
LINES = []


def say(text=""):
    print(text)
    LINES.append(text)


# ── loading ──────────────────────────────────────────────────────────────────────────────────────────────────────────

def rows_csv(paths, policy_prefix):
    """{policy: {seed: tardiness (1000 job-s)}} from evaluate.py episodes.csv files, policies starting with prefix."""
    out = {}
    for p in paths:
        with open(p) as f:
            for r in csv.DictReader(f):
                if r["policy"].startswith(policy_prefix):
                    out.setdefault(r["policy"], {})[int(r["seed"])] = float(r["window_tardiness"]) / 1000.0
    return out


def family(per_policy, n=5):
    """Per-seed mean over the members (seeds where all n members exist)."""
    if len(per_policy) < n:
        return {}
    seeds = set.intersection(*(set(v) for v in per_policy.values()))
    return {s: sum(v[s] for v in per_policy.values()) / len(per_policy) for s in seeds}


def b2_split(seed):
    return "test" if seed < 40 else f"fit{2000 + 40 * ((seed - 2000) // 40)}"


def final_policy(cell):
    """({seed: family mean}, {seed: s3}) of the final policy on the cell, or ({}, {})."""
    if cell in cells.B2_CONDS:
        cond = cells.B2_CONDS[cell]
        paths = [R / "eval-v5-cmix" / sp / cond / "cmix" / "episodes.csv"
                 for sp in ("test", "fit2000", "fit2040", "fit2080", "fit2120")]
    elif cell in cells.SPREADS:
        paths = [R / "eval-alpha-spread" / "out" / SPREAD_DIR[cell] / "final" / "episodes.csv"]
    elif cell in ("m50_r052", "m100_r052"):
        m = cell.split("_")[0]
        paths = [Path(p) for p in glob.glob(str(R / "rq3-size-v5" / m / "cmix*" / "episodes.csv"))]
    elif cell in ("m75_r052", "m200_r052"):
        m = cell.split("_")[0]
        paths = [Path(p) for p in glob.glob(str(R / "rq3-size-grid" / m / "cmix_s*" / "episodes.csv"))]
    else:
        return {}, {}
    per = rows_csv([p for p in paths if p.exists()], "ckpt:train-v5-cmix_s")
    s3 = next((v for k, v in per.items() if "cmix_s3/" in k), {})
    return family(per), s3


def alpha_law(cell):
    """{seed: tardiness} of MDD-PTECT at the alpha law's alpha (B2 conditions: the law's alpha is 3 = MDD-PTECT; the
    law is defined for B2 base only, so the due-date conditions have none)."""
    if cell == "b2":
        return None                                   # = MDD-PTECT
    if cell in cells.SPREADS:
        p = R / "eval-alpha-offset" / "out" / SPREAD_DIR[cell] / "off-het" / "episodes.csv"
        return rows_csv([p], "MDD-PTECT@x1").get("MDD-PTECT@x1", {}) if p.exists() else {}
    out = {}
    for p in glob.glob(str(R / "rq3-alpha-transport" / "out" / cell / "law" / "s*.json")):
        d = json.loads(Path(p).read_text())
        key = [k for k in d if k.startswith("MDD-PTECT@")]
        out[int(Path(p).stem[1:])] = d[key[0]]["total"]
    return out


def alpha_policy(cell):
    """{seed: family mean} of paper B's alpha policy: train-alpha-off-het (B2 base, spread), law + gate lg (size)."""
    if cell == "b2" or cell in cells.SPREADS:
        p = R / "eval-alpha-offset" / "out" / SPREAD_DIR[cell] / "off-het" / "episodes.csv"
        return family(rows_csv([p], "ckpt:train-alpha-off-het_s")) if p.exists() else {}
    paths = glob.glob(str(R / "eval-alpha-transport-size" / "out" / cell / "lg_*" / "episodes.csv"))
    return family(rows_csv([Path(p) for p in paths], "ckpt:train-alpha-off-het_s")) if paths else {}


def jsonl(path, variant):
    if not path.exists():
        return {}
    return {d["seed"]: d["tard"] for d in map(json.loads, path.read_text().splitlines()) if d["variant"] == variant}


def mddptect(cell):
    """{seed: tardiness}: this harness's built-in MDD-PTECT run (out/test/mddptect), else the frozen reference."""
    live = jsonl(TEST / score.REF_NAME / f"{cell}.jsonl", "ref")
    out = {}
    for s in cells.parse_seeds(score.PLAN[cell]):
        v = live.get(s)
        out[s] = v if v is not None else cells.reference(cell, s)[0]
    return {s: v for s, v in out.items() if v is not None}


def gp_runs(arm, cell, variant="gp", quiet=False):
    """{run: {seed: tardiness}} of an arm's scored runs (an aborted episode counts as missing)."""
    out = {}
    for d in sorted(TEST.glob(f"{arm}_run*")):
        r = jsonl(d / f"{cell}.jsonl", variant)
        cut = sorted(s for s, v in r.items() if v is None)
        if cut and not quiet:  # an episode over the wall limit: dropping it would favour the rule, so it is flagged
            say(f"  WARNING {d.name} {cell} {variant}: {len(cut)} episode(s) cut at the wall limit (seeds {cut[:10]}); "
                f"they are left out of every comparison of this run")
        r = {s: v for s, v in r.items() if v is not None}
        if r:
            out[int(d.name.split("_run")[1])] = r
    return out


def gp_pick(arm):
    """The arm's pick: the run with the lowest validation ratio (README: decided on the validation seeds only)."""
    best = None
    for p in sorted((HERE / "out" / arm).glob("run*/final.json")):
        d = json.loads(p.read_text())
        if best is None or d["val_ratio"] < best[1]:
            best = (d["run"], d["val_ratio"])
    return best


# ── statistics ───────────────────────────────────────────────────────────────────────────────────────────────────────

def compare(a, b, n_boot=10000):
    """a vs b on their common seeds: pooled % (sum a / sum b - 1), bootstrap CI, better / worse, Wilcoxon p."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    x = np.array([a[s] for s in seeds])
    y = np.array([b[s] for s in seeds])
    pct = (x.sum() / y.sum() - 1.0) * 100.0
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(seeds), size=(n_boot, len(seeds)))
    boot = (x[idx].sum(1) / y[idx].sum(1) - 1.0) * 100.0
    lo, hi = np.percentile(boot, [2.5, 97.5])
    d = x - y
    try:
        from scipy.stats import wilcoxon
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        p = float("nan")
    return {"n": len(seeds), "pct": pct, "lo": lo, "hi": hi, "better": int((d < 0).sum()), "worse": int((d > 0).sum()),
            "p": p}


def fmt(c):
    if c is None:
        return "–"
    return f"{c['pct']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['better']}/{c['worse']} p {c['p']:.2g} (n {c['n']})"


def sig_below(c):
    return c is not None and c["hi"] < 0 and c["p"] < 0.05


def sig_above(c):
    return c is not None and c["lo"] > 0 and c["p"] < 0.05


# ── main ─────────────────────────────────────────────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="b2,b2-seed,het")
    ap.add_argument("--min-runs", type=int, default=5, help="runs an arm needs for its family row")
    a = ap.parse_args(argv)
    arms = [x for x in a.arms.split(",") if x]
    summary = []
    say("base-gp analysis: window tardiness, % vs MDD-PTECT pooled over the cell's seeds, 95% bootstrap CI, "
        "better/worse, Wilcoxon p")
    fams = {}
    for cell in score.PLAN:
        ref = mddptect(cell)
        if not ref:
            continue
        say(f"\n== {cell} (seeds {score.PLAN[cell]}; MDD-PTECT {sum(ref.values()) / len(ref):.1f} k job-s per instance)")
        fp, s3 = final_policy(cell)
        law = alpha_law(cell)
        pol = alpha_policy(cell)
        rows = [("final policy (cmix family)", fp), ("final policy pick (cmix s3)", s3),
                ("alpha law alone", ref if law is None else law), ("alpha policy (off-het; size: law + gate)", pol)]
        for arm in arms:
            runs = gp_runs(arm, cell)
            if not runs:
                continue
            for k, r in sorted(runs.items()):
                rows.append((f"GP {arm} run {k}", r))
            if len(runs) >= a.min_runs:
                fam = family(runs, len(runs))
                fams[(arm, cell)] = fam
                rows.append((f"GP {arm} family ({len(runs)} runs)", fam))
            pick = gp_pick(arm)
            if pick and pick[0] in runs:
                rows.append((f"GP {arm} pick (run {pick[0]})", runs[pick[0]]))
            for half in ("gp-job", "gp-mach"):
                hr = gp_runs(arm, cell, half)
                if len(hr) >= a.min_runs:
                    rows.append((f"GP {arm} family, {half}", family(hr, len(hr))))
        for name, vals in rows:
            c = compare(vals, ref) if vals else None
            say(f"  {name:44s} {fmt(c)}")
            if c:
                summary.append({"cell": cell, "method": name, **{k: c[k] for k in ("n", "pct", "lo", "hi", "better",
                                                                                 "worse", "p")}})
            if name.startswith("GP") and "family (" in name and fp:
                say(f"  {'   vs final policy family':44s} {fmt(compare(vals, fp))}")
            if name.startswith("GP") and "family (" in name and pol and cell != "b2-tight" and cell != "b2-loose":
                say(f"  {'   vs alpha policy':44s} {fmt(compare(vals, pol))}")
            if name.startswith("GP") and "family (" in name and law:
                say(f"  {'   vs alpha law alone':44s} {fmt(compare(vals, law))}")
    criteria(fams, arms)
    try:                                   # post hoc rows must never cost the lab the pre-declared output
        post = posthoc(arms)
    except Exception as e:                 # noqa: BLE001
        import traceback
        traceback.print_exc()
        say(f"\n== post hoc (not pre-declared): FAILED ({type(e).__name__}: {e})")
        post = []
    (HERE / "analysis.out").write_text("\n".join(LINES) + "\n")
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cell", "method", "n", "pct", "lo", "hi", "better", "worse", "p"])
        w.writeheader()
        w.writerows(summary)
    with open(HERE / "posthoc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["arm", "cell", "method", "n", "pct", "lo", "hi", "better", "worse", "p"])
        w.writeheader()
        w.writerows(post)


def per_run_pct(arm, cell, ref):
    return {k: (sum(v[s] for s in v) / sum(ref[s] for s in v) - 1) * 100 for k, v in gp_runs(arm, cell).items()
            if all(s in ref for s in v)}


def criteria(fams, arms):
    say("\n== Criteria (README, pre-declared 2026-11-16)")
    ref = mddptect("b2")
    fam = fams.get(("b2", "b2"))
    if fam is None:
        say("  G1: arm b2 not complete")
        return
    c = compare(fam, ref)
    runs = per_run_pct("b2", "b2", ref)
    say(f"  G1  arm b2 family vs MDD-PTECT, B2 base, 200 seeds: {fmt(c)} -> {'PASS' if sig_below(c) else 'FAIL'}")
    if len(runs) >= 2:
        from scipy.stats import ttest_1samp
        v = list(runs.values())
        say(f"      per run: {', '.join(f'{k}: {x:+.2f}' for k, x in sorted(runs.items()))}; one-sample t p "
            f"{ttest_1samp(v, 0.0).pvalue:.2g}")
    for cell in ("b2-tight", "b2", "b2-loose"):
        fp, _ = final_policy(cell)
        f = fams.get(("b2", cell))
        if not (fp and f):
            continue
        cc = compare(f, fp)
        ppo = {k: (sum(v.values()) / sum(mddptect(cell)[s] for s in v) - 1) * 100
               for k, v in rows_seeds_cmix(cell).items()}
        gpr = per_run_pct("b2", cell, mddptect(cell))
        mw = float("nan")
        if len(ppo) >= 2 and len(gpr) >= 2:
            from scipy.stats import mannwhitneyu
            mw = mannwhitneyu(list(gpr.values()), list(ppo.values())).pvalue
        verdict = ("GP better" if sig_below(cc) and mw < 0.05 else "final policy better" if sig_above(cc) and mw < 0.05
                   else "parity (not separable at both the instance and the run level)")
        say(f"  C1  {cell}: GP b2 family vs final policy family {fmt(cc)}; run level MW p {mw:.2g} -> {verdict}")
    for arm in arms:
        cs = [(cell, fams.get((arm, cell))) for cell in ("s0.5", "s0.75", "s1")]
        if all(f for _, f in cs):
            pooled_gp = {(cell, s): v for cell, f in cs for s, v in f.items()}
            law = {(cell, s): v for cell, _ in cs for s, v in alpha_law(cell).items()}
            pol = {(cell, s): v for cell, _ in cs for s, v in alpha_policy(cell).items()}
            say(f"  C2  spread s 0.5-1 pooled, GP {arm} family vs alpha law alone {fmt(compare(pooled_gp, law))}")
            say(f"      vs alpha policy (off-het) {fmt(compare(pooled_gp, pol))}")
        for cell in ("m100_r052", "m200_r052", "m100_r035"):
            f = fams.get((arm, cell))
            if f:
                say(f"  C2  {cell}, GP {arm} family vs law + gate {fmt(compare(f, alpha_policy(cell)))}; "
                    f"vs MDD-PTECT {fmt(compare(f, mddptect(cell)))}")
    if ("b2-seed", "b2") in fams:
        say(f"  S   b2-seed family vs b2 family at B2 base {fmt(compare(fams[('b2-seed', 'b2')], fam))}")
    # Added 2026-11-17: pre-declared tests the first version did not print. The lines above are unchanged.
    seeded_branch(fams)
    c2_verdicts(fams, arms)


def c1_test(arm, cell, fams):
    """C1 of an arm's family on a B2 condition, as for arm b2 above: (instance comparison, run-level MW p, verdict),
    or None."""
    fp, _ = final_policy(cell)
    f = fams.get((arm, cell))
    if not (fp and f):
        return None
    cc = compare(f, fp)
    ppo = {k: (sum(v.values()) / sum(mddptect(cell)[s] for s in v) - 1) * 100
           for k, v in rows_seeds_cmix(cell).items()}
    gpr = per_run_pct(arm, cell, mddptect(cell))
    mw = float("nan")
    if len(ppo) >= 2 and len(gpr) >= 2:
        from scipy.stats import mannwhitneyu
        mw = mannwhitneyu(list(gpr.values()), list(ppo.values())).pvalue
    verdict = ("GP better" if sig_below(cc) and mw < 0.05 else "final policy better" if sig_above(cc) and mw < 0.05
               else "parity (not separable at both the instance and the run level)")
    return cc, mw, verdict


def seeded_branch(fams):
    """Rule N's seeded branch (README Criteria, N): "G1 FAIL but b2-seed passes the same test ... The seeded pick goes
    to Unity only if it beats the final policy (C1)". G1's and C1's tests applied to arm b2-seed."""
    fam = fams.get(("b2-seed", "b2"))
    g1 = fams.get(("b2", "b2"))
    if fam is None or g1 is None:
        return
    ref = mddptect("b2")
    say("  -- rule N, seeded branch: G1's and C1's tests on arm b2-seed (printed from 2026-11-17)")
    c = compare(fam, ref)
    say(f"  N   G1 test, arm b2-seed family vs MDD-PTECT, B2 base, 200 seeds: {fmt(c)} -> "
        f"{'PASS' if sig_below(c) else 'FAIL'}")
    runs = per_run_pct("b2-seed", "b2", ref)
    if len(runs) >= 2:
        from scipy.stats import ttest_1samp
        say(f"      per run: {', '.join(f'{k}: {x:+.2f}' for k, x in sorted(runs.items()))}; one-sample t p "
            f"{ttest_1samp(list(runs.values()), 0.0).pvalue:.2g}")
    for cell in ("b2-tight", "b2", "b2-loose"):
        r = c1_test("b2-seed", cell, fams)
        if r:
            say(f"  C1  {cell}: GP b2-seed family vs final policy family {fmt(r[0])}; run level MW p {r[1]:.2g} -> "
                f"{r[2]}")


def c2_verdicts(fams, arms):
    """C2's verdict words (README: "as in C1, at the instance level"), pooled and per spread cell and on the size
    cells. The numbers of the pooled and size rows are those printed above."""
    def word(c, other):
        return "–" if c is None else "GP better" if sig_below(c) else f"{other} better" if sig_above(c) else "parity"
    head = False
    for arm in arms:
        cs = [(cell, fams.get((arm, cell))) for cell in ("s0.5", "s0.75", "s1")]
        lines = []
        if all(f for _, f in cs):
            pooled_gp = {(cell, s): v for cell, f in cs for s, v in f.items()}
            law = {(cell, s): v for cell, _ in cs for s, v in alpha_law(cell).items()}
            pol = {(cell, s): v for cell, _ in cs for s, v in alpha_policy(cell).items()}
            for name, other in (("alpha law alone", law), ("alpha policy", pol)):
                c = compare(pooled_gp, other)
                lines.append(f"  C2  spread s 0.5-1 pooled, GP {arm} family vs {name}: {word(c, name)}")
            for cell, f in cs:
                for name, other in (("alpha law alone", alpha_law(cell)), ("alpha policy", alpha_policy(cell))):
                    c = compare(f, other)
                    lines.append(f"  C2  {cell}, GP {arm} family vs {name}: {fmt(c)} -> {word(c, name)}")
        for cell in ("m100_r052", "m200_r052", "m100_r035"):
            f = fams.get((arm, cell))
            if f:
                lines.append(f"  C2  {cell}, GP {arm} family vs law + gate: "
                             f"{word(compare(f, alpha_policy(cell)), 'law + gate')}")
        if lines and not head:
            say("  -- C2 verdicts, instance level (printed from 2026-11-17)")
            head = True
        for line in lines:
            say(line)


def rows_seeds_cmix(cell):
    """{policy: {seed: tardiness}} of the 5 cmix seeds on a B2 condition (run-level comparison)."""
    cond = cells.B2_CONDS[cell]
    paths = [R / "eval-v5-cmix" / sp / cond / "cmix" / "episodes.csv"
             for sp in ("test", "fit2000", "fit2040", "fit2080", "fit2120")]
    return rows_csv([p for p in paths if p.exists()], "ckpt:train-v5-cmix_s")


# ── post hoc (not pre-declared) ──────────────────────────────────────────────────────────────────────────────────────

TEST_SEEDS = range(0, 40)   # out of sample for both picks: cmix s3 was picked on the fitting seeds 2000-2159


def val_ratios(arm):
    """{run: validation ratio} from out/<arm>/run*/final.json."""
    out = {}
    for p in sorted((HERE / "out" / arm).glob("run*/final.json")):
        d = json.loads(p.read_text())
        out[int(d["run"])] = float(d["val_ratio"])
    return out


def posthoc(arms):
    """Rows asked for after arm b2's result (2026-11-16); not pre-declared, so they carry no verdict:
      - the pick (lowest validation ratio) vs the final policy family, and vs cmix s3 on all 200 seeds and on the test
        seeds 0-39 only (there both picks are out of sample; s3 was picked on the fitting seeds 2000-2159); on the
        test seeds also the pick and s3 vs MDD-PTECT and the pick vs the final policy family;
      - the family without the run with the worst validation ratio, and the family of the runs with a validation
        ratio below 1 (both chosen on the validation seeds only), vs MDD-PTECT and vs the final policy family;
      - on C2's cells, the pick vs the alpha law alone and vs the alpha policy (law + gate on the size cells)."""
    out = []
    say("\n== post hoc (not pre-declared; added 2026-11-16 after arm b2's result, README \"Results\")")

    def row(arm, cell, name, c):
        say(f"    {name:58s} {fmt(c)}")
        if c:
            out.append({"arm": arm, "cell": cell, "method": name,
                        **{k: c[k] for k in ("n", "pct", "lo", "hi", "better", "worse", "p")}})

    def test_only(d):
        return {s: v for s, v in d.items() if s in TEST_SEEDS}

    for arm in arms:
        vals = val_ratios(arm)
        if not vals or not gp_runs(arm, "b2", quiet=True):
            continue
        pick = min(vals, key=vals.get)
        worst = max(vals, key=vals.get)
        screened = sorted(k for k, v in vals.items() if v < 1.0)
        say(f"  -- {arm}: validation ratio {', '.join(f'{k}: {v:.3f}' for k, v in sorted(vals.items()))}; pick run "
            f"{pick}, worst run {worst}, ratio < 1: runs {screened}")
        for cell in ("b2-tight", "b2", "b2-loose"):
            runs = gp_runs(arm, cell, quiet=True)
            if pick not in runs:
                continue
            ref = mddptect(cell)
            fp, s3 = final_policy(cell)
            g = runs[pick]
            say(f"  {cell}")
            row(arm, cell, f"pick (run {pick}) vs final policy family", compare(g, fp) if fp else None)
            row(arm, cell, f"pick (run {pick}) vs cmix s3, 200 seeds", compare(g, s3) if s3 else None)
            row(arm, cell, f"pick (run {pick}) vs cmix s3, test seeds 0-39",
                compare(test_only(g), test_only(s3)) if s3 else None)
            row(arm, cell, f"pick (run {pick}) vs MDD-PTECT, test seeds 0-39", compare(test_only(g), test_only(ref)))
            row(arm, cell, "cmix s3 vs MDD-PTECT, test seeds 0-39",
                compare(test_only(s3), test_only(ref)) if s3 else None)
            row(arm, cell, f"pick (run {pick}) vs final policy family, test seeds 0-39",
                compare(test_only(g), test_only(fp)) if fp else None)
            if len(runs) < len(vals):
                continue
            for label, keep in ((f"family without worst-validation run {worst}", [k for k in runs if k != worst]),
                                (f"family of val-ratio < 1 runs {screened}", [k for k in runs if k in screened])):
                f = family({k: runs[k] for k in keep}, len(keep)) if keep else {}
                row(arm, cell, f"{label} vs MDD-PTECT", compare(f, ref) if f else None)
                row(arm, cell, f"{label} vs final policy family", compare(f, fp) if f and fp else None)
        cs = ("s0.5", "s0.75", "s1")
        pr = {c: gp_runs(arm, c, quiet=True).get(pick) for c in cs}
        if all(pr.values()):
            pooled = {(c, s): v for c in cs for s, v in pr[c].items()}
            law = {(c, s): v for c in cs for s, v in alpha_law(c).items()}
            pol = {(c, s): v for c in cs for s, v in alpha_policy(c).items()}
            say("  spread s 0.5-1 pooled")
            row(arm, "s0.5-1", f"pick (run {pick}) vs alpha law alone", compare(pooled, law))
            row(arm, "s0.5-1", f"pick (run {pick}) vs alpha policy (off-het)", compare(pooled, pol))
        for cell in ("m100_r052", "m200_r052", "m100_r035"):
            g = gp_runs(arm, cell, quiet=True).get(pick)
            if g:
                say(f"  {cell}")
                row(arm, cell, f"pick (run {pick}) vs law + gate", compare(g, alpha_policy(cell)))
    return out


if __name__ == "__main__":
    main()
