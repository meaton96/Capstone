"""
@file analyze.py
@brief eval-gp-unity: checks K1-K4 and the criteria U1-U3, pre-declared 2026-11-17 before any Unity result of the GP
       rules (README "Criteria"; the smoke on base seed 0 checked the plumbing and is not counted).
@details Unity rows: out/<cond>/<policy>_s<seeds>/episodes.csv (tasks with DONE). Reused Unity rows of the final policy
         (cmix s3) and their MDD-PTECT: ../eval-v5-cmix-unity/runs/{base,due-loose}/pc (seeds 0-39) and
         ../rq3-gen-v5-unity-cmix/runs/due-tight/pc (0-19); due-tight 20-39 from this run's s3t tasks. Twin rows on the
         same seeds: ../base-gp/out/test (the GP picks, MDD-PTECT) and ../eval-v5-cmix/test (cmix s3).
         Metric: window tardiness pooled over test seeds 0-39, % vs the reference, 95% seed-bootstrap CI (10,000, rng 0),
         better / worse, Wilcoxon p; "significant" = CI excludes 0 and p < 0.05. Writes analysis.out, summary.csv.
@par Usage
@code{.sh}
.venv/bin/python results/eval-gp-unity/analyze.py
@endcode
"""
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE.parent
OUT = HERE / "out"
SEEDS = list(range(40))
CONDS = {"tight": "due-tight", "base": "base", "loose": "due-loose"}
CELL = {"tight": "b2-tight", "base": "b2", "loose": "b2-loose"}
ARMS = {"gpseed": ("seeded pick (b2-seed run 1)", "b2-seed_run1"),
        "gpb2": ("b2 pick (b2 run 4)", "b2_run4"),
        "gphet": ("het pick (het run 4)", "het_run4")}
FIELDS = ("window_tardiness", "jobs_exited", "decisions", "makespan", "instance_hash")
CMIX = "cmix_s3/"
LINES, SUMMARY = [], []


def say(text=""):
    print(text)
    LINES.append(text)


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def unity(cond, policy, which=None):
    """{seed: row} of this run's tasks <policy>_s*/ (DONE only); which picks a policy name inside s3 tasks."""
    out = {}
    for d in sorted((OUT / cond).glob(f"{policy}_s*")):
        if not (d / "DONE").exists():
            continue
        for r in read_csv(d / "episodes.csv"):
            if which is None or which(r["policy"]):
                out[int(r["seed"])] = r
    return out


def reused(cond, which):
    """{seed: row} of the earlier Unity runs (final policy and its MDD-PTECT)."""
    if cond == "tight":
        dirs = [R / "rq3-gen-v5-unity-cmix" / "runs" / "due-tight" / "pc" / f"s{s}" for s in SEEDS]
    else:
        dirs = [R / "eval-v5-cmix-unity" / "runs" / CONDS[cond] / "pc" / f"s{s}" for s in SEEDS]
    out = {}
    for d in dirs:
        if (d / "episodes.csv").exists():
            for r in read_csv(d / "episodes.csv"):
                if which(r["policy"]):
                    out[int(r["seed"])] = r
    return out


def tard(rows):
    return {s: float(r["window_tardiness"]) / 1000.0 for s, r in rows.items()}


def twin_gp(cond, arm):
    p = R / "base-gp" / "out" / "test" / ARMS[arm][1] / f"{CELL[cond]}.jsonl"
    rows = [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
    return {d["seed"]: d["tard"] for d in rows if d["variant"] == "gp" and d["seed"] in SEEDS and d["tard"] is not None}


def twin_ref(cond):
    p = R / "base-gp" / "out" / "test" / "mddptect" / f"{CELL[cond]}.jsonl"
    return {d["seed"]: d["tard"] for d in map(json.loads, p.read_text().splitlines()) if d["seed"] in SEEDS}


def twin_s3(cond):
    p = R / "eval-v5-cmix" / "test" / CONDS[cond] / "cmix" / "episodes.csv"
    return {int(r["seed"]): float(r["window_tardiness"]) / 1000.0 for r in read_csv(p)
            if CMIX in r["policy"] and int(r["seed"]) in SEEDS}


def compare(a, b, n_boot=10000):
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    x, y = np.array([a[s] for s in seeds]), np.array([b[s] for s in seeds])
    pct = (x.sum() / y.sum() - 1.0) * 100.0
    idx = np.random.default_rng(0).integers(0, len(seeds), size=(n_boot, len(seeds)))
    lo, hi = np.percentile((x[idx].sum(1) / y[idx].sum(1) - 1.0) * 100.0, [2.5, 97.5])
    d = x - y
    from scipy.stats import wilcoxon
    p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
    return {"n": len(seeds), "pct": pct, "lo": lo, "hi": hi, "better": int((d < 0).sum()), "worse": int((d > 0).sum()),
            "p": p}


def transfer(gu, ru, gt, rt, n_boot=10000):
    """Unity % minus twin % of the same comparison on the same seeds, paired seed bootstrap."""
    seeds = sorted(set(gu) & set(ru) & set(gt) & set(rt))
    if not seeds:
        return None
    a, b, c, d = (np.array([m[s] for s in seeds]) for m in (gu, ru, gt, rt))
    u, t = (a.sum() / b.sum() - 1) * 100, (c.sum() / d.sum() - 1) * 100
    idx = np.random.default_rng(0).integers(0, len(seeds), size=(n_boot, len(seeds)))
    diff = (a[idx].sum(1) / b[idx].sum(1) - c[idx].sum(1) / d[idx].sum(1)) * 100
    lo, hi = np.percentile(diff, [2.5, 97.5])
    return {"n": len(seeds), "unity": u, "twin": t, "diff": u - t, "lo": lo, "hi": hi,
            "kept": (u / t) if t < 0 else float("nan")}


def fmt(c):
    if c is None:
        return "–"
    return f"{c['pct']:+.2f} [{c['lo']:+.2f}, {c['hi']:+.2f}] {c['better']}/{c['worse']} p {c['p']:.2g} (n {c['n']})"


def sig_below(c):
    return c is not None and c["hi"] < 0 and c["p"] < 0.05


def sig_above(c):
    return c is not None and c["lo"] > 0 and c["p"] < 0.05


def word(c, a, b):
    if c is None or c["n"] < len(SEEDS):
        return "incomplete"
    return f"{a} better" if sig_below(c) else f"{b} better" if sig_above(c) else "parity"


def row(cond, name, c):
    say(f"  {name:52s} {fmt(c)}")
    if c:
        SUMMARY.append({"cond": cond, "comparison": name, **{k: c[k] for k in ("n", "pct", "lo", "hi", "better",
                                                                            "worse", "p")}})


def same(r1, r2):
    return all(r1[k] == r2[k] for k in FIELDS)


def main():
    say("eval-gp-unity analysis: window tardiness, Unity (player -pyrules for the GP rules), test seeds 0-39; "
        "% vs the reference, 95% seed-bootstrap CI, better/worse, Wilcoxon p")
    tasks = [d for d in OUT.glob("*/*_s*")] if OUT.exists() else []
    md5s = {json.loads((d / "cond.json").read_text())["player_md5"] for d in tasks if (d / "cond.json").exists()}
    say(f"player(s): {', '.join(sorted(md5s)) or '–'}; tasks done {sum((d / 'DONE').exists() for d in tasks)} / "
        f"{len(tasks)} started")

    # ── checks ──
    say("\n== Checks")
    ref = {c: unity(c, "ref", lambda p: p == "MDD-PTECT") for c in CONDS}
    k1 = unity("base", "k1")
    k1_eq = sum(s in ref["base"] and same(k1[s], ref["base"][s]) for s in k1)
    k1_ok = len(k1) == 10 and k1_eq == 10
    k1_word = "PASS" if k1_ok else "FAIL" if k1_eq < len([s for s in k1 if s in ref["base"]]) else "incomplete"
    say(f"  K1  GP expression of MDD-PTECT (Python) = C# MDD-PTECT, base seeds 0-9: {k1_eq} / {len(k1)} -> {k1_word}")
    k2 = {}
    for c in CONDS:
        old = reused(c, lambda p: p == "MDD-PTECT")
        s3t_ref = unity(c, "s3t", lambda p: p == "MDD-PTECT")
        s3x_ref = unity(c, "s3x", lambda p: p == "MDD-PTECT")
        other = {**old, **s3t_ref, **s3x_ref}
        common = sorted(set(other) & set(ref[c]))
        bad = [s for s in common if not same(other[s], ref[c][s])]
        k2[c] = len(ref[c]) == len(SEEDS) and len(common) == len(SEEDS) and not bad
        say(f"  K2  {c}: C# MDD-PTECT here = the s3 rows' MDD-PTECT (earlier Unity runs, s3 tasks) on "
            f"{len(common) - len(bad)} / {len(common)} seeds (this run has {len(ref[c])} / 40) -> "
            f"{'PASS' if k2[c] else 'FAIL' if bad else 'incomplete'}{f'; differ on {bad[:10]}' if bad else ''}")
    py_tasks = [d for d in tasks if d.name.split("_s")[0] in ARMS or d.name.startswith("k1")]
    no_pick = [d.relative_to(OUT) for d in py_tasks if (d / "DONE").exists()
               and not json.loads((d / "cond.json").read_text()).get("python_picks")]
    say(f"  K3  every Python-rule task picked in Python: {len(py_tasks) - len(no_pick)} / {len(py_tasks)} -> "
        f"{'PASS' if not no_pick else 'FAIL ' + str(no_pick)}")
    bad4 = [(str(d.relative_to(OUT)), r["seed"]) for d in tasks if (d / "DONE").exists()
            for r in read_csv(d / "episodes.csv") if "True" in (r["deadlock"], r["timed_out"], r["tick_error"])]
    say(f"  K4  no deadlock / time-out / tick-error episode: {'PASS' if not bad4 else 'FAIL ' + str(bad4)}")
    checks_ok = k1_ok and all(k2.values()) and not no_pick and not bad4
    if not checks_ok:
        say("  -> a check fails or is incomplete: the criteria below are not to be read until it is fixed and the "
            "affected tasks rerun (README, Checks)")

    # ── the final policy's Unity rows ──
    s3 = {}
    for c in CONDS:
        x = unity(c, "s3x", lambda p: CMIX in p)
        rows = x if len(x) == len(SEEDS) or not k2[c] else {**reused(c, lambda p: CMIX in p),
                                                           **unity(c, "s3t", lambda p: CMIX in p), **x}
        s3[c] = tard(rows)

    # ── criteria ──
    say("\n== Per condition (Unity, then twin on the same seeds)")
    refu = {c: tard(ref[c]) for c in CONDS}
    arms = [a for a in ARMS if any(unity(c, a) for c in CONDS)]
    gu = {(a, c): tard(unity(c, a)) for a in arms for c in CONDS}
    for c in CONDS:
        say(f"-- {c} (C# MDD-PTECT in Unity {sum(refu[c].values()) / max(len(refu[c]), 1):.1f} k job-s per instance)")
        row(c, "final policy cmix s3 vs MDD-PTECT, Unity", compare(s3[c], refu[c]))
        row(c, "final policy cmix s3 vs MDD-PTECT, twin", compare(twin_s3(c), twin_ref(c)))
        for a in arms:
            row(c, f"{ARMS[a][0]} vs MDD-PTECT, Unity", compare(gu[(a, c)], refu[c]))
            row(c, f"{ARMS[a][0]} vs MDD-PTECT, twin", compare(twin_gp(c, a), twin_ref(c)))
            row(c, f"{ARMS[a][0]} vs cmix s3, Unity", compare(gu[(a, c)], s3[c]))
            row(c, f"{ARMS[a][0]} vs cmix s3, twin", compare(twin_gp(c, a), twin_s3(c)))

    say("\n== Criteria (README, pre-declared 2026-11-17; the seeded pick is the primary arm)")
    for a in arms:
        say(f"-- {ARMS[a][0]}")
        c = compare(gu[(a, "base")], refu["base"])
        say(f"  U1  base c, vs C# MDD-PTECT in Unity: {fmt(c)} -> "
            f"{'incomplete' if c is None or c['n'] < 40 else 'PASS' if sig_below(c) else 'FAIL'}")
        for cond in ("tight", "loose"):
            c = compare(gu[(a, cond)], refu[cond])
            say(f"      {cond} c (reported): {fmt(c)} -> {word(c, 'GP', 'MDD-PTECT')}")
        for cond in CONDS:
            c = compare(gu[(a, cond)], s3[cond])
            say(f"  U2  {cond} c, vs cmix s3 in Unity: {fmt(c)} -> {word(c, 'GP', 's3')}")
        for cond in CONDS:
            t = transfer(gu[(a, cond)], refu[cond], twin_gp(cond, a), twin_ref(cond))
            if t is None:
                say(f"  U3  {cond} c: –")
                continue
            holds = t["twin"] < 0 and t["unity"] <= 0.5 * t["twin"]
            verdict = "incomplete" if t["n"] < len(SEEDS) else "holds (at least half kept)" if holds else "does not hold"
            say(f"  U3  {cond} c, vs MDD-PTECT: Unity {t['unity']:+.2f}% vs twin {t['twin']:+.2f}% (n {t['n']}); "
                f"Unity - twin {t['diff']:+.2f} [{t['lo']:+.2f}, {t['hi']:+.2f}]; kept {t['kept']:.2f} of the twin gain"
                + (f" -> {verdict}" if cond == "base" else ""))
            t2 = transfer(gu[(a, cond)], s3[cond], twin_gp(cond, a), twin_s3(cond))
            if t2:
                say(f"      vs cmix s3: Unity {t2['unity']:+.2f}% vs twin {t2['twin']:+.2f}%; Unity - twin "
                    f"{t2['diff']:+.2f} [{t2['lo']:+.2f}, {t2['hi']:+.2f}]")
    (HERE / "analysis.out").write_text("\n".join(LINES) + "\n")
    with open(HERE / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["cond", "comparison", "n", "pct", "lo", "hi", "better", "worse", "p"])
        w.writeheader()
        w.writerows(SUMMARY)


if __name__ == "__main__":
    main()
