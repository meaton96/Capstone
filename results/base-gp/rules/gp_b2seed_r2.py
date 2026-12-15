"""base-gp evolved dispatching rule GPJB2SEEDR2-GPMB2SEEDR2 (written by results/base-gp/export.py; do not edit by hand).
Arm b2-seed, run 2: tuned on b2-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.9570).
Job rule GPJB2SEEDR2 (lowest first):     max(RDD,WKR)
Machine rule GPMB2SEEDR2 (lowest first): add(mul(add(max(TR,Q),PT),div(add(max(TR,Q),PT),PMEAN)),mul(3,add(add(max(TR,Q),PT),mul(add(max(TR,Q),PT),div(mul(PT,PT),PMEAN)))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJB2SEEDR2-GPMB2SEEDR2 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJB2SEEDR2-GPMB2SEEDR2 (Unity player; the player is launched with -pyrules)
"""
import math

import numpy as np

from rules_api import rule

f32 = np.float32
INF = math.inf
BIG = 1000000000.0


def _pdiv(a, b):
    return a / b if abs(b) > 1e-12 else 1.0


def _clamp(x):
    return BIG if x > BIG else (-BIG if x < -BIG else x)


def _stats(job, ctx):
    """(p_min, p_mean) over the job's candidates, as rules_api.builtin.ptime_score (cached per decision)."""
    key = ("gp_pstats", job.id)
    st = ctx.cache.get(key)
    if st is None:
        ps = [float(c.ptime) for c in job.machines]
        st = ctx.cache[key] = (max(min(ps), 1e-6), max(sum(ps) / len(ps), 1e-6))
    return st


@rule("job", "GPJB2SEEDR2")
def gp_job(job, ctx):
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    r = max(RDD, WKR)
    return r if r == r else INF


@rule("machine", "GPMB2SEEDR2")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    TR = float(m.travel)
    PMEAN = _stats(job, ctx)[1]
    r = (((max(TR, Q) + PT) * _pdiv((max(TR, Q) + PT), PMEAN)) + (3.0 * ((max(TR, Q) + PT) + ((max(TR, Q) + PT) * _pdiv((PT * PT), PMEAN)))))
    return f32(r) if r == r else f32(INF)
