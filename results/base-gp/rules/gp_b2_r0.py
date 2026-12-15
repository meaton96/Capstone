"""base-gp evolved dispatching rule GPJB2R0-GPMB2R0 (written by results/base-gp/export.py; do not edit by hand).
Arm b2, run 0: tuned on b2-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.9669).
Job rule GPJB2R0 (lowest first):     max(WKR,RDD)
Machine rule GPMB2R0 (lowest first): max(mul(add(max(mul(add(mul(WPA,PT),div(max(SL,PT),PT)),add(Q,PT)),SL),mul(WPA,PT)),add(mul(WPA,PT),mul(WPA,PT))),mul(PT,max(PMEAN,max(PMEAN,add(Q,PT)))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJB2R0-GPMB2R0 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJB2R0-GPMB2R0 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJB2R0")
def gp_job(job, ctx):
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    r = max(WKR, RDD)
    return r if r == r else INF


@rule("machine", "GPMB2R0")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    PMEAN = _stats(job, ctx)[1]
    SL = _clamp(job.due - ctx.now - float(job.remaining_work))
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = max(((max((((WPA * PT) + _pdiv(max(SL, PT), PT)) * (Q + PT)), SL) + (WPA * PT)) * ((WPA * PT) + (WPA * PT))), (PT * max(PMEAN, max(PMEAN, (Q + PT)))))
    return f32(r) if r == r else f32(INF)
