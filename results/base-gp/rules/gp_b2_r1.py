"""base-gp evolved dispatching rule GPJB2R1-GPMB2R1 (written by results/base-gp/export.py; do not edit by hand).
Arm b2, run 1: tuned on b2-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 1.0107).
Job rule GPJB2R1 (lowest first):     add(add(max(max(SL,WKR),sub(add(RDD,SL),max(WPA,WKR))),PT),PT)
Machine rule GPMB2R1 (lowest first): max(max(max(min(PT,Q),max(U,div(PT,1.36))),max(U,div(PT,1.36))),max(U,div(PT,1.46)))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJB2R1-GPMB2R1 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJB2R1-GPMB2R1 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJB2R1")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    SL = _clamp(job.due - ctx.now - float(job.remaining_work))
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = ((max(max(SL, WKR), ((RDD + SL) - max(WPA, WKR))) + PT) + PT)
    return r if r == r else INF


@rule("machine", "GPMB2R1")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    U = float(m.util)
    r = max(max(max(min(PT, Q), max(U, _pdiv(PT, 1.36))), max(U, _pdiv(PT, 1.36))), max(U, _pdiv(PT, 1.46)))
    return f32(r) if r == r else f32(INF)
