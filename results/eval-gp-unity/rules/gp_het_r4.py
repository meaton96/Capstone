"""base-gp evolved dispatching rule GPJHETR4-GPMHETR4 (written by results/base-gp/export.py; do not edit by hand).
Arm het, run 4: tuned on het-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.8278).
Job rule GPJHETR4 (lowest first):     add(add(max(WKR,RDD),min(max(WKR,RDD),PT)),PT)
Machine rule GPMHETR4 (lowest first): mul(add(mul(min(mul(max(Q,TR),sub(max(PT,TR),add(div(4.72,PMIN),div(WPA,PMIN)))),max(WPA,Q)),min(div(4.72,PMIN),div(min(NC,4.25),sub(PT,PMIN)))),add(TR,PT)),max(sub(div(4.21,SL),div(min(NC,4.25),PT)),mul(mul(NC,mul(max(Q,TR),sub(max(PT,TR),add(div(4.21,SL),div(WPA,PMIN))))),sub(max(PT,TR),mul(U,NC)))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJHETR4-GPMHETR4 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJHETR4-GPMHETR4 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJHETR4")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    r = ((max(WKR, RDD) + min(max(WKR, RDD), PT)) + PT)
    return r if r == r else INF


@rule("machine", "GPMHETR4")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    TR = float(m.travel)
    U = float(m.util)
    PMIN = _stats(job, ctx)[0]
    NC = float(len(job.machines))
    SL = _clamp(job.due - ctx.now - float(job.remaining_work))
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = (((min((max(Q, TR) * (max(PT, TR) - (_pdiv(4.72, PMIN) + _pdiv(WPA, PMIN)))), max(WPA, Q)) * min(_pdiv(4.72, PMIN), _pdiv(min(NC, 4.25), (PT - PMIN)))) + (TR + PT)) * max((_pdiv(4.21, SL) - _pdiv(min(NC, 4.25), PT)), ((NC * (max(Q, TR) * (max(PT, TR) - (_pdiv(4.21, SL) + _pdiv(WPA, PMIN))))) * (max(PT, TR) - (U * NC)))))
    return f32(r) if r == r else f32(INF)
