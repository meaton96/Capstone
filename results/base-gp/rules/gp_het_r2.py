"""base-gp evolved dispatching rule GPJHETR2-GPMHETR2 (written by results/base-gp/export.py; do not edit by hand).
Arm het, run 2: tuned on het-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.8440).
Job rule GPJHETR2 (lowest first):     sub(mul(max(PAVG,PT),max(sub(max(NJ,WKR),sub(2.78,PT)),add(PAVG,RDD))),div(mul(sub(max(NJ,WKR),sub(2.78,PT)),WKR),mul(add(PAVG,RDD),div(sub(max(NOR,TIQ),PT),min(TIQ,WKR)))))
Machine rule GPMHETR2 (lowest first): mul(add(PMIN,add(mul(add(PMIN,add(PMIN,mul(Q,WPA))),PT),add(PMIN,mul(Q,PMIN)))),PT)
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJHETR2-GPMHETR2 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJHETR2-GPMHETR2 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJHETR2")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    NOR = float(job.ops_left)
    TIQ = float(job.time_in_queue)
    RDD = _clamp(job.due - ctx.now)
    PAVG = ctx.p_mean
    NJ = float(len(ctx.jobs))
    r = ((max(PAVG, PT) * max((max(NJ, WKR) - (2.78 - PT)), (PAVG + RDD))) - _pdiv(((max(NJ, WKR) - (2.78 - PT)) * WKR), ((PAVG + RDD) * _pdiv((max(NOR, TIQ) - PT), min(TIQ, WKR)))))
    return r if r == r else INF


@rule("machine", "GPMHETR2")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    PMIN = _stats(job, ctx)[0]
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = ((PMIN + (((PMIN + (PMIN + (Q * WPA))) * PT) + (PMIN + (Q * PMIN)))) * PT)
    return f32(r) if r == r else f32(INF)
