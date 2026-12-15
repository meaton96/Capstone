"""base-gp evolved dispatching rule GPJHETR3-GPMHETR3 (written by results/base-gp/export.py; do not edit by hand).
Arm het, run 3: tuned on het-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.8633).
Job rule GPJHETR3 (lowest first):     mul(mul(max(RDD,mul(max(PT,PAVG),WKR)),mul(mul(PT,mul(div(PT,NOR),mul(max(PT,PAVG),WKR))),WKR)),mul(max(RDD,mul(max(RDD,PAVG),max(max(RDD,div(TIQ,WKR)),PAVG))),NOR))
Machine rule GPMHETR3 (lowest first): mul(add(mul(min(Q,WKR),max(mul(max(PMEAN,WKR),max(NC,PT)),WPA)),div(sub(mul(add(SL,SL),max(Q,PT)),add(PT,U)),div(div(mul(SL,SL),sub(SL,sub(max(NC,WKR),max(PMIN,WKR)))),add(max(mul(max(PMEAN,WKR),max(NC,PT)),WPA),div(PT,WKR))))),add(add(sub(div(NC,PMEAN),max(add(Q,4.96),min(PT,PMIN))),add(max(WPA,max(add(PT,U),PT)),max(sub(WPA,Q),sub(NC,NC)))),max(max(add(add(0.11,TR),add(Q,4.33)),add(mul(TR,U),div(Q,1.2))),add(sub(max(NC,WKR),max(PMIN,WKR)),div(mul(min(Q,NC),min(NC,3.32)),sub(mul(WKR,WPA),min(3.34,U)))))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJHETR3-GPMHETR3 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJHETR3-GPMHETR3 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJHETR3")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    NOR = float(job.ops_left)
    TIQ = float(job.time_in_queue)
    RDD = _clamp(job.due - ctx.now)
    PAVG = ctx.p_mean
    r = ((max(RDD, (max(PT, PAVG) * WKR)) * ((PT * (_pdiv(PT, NOR) * (max(PT, PAVG) * WKR))) * WKR)) * (max(RDD, (max(RDD, PAVG) * max(max(RDD, _pdiv(TIQ, WKR)), PAVG))) * NOR))
    return r if r == r else INF


@rule("machine", "GPMHETR3")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    TR = float(m.travel)
    U = float(m.util)
    PMIN = _stats(job, ctx)[0]
    PMEAN = _stats(job, ctx)[1]
    NC = float(len(job.machines))
    WKR = float(job.remaining_work)
    SL = _clamp(job.due - ctx.now - float(job.remaining_work))
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = (((min(Q, WKR) * max((max(PMEAN, WKR) * max(NC, PT)), WPA)) + _pdiv((((SL + SL) * max(Q, PT)) - (PT + U)), _pdiv(_pdiv((SL * SL), (SL - (max(NC, WKR) - max(PMIN, WKR)))), (max((max(PMEAN, WKR) * max(NC, PT)), WPA) + _pdiv(PT, WKR))))) * (((_pdiv(NC, PMEAN) - max((Q + 4.96), min(PT, PMIN))) + (max(WPA, max((PT + U), PT)) + max((WPA - Q), (NC - NC)))) + max(max(((0.11 + TR) + (Q + 4.33)), ((TR * U) + _pdiv(Q, 1.2))), ((max(NC, WKR) - max(PMIN, WKR)) + _pdiv((min(Q, NC) * min(NC, 3.32)), ((WKR * WPA) - min(3.34, U)))))))
    return f32(r) if r == r else f32(INF)
