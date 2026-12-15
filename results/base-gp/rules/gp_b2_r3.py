"""base-gp evolved dispatching rule GPJB2R3-GPMB2R3 (written by results/base-gp/export.py; do not edit by hand).
Arm b2, run 3: tuned on b2-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.9635).
Job rule GPJB2R3 (lowest first):     add(add(add(mul(add(mul(add(PT,RDD),4.99),mul(PT,WKR)),PAVG),WPA),add(mul(add(add(mul(max(PT,RDD),PAVG),max(PT,RDD)),mul(PT,WKR)),PAVG),WPA)),add(add(add(mul(max(PT,RDD),PAVG),add(add(mul(max(PT,RDD),PAVG),min(WPA,WKR)),mul(PT,WKR))),add(WINQ,add(mul(max(PT,RDD),PAVG),mul(max(PT,RDD),PAVG)))),mul(PT,WKR)))
Machine rule GPMB2R3 (lowest first): add(max(div(min(sub(max(NC,Q),mul(PMIN,NC)),TR),max(max(max(NC,Q),max(add(TR,Q),sub(PMEAN,PT))),min(1.58,mul(U,PMEAN)))),min(add(div(sub(Q,U),add(WPA,sub(add(U,WPA),div(U,Q)))),min(min(PMIN,PMIN),mul(SL,PT))),div(mul(add(PMIN,3.9),min(SL,PMEAN)),min(sub(WKR,NC),div(U,4.85))))),max(max(sub(min(add(TR,Q),add(PMIN,3.9)),sub(sub(NC,PMEAN),add(PT,PT))),sub(min(add(TR,Q),add(PMIN,3.9)),sub(sub(NC,PMEAN),add(PT,add(PMIN,3.98))))),min(sub(sub(max(NC,Q),mul(PMIN,NC)),div(div(PMIN,WPA),max(SL,PMEAN))),mul(div(add(PMIN,U),add(Q,U)),max(div(TR,PT),add(PMIN,3.9))))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJB2R3-GPMB2R3 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJB2R3-GPMB2R3 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJB2R3")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    WINQ = float(job.winq)
    PAVG = ctx.p_mean
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = (((((((PT + RDD) * 4.99) + (PT * WKR)) * PAVG) + WPA) + (((((max(PT, RDD) * PAVG) + max(PT, RDD)) + (PT * WKR)) * PAVG) + WPA)) + ((((max(PT, RDD) * PAVG) + (((max(PT, RDD) * PAVG) + min(WPA, WKR)) + (PT * WKR))) + (WINQ + ((max(PT, RDD) * PAVG) + (max(PT, RDD) * PAVG)))) + (PT * WKR)))
    return r if r == r else INF


@rule("machine", "GPMB2R3")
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
    r = (max(_pdiv(min((max(NC, Q) - (PMIN * NC)), TR), max(max(max(NC, Q), max((TR + Q), (PMEAN - PT))), min(1.58, (U * PMEAN)))), min((_pdiv((Q - U), (WPA + ((U + WPA) - _pdiv(U, Q)))) + min(min(PMIN, PMIN), (SL * PT))), _pdiv(((PMIN + 3.9) * min(SL, PMEAN)), min((WKR - NC), _pdiv(U, 4.85))))) + max(max((min((TR + Q), (PMIN + 3.9)) - ((NC - PMEAN) - (PT + PT))), (min((TR + Q), (PMIN + 3.9)) - ((NC - PMEAN) - (PT + (PMIN + 3.98))))), min(((max(NC, Q) - (PMIN * NC)) - _pdiv(_pdiv(PMIN, WPA), max(SL, PMEAN))), (_pdiv((PMIN + U), (Q + U)) * max(_pdiv(TR, PT), (PMIN + 3.9))))))
    return f32(r) if r == r else f32(INF)
