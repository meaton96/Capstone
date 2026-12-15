"""base-gp evolved dispatching rule GPJHETR1-GPMHETR1 (written by results/base-gp/export.py; do not edit by hand).
Arm het, run 1: tuned on het-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.8301).
Job rule GPJHETR1 (lowest first):     add(PT,add(max(max(PT,SL),SL),WKR))
Machine rule GPMHETR1 (lowest first): add(mul(div(PT,PMIN),add(mul(Q,div(PT,PMIN)),sub(TR,div(PT,PMIN)))),add(PT,3.31))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJHETR1-GPMHETR1 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJHETR1-GPMHETR1 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJHETR1")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    SL = _clamp(job.due - ctx.now - float(job.remaining_work))
    r = (PT + (max(max(PT, SL), SL) + WKR))
    return r if r == r else INF


@rule("machine", "GPMHETR1")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    TR = float(m.travel)
    PMIN = _stats(job, ctx)[0]
    r = ((_pdiv(PT, PMIN) * ((Q * _pdiv(PT, PMIN)) + (TR - _pdiv(PT, PMIN)))) + (PT + 3.31))
    return f32(r) if r == r else f32(INF)
