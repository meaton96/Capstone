"""base-gp evolved dispatching rule GPJHETR0-GPMHETR0 (written by results/base-gp/export.py; do not edit by hand).
Arm het, run 0: tuned on het-cmix, picked on 100 validation seeds (ratio to MDD-PTECT 0.8410).
Job rule GPJHETR0 (lowest first):     add(PT,max(RDD,sub(max(RDD,add(PT,max(RDD,WKR))),WPA)))
Machine rule GPMHETR0 (lowest first): mul(mul(WPA,PT),mul(PMEAN,max(mul(WPA,add(PMEAN,max(sub(Q,WPA),sub(TR,WPA)))),max(sub(TR,WPA),sub(Q,WPA)))))
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr GPJHETR0-GPMHETR0 [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr GPJHETR0-GPMHETR0 (Unity player; the player is launched with -pyrules)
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


@rule("job", "GPJHETR0")
def gp_job(job, ctx):
    PT = float(job.p)
    WKR = float(job.remaining_work)
    RDD = _clamp(job.due - ctx.now)
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = (PT + max(RDD, (max(RDD, (PT + max(RDD, WKR))) - WPA)))
    return r if r == r else INF


@rule("machine", "GPMHETR0")
def gp_machine(m, job, ctx):
    PT = float(m.ptime)
    Q = float(m.load)
    TR = float(m.travel)
    PMEAN = _stats(job, ctx)[1]
    WPA = ctx.wip / max(ctx.fleet, 1)
    r = ((WPA * PT) * (PMEAN * max((WPA * (PMEAN + max((Q - WPA), (TR - WPA)))), max((TR - WPA), (Q - WPA)))))
    return f32(r) if r == r else f32(INF)
