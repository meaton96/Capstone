"""
@file gp.py
@brief base-gp (2026-11-16): a small hand-written genetic-programming core for evolving dispatching rules as
       priority expressions over the rules_api decision view (env/rules_api/views.py). No simulator code here: the
       trees, their text form, compilation to rules_api Rule objects, and the variation / selection operators.

An individual is a pair of trees (multi-tree GP, as for DFJSS routing + sequencing rules): the JOB tree scores a
candidate job (lowest first) at routing (the pool) and at dispatch (an idle machine's queue); the MACHINE tree scores a
candidate machine for the routed job (lowest first). Trees are nested tuples: (op, left, right), a terminal name (str)
or a constant (float). Text form: functional prefix, e.g. "add(max(TR,Q),add(PT,mul(3,div(mul(PT,PT),PMEAN))))".

Terminals (all readable in the twin and in Unity's -pyrules view, so an evolved rule runs in both; operation due dates
and per-AGV state are not in Unity's view and are left out):
  job tree      PT    job.p: processing time (dispatch: on this machine; routing: fastest eligible machine)
                WKR   job.remaining_work: remaining work incl. the current operation (fastest times)
                NOR   job.ops_left: operations left incl. the current one
                TIQ   job.time_in_queue: time in the current queue
                TIS   now - arrival: time in system
                RDD   due - now: time to the due date (clamped to +-1e9; +inf without a due date)
                SL    due - now - WKR: slack (clamped as RDD)
                WINQ  job.winq: least load among the next operation's machines (0 on the last operation)
                PAVG  ctx.p_mean: mean PT over the candidates
                NJ    number of candidate jobs
                WPA   WIP per on-duty AGV, ctx.wip / max(ctx.fleet, 1)
  machine tree  PT    m.ptime: the job's processing time on the candidate
                Q     m.load: queued + committed work incl. the in-process remainder
                TR    m.travel: loaded AGV travel estimate from the job's location (seconds)
                U     m.util: busy / operational time so far
                PMIN  fastest PT over the job's candidates (>= 1e-6)
                PMEAN mean PT over the job's candidates (>= 1e-6; PECT's p-bar)
                NC    number of candidate machines
                WKR   the routed job's remaining work
                SL    the routed job's slack (as the job tree)
                WPA   WIP per on-duty AGV
Functions: add sub mul div (protected: 1 when |denominator| < 1e-12) max min. Constants: ephemeral random constants
uniform in [0, 5], 2 decimals.

Exactness: the machine score is rounded to float32 at the end and the job score kept in float64, as the built-in
rules do (des_twin.rules, rules_api.builtin); ties go to the first candidate (rules_api.registry.pick_job /
pick_machine). So MDD = "max(RDD,WKR)" and PTECT = "add(add(max(TR,Q),PT),mul(3,div(mul(PT,PT),PMEAN)))" reproduce the
built-in MDD-PTECT (dry_run.py checks it decision for decision). A NaN score is mapped to +inf (never preferred).
"""
import math
import random

import numpy as np

f32 = np.float32
BIG = 1e9
INF = math.inf

FUNCS = ("add", "sub", "mul", "div", "max", "min")
JOB_TERMS = ("PT", "WKR", "NOR", "TIQ", "TIS", "RDD", "SL", "WINQ", "PAVG", "NJ", "WPA")
MACH_TERMS = ("PT", "Q", "TR", "U", "PMIN", "PMEAN", "NC", "WKR", "SL", "WPA")
TERMS = {"job": JOB_TERMS, "machine": MACH_TERMS}
ERC_RANGE = (0.0, 5.0)

## @brief The built-in rules as trees (seeds for the seeded arm, and the reproduction check).
KNOWN = {
    "job": {
        "MDD": "max(RDD,WKR)",
        "SRT": "WKR",
        "EDD": "RDD",
        "SLACK": "SL",
        "SPT": "PT",
    },
    "machine": {
        "PTECT": "add(add(max(TR,Q),PT),mul(3,div(mul(PT,PT),PMEAN)))",
        "PECT": "add(add(Q,PT),mul(3,div(mul(PT,PT),PMEAN)))",
        "TECT": "add(max(TR,Q),PT)",
        "ECT": "add(Q,PT)",
        "SMPT": "PT",
    },
}


# ── text form ────────────────────────────────────────────────────────────────────────────────────────────────────────

def to_str(t):
    if isinstance(t, tuple):
        return f"{t[0]}({to_str(t[1])},{to_str(t[2])})"
    if isinstance(t, float):
        return f"{t:g}"
    return t


def parse(text, kind=None):
    """Tree from its text form. kind ("job" / "machine") checks the terminals."""
    s = text.replace(" ", "")
    pos = 0

    def node():
        nonlocal pos
        j = pos
        while j < len(s) and s[j] not in "(),":
            j += 1
        tok = s[pos:j]
        pos = j
        if pos < len(s) and s[pos] == "(":
            if tok not in FUNCS:
                raise ValueError(f"unknown function {tok!r} in {text!r}")
            pos += 1
            a = node()
            if s[pos] != ",":
                raise ValueError(f"expected ',' at {pos} in {text!r}")
            pos += 1
            b = node()
            if s[pos] != ")":
                raise ValueError(f"expected ')' at {pos} in {text!r}")
            pos += 1
            return (tok, a, b)
        try:
            return float(tok)
        except ValueError:
            pass
        if kind is not None and tok not in TERMS[kind]:
            raise ValueError(f"unknown {kind} terminal {tok!r} in {text!r}")
        return tok

    t = node()
    if pos != len(s):
        raise ValueError(f"trailing text at {pos} in {text!r}")
    return t


def depth(t):
    return 1 + max(depth(t[1]), depth(t[2])) if isinstance(t, tuple) else 0


def size(t):
    return 1 + size(t[1]) + size(t[2]) if isinstance(t, tuple) else 1


def terminals_used(t, out=None):
    out = set() if out is None else out
    if isinstance(t, tuple):
        terminals_used(t[1], out)
        terminals_used(t[2], out)
    elif isinstance(t, str):
        out.add(t)
    return out


# ── compilation to rules_api scoring functions ───────────────────────────────────────────────────────────────────────

def _pdiv(a, b):
    return a / b if abs(b) > 1e-12 else 1.0


def _clamp(x):
    return BIG if x > BIG else (-BIG if x < -BIG else x)


def _py(t):
    if isinstance(t, tuple):
        op, a, b = t
        a, b = _py(a), _py(b)
        if op == "add":
            return f"({a} + {b})"
        if op == "sub":
            return f"({a} - {b})"
        if op == "mul":
            return f"({a} * {b})"
        if op == "div":
            return f"_pdiv({a}, {b})"
        if op == "max":
            return f"max({a}, {b})"
        if op == "min":
            return f"min({a}, {b})"
        raise ValueError(op)
    if isinstance(t, float):
        return repr(t)
    return t


# How each terminal is read (only the ones a tree uses are computed). WKR first: SL reads it.
_JOB_READ = {
    "PT": "PT = float(job.p)",
    "WKR": "WKR = float(job.remaining_work)",
    "NOR": "NOR = float(job.ops_left)",
    "TIQ": "TIQ = float(job.time_in_queue)",
    "TIS": "TIS = ctx.now - job.arrival",
    "RDD": "RDD = _clamp(job.due - ctx.now)",
    "SL": "SL = _clamp(job.due - ctx.now - float(job.remaining_work))",
    "WINQ": "WINQ = float(job.winq)",
    "PAVG": "PAVG = ctx.p_mean",
    "NJ": "NJ = float(len(ctx.jobs))",
    "WPA": "WPA = ctx.wip / max(ctx.fleet, 1)",
}
_MACH_READ = {
    "PT": "PT = float(m.ptime)",
    "Q": "Q = float(m.load)",
    "TR": "TR = float(m.travel)",
    "U": "U = float(m.util)",
    "PMIN": "PMIN = _stats(job, ctx)[0]",
    "PMEAN": "PMEAN = _stats(job, ctx)[1]",
    "NC": "NC = float(len(job.machines))",
    "WKR": "WKR = float(job.remaining_work)",
    "SL": "SL = _clamp(job.due - ctx.now - float(job.remaining_work))",
    "WPA": "WPA = ctx.wip / max(ctx.fleet, 1)",
}


def _stats(job, ctx):
    """(p_min, p_mean) over the job's candidates, as rules_api.builtin.ptime_score (cached per decision)."""
    key = ("gp_pstats", job.id)
    st = ctx.cache.get(key)
    if st is None:
        ps = [float(c.ptime) for c in job.machines]
        st = ctx.cache[key] = (max(min(ps), 1e-6), max(sum(ps) / len(ps), 1e-6))
    return st


_NS = {"_pdiv": _pdiv, "_clamp": _clamp, "_stats": _stats, "max": max, "min": min, "f32": f32, "INF": INF}
_FN_CACHE = {}


def source(t, kind, fname="score"):
    """Python source of a tree's scoring function (export.py writes the same text into a rules_api module)."""
    used = terminals_used(t)
    read = _JOB_READ if kind == "job" else _MACH_READ
    unknown = used - set(read)
    if unknown:
        raise ValueError(f"{kind} tree uses unknown terminals {sorted(unknown)}")
    lines = [read[n] for n in read if n in used]
    expr = _py(t)
    if kind == "job":
        head, ret = f"def {fname}(job, ctx):", f"    r = {expr}\n    return r if r == r else INF"
    else:
        head, ret = f"def {fname}(m, job, ctx):", f"    r = {expr}\n    return f32(r) if r == r else f32(INF)"
    return "\n".join([head] + ["    " + ln for ln in lines] + [ret])


def compile_tree(t, kind):
    """Python scoring function of a tree: job (job, ctx) -> float64; machine (m, job, ctx) -> float32."""
    key = (kind, to_str(t))
    fn = _FN_CACHE.get(key)
    if fn is not None:
        return fn
    src = source(t, kind)
    ns = dict(_NS)
    exec(compile(src, f"<gp {kind}: {key[1][:60]}>", "exec"), ns)
    fn = ns["score"]
    fn.gp_source = src
    _FN_CACHE[key] = fn
    if len(_FN_CACHE) > 20000:
        _FN_CACHE.clear()
    return fn


def rule_pair(job_tree, mach_tree, name="GP"):
    """rules_api.RulePair of an individual (rules_api must be importable: cells.setup() puts the snapshot first). The
    Rule objects are built directly, not registered, so thousands of individuals never clash in the registry."""
    from rules_api.registry import Rule, RulePair
    jt = parse(job_tree, "job") if isinstance(job_tree, str) else job_tree
    mt = parse(mach_tree, "machine") if isinstance(mach_tree, str) else mach_tree
    jr = Rule("job", f"{name}J", compile_tree(jt, "job"), False, __name__, to_str(jt))
    mr = Rule("machine", f"{name}M", compile_tree(mt, "machine"), False, __name__, to_str(mt))
    return RulePair(jr, mr)


# ── random trees and variation ───────────────────────────────────────────────────────────────────────────────────────

def _leaf(rng, kind, p_erc):
    if rng.random() < p_erc:
        return round(rng.uniform(*ERC_RANGE), 2)
    return rng.choice(TERMS[kind])


def gen_tree(rng, kind, max_d, method, p_erc):
    """'full' or 'grow' tree of depth <= max_d (grow: leaf with probability n_terms / (n_terms + n_funcs))."""
    n_t, n_f = len(TERMS[kind]) + 1, len(FUNCS)
    if max_d == 0 or (method == "grow" and rng.random() < n_t / (n_t + n_f)):
        return _leaf(rng, kind, p_erc)
    return (rng.choice(FUNCS), gen_tree(rng, kind, max_d - 1, method, p_erc),
            gen_tree(rng, kind, max_d - 1, method, p_erc))


def ramped(rng, kind, n, min_d, max_d, p_erc):
    """Ramped half-and-half: n trees over depths min_d..max_d, half full, half grow; duplicates retried."""
    out, seen, tries = [], set(), 0
    depths = list(range(min_d, max_d + 1))
    while len(out) < n:
        d = depths[len(out) % len(depths)]
        t = gen_tree(rng, kind, d, "full" if len(out) % 2 == 0 else "grow", p_erc)
        k = to_str(t)
        tries += 1
        if k in seen and tries < 50 * n:
            continue
        seen.add(k)
        out.append(t)
    return out


def _nodes(t, path=()):
    """(path, subtree, is_function) for every node, pre-order."""
    yield path, t, isinstance(t, tuple)
    if isinstance(t, tuple):
        yield from _nodes(t[1], path + (1,))
        yield from _nodes(t[2], path + (2,))


def _get(t, path):
    for i in path:
        t = t[i]
    return t


def _put(t, path, sub):
    if not path:
        return sub
    i = path[0]
    lst = list(t)
    lst[i] = _put(t[i], path[1:], sub)
    return tuple(lst)


def _pick(rng, t, p_internal=0.9):
    """A crossover / mutation point, internal with probability p_internal (Koza), when the tree has internal nodes."""
    nodes = list(_nodes(t))
    inner = [n for n in nodes if n[2]]
    leaves = [n for n in nodes if not n[2]]
    pool = inner if inner and rng.random() < p_internal else leaves
    return rng.choice(pool)


def crossover(rng, a, b, max_d, tries=10):
    """Subtree crossover of two trees of the same kind: two children within max_d (a parent is kept if no swap fits)."""
    for _ in range(tries):
        pa, sa, _ = _pick(rng, a)
        pb, sb, _ = _pick(rng, b)
        ca, cb = _put(a, pa, sb), _put(b, pb, sa)
        if depth(ca) <= max_d and depth(cb) <= max_d:
            return ca, cb
    return a, b


def mutate(rng, t, kind, max_d, p_erc, sub_d=4, p_const=0.2, tries=10):
    """Subtree mutation (a node replaced by a grown tree of depth <= sub_d); with probability p_const, when the tree
    has constants, one constant is perturbed instead (x exp(N(0, 0.3)), 2 decimals)."""
    consts = [n for n in _nodes(t) if isinstance(n[1], float)]
    if consts and rng.random() < p_const:
        path, c, _ = rng.choice(consts)
        return _put(t, path, round(max(c, 0.01) * math.exp(rng.gauss(0.0, 0.3)), 2))
    for _ in range(tries):
        path, _, _ = _pick(rng, t)
        new = _put(t, path, gen_tree(rng, kind, rng.randint(0, sub_d), "grow", p_erc))
        if depth(new) <= max_d:
            return new
    return t


# ── individuals and selection ────────────────────────────────────────────────────────────────────────────────────────

class Ind:
    __slots__ = ("job", "mach", "fit", "origin")

    def __init__(self, job, mach, origin="init"):
        self.job, self.mach, self.fit, self.origin = job, mach, None, origin

    @property
    def key(self):
        return f"{to_str(self.job)} | {to_str(self.mach)}"

    @property
    def size(self):
        return size(self.job) + size(self.mach)

    def to_json(self):
        return {"job": to_str(self.job), "machine": to_str(self.mach), "fit": self.fit, "origin": self.origin,
                "size": self.size}

    @staticmethod
    def from_json(d):
        ind = Ind(parse(d["job"], "job"), parse(d["machine"], "machine"), d.get("origin", "loaded"))
        ind.fit = d.get("fit")
        return ind


def tournament(rng, pop, k):
    """Tournament of k (lower fitness wins; ties go to the smaller individual: lexicographic parsimony)."""
    group = [pop[rng.randrange(len(pop))] for _ in range(k)]
    return min(group, key=lambda i: (i.fit, i.size))


def breed(rng, pop, n, P):
    """n offspring from the evaluated population: crossover / mutation / reproduction with P's probabilities, one of
    the two trees varied per operation (the other copied), as multi-tree GP for DFJSS."""
    out = []
    while len(out) < n:
        r = rng.random()
        if r < P["p_xo"]:
            a, b = tournament(rng, pop, P["tournament"]), tournament(rng, pop, P["tournament"])
            if rng.random() < 0.5:
                ja, jb = crossover(rng, a.job, b.job, P["max_depth"])
                kids = [Ind(ja, a.mach, "xo-job"), Ind(jb, b.mach, "xo-job")]
            else:
                ma, mb = crossover(rng, a.mach, b.mach, P["max_depth"])
                kids = [Ind(a.job, ma, "xo-mach"), Ind(b.job, mb, "xo-mach")]
            out.extend(kids[: n - len(out)])
        elif r < P["p_xo"] + P["p_mut"]:
            a = tournament(rng, pop, P["tournament"])
            if rng.random() < 0.5:
                out.append(Ind(mutate(rng, a.job, "job", P["max_depth"], P["p_erc"]), a.mach, "mut-job"))
            else:
                out.append(Ind(a.job, mutate(rng, a.mach, "machine", P["max_depth"], P["p_erc"]), "mut-mach"))
        else:
            a = tournament(rng, pop, P["tournament"])
            out.append(Ind(a.job, a.mach, "repro"))
    return out


def init_population(rng, P, seeds=()):
    """Ramped half-and-half for both trees (paired at random), plus the seed individuals (text pairs) in front."""
    n = P["pop"] - len(seeds)
    jobs = ramped(rng, "job", n, P["init_min_depth"], P["init_max_depth"], P["p_erc"])
    machs = ramped(rng, "machine", n, P["init_min_depth"], P["init_max_depth"], P["p_erc"])
    rng.shuffle(machs)
    pop = [Ind(parse(j, "job"), parse(m, "machine"), "seed") for j, m in seeds]
    pop += [Ind(j, m) for j, m in zip(jobs, machs)]
    return pop
