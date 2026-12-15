"""
@file export.py
@brief base-gp (2026-11-16): write an evolved rule (a run's final.json, or job / machine texts) as a standalone
       rules_api module, so it runs wherever Python rules run: evaluate.py --py-rules <module> --pdr <JOB>-<MACHINE>,
       in the twin (--twin) and in a Unity player launched with -pyrules (env_wrappers.unity_env). The module imports
       only math, numpy and rules_api; its scoring functions are gp.source()'s text, so they compute what the GP
       evaluated (dry_run.py checks the module against gp.rule_pair in the twin and through evaluate.py --twin).
@par Usage (from the repo root)
@code{.sh}
.venv/bin/python results/base-gp/export.py results/base-gp/out/b2/run0/final.json        # -> rules/gp_b2_r0.py
.venv/bin/python results/base-gp/export.py --job 'max(RDD,WKR)' --machine '<text>' --name GPMDDPTECT --out <file>
@endcode
"""
import argparse
import inspect
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gp                                                          # noqa: E402

HEADER = '''"""base-gp evolved dispatching rule {pair} (written by results/base-gp/export.py; do not edit by hand).
{origin}
Job rule {jname} (lowest first):     {job}
Machine rule {mname} (lowest first): {machine}
Terminals and functions: results/base-gp/gp.py. Run it with
  evaluate.py --py-rules <this file> --pdr {pair} [--twin <floor> ...]   (twin)
  evaluate.py --py-rules <this file> --pdr {pair} (Unity player; the player is launched with -pyrules)
"""
import math

import numpy as np

from rules_api import rule

f32 = np.float32
INF = math.inf
BIG = {big!r}

'''


def name_for(arm, run):
    return re.sub(r"[^A-Z0-9]", "", f"{arm}R{run}".upper())


def module_text(job, machine, name, origin=""):
    jt, mt = gp.parse(job, "job"), gp.parse(machine, "machine")
    jname, mname = f"GPJ{name}", f"GPM{name}"
    pair = f"{jname}-{mname}"
    parts = [HEADER.format(pair=pair, origin=origin, jname=jname, mname=mname, job=gp.to_str(jt),
                           machine=gp.to_str(mt), big=gp.BIG)]
    for fn in (gp._pdiv, gp._clamp, gp._stats):
        parts.append(inspect.getsource(fn) + "\n")
    parts.append(f'@rule("job", "{jname}")\n' + gp.source(jt, "job", "gp_job") + "\n\n")
    parts.append(f'@rule("machine", "{mname}")\n' + gp.source(mt, "machine", "gp_machine") + "\n")
    return "\n".join(parts), pair


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("final", nargs="?", help="a run's final.json")
    ap.add_argument("--job")
    ap.add_argument("--machine")
    ap.add_argument("--name", help="rule name suffix (letters / digits); default from arm and run")
    ap.add_argument("--out", help="module path (default rules/gp_<arm>_r<run>.py)")
    a = ap.parse_args(argv)
    if a.final:
        d = json.loads(Path(a.final).read_text())
        job, machine = d["job"], d["machine"]
        name = a.name or name_for(d["arm"], d["run"])
        origin = (f"Arm {d['arm']}, run {d['run']}: tuned on {d['cell']}, picked on {len(d['val_seeds'])} validation "
                  f"seeds (ratio to MDD-PTECT {d['val_ratio']:.4f}).")
        out = Path(a.out) if a.out else HERE / "rules" / f"gp_{d['arm'].replace('-', '')}_r{d['run']}.py"
    else:
        if not (a.job and a.machine and a.name and a.out):
            ap.error("give a final.json, or --job, --machine, --name and --out")
        job, machine, name, origin, out = a.job, a.machine, a.name, "Hand-given expressions.", Path(a.out)
    text, pair = module_text(job, machine, name, origin)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"{out}: {pair}")
    return out, pair


if __name__ == "__main__":
    main()
