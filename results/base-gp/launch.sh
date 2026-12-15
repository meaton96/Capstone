#!/usr/bin/env bash
# base-gp launcher, for the lab (one lab experiment per arm, plus "ref" once).
#   bash results/base-gp/launch.sh ref [W]              built-in MDD-PTECT on every held-out cell (out/test/mddptect)
#   bash results/base-gp/launch.sh <arm> [W] [RUNS]     arm = b2 | b2-seed | het: the 5 GP runs in parallel (W workers
#                                                       each), then export and score each run's pick on every cell
# W defaults to 4 (so an arm's 5 runs fill 20 slots; ref uses W x 5). RUNS defaults to "0 1 2 3 4".
# Resumes: evolve.py continues after its last generation and skips a run with final.json; score.py skips finished
# episodes and cells. Done-check: results/base-gp/out/<arm>/DONE (or out/test/mddptect/DONE for ref).
set -uo pipefail
cd "$(dirname "$0")/../.."
HERE=results/base-gp
PY=.venv/bin/python
ARM="$1"; W="${2:-4}"; RUNS="${3:-0 1 2 3 4}"
mkdir -p "$HERE/logs"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

if [ "$ARM" = ref ]; then
    $PY $HERE/score.py --ref --plan all --workers $((W * 5)) >> "$HERE/logs/ref.log" 2>&1 || exit 1
    n=$(ls $HERE/out/test/mddptect/DONE_* 2>/dev/null | wc -l)
    [ "$n" -eq 15 ] || { echo "ref: $n / 15 cells done (see logs/ref.log)"; exit 1; }
    date -Iseconds > $HERE/out/test/mddptect/DONE
    exit 0
fi

pids=()
for k in $RUNS; do
    $PY $HERE/evolve.py --arm "$ARM" --run "$k" --workers "$W" >> "$HERE/logs/${ARM}_run$k.log" 2>&1 &
    pids+=($!)
done
fail=0
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for k in $RUNS; do
    [ -f "$HERE/out/$ARM/run$k/final.json" ] || { echo "$ARM run $k has no final.json (see logs/${ARM}_run$k.log)"; fail=1; }
done
[ "$fail" -eq 0 ] || exit 1

pids=()
for k in $RUNS; do
    $PY $HERE/export.py "$HERE/out/$ARM/run$k/final.json" >> "$HERE/logs/${ARM}_run$k.log" 2>&1
    $PY $HERE/score.py --final "$HERE/out/$ARM/run$k/final.json" --plan all --workers "$W" \
        >> "$HERE/logs/${ARM}_score_run$k.log" 2>&1 &
    pids+=($!)
done
for p in "${pids[@]}"; do wait "$p" || fail=1; done
for k in $RUNS; do
    n=$(ls "$HERE/out/test/${ARM}_run$k"/DONE_* 2>/dev/null | wc -l)
    [ "$n" -eq 15 ] || { echo "$ARM run $k: $n / 15 cells scored"; fail=1; }
done
[ "$fail" -eq 0 ] || exit 1
date -Iseconds > "$HERE/out/$ARM/DONE"
