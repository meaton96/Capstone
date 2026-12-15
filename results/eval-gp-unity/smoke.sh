#!/usr/bin/env bash
# eval-gp-unity smoke (minutes, not part of the results): one episode each of C# MDD-PTECT, the seeded GP pick and the
# K1 expression on base seed 0, and one s3t task (tight seed 20: MDD-PTECT + cmix s3 through the v5 harness), 4 players
# in parallel, each capped at 590 s. Outputs in smoke/<cond>/<policy>_s<seeds>/, logs in smoke/*.log.
# Usage: bash results/eval-gp-unity/smoke.sh [TASK ...]   (TASK = cond:policy:seeds; default the four above)
set -uo pipefail
cd "$(dirname "$0")/../.."
S=results/eval-gp-unity/smoke
mkdir -p "$S"
TASKS=("$@"); [ ${#TASKS[@]} -gt 0 ] || TASKS=(base:ref:0 base:gpseed:0 base:k1:0 tight:s3t:20)
T=$(date +%s)
for t in "${TASKS[@]}"; do
    IFS=: read -r c p s <<< "$t"
    ( timeout 590 .venv/bin/python results/eval-gp-unity/task.py "$c" "$p" "$s" --out-root "$S" > "$S/${c}_${p}_$s.log" 2>&1
      echo "$t rc=$?" ) &
done
wait
echo "wall $(( $(date +%s) - T )) s"
