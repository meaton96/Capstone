#!/bin/bash
# dev-twin-sync: rerun the offline checks on the stored outputs (out/) and collect their summary lines in checks.out.
# The Unity runs themselves are in out/ (results/twin-sync-poc/task.py; commands in README.md).
cd "$(dirname "$0")/../.." || exit 1
P=${PYTHON:-.venv/bin/python}
C=results/dev-twin-sync/check_unity.py
O=results/dev-twin-sync/out
REF=${EAU_PDR:-results/eval-alpha-unity/out/b2/pdr_s0-9/episodes.csv}
[ -f "$REF" ] || REF=$HOME/Documents/Github/Capstone/results/eval-alpha-unity/out/b2/pdr_s0-9/episodes.csv
{
  echo "== dev-twin-sync checks $(date -Is), git $(git rev-parse --short HEAD), player $(md5sum linux_server/capstone_Data/Managed/Simulation.dll | cut -c1-8)"
  grep -h "pauses exact" $O/resume_final.out
  for d in v2_agv1 v2b_agv1_dense v6_sync; do for t in $O/$d/*/; do
    $P $C roundtrip "$t" | tail -1; $P $C order "$t" | tail -1
  done; done
  for t in $O/v2_agv1/*/ $O/v2b_agv1_dense/*/; do $P $C step "$t" MDD-PTECT | tail -1; $P results/dev-twin-sync/v2_detail.py "$t" MDD-PTECT | head -1; done
  $P $C regress $O/v5_flag_on/pdr_s0-1 "$REF" | tail -1
  $P $C regress $O/v5_flag_off/pdr_s0-1 "$REF" | tail -1
  $P $C regress $O/v5_flag_on/pdr_s0-1 $O/v5_flag_off/pdr_s0-1/episodes.csv | tail -1
  cmp -s $O/v5_flag_on/pdr_s0-1/decisions.csv $O/v5_flag_off/pdr_s0-1/decisions.csv && echo "V5 decisions.csv on = off: identical"
  $P $C regress $O/v5_fail_new $O/v5_fail_old/episodes.csv | tail -1
  cmp -s $O/v5_fail_new/decisions.csv $O/v5_fail_old/decisions.csv && echo "V5 failure-on decisions.csv new = old: identical"
  grep -h "^plant" $O/plant_*.out 2>/dev/null
  echo "V6: $(tail -1 $O/v6_sync.log)"
} 2>&1 | tee results/dev-twin-sync/checks.out
