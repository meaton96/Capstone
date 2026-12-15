#!/usr/bin/env bash
# eval-gp-unity (2026-11-17, user: "Yes, plan it now"): local lab run, W Unity tasks at a time.
#   bash results/eval-gp-unity/launch.sh [W=20] [GROUPS=core]     GROUPS: comma list of core, het, s3all (README)
# task.py lists the tasks (s3 tasks first); each runs one player on its own port (worker id 900 + task index).
# Finished tasks (DONE) are skipped, so relaunching resumes. The first launch pins the player (PLAYER_MD5); a later
# launch on another player is refused per task. ALL_DONE is written only when every listed task has its output (the
# lab's done check); then the analysis runs.
set -uo pipefail
W="${1:-20}"; G="${2:-core}"
cd "$(dirname "$0")/../.."
H=results/eval-gp-unity
PY=.venv/bin/python
mkdir -p $H/logs
rm -f $H/ALL_DONE
MD5=$(md5sum linux_server/capstone_Data/Managed/Simulation.dll | cut -d' ' -f1)
[ -f $H/PLAYER_MD5 ] || echo "$MD5 $(date -Is)" > $H/PLAYER_MD5
{
    echo "== start $(date -Is) W=$W groups=$G"; echo "git HEAD $(git rev-parse HEAD)"
    echo "Simulation.dll $MD5 (pinned $(cat $H/PLAYER_MD5))"
    echo "base-gp code $(cat results/base-gp/code/STAMP | tr '\n' ' ')"
    echo "rules $(md5sum $H/rules/*.py | md5sum | cut -d' ' -f1); task.py $(md5sum $H/task.py | cut -d' ' -f1)"
} >> $H/PROVENANCE.txt
$PY $H/task.py list "$G" > $H/tasks.txt
echo "$(wc -l < $H/tasks.txt) tasks, $W at a time ($(date -Is))"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
xargs -P "$W" -L 1 bash -c '
.venv/bin/python results/eval-gp-unity/task.py "$1" "$2" "$3" > "results/eval-gp-unity/logs/$1_$2_s$3.log" 2>&1
echo "$* rc=$?"' _ < $H/tasks.txt
missing=0
while read -r c p s; do
    [ -f "$H/out/$c/${p}_s$s/DONE" ] || { echo "missing: $c $p $s"; missing=$((missing + 1)); }
done < $H/tasks.txt
if [ "$missing" -eq 0 ]; then
    touch $H/ALL_DONE; echo "all tasks done ($(date -Is))"
    $PY $H/analyze.py > /dev/null && echo "analysis written ($H/analysis.out)"
else
    echo "$missing tasks missing"; exit 1
fi
