#!/bin/bash
# twin-sync-poc (11-16, user approved the design and its 9 decisions: "Approve both"): the B2 gate, a local lab run with
# W Unity tasks at a time. task.py lists the tasks (arm, seeds), the costliest first; each runs one player on its own
# port. Finished tasks (DONE) are skipped, so relaunching resumes. The first launch freezes env/ into code/ (memory:
# live-checkout runs pick up edits); later launches reuse it. task.py refuses a player other than the -twinsync build
# when TWIN_SYNC_PLAYER_MD5 is set (it is, below). ALL_DONE is written only when every task has its output.
set -uo pipefail
W="${1:-5}"
MAXPAR="${2:-3}"                      # planner forks at once per sync task
cd "$(dirname "$0")/../.."
H=results/twin-sync-poc
export TWIN_SYNC_PLAYER_MD5=5166fff3f2eada7ac7885e548338c6e8
mkdir -p $H/logs
rm -f $H/ALL_DONE
if [ ! -d $H/code/env ]; then
    mkdir -p $H/code
    rsync -a --exclude __pycache__ --exclude tests --exclude results env/ $H/code/env/
    { echo "snapshot $(date -Is) for twin-sync-poc: env/ at git HEAD $(git rev-parse HEAD)";
      echo "uncommitted env/ changes at the copy: $(git status --short env | wc -l)"; } > $H/code/STAMP
fi
{
    echo "== start $(date -Is) W=$W max_parallel=$MAXPAR"; echo "git HEAD $(git rev-parse HEAD)"
    echo "Simulation.dll $(md5sum linux_server/capstone_Data/Managed/Simulation.dll | cut -d' ' -f1)"
    echo "code $(cd $H/code && find env -name '*.py' -not -path '*__pycache__*' | sort | xargs md5sum | md5sum | cut -d' ' -f1)"
} >> $H/PROVENANCE.txt
.venv/bin/python $H/task.py list > $H/tasks.txt
echo "$(wc -l < $H/tasks.txt) tasks, $W at a time ($(date -Is))"
MAXPAR=$MAXPAR xargs -P "$W" -L 1 bash -c '
.venv/bin/python results/twin-sync-poc/task.py "$1" "$2" --max-parallel "$MAXPAR" > "results/twin-sync-poc/logs/$1_s$2.log" 2>&1
echo "$* rc=$?"' _ < $H/tasks.txt
missing=0
while read -r arm s; do
    [ -f "$H/out/${arm}_s$s/DONE" ] || { echo "missing: $arm $s"; missing=$((missing + 1)); }
done < $H/tasks.txt
if [ "$missing" -eq 0 ]; then touch $H/ALL_DONE; echo "all tasks done ($(date -Is))"; else echo "$missing tasks missing"; exit 1; fi
