# CapstoneBuild-twinsync/linux_server_dev: build of 2026-11-16 19:35 UTC (twin state snapshots, -twinsync)

Built for `results/twin-sync-poc` (Unity → twin sync proof of concept, design approved by the user 11-16) on branch
`claude/twin-sync-poc-0231de`, installed in that worktree's `linux_server/`. It replaces the resume player (Simulation.dll
`22891261`, 10-28) once landed in the main checkout. Its notes are in git at e31a7519 (`linux_server/BUILD_NOTES.md`);
move them to `linux_server_archive/notes/linux_server_resume_1028/` when landing.

- **Source:** commit c18c2b2e (= main e31a7519 + the twin sync change). The build copy's `Assets/` equals that commit's
  (`diff -rq`, .meta files of the copy aside); Unity edited only the copy's Packages / ProjectSettings during the
  import, as in every headless build.
- **How:** headless from a copy without Library/ (`~/Documents/Github/CapstoneBuild-twinsync/Capstone`; script
  `results/dev-twin-sync/build.sh`), `DOTNET_USE_POLLING_FILE_WATCHER=1`, `LinuxServerBuild.BuildDev`:
  "[LinuxServerBuild] Succeeded (0 errors, 00:01:17)", 0 "is missing". BUILD_MANIFEST.json says "commit unknown" (no
  git in the copy): this file is the provenance. Installed by copying `capstone_Data/`, the Burst debug folder and
  BUILD_MANIFEST.json; `capstone.x86_64`, `UnityPlayer.so` and the libdecor libraries were byte-identical. Results/,
  BatchConfigs/, slurm/ and the scripts kept.
- **Simulation.dll:** md5 `5166fff3f2eada7ac7885e548338c6e8` (resume player `22891261e82b72d3bb3dc0fbc3764e38`).
- **New vs the resume player:** the launch flag `-twinsync <seconds>` exports the plant's full state (des_state/1:
  jobs, machines, AGVs) at the top of each re-plan boundary tick, warm-up end + j × interval, and sends it to Python
  over a new side channel (TwinSyncChannel, registered only with the flag). The export is read-only. Without the flag
  nothing runs that the resume player did not run.
- **Verified** (`results/dev-twin-sync`, 11-16; all pass):
  - V5 regression: with `-twinsync` off and on, B2 MDD-PTECT seeds 0-1 (full window) equal the resume player's rows
    (`results/eval-alpha-unity` pdr: window tardiness, decisions, jobs exited, makespan, instance hash), and
    decisions.csv is byte-identical on vs off. A failure-on cell (23 machine failures) is identical to the resume
    player.
  - V1 round trip: 1,003 / 1,003 snapshots.
  - V2: at 1 AGV the twin built from snapshot j reproduces snapshot j + 1 in 927 / 927 intervals.
  - V4: delivery order in every run.
  - V6: one planner-driven B2 episode completes.
- Not glibc-patched here (local use).
- **Cluster copy (11-29):** synced to `~/capstone/linux_server` with `slurm/sync_to_rit.sh`, which glibc-patches UnityPlayer.so there (md5 96234e9d, the same as the resume player's patched file).
  - For `eval-gp-unity-fam`'s cluster rerun.
  - The resume player it replaced on the cluster is kept in `~/capstone/linux_server_archive/linux_server_resume_1028`; its notes are in `.../notes/linux_server_resume_1028/`.
