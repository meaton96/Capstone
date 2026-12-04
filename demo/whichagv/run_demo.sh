#!/usr/bin/env bash
# Start the "Which AGV?" live-learning demo: PPO trains from scratch while you talk.
#
#   ./run_demo.sh                      # train against the Unity Editor (press Play when asked)
#   ./run_demo.sh path/to/WhichAgv.app  # launch the built player (macOS .app or Linux .x86_64) and train
#
# Every run starts from an untrained policy (--force overwrites the previous run), so the chart starts at
# about 50/50. Extra arguments after the player path go to mlagents-learn.
# Needs Python with mlagents==1.1.0 (the version matching the project's ML-Agents package 2.0.2).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
# CPU only. The network is tiny, and mlagents 1.1.0 mixes cpu and cuda tensors (and crashes) when a GPU is
# visible, even with torch_settings.device: cpu.
export CUDA_VISIBLE_DEVICES=""
config="$here/whichagv_ppo.yaml"
results="$here/results"
run_id="whichagv-live"

env_args=()
if [[ $# -gt 0 && "$1" != --* ]]; then
    env_args=(--env "$1" --width 1920 --height 1080)
    shift
fi

exec mlagents-learn "$config" --run-id "$run_id" --results-dir "$results" --force --timeout-wait 300 \
    ${env_args[@]+"${env_args[@]}"} "$@"
