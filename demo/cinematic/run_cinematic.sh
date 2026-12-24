#!/usr/bin/env bash
# Intro video for the final talk: a camera fly-through of floor B2 (layout D, 15 machines, 7 AGVs), then a follow
# of one AGV carrying a job. Player: builds/demo/linux_cinematic (Unity menu Capstone > Demo > Build Cinematic (Linux)).
#
#   demo/cinematic/run_cinematic.sh live               1920x1080 borderless window to record with OBS.
#                                                      After a ~6 s warm-up on black: Space rolls, R rolls again, Esc quits.
#   demo/cinematic/run_cinematic.sh capture [out.mp4]  Renders every frame off-screen at exactly 1920x1080 and encodes
#                                                      the video with ffmpeg (default demo/cinematic/intro.mp4).
#
# Environment: SHOT (shot file, default demo/cinematic/shot.json), FPS (capture, default 60),
# SCALE (capture supersampling, default 1; 2 renders 3840x2160 and downscales), KEEP=1 keeps the frames.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
PLAYER="${PLAYER:-$ROOT/builds/demo/linux_cinematic/Cinematic.x86_64}"
SHOT="${SHOT:-$HERE/shot.json}"
MODE="${1:-live}"
LOGDIR="${TMPDIR:-/tmp}"

case "$MODE" in
  live)
    exec "$PLAYER" -cinematic -kenneyvisuals -cineshot "$SHOT" \
      -screen-width 1920 -screen-height 1080 -screen-fullscreen 0 -popupwindow \
      -logFile "$LOGDIR/cinematic_live.log"
    ;;
  capture)
    OUT="${2:-$HERE/intro.mp4}"
    FPS="${FPS:-60}"
    SCALE="${SCALE:-1}"
    FRAMES="$(mktemp -d "$LOGDIR/cinematic_frames.XXXXXX")"
    echo "Rendering frames to $FRAMES (the player window shows black; it quits when done) ..."
    timeout "${CAPTURE_TIMEOUT:-900}" "$PLAYER" -cinematic -kenneyvisuals -cineshot "$SHOT" -cinecapture "$FRAMES" -cinefps "$FPS" -cinescale "$SCALE" \
      -screen-width 1280 -screen-height 720 -screen-fullscreen 0 -logFile "$LOGDIR/cinematic_capture.log" || true
    N=$(find "$FRAMES" -name 'f*.jpg' | wc -l)
    if [ "$N" -eq 0 ]; then echo "No frames written; see $LOGDIR/cinematic_capture.log" >&2; exit 1; fi
    read -r FIN FOUT FOUT_ST < <(python3 - "$SHOT" "$N" "$FPS" <<'EOF'
import json, sys
s = json.load(open(sys.argv[1]))
n, fps = int(sys.argv[2]), float(sys.argv[3])
fin, fout = float(s.get("fadeIn", 1.0)), float(s.get("fadeOut", 1.0))
print(fin, fout, max(0.0, n / fps - fout))
EOF
)
    ffmpeg -hide_banner -loglevel warning -y -framerate "$FPS" -i "$FRAMES/f%05d.jpg" \
      -vf "scale=1920:1080:flags=lanczos,fade=t=in:st=0:d=$FIN,fade=t=out:st=$FOUT_ST:d=$FOUT,format=yuv420p" \
      -c:v libx264 -preset slow -crf 21 -movflags +faststart "$OUT"
    echo "Wrote $OUT ($N frames at $FPS fps)"
    if [ "${KEEP:-0}" != "1" ]; then rm -rf "$FRAMES"; else echo "Frames kept in $FRAMES"; fi
    ;;
  *)
    echo "usage: $0 live | capture [out.mp4]" >&2
    exit 2
    ;;
esac
