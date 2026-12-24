# Intro video: a camera fly-through of the floor

A 35 s silent opener for the final talk (slide 2): the camera starts high over the whole floor, sweeps down along
it, then settles in behind one AGV carrying a job and follows it for about 10 s. It's the real simulation, not an
animation. It runs layout D with 15 machines (3 per type), 7 AGVs and 60 jobs, seed 42, the start menu's defaults
otherwise, with the built-in heuristic deciding and no Python attached. The camera is the only thing scripted.

The finished video is `demo/cinematic/intro.mp4` (1920x1080, 60 fps, H.264, about 50 MB; fades in and out
built in).

## Pieces

- `Capstone/Assets/Scripts/Demo/Cinematic/CinematicDirector.cs`: does nothing unless the player is launched with
  `-cinematic`, so experiment, race and Which-AGV runs never see it. It starts a run through the start menu
  (`SimulationMenuUI.AutoStart`, which forces one plain layout-D floor), runs a warm-up of 600 sim-s at full speed
  behind black so the floor is busy, then plays the shot: a Catmull-Rom path through the keyframes with eased
  speed, blended into a damped follow of the AGV nearest the path's end that is carrying a job.
- `shot.json`: the run settings and the camera move (keyframes `t` in seconds, `pos` / `look` in world units;
  the floor spans about x -14..14, z -19..20). Read at launch, so edit it and run again with no rebuild.
- Player: Unity menu **Capstone > Demo > Build Cinematic (Linux)** writes `builds/demo/linux_cinematic/`
  (gitignored; same scene as the race, its own folder).
- `run_cinematic.sh`: launches the player in one of two modes (below). Passes `-kenneyvisuals` for the LowPoly
  factory art.

## Making the video

**Capture mode (recommended; how intro.mp4 was made).** The camera renders off-screen at exactly 1920x1080, one
frame per 1/60 s of shot time, whatever the machine's speed; ffmpeg encodes them and adds the fades. A window
stays black while it works. Takes about 2 minutes on this workstation:

```bash
demo/cinematic/run_cinematic.sh capture
```

`FPS=30`, `SCALE=2` (renders 3840x2160 and downscales, for smoother edges), `KEEP=1` (keep the frames) and
`SHOT=other.json` are environment variables. A second argument names the output file.

**Live mode (to record with OBS instead).** A 1920x1080 borderless window; after a warm-up of a few seconds on
black it holds with a key hint at the bottom. **Space** rolls the shot (fade in, move, fade out to black),
**R** rolls it again, **Esc** quits.

```bash
demo/cinematic/run_cinematic.sh live
```

In OBS: Settings > Video, base and output resolution 1920x1080, 60 fps. Add a Screen Capture (PipeWire) source,
pick the player window (titled "Capstone"), start recording, press Space in the player, stop after the fade to black. The
hint disappears when the shot rolls. On this Wayland desktop with mixed-DPI monitors (2560x1440 + 3840x2160),
display scaling can change the captured size, which is why capture mode exists.

## Tuning notes

- Length: `followAt + followBlend + followFor` plus the fade out (20 + 4 + 10 + 1 = 35 s). Shorter: lower
  `followFor`.
- `speed` is the sim time scale while the camera rolls (4 = AGVs visibly moving without looking frantic).
- `followOffset` is relative to the AGV's heading (x right, y up, z forward); `followTurnDamping` slows how fast
  the camera swings round when the AGV turns.
- `easeFraction` is the share of the path spent speeding up (and again slowing down).
