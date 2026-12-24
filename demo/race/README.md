# The race: FIFO vs the evolved GP rule, side by side in Unity

Instead of a slide of numbers: two copies of the real simulation, same jobs, same floor, same seed, one dispatching
by FIFO (left), one by the evolved GP rule (right), racing through the first hours of a shift. Each side shows
how late its jobs are running; a shared bar compares the two.

## What runs

- **Floor and jobs:** B2, base due dates (c 1.75-2.5), the D7 floor (15 machines), machine failures off, the
  randomized generator with random warm-up: exactly the setting of `results/eval-gp-unity`. Test seed 0 by default:
  its scripted warm-up (59 min under SPT, identical on both floors, about 35 s on screen) ends in a surge above
  capacity (utilization 1.5), so the race starts with a backlog and the rules part ways at once.
- **Left: FIFO** = the catalog's FIFO-SRWT (first come, first served), run inside Unity.
- **Right: the evolved rule** = base-gp arm b2-seed, run 1 (`rules/gp_b2seed_r1.py`, md5 029869f4..., the file
  evaluated in eval-gp-unity): job rule max(due slack, remaining work), machine rule p⁸ · w · (w + 2p) with
  w = max(travel, queue). It runs in Python rule mode, as in the experiment: Unity sends each decision's
  candidates to Python, the rule picks.
- **Both** are driven by the experiments' own `evaluate.py` (base-gp's frozen code snapshot, `code/env`), with the
  tardiness reward. The panel numbers are that reward's quantities, counted from the start of the window:
  **hours late** (total time past due, open jobs included), **late finishes**, **jobs finished**, **jobs on the
  floor**.
- **For scale (eval-gp-unity, 40 seeds, 6 h windows):** the GP rule is 5-10% less tardy than MDD-PTECT, the best
  hand-designed pair; FIFO pairs ran 55-73% more tardiness than the best pair (`results/base-due-c2`).

## Running it (Mac)

Once: the same Python as the "Which AGV?" demo (Python 3.10, `pip install mlagents==1.1.0`). Copy
`builds/demo/Race-macOS.zip` to the Mac and unzip it; clear the quarantine of the unsigned app:

```bash
unzip Race-macOS.zip -d ~/race && cd ~/race
xattr -cr Race.app
```

Then:

```bash
source ~/whichagv-venv/bin/activate
cd ~/race
python race.py Race.app
```

1. Two windows open, left and right halves of the screen. They warm up (about 35 s; start the script before you
   reach this part of the talk), then hold at **Ready**.
2. When both say **Ready**, press **Enter** in the terminal: both start together.
3. They run 1 hour of the shift at up to 60x (about a minute), kept level with each other. (1 h since 12-09; it was
   1.5 h, which felt long. `--window-hours 1.5` brings that back.)
4. At the end both freeze with their totals; the terminal prints the comparison. Enter again closes the windows.

Options: `--seed N`, `--window-hours H` (below 6), `--speed X` (sim seconds per second, at most 100),
`--cond tight|base|loose`, `--no-place` (leave the windows where macOS puts them).

The players always start windowed (`-screen-fullscreen 0`): the "Which AGV?" app shares their saved screen
settings, and going fullscreen there once made the next race open one window fullscreen (Mac, 12-08).

## Running it (this Linux workstation; the talk went to Zoom, 12-09)

```bash
cd ~/Documents/Github/monodisco-michaeleaton/monodisco/research/Capstone
.venv/bin/python demo/race/race.py builds/demo/linux_race/Race.x86_64
```

Same steps as on the Mac. The windows open on one monitor (where the player opens); share that whole monitor in Zoom.

## Tested (workstation)

Linux build, both players on one machine: 57x real time (the target is 60x), the two clocks within 20 sim-seconds.
Seed 0, base due dates (two 0.25 h test runs on 12-09 gave identical numbers, so a seed replays the same race):

| window | | hours late | late finishes | jobs finished | on the floor |
|---|---|---|---|---|---|
| **1 h (default, 12-09)** | FIFO | 15.5 | 40 | 52 | 29 |
| | Evolved rule (GP) | 10.5 | 40 | 58 | 23 |
| 1.5 h (12-07) | FIFO | 18.7 | 59 | 72 | 21 |
| | Evolved rule (GP) | 12.5 | 49 | 75 | 18 |

**The evolved rule is 32% less late than FIFO after 1 h (33% after 1.5 h).** At 1 h both have 40 late finishes;
the GP floor has finished 6 more jobs and has fewer late jobs still open. One seed and part of one shift, so it shows
the effect rather than measures it; the measured result is eval-gp-unity's (40 seeds, 6 h windows). The Mac app ran
too (user, 12-08). A 1 h `--auto` run takes about 2 minutes end to end (start-up and warm-up, the race, 15 s at the
finish).

Rehearsal without prompts: `python race.py Race.app --auto` (starts when ready, closes 15 s after the finish).
Screenshots during a race: write a tag into `<race folder>/shot` (the folder is printed at the start); each window
saves `shot_<tag>_left.png` / `_right.png` there.

## Building it (workstation)

Unity menu **Capstone > Demo > Build Race (macOS)** (or Linux), or headless:
`Unity -batchmode -quit -projectPath Capstone -executeMethod Assets.Scripts.Editor.DemoBuild.RaceMac`.
It builds `SimulationGrid.unity` as a graphical player. The race director (`Scripts/Demo/Race/RaceDirector.cs`)
creates itself only in a player launched with `-race`, so the scene is unchanged and other runs never see it.
Package: `Race.app` plus this folder and the code snapshot:

```bash
cd builds/demo && rm -f Race-macOS.zip
(cd macos && zip -qry ../Race-macOS.zip Race.app)
(cd ../../demo/race && zip -qry ../../builds/demo/Race-macOS.zip race.py conditions.json rules README.md)
(cd ../../results/base-gp && zip -qry ../../builds/demo/Race-macOS.zip code/env -x '*/__pycache__/*')
```

The art (EK Studio's LowPoly Factory packs) is Asset Store content, not in git; see `demo/whichagv/README.md`.
