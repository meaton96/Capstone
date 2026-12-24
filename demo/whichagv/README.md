# "Which AGV goes?" — live-learning demo

PPO learns, live, which of two AGVs to send to pick up a finished job. It runs in place of the RL/PPO
slide: start it, talk over it, and the bar chart moves from about 50/50 to about 100% short routes in under
a minute.

## What it shows

A small layout-D floor: 2 rows of 3 passthrough machines (input belt north, output belt south), a
clockwise one-way loop round the outside and a westbound middle aisle. Art: EK Studio's LowPoly Factory
Machine Pack (Vol 1 machines, which have their own belt running through them, and animate). Each round a finished job comes out
on one machine's output belt. The agent picks **A** (bay beside the middle aisle) or **B** (bay off the
right side of the loop). The chosen AGV drives the shortest *legal* route, hands the box over its roller
bridge (the deck lifts to belt height, the bridge slides out, the crate rolls across), and both go back
to their bays.

| job at | A (m) | B (m) | looks closer | right pick |
|---|---|---|---|---|
| middle aisle, left | 1.5 | 55.9 | A | A |
| middle aisle, centre | 34.5 | 51.9 | A | A |
| middle aisle, right | 30.5 | 47.9 | **B** | A |
| bottom row, left | 44.5 | 12.9 | **A** | B |
| bottom row, centre | 40.5 | 8.9 | **A** | B |
| bottom row, right | 36.5 | 4.9 | B | B |

(Plus about 2 m to pull out of the bay.) Sending whichever AGV looks closer is right for only 3 of the 6
machines, the same as a coin flip, and every wrong pick costs 17 m or more. PPO gets only the reward
(minus metres driven) and learns all six, including the three where the obvious answer is wrong.

- **Agent:** one decision per episode. Observes which machine has the job (one-hot) and where A and B wait;
  action A or B; reward = −route metres / 60. Behavior name `WhichAgv`.
- **Big floor + copies:** the large floor is the one to watch; 15 copies (bottom right) learn with the same
  policy so there are enough picks to learn in a minute.
- **Chart:** share of short vs long routes over the last 80 picks (all floors).

Measured on the workstation (editor, 16 floors, speed 2): about 300 picks to go from 50% to 95%+,
**about 40 s**; the reward reaches the optimum (−0.29 per pick) by step 512.

## Setting up the Mac (once)

1. **Python 3.10** with **mlagents 1.1.0** (the version that matches the project's ML-Agents package 2.0.2,
   communicator API 1.5.0; a different version will refuse to connect):
   ```bash
   python3.10 -m venv ~/whichagv-venv
   source ~/whichagv-venv/bin/activate
   pip install mlagents==1.1.0
   ```
2. **The app:** copy `builds/demo/WhichAgv-macOS.zip` (built on the workstation, see below: the app plus
   this folder's scripts) to the Mac and unzip it. The app is unsigned, so clear the download quarantine or
   macOS will refuse to open it:
   ```bash
   unzip WhichAgv-macOS.zip -d ~/whichagv && cd ~/whichagv
   xattr -cr WhichAgv.app
   ```

## Running it

```bash
source ~/whichagv-venv/bin/activate
cd ~/whichagv
./run_demo.sh WhichAgv.app
```

On this Linux workstation (the talk went to Zoom, 12-09):

```bash
cd ~/Documents/Github/monodisco-michaeleaton/monodisco/research/Capstone
source .venv/bin/activate
demo/whichagv/run_demo.sh builds/demo/linux/WhichAgv.x86_64
```

`run_demo.sh` starts `mlagents-learn` with `whichagv_ppo.yaml`, launches the app and trains from scratch
(`--force`: every run starts untrained, at about 50/50). Close the app or press Ctrl-C to stop. Without a
path, it waits for you to press Play in the Unity editor instead.

| key | does |
|---|---|
| F | fullscreen on/off |
| Space | pause |
| Up / Down | faster / slower (also changes how fast it learns) |
| H | hide the panel |
| M | hide the copies view |
| R | reset the chart and clock (not the policy) |
| P | trained policy on/off, only when no trainer is connected |

## If Python fails on the day

Open the app on its own (no trainer). It starts **untrained** (coin flips, about 50/50); press **P** to
switch to the trained policy (`Assets/Models/WhichAgv.onnx`, exported by the workstation run) and the chart
climbs to 100%. Or start it straight on the trained policy: `open WhichAgv.app --args -pretrained`.

Command-line options: `-arenas N` (floors including the big one, default 16), `-demospeed X` (default 2),
`-pretrained`.

## Building the app (workstation)

Unity menu **Capstone > Demo > Build Which AGV (macOS)** (or Linux); the macOS one is a universal app
(Apple silicon + Intel). It needs Unity Hub's **Mac Build Support (Mono)** module (installed 12-03). The build
contains only `Assets/Scenes/WhichAgvDemo.unity`, leaves Build Settings alone and puts the editor back on
its previous build target (Linux, Server), so the `linux_server` experiment build is unaffected. Output:
`builds/demo/<platform>/` (gitignored). Package for the Mac:
`cd builds/demo && zip -ry WhichAgv-macOS.zip -j ../../demo/whichagv/{run_demo.sh,whichagv_ppo.yaml,README.md} && (cd macos && zip -ry ../WhichAgv-macOS.zip WhichAgv.app)`.

The art (EK Studio's LowPoly Factory Machine Packs, Asset Store) is **not in git**: this repo is public and
the packs are not redistributable. Install them into `Capstone/Assets/` from the Asset Store to build;
`Assets/Art/FactoryArt.asset` points at them. Without them the demo logs an error and the simulation skin
keeps the primitive floor.

Code: `Capstone/Assets/Scripts/Demo/WhichAgv/` (`WhichAgvDemo` panel, copies and controls; `WhichAgvArena`
floor, routes and round loop; `WhichAgvAgent` the ML-Agents agent). Shared with the simulation's art skin
(`FactorySkin`): `FactoryAgvModel` (the AGV, with lift and bridge), `FactoryKit` (fitted machines, belts,
floor markings) and `FactoryArt` (the asset listing the pack models).
