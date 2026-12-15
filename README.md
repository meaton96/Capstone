# DRL-Based Dynamic Flexible Job Shop Scheduling in Spatially Constrained Environments

Capstone and MS thesis project (Data Science, Rochester Institute of Technology).

A factory where jobs must be **physically carried** between machines by a fleet of automated guided vehicles
(AGVs), and the question of how to dispatch work on it. The repository holds:

- a **Unity simulator** of the factory floor: machines with conveyor belts, AGVs that drive a one-way aisle network
  with zone reservations, machine failures, and a decision loop that a dispatching rule or a trained policy drives;
- an **event-based twin** of the same floor in Python, which replays the same jobs and dispatching logic hundreds of
  times faster than Unity (a 6-hour shift in about 2 seconds), for training and large evaluations;
- **methods for choosing dispatching rules**: PPO (deep reinforcement learning) that picks a (job rule, machine rule)
  pair every 15 minutes, and genetic programming (GP) that evolves a new rule;
- the **experiments** behind the thesis results, one folder each under `results/`.

## Contents

- [Project status](#project-status-december-2026)
- [Repository layout](#repository-layout)
- [Installation](#installation)
- [Data](#data)
- [Replicating the results](#replicating-the-results)
- [Running the simulator](#running-the-simulator)
- [Code documentation](#code-documentation)
- [Tests](#tests)

## Project status (December 2026)

The simulator, the twin, and the training and evaluation pipelines are complete, and the thesis experiments are
done; the thesis is being written (target: May 2027). The main results are measured on **B2**, a dynamic flexible job
shop with 15 machines and 7 AGVs, where jobs arrive continuously, load surges and AGV shortages come in 1.5-hour
blocks, and the goal is to minimize **total tardiness** (time jobs spend past their due date) over a 6-hour window.
On the 40 held-out test instances, against the best hand-designed rule pair MDD-PTECT (negative = less tardy = better):

| method | twin | Unity |
|---|---|---|
| PPO policy (final, picks a rule pair every 15 min) | −1.7% | +0.5% (not significant) |
| **GP-evolved rule** | **−5.9%** | **−5.4%** |
| switching oracle with hindsight (an upper bound for any rule-switching policy) | −9.4% | not measured |

What this shows so far:

1. **The rule set matters most.** Two machine rules add a penalty on long processing times to earliest
   completion time (PECT, and PTECT, which also counts AGV travel). Paired with the job rule MDD, they cut tardiness
   by 10-23% against the best classic rule pair in each of 12 test conditions; on B2, MDD-PTECT is 15.6% below it.
2. **Learning when to switch rules gains little.** PPO reaches parity to about 2% better than MDD-PTECT, although
   switching with hindsight could gain 9.4%; most of that needs knowing future arrivals, which the policy cannot know.
3. **Searching for a new rule gains more.** A GP rule seeded with the built-in rules is 5.9% better than MDD-PTECT
   in the twin and 5.4% in Unity, and beats the PPO policy in both simulators (−4.3% twin, −5.9% Unity).
4. **The twin can stand in for Unity where machines are the bottleneck** (within 2-4% up to 15 AGVs), less so where
   transport is: with 20-25 AGVs on transport-bound floors, congestion makes some Unity runs far slower than the
   twin (mean gap 39%, median 4%).

Each result has its own folder under `results/` with a README (method, numbers, checks); `results/INDEX.md` lists
them all. The early fixed-rule baselines on Brandimarte and Taillard instances (601 end-term paper, September 2026)
were measured on a build that a later code audit corrected, and are superseded by the results above.

## Repository layout

| path | contents |
|---|---|
| `Capstone/` | Unity 6 project of the simulator; C# code in `Capstone/Assets/Scripts/` |
| `linux_server/` | the current Linux build of the simulator, the headless player every experiment runs |
| `env/` | Python: the event-based twin (`des_twin/`), the Unity bridge, PPO training (`train.py`), evaluation (`evaluate.py`), the Python rules API, tests |
| `data/` | the B2 benchmark settings and floor, the trained and evolved policies, the Brandimarte and Taillard instances |
| `results/` | one folder per experiment (launcher, analysis script, README with the results); `INDEX.md` lists them. Raw outputs are too large for git, so only the code, READMEs and summaries of selected experiments are committed |
| `doc/` | generated HTML documentation of the Python and C# code |
| `demo/` | the two live demos of the final presentation |
| `poster/` | the project poster |
| `.doxy/`, `tools/make_docs.sh` | Doxygen configuration for `doc/` |

## Installation

**Requirements**

- **Linux x86-64** for the Unity player in `linux_server/` (tested on Ubuntu and on RIT's research cluster). The
  Python parts (twin, training, evaluation in the twin, tests) also run on macOS and Windows.
- **Python 3.10.1-3.10.12.** `mlagents==1.1.0` pins this range; newer Pythons, including later 3.10 patches, fail to
  resolve. With pyenv: `pyenv install 3.10.12`.
- Python packages, pinned in `env/pyproject.toml` (installed below): PyTorch 2.1.1, NumPy 1.23.5, ML-Agents 1.1.0,
  Gymnasium 0.26.3, TensorBoard, pytest.
- Optional: an NVIDIA GPU with CUDA for training (`--device cuda`); everything also runs on the CPU.
- Optional: **Unity 6000.3.15f1** (with Linux build support) only to change and rebuild the simulator.
- Optional: **Doxygen** and **Graphviz** only to regenerate `doc/`.

**Setup**

```bash
git clone https://github.com/meaton96/Capstone.git
cd Capstone
python3.10 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ./env
```

Every command below runs from the repository root with this environment active.

## Data

All data the results need is in [`data/`](data/README.md); nothing has to be downloaded.

- **B2 instances are generated, not downloaded.** `env/scenarios/randomized.py` builds each instance from a seed,
  so a seed number rebuilds the same jobs, arrivals, due dates and load blocks bit for bit. `data/b2/` fixes the
  rest: the floor (`floor_D7.json`, layout D, 15 machines, 7 AGVs) and the generator settings of the three due-date
  conditions (`params_base.json`, `params_due-tight.json`, `params_due-loose.json`). Seeds 0-39 are the held-out
  test set of every reported comparison; training uses seeds of 10,000 and up.
- **Trained and evolved policies** are in `data/policies/`: the final PPO checkpoint and the evolved GP rule.
- **Public benchmarks:** the Brandimarte (mk01-mk15, flexible job shop) and Taillard (ta01-ta80, job shop)
  instances, converted to JSON, are in `data/benchmarks/` with their sources. The simulator loads its own copies
  from `Capstone/Assets/Resources/`.

## Replicating the results

All numbers are on B2, test seeds 0-39, as total tardiness in the 6-hour window pooled over the seeds, in % against
MDD-PTECT. The twin is deterministic: rerunning a command gives the same numbers to the last digit. Step 1 was
checked for this README on 2026-12-15: with today's code, seeds 0-1 of all three conditions reproduced the original
runs' per-seed values exactly for all three policies. The 40-seed numbers in its table are those original runs'.

### 1. The main comparison, in the twin (about 5 minutes on one CPU core)

MDD-PTECT, the evolved GP rule and the final PPO policy on the 40 test instances:

```bash
python env/evaluate.py --twin data/b2/floor_D7.json \
    --scenario-generator randomized --random-warmup --episode-duration-seconds 21600 \
    --params "$(cat data/b2/params_base.json)" --reward-spec env/config/rewards/tardiness.json \
    --slot-seconds 900 --seeds 0-39 \
    --py-rules data/policies/gp_b2seed_r1.py --pdr MDD-PTECT,GPJB2SEEDR1-GPMB2SEEDR1 \
    --checkpoint data/policies/ppo_final_cmix_s3.pt --best-fixed py:MDD-PTECT \
    --device cpu --out results/dev-repro-twin-base
```

- `--twin` runs the event-based twin on the given floor. `--py-rules` loads the GP rule (`GPJB2SEEDR1-GPMB2SEEDR1`)
  and runs every `--pdr` rule through the Python rules API, which reproduces the simulators' built-in rules decision
  for decision.
- It prints a summary and writes `episodes.csv` (one row per policy and seed) and `summary.csv` to `--out`.
- **Read the `vs best` column** of the second table: the change in total tardiness against MDD-PTECT, in %.
  `return` is minus the mean window tardiness per instance, in thousands of job-seconds.
- A warning that the checkpoint was trained with other `params` is expected: the policy was trained on mixed due
  dates (`params_cmix_train.json`).

For the other due-date conditions, swap the `--params` file. Expected output:

| `--params` file | MDD-PTECT `return` | GP rule `vs best` | PPO policy `vs best` |
|---|---|---|---|
| `params_base.json` | −145.52 | −5.92 | −1.71 |
| `params_due-tight.json` | −240.83 | −5.55 | −1.13 |
| `params_due-loose.json` | −69.58 | −10.38 | −6.71 |

The GP rule against the PPO policy at base is −4.28% (`return` −136.91 vs −143.03). The original experiments are
`results/base-gp` (the GP search and its scoring) and `results/eval-v5-cmix` (the PPO policies); their READMEs add
confidence intervals, the 160 further held-out seeds 2000-2159, and the other policies of each family.

### 2. The same comparison in Unity (hours; Linux)

The same flags with `--unity-path` instead of `--twin` run the physically simulated floor. The GP rule runs in
Python rule mode: the player is started with `-pyrules` and sends every decision's candidates to Python. Run the GP
rule separately from the reference, so that MDD-PTECT is Unity's own C# rule:

```bash
# the C# MDD-PTECT rule and the PPO policy
python env/evaluate.py --unity-path linux_server/capstone.x86_64 --no-graphics \
    --scenario-generator randomized --random-warmup --episode-duration-seconds 21600 \
    --params "$(cat data/b2/params_base.json)" --reward-spec env/config/rewards/tardiness.json \
    --slot-seconds 900 --seeds 0-39 --pdr MDD-PTECT \
    --checkpoint data/policies/ppo_final_cmix_s3.pt --device cpu --out results/dev-repro-unity-ref

# the GP rule (its own player port: --base-worker-id)
python env/evaluate.py --unity-path linux_server/capstone.x86_64 --no-graphics --base-worker-id 20 \
    --scenario-generator randomized --random-warmup --episode-duration-seconds 21600 \
    --params "$(cat data/b2/params_base.json)" --reward-spec env/config/rewards/tardiness.json \
    --slot-seconds 900 --seeds 0-39 \
    --py-rules data/policies/gp_b2seed_r1.py --pdr GPJB2SEEDR1-GPMB2SEEDR1 \
    --device cpu --out results/dev-repro-unity-gp
```

Compare `return_mean` in the two `summary.csv` files. The original runs (`results/eval-gp-unity`,
`results/eval-v5-cmix-unity`, same player build: `Simulation.dll` md5 5166fff3) found the GP rule −5.42% and the PPO
policy +0.5% against C# MDD-PTECT. A Unity episode takes roughly 20 minutes, so split the seeds over a few processes
(`--seeds 0-9`, `10-19`, ..., each with its own `--base-worker-id`); on a desktop, keep it to a few players at once.
These commands were not rerun for this README.

### 3. Retraining the PPO policy (about 2.5 hours per seed on 7 CPU cores)

The final policy is seed 3 of the train-v5-cmix family: 100k agent steps in the twin on mixed due dates, one rule
pair per 15-minute slot, tardiness reward. It was trained on the CPU, as below; `--device cuda` uses a GPU instead.

```bash
python env/train.py --twin data/b2/floor_D7.json --twin-workers 2 \
    --scenario-generator randomized --random-warmup --episode-duration-seconds 21600 \
    --params "$(cat data/b2/params_cmix_train.json)" --reward-spec env/config/rewards/tardiness.json \
    --train-seed 3 --num-envs 16 --total-timesteps 100000 --slot-seconds 900 \
    --discount-horizon-s 5400 --ent-coef 0.01 --ent-coef-final 0.001 \
    --prior-init offset --prior-pair "" --prior-kl-coef 0 --shared-baseline-group 4 \
    --rollout-length 128 --batch-size 256 --device cpu --torch-threads 2 \
    --results-dir results --run-id dev-repro-train-cmix_s3
```

This writes `results/dev-repro-train-cmix_s3/checkpoint.pt` (TensorBoard: `tensorboard --logdir results`); evaluate
it with step 1's command and `--checkpoint results/dev-repro-train-cmix_s3/checkpoint.pt`. The published checkpoint
was trained with an earlier snapshot of `env/` (commit 6d13412a); retraining with today's code should land close to
it, but this was not rerun. The family of 5 seeds (`--train-seed 0` to `4`) averaged −2.1% against MDD-PTECT at
base over 200 held-out seeds (`results/train-v5-cmix`, `results/eval-v5-cmix`).

### 4. Re-running the GP search (about 21 core-hours per run)

The rule in `data/policies/gp_b2seed_r1.py` is run 1 of arm b2-seed in `results/base-gp`: a two-tree GP (one tree
scores jobs, one scores machines) over the decision features of the rules API, population 200, 40 generations, each
individual scored by its total tardiness relative to MDD-PTECT on 10 rotating training instances, started from a
population that contains the built-in rules. `results/base-gp/README.md` gives the terminals, parameters and
selection.

```bash
bash results/base-gp/make_snapshot.sh            # freezes env/ into results/base-gp/code/env for the run
python results/base-gp/evolve.py --arm b2-seed --run 1 --workers 8 --out results/dev-repro-gp/run1
python results/base-gp/export.py results/dev-repro-gp/run1/final.json --out results/dev-repro-gp/gp_b2seed_r1.py
```

`export.py` writes the evolved rule as a rule module; score it with step 1's command and
`--py-rules results/dev-repro-gp/gp_b2seed_r1.py`. The search is seeded (`random.Random(2000 + run)`) and the twin is
deterministic, so the same code should evolve the same rule; this was not rerun for this README. A quick check of the
pipeline, a few minutes:

```bash
python results/base-gp/evolve.py --arm b2-seed --run 0 --workers 4 --pop 12 --gens 2 --k 2 --val 4 \
    --out results/dev-repro-gp/check
```

### Other results

Every other experiment (the twin-vs-Unity gap, switching oracles, imitation learning, larger floors, failures)
has a folder under `results/` with its launcher, analysis script and README; `results/INDEX.md` lists them with
their status. Most launchers are written for the lab's job queue and RIT's Slurm cluster, so they may need their
paths adjusted elsewhere.

## Running the simulator

**Headless player.** `linux_server/capstone.x86_64` needs no setup: `env/evaluate.py` and `env/train.py` start it
with `--unity-path` and talk to it over ML-Agents. To check the connection with one player:

```bash
python env/scripts/channel_roundtrip.py --unity-path linux_server/capstone.x86_64
```

**Interactive build.** The [latest release](https://github.com/meaton96/Capstone/releases/latest) (Windows and macOS,
April 2026) lets you watch the floor: choose the problem size and number of AGVs in the menu and press **Start Sim**.
It predates the experiments' player, so its rules and numbers differ from the results above.

| key | action |
|---|---|
| F | free camera on/off; W A S D to fly, E / R up and down |
| C | follow an AGV; Left / Right arrows switch AGVs |
| speed slider | time scale |
| Stop | end the episode and return to the menu |

Machine lights: green idle, yellow busy, orange blocked (outgoing belt full), red failed, blue under repair.

**Rebuilding.** Open `Capstone/` in Unity 6000.3.15f1 and use **Build > Linux Server (ML-Agents)**, which writes
`linux_server/capstone.x86_64`. Headless:
`Unity -batchmode -quit -projectPath Capstone -executeMethod Assets.Scripts.Editor.LinuxServerBuild.Build`.
The demo builds are under **Capstone > Demo**. The low-poly factory art of the demos is a licensed Asset Store pack
that is not in this repository; the simulator runs without it.

**Demos.** `demo/race` (FIFO against the GP rule in two Unity windows side by side) and `demo/whichagv` (PPO learning
live which AGV to send) were the live parts of the final presentation; their READMEs explain how to build and run them.

## Code documentation

`doc/` holds the HTML documentation generated by Doxygen from the code comments: open
[`doc/index.html`](doc/index.html), which links the Python docs (`doc/env/html/index.html`) and the C# docs
(`doc/unity/html/index.html`). Python modules use docstrings with Doxygen tags (`@brief`, `@details`, `@param`); C#
uses XML comments (`/// <summary>`). To regenerate after a change (needs `doxygen` and `graphviz`, e.g.
`sudo apt install doxygen graphviz`):

```bash
bash tools/make_docs.sh
```

## Tests

```bash
pytest env
```

The suite (453 tests, about 3 minutes) covers the twin, the rules API, the scenario generators, rewards, the PPO
stack and the evaluation code. It never starts a Unity player.

## License

MIT, see [LICENSE](LICENSE).
