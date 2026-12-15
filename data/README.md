# data/

Everything the replication commands in the main [README](../README.md#replicating-the-results) need, plus the two
public benchmark sets the simulator ships with. All of it is small enough to live in the repository and can be shared.

## `b2/`: the B2 benchmark (main results)

The main results are measured on **B2**, a dynamic flexible job shop with AGV transport. B2 is not a downloaded
dataset: each instance is **generated from a seed** by `env/scenarios/randomized.py`, so a seed number is enough to
rebuild it bit for bit. The files here fix everything else.

| file | what it is |
|---|---|
| `floor_D7.json` | the factory floor: layout D, 15 machines, 7 AGVs. An export of the Unity floor (machine and dock positions, zone graph) that the event-based twin runs on (`--twin`). Same file as `results/dev-popart-smoke/floor7/des_floor.json` |
| `params_base.json` | generator settings for the base condition: due-date allowance c ~ U[1.75, 2.5], 1.5 h regime blocks (normal load, surge, short fleet of 2 AGVs), machine failures off |
| `params_due-tight.json`, `params_due-loose.json` | the same with c ~ U[1.25, 1.75] and U[2.5, 3.5] |
| `params_cmix_train.json` | the training distribution of the final PPO policy: c ~ U[1.25, 3.5] |
| `conditions.json` | the three evaluation conditions in one file |

Seeds: **0-39 are the held-out test seeds** of every reported comparison, 2000-2159 were used to pick policies and
rules, and training uses seeds of 10,000 and up (`env_wrappers.unity_env.TRAIN_SEED_LOW`), so they never overlap.
Each episode starts after a random warm-up (0-2.5 h under a fixed rule) and scores a 6 h window
(`--episode-duration-seconds 21600`).

## `policies/`: the trained and evolved policies

| file | what it is |
|---|---|
| `ppo_final_cmix_s3.pt` | the final PPO policy: train-v5-cmix, seed 3, 100k agent steps on `params_cmix_train.json`, picked on the fitting seeds. A `env/train.py` checkpoint (weights, optimizer state and the run settings it was trained with) |
| `gp_b2seed_r1.py` | the evolved dispatching rule: genetic programming run 1 of arm b2-seed (`results/base-gp`). Job rule `max(due slack, remaining work)`; machine rule `PT^8 * w * (w + 2 PT)` with `w = max(travel time, queue)`. Load it with `--py-rules` |

## `benchmarks/`: public scheduling benchmarks

Converted to JSON for the Unity simulator, which loads its own copies from `Capstone/Assets/Resources/` (Unity can
only load resources from there). They were used for the early baselines and the validation of the stand-alone
discrete-event simulator, not for the B2 results.

| folder | instances | source |
|---|---|---|
| `brandimarte/` | mk01-mk15, flexible job shop (each operation has a set of eligible machines) | P. Brandimarte, "Routing and scheduling in a flexible job shop by tabu search," *Annals of Operations Research* 41, 157-183, 1993. doi:10.1007/BF02023073 |
| `taillard/` | ta01-ta80, classical job shop (15x15 up to 100x20), with the best known bounds in `metadata` | E. Taillard, "Benchmarks for basic scheduling problems," *European Journal of Operational Research* 64(2), 278-285, 1993. doi:10.1016/0377-2217(93)90182-M |

Both sets are public and widely redistributed; the original text files can be found through the papers above.
The JSON here only changes the format.
