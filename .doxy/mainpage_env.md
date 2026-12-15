# Python environment (env/) {#mainpage}

The Python half of the project: the event-based twin of the factory floor, the bridge to the Unity player,
PPO training, evaluation, and dispatching rules written in Python. The repository
[README](https://github.com/meaton96/Capstone#readme) explains how to install and run it.

## Where to start

| module | what it does |
|---|---|
| `train.py` | PPO training loop (twin or Unity player); writes `results/<run-id>/checkpoint.pt` |
| `evaluate.py` | scores trained checkpoints and fixed dispatching rules on the same seeded instances; writes `episodes.csv` and `summary.csv` |
| `switch_oracle.py` | hindsight rule-switching oracle: how much switching rules within an episode could gain |
| `config.py` | network, observation and action-space settings; the rule catalog (`PDR_ACTIONS`, `H15_PAIRS`) |

## Packages

| package | what it does |
|---|---|
| `des_twin` | event-based twin of the Unity floor: same jobs and dispatching logic, a swappable transport model (`instant`, `geometric`, `kinematic`), machine failures, an uncertainty layer, a rolling-horizon planner |
| `env_wrappers` | Gymnasium-style environments: `unity_env` (ML-Agents player), `twin_env` (the twin behind the same interface), `slot_env` (one rule pair per time slot) |
| `models` | the multimodal actor-critic network: encoders, fusion, policy and value heads |
| `rewards` | reward functions loaded from JSON specs (`config/rewards/`), e.g. tardiness and flow time |
| `rules_api` | write a dispatching rule in Python once and run it in both the twin and Unity; reference ports of every built-in rule |
| `scenarios` | seeded instance generators (the `randomized` generator makes the B2 benchmark instances) |
| `channels` | ML-Agents side channels: configs and scenarios to Unity, episode telemetry back |
