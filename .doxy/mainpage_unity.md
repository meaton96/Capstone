# Unity simulation (C#) {#mainpage}

The physically simulated factory floor, built in Unity 6 with ML-Agents: machines with conveyor belts, a fleet of
AGVs that drive a zone graph with reservations, machine and AGV failures, and the decision loop that a fixed
dispatching rule, a Python rule or a trained policy drives. The repository
[README](https://github.com/meaton96/Capstone#readme) explains how to build and run it.

## Where to start

| class | what it does |
|---|---|
| `FactoryOrchestrator` | runs an episode: ticks machines, AGVs and jobs in a fixed order and asks for decisions |
| `DecisionCoordinator` | turns pending work into routing and dispatching decisions and applies the answer |
| `DispatchingEngine` | the built-in dispatching rules (job rules such as MDD, SRT, ATC; machine rules such as PECT, PTECT) |
| `SchedulingAgent` | the ML-Agents agent: observations out, a (job rule, machine rule) action in |
| `PyRules` | Python rule mode (`-pyrules`): sends each decision's candidates to Python and applies its pick |
| `AGVController`, `TrafficZoneManager` | AGV motion and zone reservations (deadlock-free one-way traffic) |
| `FailureCoordinator` | machine breakdowns and repairs |
| `HeadlessBatchRunner` | command-line batch runs of the player (`-batchmode`) for experiments |

## Folders

| folder | what it holds |
|---|---|
| `Simulation/` | the simulator: orchestration, decisions, rewards, observations, side channels, logging |
| `Simulation/AGV`, `Simulation/Machines`, `Simulation/Jobs` | the floor's entities |
| `Simulation/FactoryLayout` | floor layouts and the traffic-zone graph |
| `Simulation/Stochastic` | failure models and other random events |
| `Scheduling/` | an older stand-alone discrete-event simulator, validated on Taillard instances |
| `UI/`, `Camera/` | menu, HUD and cameras of the interactive build |
| `Demo/` | the final-presentation demos ("Which AGV?", the FIFO vs GP race) |
