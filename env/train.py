"""
@file train.py
@brief PPO Training Loop for the DRL Scheduling Network.

@details
Supports two environment backends:
  --unity          Connect to Unity Editor or built executable.
  (default)        Use the placeholder synthetic environment.

With --unity the reward is computed in Python by the function named in --reward-spec
(see env/rewards), so rewards can be changed or compared without rebuilding Unity. Each
run writes to results/<run-id>/: TensorBoard logs (losses, episode metrics, per-term
reward totals), a copy of the reward spec and source, Unity player logs, and checkpoints.

Domain randomization (noise/dropout) is handled on the C# side by
ObservationBuilder.ApplyDomainRandomization, so no Python-side sensor
corruption wrapper is needed.

@par Usage
@code{.sh}
# Placeholder (no Unity needed):
python env/train.py --total-timesteps 50000 --num-envs 4

# Built Unity executable with the flow-time reward:
python env/train.py --unity --unity-path linux_server/capstone.x86_64 --no-graphics \
    --reward-spec env/config/rewards/flow_time.json --run-id flow01 --num-envs 1 --device cuda

tensorboard --logdir results
@endcode
"""

import argparse
import csv
import json
import math
import os
import shutil
import sys
import time

## @brief Wall clock at import, for the startup time in timing.json.
PROCESS_START = time.time()
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    EncoderConfig, FusionConfig, ActorCriticConfig, PPOConfig, OBS_SHAPES, OBS_LAYOUT,
    ACTION_BRANCHES, ACTION_LAYOUT, JOB_HEAD_RULES, MACHINE_HEAD_RULES, PTIME_RULE_PARAMS, obs_shapes as shapes_for_caps,
)
from models.actor_critic import prior_log_probs
from models.network import SchedulingNetwork, ac_config_for, encoder_config_for
from notify import Watchdog, notify, run_label
from rollout_buffer import RolloutBuffer
from scenarios.uncertainty import UNCERTAINTY_HELP

ENV_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ENV_ROOT.parent


def obs_to_torch(obs: dict, device: str) -> dict:
    """@brief Convert a numpy observation dict to a dict of PyTorch tensors."""
    return {
        k: torch.as_tensor(v, dtype=torch.float32).to(device)   # no extra host copy when v is already float32
        for k, v in obs.items()
    }


def paired_settings(ppo_cfg):
    """@brief PairedSlotEnv keyword arguments for the paired advantage, or None when it is off."""
    if not getattr(ppo_cfg, "paired_advantage", False):
        return None
    from env_wrappers.paired_slot_env import default_action_for
    pair = ppo_cfg.paired_default or ppo_cfg.prior_pair or "MDD-TECT"
    return {"default_action": default_action_for(pair), "futures": ppo_cfg.paired_futures,
            "tail_seconds": ppo_cfg.paired_tail_s}


def build_env(args, ppo_cfg, run_dir: Path, reward, scenario_generator=None, seed_stream: int = 0):
    """@brief Factory function to create the appropriate vectorized env.

    @param args     Parsed CLI arguments (checked for --unity flag).
    @param ppo_cfg  PPO config with num_envs.
    @param run_dir  Run output directory (Unity player logs go here).
    @param reward   Loaded reward spec for the Unity backend.
    @param scenario_generator  Optional seed -> scenario callable (see scenarios/); each env
                               then gets a fresh scripted-scenario variant every episode.
    @param seed_stream  Instance-seed stream: 0 fresh, the resumed global step on a resume.
    @return Tuple of (vec_env, obs_shapes_dict).
    """
    obs_shapes = dict(OBS_SHAPES)

    if args.twin:
        # Event-based twin (env/des_twin): same interface, episodes simulated in this process.
        from env_wrappers.twin_env import VectorizedTwinEnv
        from scenarios import row_caps_for
        if args.scenario:
            planned = [args.scenario]
        elif scenario_generator is not None:
            planned = [scenario_generator(10_000 + i) for i in range(8)]
        else:
            raise ValueError("--twin needs --scenario or --scenario-generator (the twin has no default job set)")
        obs_caps = row_caps_for(planned, args.obs_max_machines, args.obs_max_jobs)
        obs_shapes = shapes_for_caps(*obs_caps)
        if lookahead_obs(args):
            from des_twin.lookahead import LOOKAHEAD_DIM
            obs_shapes["critic_lookahead"] = (LOOKAHEAD_DIM,)
        if future_rows(args):
            from des_twin.future_table import FUTURE_JOB_FEATURES
            obs_shapes["future_job_table"] = (future_rows(args), FUTURE_JOB_FEATURES)
            print(f"Future job table: next {future_rows(args)} jobs within {args.future_horizon_s:,.0f} s "
                  "(des_twin/future_table.py, models/future_net.py)")
        print(f"Observation row caps: {obs_caps[0]} machines, {obs_caps[1]} jobs")
        scenario = None
        if args.scenario:
            with open(args.scenario) as f:
                scenario = json.load(f)
        twin_kwargs = dict(
            floor=args.twin,
            transport=args.twin_transport,
            reward_spec=reward,
            train_seed=None if args.train_seed < 0 else args.train_seed,
            scenario_generator=scenario_generator,
            scenario=scenario,
            obs_caps=obs_caps,
            instant_fleet=args.twin_instant_fleet,
            seed_stream=seed_stream,
            slot_seconds=getattr(args, "slot_seconds", 0.0),
            gamma_per_second=getattr(ppo_cfg, "gamma_per_second", None),
            instance_group=getattr(ppo_cfg, "shared_baseline_group", 1),
            paired=paired_settings(ppo_cfg),
            critic_lookahead=lookahead_obs(args),
            future_table=(future_rows(args), args.future_horizon_s) if future_rows(args) else None,
        )
        if getattr(args, "twin_workers", 0) > 1:
            from env_wrappers.twin_env import SubprocTwinEnv
            vec_env = SubprocTwinEnv(num_envs=ppo_cfg.num_envs, num_workers=args.twin_workers, **twin_kwargs)
            print(f"Twin envs: {ppo_cfg.num_envs} over {len(vec_env.slices)} worker processes")
        else:
            vec_env = VectorizedTwinEnv(num_envs=ppo_cfg.num_envs, **twin_kwargs)
        shutil.copy2(args.twin, run_dir / "des_floor.json")
    elif args.unity:
        if lookahead_obs(args) or future_rows(args):
            raise ValueError("--critic-lookahead / --policy-lookahead / --future-table are twin only (the player does "
                             "not export future arrivals)")
        if getattr(args, "slot_seconds", 0.0) > 0:
            raise ValueError("--slot-seconds is implemented for --twin only so far (VectorizedUnityEnv wraps per env "
                             "the same way; add it before training on Unity)")
        from env_wrappers.unity_env import TRAIN_SEED_LOW, VectorizedUnityEnv
        from scenarios import row_caps_for
        # Row caps fit the floors this run will see, so a small floor isn't padded to the largest one.
        # A generator's floor is fixed per generator; sample a few training seeds to be safe.
        if args.scenario:
            planned = [args.scenario]
        elif scenario_generator is not None:
            planned = [scenario_generator(TRAIN_SEED_LOW + i) for i in range(8)]
        else:
            planned = []   # the player's own default floor: size unknown here, use the defaults
        obs_caps = row_caps_for(planned, args.obs_max_machines, args.obs_max_jobs)
        obs_shapes = shapes_for_caps(*obs_caps)
        print(f"Observation row caps: {obs_caps[0]} machines, {obs_caps[1]} jobs")
        vec_env = VectorizedUnityEnv(
            num_envs=ppo_cfg.num_envs,
            file_name=args.unity_path,
            reward_spec=reward,
            time_scale=args.time_scale,
            base_worker_id=args.base_worker_id,
            no_graphics=args.no_graphics,
            decision_drain=not args.no_decision_drain,
            log_dir=run_dir,
            train_seed=None if args.train_seed < 0 else args.train_seed,
            parallel=not args.sequential_envs,
            scenario_generator=scenario_generator,
            obs_caps=obs_caps,
            seed_stream=seed_stream,
        )
    else:
        from env_wrappers.placeholder_env import VectorizedPlaceholderEnv
        vec_env = VectorizedPlaceholderEnv(num_envs=ppo_cfg.num_envs)

    return vec_env, obs_shapes


EPISODE_CSV_FIELDS = [
    "global_step", "env", "seed", "seed_index", "return", "length", "makespan",
    "mean_flow_time", "total_flow_time", "jobs_exited", "deadlock", "timed_out", "truncated",
    "config_hash", "instance_hash", "tick_error",
]


def log_episodes(writer: SummaryWriter, infos, global_step: int, recent: deque,
                 episode_csv: csv.DictWriter = None, applied_configs=None) -> int:
    """@brief Write every episode that finished this step to TensorBoard (and episodes.csv).

    @param applied_configs  Open text file (applied_configs.jsonl): one line per config hash the first time a
                            player applies it, so every config_hash in episodes.csv resolves to its config.

    @return Number of episodes that finished.
    """
    finished = 0
    for env_index, info in enumerate(infos):
        episode = info.get("episode") if isinstance(info, dict) else None
        if not episode:
            continue
        finished += 1
        recent.append(episode)
        if episode_csv is not None:
            episode_csv.writerow({"global_step": global_step, "env": env_index,
                                  **{k: episode.get(k) for k in EPISODE_CSV_FIELDS[2:]}})
        if applied_configs is not None and episode.get("applied_config"):
            applied_configs.write(json.dumps({"config_hash": episode.get("config_hash"), "env": env_index,
                                              "global_step": global_step, "config": episode["applied_config"]}) + "\n")
        for key in ("return", "length", "makespan", "mean_flow_time", "jobs_exited"):
            value = episode.get(key)
            if value is not None and not math.isnan(value):
                writer.add_scalar(f"episode/{key}", value, global_step)
        for key in ("deadlock", "timed_out", "truncated", "interrupted", "tick_error"):
            if key in episode:
                writer.add_scalar(f"episode/{key}", float(episode[key]), global_step)
        for name, total in episode.get("reward_terms", {}).items():
            writer.add_scalar(f"reward_terms/{name}", total, global_step)
    return finished


def compute_truncation_bootstrap(net, truncateds: np.ndarray, infos, device: str) -> np.ndarray:
    """@brief V(terminal_obs) for each truncated env this step, 0 for every other env.

    @details Unity has already auto-reset a done env by the time step() returns, so obs/next_obs
    is the new episode's first frame — not the state to bootstrap the ended (truncated) one from.
    info["terminal_obs"] (Unity and twin backends) carries that ended episode's last decision
    observation instead (before 2026-10-01 the Unity wrapper passed the player's zero-padded terminal
    observation, so every truncated run bootstrapped from V(zeros)); this is the only place it's used (see rollout_buffer.RolloutBuffer.add /
    compute_gae). The placeholder backend has no "terminal_obs", so its truncations get no
    correction (0, the same as before this existed) — a reasonable fallback, not the backend this
    was built for. A per-env loop is fine here: truncation is rare (only at a scenario's
    time-limit cutoff), typically 0-1 envs per step, not the hot path a batched call would be
    worth optimizing.
    """
    bootstrap = np.zeros(len(truncateds), dtype=np.float32)
    if not truncateds.any():
        return bootstrap
    with torch.no_grad():
        for i in np.flatnonzero(truncateds):
            term_obs = infos[i].get("terminal_obs")
            if term_obs is None:
                continue
            term_obs_t = {k: torch.tensor(v[None], dtype=torch.float32, device=device)
                         for k, v in term_obs.items()}
            _, _, value = net.act(term_obs_t)
            bootstrap[i] = value.item()
    return bootstrap


def step_durations(infos) -> np.ndarray:
    """@brief Simulated seconds each env's step took (info["dt"]), for discounting over simulated time.

    @details Every backend reports it: Unity and twin from the reward-metrics sim_time, the placeholder a
    nominal constant. It is None only when the Unity wrapper has no metrics snapshot (no reward function),
    which cannot train with time discounting, so that is an error rather than a silent per-decision fallback.
    """
    dts = [info.get("dt") for info in infos]
    if any(dt is None for dt in dts):
        raise RuntimeError("Discounting over simulated time needs info['dt'] from every env, but a step "
                           "returned none (Unity without a reward spec?). Pass --discount-horizon-s 0 to "
                           "discount per decision instead.")
    return np.asarray(dts, dtype=np.float32)


def entropy_coef_at(ppo_cfg: PPOConfig, global_step: int) -> float:
    """@brief Entropy coefficient at global_step: constant, or linear decay to entropy_coef_final."""
    if ppo_cfg.entropy_coef_final is None:
        return ppo_cfg.entropy_coef
    frac = min(max(global_step / max(ppo_cfg.total_timesteps, 1), 0.0), 1.0)
    return ppo_cfg.entropy_coef + frac * (ppo_cfg.entropy_coef_final - ppo_cfg.entropy_coef)


def prior_kl_coef_at(ppo_cfg: PPOConfig, global_step: int) -> float:
    """@brief KL-to-prior coefficient at global_step: constant, or linear decay to prior_kl_coef_final."""
    if ppo_cfg.prior_kl_coef_final is None:
        return ppo_cfg.prior_kl_coef
    frac = min(max(global_step / max(ppo_cfg.total_timesteps, 1), 0.0), 1.0)
    return ppo_cfg.prior_kl_coef + frac * (ppo_cfg.prior_kl_coef_final - ppo_cfg.prior_kl_coef)


def check_obs_schema(ckpt: dict, path) -> None:
    """@brief Refuse a checkpoint whose observation layout this network cannot read, with a clear message.

    @details Compares OBS_LAYOUT (column meanings and per-row widths). Row caps may differ: a network
    trained with 100 machine rows loads into a player built with more. Checkpoints saved before the
    layout was recorded are schema v1 (13,328-float observation) and are always refused.
    """
    saved = ckpt.get("obs_layout")
    if saved is None:
        raise ValueError(
            f"{path}: checkpoint uses observation schema v1 (no obs_layout recorded), this code is "
            f"v{OBS_LAYOUT['schema_version']}. Networks do not transfer across schemas (see env/config.py); "
            f"train a new run.")
    diff = {k: (saved.get(k), v) for k, v in OBS_LAYOUT.items() if saved.get(k) != v}
    if diff:
        detail = ", ".join(f"{k}: checkpoint {a} vs code {b}" for k, (a, b) in diff.items())
        raise ValueError(f"{path}: observation layout differs ({detail}); the network cannot read it.")


def load_checkpoint(path, device) -> dict:
    """@brief Load a checkpoint as tensors and plain containers only (thesis section 7.2).

    @details Plain torch.load unpickles arbitrary objects in the pinned PyTorch (the default only became
    weights_only=True in 2.6), so a shared checkpoint could run code on the machine that loads it.
    save_checkpoint writes only dicts, lists, numbers, strings and tensors, which weights_only accepts.
    """
    return torch.load(path, map_location=device, weights_only=True)


def check_action_layout(ckpt: dict, path) -> None:
    """@brief Refuse a checkpoint trained on a different action space (see config.ACTION_LAYOUT).

    @details Checkpoints saved before action schema v2 have no action_layout: they have a single 8-way
    actor output and cannot drive the two-branch player.
    """
    saved = ckpt.get("action_layout")
    if saved is None:
        raise ValueError(
            f"{path}: checkpoint uses action schema v1 (one 8-way composite-rule branch), this code is "
            f"v{ACTION_LAYOUT['schema_version']} (job head x machine head, see env/config.py); train a new run.")
    if saved.get("schema_version") != ACTION_LAYOUT["schema_version"]:
        raise ValueError(
            f"{path}: checkpoint uses action schema v{saved.get('schema_version')} (job head {saved.get('job_head')} x "
            f"machine head {saved.get('machine_head')}), this code is v{ACTION_LAYOUT['schema_version']} (job head "
            f"{ACTION_LAYOUT['job_head']} x machine head {ACTION_LAYOUT['machine_head']}, since 2026-10-10, "
            "results/dev-pect-unity); its action indices would select other rules. Evaluate it with code from before "
            "the v5 heads (action-prior dd0b3092 or earlier) and a player with the matching heads (linux_server/"
            "archive_1010), or train a new run.")
    if saved != ACTION_LAYOUT:
        raise ValueError(f"{path}: action layout differs (checkpoint {saved} vs code {ACTION_LAYOUT}).")


## @brief CLI settings that decide what a checkpoint's policy was trained on, saved with it (audit m2, 2026-10-07):
##        evaluate.py takes slot_seconds from here and warns when its own flags differ from the rest.
RUN_SETTING_KEYS = ("slot_seconds", "critic_lookahead", "policy_lookahead", "future_table", "future_horizon_s",
                    "future_encoder", "future_attn", "init_from", "critic_warmup_steps", "twin", "twin_transport", "scenario", "scenario_generator", "params",
                    "episode_duration_seconds", "random_warmup", "warmup_dispatching_rule", "agv_move_speed",
                    "agv_handshake_duration", "machine_flexibility", "secondary_time_multiplier", "reward_spec",
                    "uncertainty")


def future_rows(args) -> int:
    """@brief Rows of the future job table (obs "future_job_table", des_twin.future_table) the policy reads; 0 = none."""
    return int(getattr(args, "future_table", 0) or 0)


def future_encoder_spec(args):
    """@brief (kind, attn) of the future encoder: --future-encoder, and for an attention encoder the (width, heads,
    layers, ff) of --future-attn (models.future_net.ATTN_DEFAULT when not given); attn is None for "pool"."""
    from models.future_net import ATTN_DEFAULT
    kind = getattr(args, "future_encoder", None) or "pool"
    if kind == "pool":
        if getattr(args, "future_attn", None):
            raise ValueError("--future-attn is for an attention future encoder (--future-encoder attn / joint)")
        return kind, None
    spec = getattr(args, "future_attn", None)
    attn = tuple(int(v) for v in spec.split(",")) if spec else ATTN_DEFAULT
    if len(attn) != 4:
        raise ValueError(f"--future-attn {spec!r}: give width,heads,layers,ff")
    return kind, attn


def lookahead_obs(args) -> bool:
    """@brief Whether the twin adds the look-ahead features (obs "critic_lookahead"): for a look-ahead critic or policy."""
    return bool(getattr(args, "critic_lookahead", False) or getattr(args, "policy_lookahead", False))


def run_settings(args) -> dict:
    """@brief The RUN_SETTING_KEYS of @p args as plain values (checkpoints load with weights_only=True)."""
    out = {}
    for key in RUN_SETTING_KEYS:
        value = getattr(args, key, None)
        out[key] = value if value is None or isinstance(value, (bool, int, float, str)) else str(value)
    # The machine head's PECT / PTECT parameters (also in action_layout; JSON so weights_only loading accepts it).
    out["machine_head_params"] = json.dumps(PTIME_RULE_PARAMS, sort_keys=True)
    return out


def save_checkpoint(path: Path, net, optimizer, global_step: int, ppo_cfg: PPOConfig,
                    reward_name, row_caps, settings: dict = None):
    """@brief Save network, optimizer, and config so a run can be resumed or evaluated.

    @details Keep every value a tensor, dict, list, tuple, str, number, bool or None: load_checkpoint uses
    weights_only=True and refuses anything else (e.g. a Path or a dataclass instance). Written to a temp file and
    renamed, so a kill mid-write never leaves a corrupt checkpoint for a resume to pick up.
    """
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({
        "model_state_dict": net.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "global_step": global_step,
        "reward": reward_name,
        "obs_layout": dict(OBS_LAYOUT),
        "action_layout": dict(ACTION_LAYOUT),
        "obs_row_caps": {"max_machines": row_caps[0], "max_jobs": row_caps[1]},   # informational only
        "run_settings": settings or {},
        "config": {
            "encoder": dict((getattr(net, "encoder_cfg", None) or EncoderConfig()).__dict__),
            "fusion": FusionConfig().__dict__,
            "actor_critic": dict((getattr(net, "ac_cfg", None) or ActorCriticConfig()).__dict__),
            "ppo": ppo_cfg.__dict__,
        },
    }, tmp)
    os.replace(tmp, path)


## @brief Live run status for the watchdog and the crash handler in __main__ (label, step, total, phase).
RUN_STATUS = {"label": "", "step": 0, "total": 0, "phase": "not started"}


def write_progress(run_dir: Path, progress: dict) -> None:
    """@brief Atomically write run_dir/progress.json (read by slurm/train_status.sh)."""
    tmp = run_dir / "progress.json.tmp"
    tmp.write_text(json.dumps(progress, indent=1))
    os.replace(tmp, run_dir / "progress.json")


def progress_line(p: dict) -> str:
    """@brief One-line summary of a progress.json dict."""
    ret = f", recent return {p['recent_return']:.2f}" if p.get("recent_return") is not None else ""
    flow = f", recent mean flow {p['recent_mean_flow']:.0f} s (exited jobs, censored)" \
        if p.get("recent_mean_flow") is not None else ""
    return (f"step {p['global_step']:,}/{p['total_timesteps']:,} "
            f"({100 * p['global_step'] / max(p['total_timesteps'], 1):.1f}%), {p['sps']:.1f} SPS, "
            f"ETA {p['eta_hours']:.1f} h, {p['episodes']} episodes{ret}{flow}")


def train(ppo_cfg: PPOConfig, args, device: str = "cpu"):
    """@brief Main PPO training loop.

    @param ppo_cfg  PPOConfig dataclass with all training hyperparameters.
    @param args     Parsed CLI arguments (env backend, paths, etc.).
    @param device   Torch device string for network and tensor allocation.
    @return The trained SchedulingNetwork instance.
    """
    print("=" * 60)
    print("DRL Scheduling Network — PPO Training")
    print("=" * 60)

    run_dir = Path(args.results_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # Progress shared with the watchdog, the heartbeat messages, progress.json and the crash handler in __main__.
    label = run_label(args.run_id)
    RUN_STATUS.update(label=label, step=0, total=ppo_cfg.total_timesteps, phase="starting")
    watchdog = Watchdog(args.stall_minutes, label,
                        status=lambda: f"Last phase: {RUN_STATUS['phase']}, step {RUN_STATUS['step']:,}.")

    reward = None
    if args.unity or args.twin:
        from rewards import load_reward
        reward = load_reward(args.reward_spec)
        reward.archive(run_dir)
        print(f"\nReward: {reward.name} ({reward.spec['entry']})")

    # A resumed checkpoint decides the grid normalization (BatchNorm before 2026-10-01, GroupNorm after). Loaded on the
    # CPU: nothing touches CUDA until the env's worker processes are forked (audit m3).
    ckpt = load_checkpoint(args.resume_from, "cpu") if args.resume_from else None
    # A resume keys its instance seeds, action sampling and minibatch order on its resumed step; with the
    # bare train seed every Slurm leg would replay the first leg's instances in order (audit P1.1).
    seed_stream = int(ckpt["global_step"]) if ckpt else 0

    if args.train_seed >= 0:
        # Same seed -> same initial weights and minibatch order, so runs that differ only in
        # their reward start from an identical policy (GPU kernels can still add small noise).
        rng_seed = args.train_seed if seed_stream == 0 else \
            int(np.random.SeedSequence([args.train_seed, seed_stream]).generate_state(1)[0])
        torch.manual_seed(rng_seed)
        np.random.seed(rng_seed)

    # ---- Scripted scenario: a fixed file, a generator of fresh seeded variants, or neither ----
    scenario_generator = None
    if (args.unity or args.twin) and args.scenario_generator:
        if args.scenario:
            raise ValueError("--scenario and --scenario-generator are mutually exclusive")
        if args.train_seed < 0:
            raise ValueError("--scenario-generator needs --train-seed >= 0, to draw variant seeds")
        from scenarios import REGISTRY
        duration = args.episode_duration_seconds if args.episode_duration_seconds > 0 else None
        extra = {}
        if args.params is not None:
            if args.scenario_generator != "randomized":
                raise ValueError("--params applies to the randomized generator only")
            extra["params_overrides"] = json.loads(args.params)
            if not isinstance(extra["params_overrides"], dict):
                raise ValueError("--params: expected a JSON object")
        scenario_generator = REGISTRY[args.scenario_generator](
            duration, random_warmup=args.random_warmup,
            warmup_dispatching_rule=args.warmup_dispatching_rule,
            agv_move_speed=args.agv_move_speed, agv_handshake_duration=args.agv_handshake_duration,
            machine_flexibility=args.machine_flexibility, secondary_time_multiplier=args.secondary_time_multiplier,
            **extra)
        if getattr(args, "uncertainty", None):
            if not args.twin:
                raise ValueError("--uncertainty needs --twin (the uncertainty layer is twin-only)")
            from scenarios.uncertainty import spec_from_arg, with_uncertainty
            scenario_generator = with_uncertainty(scenario_generator, spec_from_arg(args.uncertainty))
            print(f"Uncertainty layer: {args.uncertainty}")
        print(f"\nScenario generator: {args.scenario_generator}"
              + (f" (episode_duration_seconds={args.episode_duration_seconds})"
                 if args.episode_duration_seconds else "")
              + (f" (random_warmup, rule={args.warmup_dispatching_rule or 'default'})"
                 if args.random_warmup else "")
              + (f" (agv_move_speed={args.agv_move_speed})" if args.agv_move_speed else "")
              + (f" (agv_handshake_duration={args.agv_handshake_duration})"
                 if args.agv_handshake_duration else "")
              + (f" (machine_flexibility={args.machine_flexibility}, secondary_time_multiplier="
                 f"{args.secondary_time_multiplier})" if args.machine_flexibility else "")
              + (f" (params {args.params})" if args.params else ""))

    # ---- Initialize environments ----
    # Before the network: SubprocTwinEnv forks its workers here, and nothing has touched CUDA yet (audit m3; a CUDA
    # context does not survive a fork, so a worker that ever used torch on the GPU would hang).
    group = ppo_cfg.shared_baseline_group
    if group > 1:
        if not args.twin or args.slot_seconds <= 0:
            raise ValueError("--shared-baseline-group needs --twin and --slot-seconds (it compares envs slot by slot on "
                             "the same instance; per-decision steps do not line up across envs)")
        if ppo_cfg.num_envs % group:
            raise ValueError(f"--num-envs {ppo_cfg.num_envs} is not a multiple of --shared-baseline-group {group}")
        if args.train_seed < 0 or args.scenario:
            raise ValueError("--shared-baseline-group needs --scenario-generator and --train-seed >= 0")
    if ppo_cfg.paired_advantage:
        if not args.twin or args.slot_seconds <= 0 or ppo_cfg.gamma_per_second is None:
            raise ValueError("--paired-advantage needs --twin, --slot-seconds and --discount-horizon-s > 0")
        if group > 1:
            raise ValueError("--paired-advantage and --shared-baseline-group are two different advantages; pick one")
        print(f"Paired advantage: vs {ppo_cfg.paired_default or ppo_cfg.prior_pair or 'MDD-TECT'} on "
              f"{ppo_cfg.paired_futures or 'the own'} future(s), slot + {ppo_cfg.paired_tail_s:,.0f} s tail")
    vec_env, obs_shapes = build_env(args, ppo_cfg, run_dir, reward, scenario_generator, seed_stream)
    row_caps = (obs_shapes["machine_table"][0], obs_shapes["job_table"][0])
    if (args.unity or args.twin) and args.scenario:
        if args.unity:
            vec_env.load_scenario_all(args.scenario)
        shutil.copy2(args.scenario, run_dir / "scenario.json")
        print(f"Scenario: {args.scenario}")

    # ---- Initialize network ----
    encoder_cfg = encoder_config_for(ckpt["model_state_dict"]) if ckpt else EncoderConfig()
    if encoder_cfg.grid_norm == "batch":
        print("\n[NOTE] the checkpoint's grid CNN uses BatchNorm (before 2026-10-01). It now stays on its running "
              "statistics during updates too, so its statistics are frozen; the old runs normalized updates with "
              "minibatch statistics.")
    from des_twin.lookahead import LOOKAHEAD_DIM
    ac_cfg = ac_config_for(ckpt["model_state_dict"]) if ckpt else \
        ActorCriticConfig(critic_extra_dim=LOOKAHEAD_DIM if getattr(args, "critic_lookahead", False) else 0,
                          policy_extra_dim=LOOKAHEAD_DIM if getattr(args, "policy_lookahead", False) else 0)
    if bool(ac_cfg.policy_extra_dim) != bool(getattr(args, "policy_lookahead", False)):
        raise ValueError(f"the checkpoint's policy {'reads' if ac_cfg.policy_extra_dim else 'does not read'} look-ahead "
                         f"features; {'pass' if ac_cfg.policy_extra_dim else 'drop'} --policy-lookahead to match it")
    if bool(ac_cfg.critic_extra_dim) != bool(getattr(args, "critic_lookahead", False)):
        raise ValueError(f"the checkpoint's critic {'reads' if ac_cfg.critic_extra_dim else 'does not read'} look-ahead "
                         f"features; pass --critic-lookahead {'' if ac_cfg.critic_extra_dim else 'only '}to match it")
    if ac_cfg.policy_extra_dim:
        print(f"\nPolicy look-ahead: {ac_cfg.policy_extra_dim} features (des_twin/lookahead.py) appended to the fused "
              "features; actor and critic both read them")
    if ac_cfg.critic_extra_dim:
        print(f"\nCritic-only look-ahead: {ac_cfg.critic_extra_dim} features (des_twin/lookahead.py); the actor never sees them")
    from models.future_net import FutureSchedulingNetwork, future_attn_of, future_encoder_of, reads_future_table
    if ckpt and reads_future_table(ckpt["model_state_dict"]) != bool(future_rows(args)):
        raise ValueError(f"the checkpoint {'reads' if future_rows(args) == 0 else 'does not read'} the future job "
                         f"table; {'pass' if future_rows(args) == 0 else 'drop'} --future-table to match it")
    if future_rows(args):
        kind, attn = future_encoder_spec(args)
        for what, sd in (("--resume-from", ckpt["model_state_dict"] if ckpt else None),
                         ("--init-from", load_checkpoint(args.init_from, "cpu")["model_state_dict"]
                          if args.init_from and not args.resume_from else None)):
            if sd is not None and (future_encoder_of(sd), future_attn_of(sd)) != (kind, attn):
                raise ValueError(f"{what}: its future encoder is {future_encoder_of(sd)} {future_attn_of(sd) or ''}, "
                                 f"this run asks for {kind} {attn or ''}; match --future-encoder / --future-attn to it")
        net = FutureSchedulingNetwork(encoder_cfg=encoder_cfg, fusion_cfg=FusionConfig(), ac_cfg=ac_cfg,
                                      future_encoder=kind, attn=attn).to(device)
        desc = "second set encoder" if kind == "pool" else \
            (f"{'joint live + future' if kind == 'joint' else 'future'} self-attention encoder "
             f"(width {attn[0]}, {attn[1]} heads, {attn[2]} layers, ff {attn[3]})")
        print(f"\nFuture job table: {future_rows(args)} rows, {desc} ({net.future_out}-D) before the fusion "
              "head; actor and critic both read it")
    else:
        net = SchedulingNetwork(
            encoder_cfg=encoder_cfg,
            fusion_cfg=FusionConfig(),
            ac_cfg=ac_cfg,
        ).to(device)
    if args.init_from and not args.resume_from:
        # Warm start (rq2-oracle-bc-future, 10-20): weights only, e.g. a behaviour-cloned actor; fresh optimizer, step 0.
        init = load_checkpoint(args.init_from, "cpu")
        check_obs_schema(init, args.init_from)
        check_action_layout(init, args.init_from)
        if reads_future_table(init["model_state_dict"]) != bool(future_rows(args)):
            raise ValueError(f"--init-from {args.init_from}: its network {'reads' if future_rows(args) == 0 else 'does not read'} "
                             "the future job table; match --future-table to it")
        net.load_state_dict(init["model_state_dict"])
        init_rows = (init.get("run_settings") or {}).get("future_rows") or (init.get("run_settings") or {}).get("future_table")
        if init_rows and int(init_rows) != future_rows(args):
            print(f"[WARNING] --init-from was trained on {init_rows} future rows, this run uses {future_rows(args)}")
        print(f"\nWarm start: network weights from {args.init_from} (optimizer and step start fresh)")
    elif args.init_from:
        print(f"\n[NOTE] --init-from {args.init_from} ignored: resuming from {args.resume_from}")

    param_summary = net.get_param_summary()
    print("\nParameter counts:")
    for name, count in param_summary.items():
        print(f"  {name:30s} {count:>10,}")

    # Action prior (action-prior branch, 2026-10-06): a fresh network starts at p0; the KL term is in the update.
    prior_logp = None
    if ppo_cfg.prior_pair:
        prior_logp = prior_log_probs(ppo_cfg.prior_pair, ppo_cfg.prior_prob,
                                     (JOB_HEAD_RULES, MACHINE_HEAD_RULES)).to(device)
        if args.resume_from:
            # A resume keeps the checkpoint's own start (offset buffer or scaled layer). One trained without a prior
            # never started at p0, so a KL toward it would pull a free policy to p0 mid-run (audit m5).
            saved = ckpt.get("config", {}).get("ppo", {})
            if not saved.get("prior_pair"):
                raise ValueError(f"--prior-pair {ppo_cfg.prior_pair} with --resume-from a checkpoint trained without a "
                                 "prior: the policy never started at p0. Drop --prior-pair, or start a fresh run.")
            for key in ("prior_pair", "prior_prob"):
                if saved.get(key) != getattr(ppo_cfg, key):
                    print(f"[WARNING] the checkpoint was trained with {key}={saved.get(key)!r}, this run uses "
                          f"{getattr(ppo_cfg, key)!r}; the KL now pulls toward a different p0 than the policy started at.")
            ppo_cfg.prior_init = saved.get("prior_init", "scale")   # how it started (no prior_init before 10-07: scale)
        elif ppo_cfg.prior_init == "offset":
            net.actor_critic.actor.set_prior_offset(prior_logp)
        elif ppo_cfg.prior_init == "scale":
            net.actor_critic.actor.init_prior(prior_logp, ppo_cfg.prior_weight_scale)
        else:
            raise ValueError(f"prior_init must be 'offset' or 'scale', got {ppo_cfg.prior_init!r}")
        how = ("fixed logit offset log p0" if ppo_cfg.prior_init == "offset"
               else f"output weights x{ppo_cfg.prior_weight_scale}, bias log p0")
        print(f"\nAction prior {ppo_cfg.prior_pair} (p = {ppo_cfg.prior_prob} per head)"
              f"{'' if args.resume_from else f', policy started at the prior ({how})'}; KL coef {ppo_cfg.prior_kl_coef}"
              f"{'' if ppo_cfg.prior_kl_coef_final is None else f' -> {ppo_cfg.prior_kl_coef_final}'}")

    optimizer = torch.optim.Adam(net.parameters(), lr=ppo_cfg.lr, eps=1e-5)

    resumed_global_step = 0
    if args.resume_from:
        check_obs_schema(ckpt, args.resume_from)
        check_action_layout(ckpt, args.resume_from)
        net.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        resumed_global_step = ckpt["global_step"]
        ckpt_reward = ckpt.get("reward")
        print(f"\nResumed from {args.resume_from} at step {resumed_global_step:,} "
              f"(checkpoint reward: {ckpt_reward})")
        ckpt_horizon = ckpt.get("config", {}).get("ppo", {}).get("discount_horizon_s")   # absent = per-decision (before 10-01)
        if ckpt_horizon != ppo_cfg.discount_horizon_s:
            print(f"[WARNING] the checkpoint was trained with discount_horizon_s={ckpt_horizon} "
                  f"(None = per-decision gamma) but this run uses {ppo_cfg.discount_horizon_s} -- "
                  "continuing anyway, but this changes the objective mid-training.")
        if (args.unity or args.twin) and ckpt_reward is not None and ckpt_reward != reward.name:
            print(f"[WARNING] --reward-spec is '{reward.name}' but the checkpoint was trained "
                  f"with '{ckpt_reward}' -- continuing anyway, but this changes the objective "
                  "mid-training.")

    obs, infos = vec_env.reset()
    watchdog.beat()
    RUN_STATUS["phase"] = "collecting the first rollout"
    # Wall-clock split for the compute comparison (2026-10-04): env stepping, policy inference (incl. the truncation
    # bootstrap and the GAE bootstrap value), PPO update; startup = process start to the first rollout.
    timing = {"startup_s": time.time() - PROCESS_START, "env_s": 0.0, "infer_s": 0.0, "update_s": 0.0,
              "steps": 0, "updates": 0}

    buffer = RolloutBuffer(
        rollout_length=ppo_cfg.rollout_length,
        num_envs=ppo_cfg.num_envs,
        obs_shapes=obs_shapes,
        gamma=ppo_cfg.gamma,
        gae_lambda=ppo_cfg.gae_lambda,
        device=device,
        action_shape=(len(ACTION_BRANCHES),),
        gamma_per_second=ppo_cfg.gamma_per_second,
        gae_lambda_time_s=ppo_cfg.gae_lambda_time_s,
    )
    if ppo_cfg.gae_lambda_time_s is not None:
        print(f"GAE lambda: {ppo_cfg.gae_lambda} per {ppo_cfg.gae_lambda_time_s:,.0f} simulated s")
    if ppo_cfg.gamma_per_second is None:
        print(f"Discount: gamma = {ppo_cfg.gamma} per decision")
    else:
        print(f"Discount: gamma_s = {ppo_cfg.gamma_per_second:.6f} per simulated second "
              f"(horizon {ppo_cfg.discount_horizon_s:,.0f} s)")
    writer = SummaryWriter(log_dir=str(run_dir))

    # ---- Training loop ----
    # total_timesteps is always the target CUMULATIVE step count, resumed or not -- resuming at
    # step 300k with --total-timesteps 500k trains 200k more, not 500k more.
    steps_per_update = ppo_cfg.rollout_length * ppo_cfg.num_envs
    remaining_steps = max(0, ppo_cfg.total_timesteps - resumed_global_step)
    num_updates = remaining_steps // steps_per_update
    if not args.resume_from:
        num_updates = max(1, num_updates)   # unresumed runs always do at least one update
    global_step = resumed_global_step
    RUN_STATUS["step"] = global_step
    last_heartbeat = time.time()
    episodes_done = 0
    recent_episodes = deque(maxlen=20)
    start_time = time.time()
    reward_name = reward.name if reward is not None else None
    ckpt_path = run_dir / "checkpoint.pt"
    settings = run_settings(args)
    if not args.resume_from:
        # Untrained starting policy, as a reference point for evaluation. Skipped when resuming
        # -- that file already exists from the original run and still means "untrained".
        save_checkpoint(run_dir / "checkpoint_init.pt", net, optimizer, 0, ppo_cfg, reward_name, row_caps, settings)

    backend = (f"twin ({args.twin_transport}, {args.twin})" if args.twin
               else "Unity" if args.unity else "Placeholder")
    print(f"\nBackend: {backend}")
    print(f"Run directory: {run_dir}")
    if args.resume_from:
        print(f"Resuming at step {global_step:,} — {remaining_steps:,} more of "
              f"{ppo_cfg.total_timesteps:,} target timesteps")
    else:
        print(f"Training for {ppo_cfg.total_timesteps:,} timesteps")
    print(f"  {num_updates} updates × {ppo_cfg.rollout_length} steps "
          f"× {ppo_cfg.num_envs} envs")
    print(f"  Device: {device}")
    print()
    if num_updates == 0:
        print("Already at or past --total-timesteps -- nothing to do. Pass a larger "
              "--total-timesteps to train further.\n")

    # Append when resuming into the same run_dir (keeps prior episode history); write mode
    # otherwise. Header only if the file is new/empty either way.
    episode_file_path = run_dir / "episodes.csv"
    resuming_existing_log = bool(args.resume_from) and episode_file_path.exists() \
        and episode_file_path.stat().st_size > 0
    # A log resumed from before a column existed keeps its own header (new columns are dropped, not misaligned).
    fieldnames = EPISODE_CSV_FIELDS
    if resuming_existing_log:
        with open(episode_file_path, newline="") as f:
            fieldnames = next(csv.reader(f))
    episode_file = open(episode_file_path, "a" if args.resume_from else "w", newline="")
    episode_csv = csv.DictWriter(episode_file, fieldnames=fieldnames, extrasaction="ignore")
    if not resuming_existing_log:
        episode_csv.writeheader()
    # Canonical text of every config Unity applied, keyed by the config_hash column of episodes.csv (thesis 7.1).
    applied_configs_file = open(run_dir / "applied_configs.jsonl", "a" if args.resume_from else "w")

    # Shared-instance baseline: per env, the episode ordinal and the slot index within it. Envs of a group draw the
    # same instance seeds, so (ordinal, slot) names the same slot of the same instance across the group.
    groups = np.arange(ppo_cfg.num_envs) // ppo_cfg.shared_baseline_group
    episode_ordinal = np.zeros(ppo_cfg.num_envs, dtype=np.int64)
    episode_slot = np.zeros(ppo_cfg.num_envs, dtype=np.int64)
    step_keys = np.full((ppo_cfg.rollout_length, ppo_cfg.num_envs), -1, dtype=np.int64)
    step_paired = np.full((ppo_cfg.rollout_length, ppo_cfg.num_envs), np.nan, dtype=np.float32)
    ordinal_seed = {}   # (group, ordinal) -> instance seed, to check the group really shares its instances

    try:
        for update in range(1, num_updates + 1):
            update_start = time.time()

            # ---- Collect rollout ----
            net.eval()
            buffer.reset()

            for step in range(ppo_cfg.rollout_length):
                global_step += ppo_cfg.num_envs
                t_a = time.time()
                obs_t = obs_to_torch(obs, device)

                with torch.no_grad():
                    actions, log_probs, values = net.act(obs_t)

                actions_np = actions.cpu().numpy()
                log_probs_np = log_probs.cpu().numpy()
                values_np = values.cpu().numpy()
                t_b = time.time()

                next_obs, rewards, terminateds, truncateds, infos = vec_env.step(
                    actions_np
                )
                t_c = time.time()
                dones = np.logical_or(terminateds, truncateds).astype(np.float32)
                bootstrap_values = compute_truncation_bootstrap(net, truncateds, infos, device)
                timing["infer_s"] += (t_b - t_a) + (time.time() - t_c)
                timing["env_s"] += t_c - t_b
                timing["steps"] += ppo_cfg.num_envs
                dts = step_durations(infos) if ppo_cfg.gamma_per_second is not None else None

                buffer.add(obs, actions_np, log_probs_np, rewards, values_np, dones, bootstrap_values, dts)
                obs = next_obs
                if ppo_cfg.paired_advantage:
                    step_paired[step] = [np.nan if i.get("paired_advantage") is None else i["paired_advantage"]
                                         for i in infos]
                if ppo_cfg.shared_baseline_group > 1:
                    step_keys[step] = episode_ordinal * (1 << 20) + episode_slot
                    episode_slot += 1
                    for i in np.flatnonzero(dones):
                        seed = (infos[i].get("episode") or {}).get("seed")
                        known = ordinal_seed.setdefault((int(groups[i]), int(episode_ordinal[i])), seed)
                        if known != seed:
                            raise RuntimeError(f"shared baseline: env {i} played seed {seed} as episode "
                                               f"{episode_ordinal[i]} of group {groups[i]}, another member played "
                                               f"{known}; the group's instance streams have diverged")
                        episode_ordinal[i] += 1
                        episode_slot[i] = 0
                watchdog.beat()
                finished_now = log_episodes(writer, infos, global_step, recent_episodes, episode_csv,
                                            applied_configs_file)
                if finished_now:
                    # On the cluster's parallel filesystem Python buffers a whole block (MBs), so without this
                    # episodes.csv stays empty for days and its rows are lost if the job is hard-killed.
                    episode_file.flush()
                    applied_configs_file.flush()
                episodes_done += finished_now

            # Bootstrap value for GAE
            t_a = time.time()
            with torch.no_grad():
                obs_t = obs_to_torch(obs, device)
                _, _, last_values = net.act(obs_t)
                last_values = last_values.cpu().numpy()

            buffer.compute_gae(last_values)
            baseline_stats = None
            if ppo_cfg.shared_baseline_group > 1:
                baseline_stats = buffer.apply_shared_baseline(step_keys, groups, ppo_cfg.shared_baseline_mode)
                # Drop the seed checks of episodes every member has finished (keeps the dict small).
                done_upto = {g: int(episode_ordinal[groups == g].min()) for g in np.unique(groups)}
                ordinal_seed = {k: v for k, v in ordinal_seed.items() if k[1] >= done_upto[k[0]]}
            if ppo_cfg.paired_advantage:
                # The slot's paired same-future advantage replaces GAE's (a branch that could not reproduce the
                # state keeps GAE's); the critic still regresses the GAE returns.
                have = ~np.isnan(step_paired)
                baseline_stats = {"paired_share": float(have.mean()),
                                  "paired_nonzero_share": float((have & (step_paired != 0)).mean()),
                                  "adv_var_gae": float(np.var(buffer.advantages))}
                buffer.advantages = np.where(have, step_paired, buffer.advantages).astype(np.float32)
                baseline_stats["adv_var_paired"] = float(np.var(buffer.advantages))
            timing["infer_s"] += time.time() - t_a
            t_update = time.time()
            critic = net.actor_critic.critic
            # Explained variance of the rollout's value predictions (before this update): 1 = the critic predicts
            # the GAE returns, <= 0 = no better than their mean.
            ret_var = float(np.var(buffer.returns))
            explained_var = 1.0 - float(np.var(buffer.returns - buffer.values)) / ret_var if ret_var > 0 else float("nan")
            if ppo_cfg.value_norm_beta > 0:
                critic.update_stats(buffer.returns, ppo_cfg.value_norm_beta)
            v_scale = critic.value_loss_scale()

            # ---- PPO update ----
            net.train()
            total_pg_loss = 0.0
            total_v_loss = 0.0
            total_entropy = 0.0
            total_prior_kl = 0.0
            n_batches = 0

            ent_coef = entropy_coef_at(ppo_cfg, global_step)
            kl_coef = prior_kl_coef_at(ppo_cfg, global_step)
            # Critic warm-up (10-20, for warm-started actors): until --critic-warmup-steps only the value head learns;
            # the shared encoder, fusion and actor stay as loaded, so a random critic cannot pull the policy around.
            critic_warmup = global_step <= getattr(args, "critic_warmup_steps", 0)
            critic_ids = {id(prm) for prm in critic.parameters()} if critic_warmup else set()
            if critic_warmup:
                print(f"Critic warm-up: update {update} trains the value head only (step {global_step:,} <= "
                      f"{args.critic_warmup_steps:,})")
            for epoch in range(ppo_cfg.num_epochs):
                for batch in buffer.get_batches(ppo_cfg.batch_size):
                    out = net.evaluate(batch["obs"], batch["actions"], prior_logp)
                    new_log_probs, new_values, entropy = out[:3]
                    prior_kl = out[3] if prior_logp is not None else None

                    ratio = torch.exp(new_log_probs - batch["old_log_probs"])
                    surr1 = ratio * batch["advantages"]
                    surr2 = (
                        torch.clamp(
                            ratio,
                            1.0 - ppo_cfg.clip_epsilon,
                            1.0 + ppo_cfg.clip_epsilon,
                        )
                        * batch["advantages"]
                    )
                    pg_loss = -torch.min(surr1, surr2).mean()

                    # v_scale = 1 / return std**2: the MSE of normalized values (PopArt); 1 without normalization.
                    v_loss = v_scale * nn.functional.mse_loss(new_values, batch["returns"])
                    ent_loss = -entropy.mean()

                    loss = (
                        pg_loss
                        + ppo_cfg.value_coef * v_loss
                        + ent_coef * ent_loss
                    )
                    if critic_warmup:
                        loss = ppo_cfg.value_coef * v_loss      # value head only (the rest is frozen below)
                    if prior_kl is not None:
                        if kl_coef > 0:
                            loss = loss + kl_coef * prior_kl.mean()
                        total_prior_kl += prior_kl.mean().item()

                    optimizer.zero_grad()
                    loss.backward()
                    if critic_warmup:
                        for prm in net.parameters():
                            if id(prm) not in critic_ids:
                                prm.grad = None
                    nn.utils.clip_grad_norm_(
                        net.parameters(), ppo_cfg.max_grad_norm
                    )
                    optimizer.step()

                    total_pg_loss += pg_loss.item()
                    total_v_loss += v_loss.item()
                    total_entropy += -ent_loss.item()
                    n_batches += 1

            if device.startswith("cuda"):
                torch.cuda.synchronize()
            timing["update_s"] += time.time() - t_update
            timing["updates"] += 1
            writer.add_scalar("time/env_s", timing["env_s"], global_step)
            writer.add_scalar("time/infer_s", timing["infer_s"], global_step)
            writer.add_scalar("time/update_s", timing["update_s"], global_step)

            # ---- Logging ----
            elapsed = time.time() - start_time
            # global_step - resumed_global_step, not global_step: SPS is this invocation's
            # throughput, and global_step alone (absolute, including a resumed run's prior
            # steps) divided by only this invocation's elapsed time would be inflated.
            sps = (global_step - resumed_global_step) / elapsed
            update_time = time.time() - update_start

            avg_reward = buffer.rewards.mean()
            avg_return = buffer.returns.mean()

            writer.add_scalar("losses/policy", total_pg_loss / n_batches, global_step)
            writer.add_scalar("losses/value", total_v_loss / n_batches, global_step)
            writer.add_scalar("losses/entropy", total_entropy / n_batches, global_step)
            writer.add_scalar("charts/entropy_coef", ent_coef, global_step)
            if prior_logp is not None:
                writer.add_scalar("losses/prior_kl", total_prior_kl / n_batches, global_step)
                writer.add_scalar("charts/prior_kl_coef", kl_coef, global_step)
            writer.add_scalar("charts/step_reward_mean", avg_reward, global_step)
            writer.add_scalar("charts/explained_variance", explained_var, global_step)
            for key, value in (baseline_stats or {}).items():
                writer.add_scalar(f"charts/{key}", value, global_step)
            writer.add_scalar("charts/return_mean", float(critic.ret_mean), global_step)
            writer.add_scalar("charts/return_std", float(critic.ret_std), global_step)
            writer.add_scalar("charts/sps", sps, global_step)
            writer.add_scalar("charts/episodes", episodes_done, global_step)
            # Share of this rollout's decisions each head could change (Unity leaves more than action 0 enabled).
            offset = 0
            for name, size in zip(("job", "machine"), ACTION_BRANCHES):
                used = buffer.obs_buffers["action_mask"][..., offset + 1:offset + size].sum(-1) > 0
                writer.add_scalar(f"charts/{name}_head_used", float(used.mean()), global_step)
                offset += size

            if update % 5 == 0 or update == 1:
                episode_stats = ""
                if recent_episodes:
                    ep_return = np.mean([e["return"] for e in recent_episodes])
                    makespans = [e["makespan"] for e in recent_episodes if "makespan" in e]
                    episode_stats = f"Ep {episodes_done:5d} | EpRet {ep_return:+.3f} | "
                    if makespans:
                        episode_stats += f"Makespan {np.mean(makespans):6.0f} | "
                print(
                    f"Update {update:4d}/{num_updates} | "
                    f"Step {global_step:>8,} | "
                    f"SPS {sps:6.0f} | "
                    f"{episode_stats}"
                    f"R_avg {avg_reward:+.4f} | "
                    f"Ret {avg_return:+.3f} | "
                    f"PG {total_pg_loss/n_batches:.4f} | "
                    f"VL {total_v_loss/n_batches:.4f} | "
                    f"EV {explained_var:+.2f} | "
                    f"Ent {total_entropy/n_batches:.3f} | "
                    + (f"KLp {total_prior_kl/n_batches:.3f} | " if prior_logp is not None else "") +
                    f"T {update_time:.2f}s"
                )

            if args.save_every > 0 and update % args.save_every == 0:
                save_checkpoint(run_dir / f"checkpoint_step{global_step}.pt", net, optimizer,
                                global_step, ppo_cfg, reward_name, row_caps, settings)

            # ---- Progress file, heartbeat messages, watchdog ----
            watchdog.beat()
            RUN_STATUS.update(step=global_step, phase=f"training (update {update}/{num_updates})")
            eta_h = (ppo_cfg.total_timesteps - global_step) / sps / 3600 if sps > 0 else float("nan")
            flows = [e["mean_flow_time"] for e in recent_episodes
                     if isinstance(e.get("mean_flow_time"), float) and not math.isnan(e["mean_flow_time"])]
            progress = {
                "run_id": args.run_id, "label": label, "update": update, "num_updates": num_updates,
                "global_step": global_step, "total_timesteps": ppo_cfg.total_timesteps,
                "sps": round(sps, 2), "eta_hours": round(eta_h, 2), "episodes": episodes_done,
                "recent_return": round(float(np.mean([e["return"] for e in recent_episodes])), 3)
                if recent_episodes else None,
                "recent_mean_flow": round(float(np.mean(flows)), 1) if flows else None,
                "updated_at": datetime.now().isoformat(timespec="seconds"),
            }
            write_progress(run_dir, progress)
            if update == 1 or time.time() - last_heartbeat >= args.notify_every_hours * 3600:
                head = ":white_check_mark: **training started**" if update == 1 else ":hourglass: progress"
                notify(f"{head} {label}: {progress_line(progress)}")
                last_heartbeat = time.time()
    finally:
        # Save and shut Unity down even on Ctrl-C, so long runs keep their progress.
        save_checkpoint(ckpt_path, net, optimizer, global_step, ppo_cfg, reward_name, row_caps, settings)
        writer.close()
        episode_file.close()
        applied_configs_file.close()
        if (args.unity or args.twin) and hasattr(vec_env, 'close'):
            vec_env.close()

    elapsed = time.time() - start_time
    loop_s = timing["env_s"] + timing["infer_s"] + timing["update_s"]
    timing.update({
        "total_s": time.time() - PROCESS_START, "loop_s": loop_s,
        "sps_loop": timing["steps"] / loop_s if loop_s > 0 else 0.0,
        "backend": "twin" if args.twin else "unity" if args.unity else "placeholder",
        "num_envs": ppo_cfg.num_envs, "twin_workers": getattr(args, "twin_workers", 0), "device": device,
        "torch_threads": torch.get_num_threads(), "cpus": len(os.sched_getaffinity(0)),
        "gpu": torch.cuda.get_device_name(0) if device.startswith("cuda") else None,
        "rollout_length": ppo_cfg.rollout_length, "batch_size": ppo_cfg.batch_size, "num_epochs": ppo_cfg.num_epochs,
        "host": os.uname().nodename,
    })
    (run_dir / "timing.json").write_text(json.dumps(timing, indent=1))
    print(f"Timing: env {timing['env_s']:.0f}s, inference {timing['infer_s']:.0f}s, update {timing['update_s']:.0f}s, "
          f"startup {timing['startup_s']:.0f}s; {timing['sps_loop']:.1f} steps/s in the loop")
    watchdog.stop()
    RUN_STATUS["phase"] = "finished"
    notify(f":checkered_flag: **finished** {label}: step {global_step:,} of {ppo_cfg.total_timesteps:,} "
           f"in {elapsed / 3600:.1f} h. Checkpoint: {ckpt_path}")
    print(f"\nCheckpoint saved to {ckpt_path}")
    print(f"Total training time: {elapsed:.1f}s")
    print(f"Average SPS: {(global_step - resumed_global_step) / elapsed:.0f}")

    return net


if __name__ == "__main__":
    # Line-buffer stdout so progress lines still appear when output is redirected to a file.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(description="Train DRL Scheduling Agent")
    parser.add_argument("--total-timesteps", type=int, default=50_000)
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--rollout-length", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--run-id", type=str, default=datetime.now().strftime("%Y%m%d-%H%M%S"),
                        help="Output subdirectory name under --results-dir")
    parser.add_argument("--results-dir", type=str, default=str(REPO_ROOT / "results"))
    parser.add_argument("--save-every", type=int, default=0,
                        help="Also checkpoint every N updates (0 = only at the end)")
    parser.add_argument("--resume-from", type=str, default=None,
                        help="Path to a checkpoint .pt (e.g. results/<run>/checkpoint.pt) to "
                             "resume from: loads model/optimizer state and continues global_step "
                             "from where it left off, training up to --total-timesteps total "
                             "(not +total-timesteps more). RNG state isn't saved/restored, so the "
                             "resumed run's minibatch order isn't a bitwise continuation of the "
                             "original -- only the learned weights and optimizer state are.")

    # Unity-specific flags
    parser.add_argument("--unity", action="store_true",
                        help="Connect to Unity instead of using placeholder env")
    parser.add_argument("--unity-path", type=str, default=None,
                        help="Path to built Unity executable (None = Editor)")
    # No effect since 2026-10-02, when the launch-time check against BUILD_MANIFEST.json was removed
    # (see env/player_manifest.py); still accepted so older commands run.
    parser.add_argument("--allow-unverified-player", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--twin", type=str, default=None, metavar="DES_FLOOR_JSON",
                        help="Train on the event-based twin (env/des_twin) instead of Unity: the floor exported by a "
                             "player with -destrace (built after 2026-10-01) for the layout and fleet size trained "
                             "on. Needs --scenario or --scenario-generator; failures and flexibility are refused")
    parser.add_argument("--slot-seconds", type=float, default=0.0,
                        help="Slot actions: hold each chosen rule pair for this many simulated seconds (all decisions "
                             "in the slot), as the switching oracle does; 0 = choose at every decision (2026-10-05)")
    parser.add_argument("--uncertainty", type=str, default=None,
                        help="With --twin and --scenario-generator: " + UNCERTAINTY_HELP)
    parser.add_argument("--twin-workers", type=int, default=0,
                        help="With --twin: step the envs in this many worker processes (0/1 = in this process)")
    parser.add_argument("--twin-transport", type=str, default="kinematic",
                        choices=["instant", "geometric", "kinematic"],
                        help="Twin transport model: instant (DES-0), geometric (DES-1g) or kinematic (DES-1k)")
    parser.add_argument("--twin-instant-fleet", type=int, default=None,
                        help="AGVs a DES-0 observation reports, parked and idle (default: the floor's fleet)")
    parser.add_argument("--time-scale", type=float, default=100.0,
                        help="Unity simulation speed multiplier")
    parser.add_argument("--reward-spec", type=str,
                        default=str(ENV_ROOT / "config" / "rewards" / "flow_time.json"),
                        help="JSON reward spec (see env/rewards)")
    parser.add_argument("--no-graphics", action="store_true",
                        help="Run the Unity player without rendering")
    parser.add_argument("--no-decision-drain", action="store_true",
                        help="Use ML-Agents' per-FixedUpdate stepping instead of one step per decision")
    parser.add_argument("--train-seed", type=int, default=0,
                        help="Seed for per-episode instance seeds, making training instances "
                             "reproducible; -1 sends no seeds, so every episode replays the config's "
                             "own seed (Unity rebuilds the factory each episode)")
    parser.add_argument("--scenario", type=str, default=None,
                        help="Scripted scenario JSON (ScenarioLoader schema) to replay every episode "
                             "(mutually exclusive with --scenario-generator)")
    from scenarios import REGISTRY as _SCENARIO_REGISTRY
    parser.add_argument("--scenario-generator", type=str, default=None,
                        choices=sorted(_SCENARIO_REGISTRY),
                        help="Generate a fresh seeded scripted-scenario variant every episode "
                             "(see env/scenarios); needs --train-seed >= 0")
    parser.add_argument("--params", type=str, default=None, metavar="JSON",
                        help="With --scenario-generator randomized: RandomizedParams overrides (env/scenarios/"
                             "randomized.py), as in evaluate.py; e.g. '{\"failure_probability\": 0}' for --twin, "
                             "which refuses machine-failure scenarios")
    parser.add_argument("--episode-duration-seconds", type=float, default=0.0,
                        help="With --scenario-generator, cap each episode at this many sim-seconds "
                             "(steady-state mode: in-flight jobs censored, episode truncated not "
                             "terminated); 0 runs the scenario to its natural length")
    parser.add_argument("--random-warmup", action="store_true",
                        help="With --scenario-generator, run each episode's floor forward under "
                             "--warmup-dispatching-rule to a random phase-boundary offset (drawn "
                             "from the episode's own seed) before the RL agent takes over, instead "
                             "of always starting at t=0 -- gives phase-diverse exposure at cheap "
                             "episode length; combine with --episode-duration-seconds for a random "
                             "phase-aligned window instead of always phases 1-3")
    parser.add_argument("--warmup-dispatching-rule", type=str, default=None,
                        help="DispatchingRule name (e.g. SPT_SMPT) driving the --random-warmup "
                             "window; unset: compound uses the scenario's own rule (SRT_SRWT), randomized "
                             "rotates SPT_SMPT / SPT_SRWT / SRT_SRWT / SRT_SMPT by seed %% 4")
    parser.add_argument("--agv-move-speed", type=float, default=None,
                        help="With --scenario-generator, overrides AGV travel speed (units/sim-"
                             "second; prefab default 3.5). Faster AGVs shrink physical transit "
                             "time relative to job processing time without changing the scripted "
                             "arrival rate, so dispatch decisions are less often degenerate (<=1 "
                             "real candidate) purely from AGV transit spacing jobs out -- see "
                             "dispatch-degeneracy-regime-dependence")
    parser.add_argument("--agv-handshake-duration", type=float, default=None,
                        help="With --scenario-generator, overrides AGV pickup/dropoff handshake "
                             "time (sim-seconds; prefab default 1.5)")
    parser.add_argument("--machine-flexibility", type=float, default=0.0,
                        help="With --scenario-generator: probability that a machine can also run each other "
                             "operation type (0 = fully typed; see FJSSPConfig.MachineFlexibilityProbability)")
    parser.add_argument("--secondary-time-multiplier", type=float, default=1.0,
                        help="With --machine-flexibility: processing-time factor on a machine's secondary types")
    parser.add_argument("--sequential-envs", action="store_true",
                        help="Step Unity envs one after another instead of concurrently")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient")
    parser.add_argument("--discount-horizon-s", type=float, default=PPOConfig.discount_horizon_s,
                        help="Discount over simulated time: gamma_s = 1 - 1/H per second (SMDP). "
                             "0 = per-decision gamma 0.99, as in every run before 2026-10-01")
    parser.add_argument("--value-norm-beta", type=float, default=PPOConfig.value_norm_beta,
                        help="PopArt value normalization rate per rollout (0 = off: raw-scale critic, as before 2026-10-03)")
    parser.add_argument("--prior-pair", type=str, default=None, metavar="JOB-MACHINE",
                        help="Action prior (e.g. MDD-TECT): a fresh network starts at it; see --prior-kl-coef")
    parser.add_argument("--prior-prob", type=float, default=PPOConfig.prior_prob,
                        help="Probability each head of the prior puts on the pair's rule")
    parser.add_argument("--prior-kl-coef", type=float, default=0.0,
                        help="Weight of KL(pi || prior) in the loss (0 = prior only as the starting policy)")
    parser.add_argument("--prior-kl-coef-final", type=float, default=None,
                        help="If set, decay the KL-to-prior coefficient linearly to this value over --total-timesteps")
    parser.add_argument("--prior-init", choices=("offset", "scale"), default=PPOConfig.prior_init,
                        help="How a fresh network starts at the prior: offset = fixed logit offset log p0 on a default "
                             "output layer (since 2026-10-07); scale = output weights x --prior-weight-scale and bias "
                             "log p0 (the 10-06 runs, 0.01), which also scales the policy gradient into the trunk")
    parser.add_argument("--prior-weight-scale", type=float, default=PPOConfig.prior_weight_scale,
                        help="With --prior-init scale: factor on the actor's output weights")
    parser.add_argument("--gae-lambda-time-s", type=float, default=0.0,
                        help="Decay GAE lambda over simulated time: lambda ** (dt / this) per step, e.g. 900 (needs "
                             "--discount-horizon-s > 0); 0 = lambda per step (per decision, or per slot)")
    parser.add_argument("--shared-baseline-group", type=int, default=1,
                        help="Shared-instance baseline: run envs in groups of this size on the same instance seeds and "
                             "compare each slot's advantage with the group's other envs at the same slot "
                             "(--twin --slot-seconds only; --num-envs must be a multiple). 1 = off")
    parser.add_argument("--shared-baseline-mode", choices=("residual", "return"), default=PPOConfig.shared_baseline_mode,
                        help="residual: A - leave-one-out mean A of the group (next to V); return: G - leave-one-out "
                             "mean G (instead of V)")
    parser.add_argument("--critic-lookahead", action="store_true",
                        help="Twin: give the critic (never the policy) the next 30/60/120 min of known arrivals, load, "
                             "due-date slack and AGV fleet (des_twin/lookahead.py; asymmetric actor-critic)")
    parser.add_argument("--policy-lookahead", action="store_true",
                        help="Twin: give the policy (and critic) the same look-ahead features as --critic-lookahead, "
                             "appended to the fused features (rq3-lookahead, real schedule; excludes --critic-lookahead)")
    parser.add_argument("--future-table", type=int, default=0, metavar="ROWS",
                        help="Twin: give the policy (and critic) the next ROWS arriving jobs within --future-horizon-s as a "
                             "per-job table (obs future_job_table, des_twin/future_table.py), encoded by a second set "
                             "encoder before the fusion head (models/future_net.py; rq2-oracle-bc-future). 0 = off")
    parser.add_argument("--future-horizon-s", type=float, default=7200.0,
                        help="Horizon of --future-table, simulated seconds")
    parser.add_argument("--future-encoder", choices=("pool", "attn", "joint"), default="pool",
                        help="Encoder of --future-table (models/future_net.py): pool = set encoder (row MLP, mean + max); "
                             "attn = self-attention over the future rows; joint = self-attention over the live job "
                             "rows and the future rows together (rq2-oracle-bc-attn, 2026-12-10)")
    parser.add_argument("--future-attn", type=str, default=None, metavar="W,H,L,FF",
                        help="Size of an attention --future-encoder: width, heads, layers, feed-forward width "
                             "(default models.future_net.ATTN_DEFAULT = 64,4,2,128)")
    parser.add_argument("--init-from", type=str, default=None,
                        help="Start from this checkpoint's network weights (e.g. a behaviour-cloned policy, "
                             "results/rq2-oracle-bc-future/bc4k/bc_future128_s0.pt); optimizer and step start fresh. "
                             "Ignored when --resume-from is given")
    parser.add_argument("--critic-warmup-steps", type=int, default=0,
                        help="Until this many agent steps only the value head is updated (encoder, fusion and actor "
                             "frozen): for --init-from, so the fresh critic learns before it moves the policy. 0 = off")
    parser.add_argument("--paired-advantage", action="store_true",
                        help="Same-future paired advantage per slot (--twin --slot-seconds): G(chosen, then default) - "
                             "G(default) on redrawn futures replaces the GAE advantage (env_wrappers/paired_slot_env.py)")
    parser.add_argument("--paired-futures", type=int, default=PPOConfig.paired_futures,
                        help="Redrawn futures per slot for --paired-advantage (0 = the instance's own future only)")
    parser.add_argument("--paired-tail-s", type=float, default=PPOConfig.paired_tail_s,
                        help="Default-pair tail after the slot for --paired-advantage, simulated seconds")
    parser.add_argument("--paired-default", type=str, default=None, metavar="JOB-MACHINE",
                        help="Reference pair for --paired-advantage (default: --prior-pair, else MDD-TECT)")
    parser.add_argument("--ent-coef-final", type=float, default=None,
                        help="If set, decay the entropy coefficient linearly to this value over --total-timesteps")
    parser.add_argument("--torch-threads", type=int, default=0,
                        help="torch.set_num_threads (0 = torch default); keep low when sharing a node with Unity players")
    parser.add_argument("--base-worker-id", type=int, default=0,
                        help="Unity port offset (5005 + id); change to run several trainings at once")
    parser.add_argument("--stall-minutes", type=float, default=45.0,
                        help="Exit with code 3 (after a webhook alert) when no env step or update happens for this "
                             "long, startup included; 0 disables. See env/notify.py")
    parser.add_argument("--notify-every-hours", type=float, default=6.0,
                        help="Webhook progress message interval (plus one after the first update, and on finish, "
                             "stop or crash). The webhook is $NOTIFY_WEBHOOK_URL or ~/.capstone_webhook; none = off")
    parser.add_argument("--obs-max-machines", type=int, default=0,
                        help="Observation machine rows (0 = fit the largest floor in the run's scenarios)")
    parser.add_argument("--obs-max-jobs", type=int, default=0,
                        help="Observation job rows (0 = 256 per 15 machines of the largest floor)")

    args = parser.parse_args()
    if args.twin and args.unity:
        parser.error("--twin and --unity are mutually exclusive")
    if args.policy_lookahead and args.critic_lookahead:
        parser.error("--policy-lookahead already gives the critic the look-ahead features; drop --critic-lookahead")
    if args.future_table < 0 or (args.future_table and not args.twin):
        parser.error("--future-table needs --twin and a row count > 0")

    cfg = PPOConfig(
        total_timesteps=args.total_timesteps,
        num_envs=args.num_envs,
        rollout_length=args.rollout_length,
        batch_size=args.batch_size,
        lr=args.lr,
        entropy_coef=args.ent_coef,
        entropy_coef_final=args.ent_coef_final,
        discount_horizon_s=args.discount_horizon_s if args.discount_horizon_s > 0 else None,
        value_norm_beta=args.value_norm_beta,
        prior_pair=args.prior_pair,
        prior_prob=args.prior_prob,
        prior_kl_coef=args.prior_kl_coef,
        prior_kl_coef_final=args.prior_kl_coef_final,
        prior_init=args.prior_init,
        prior_weight_scale=args.prior_weight_scale,
        gae_lambda_time_s=args.gae_lambda_time_s if args.gae_lambda_time_s > 0 else None,
        shared_baseline_group=args.shared_baseline_group,
        shared_baseline_mode=args.shared_baseline_mode,
        paired_advantage=args.paired_advantage,
        paired_futures=args.paired_futures,
        paired_tail_s=args.paired_tail_s,
        paired_default=args.paired_default,
    )
    if args.torch_threads > 0:
        torch.set_num_threads(args.torch_threads)

    # Slurm ends a job with SIGTERM (at --time, or early with #SBATCH --signal). Python's default SIGTERM
    # exits without running train()'s finally block, so the final checkpoint.pt would be lost; raising
    # KeyboardInterrupt takes the same save-and-close path as Ctrl-C.
    import signal

    def _terminate(signum, _frame):
        raise KeyboardInterrupt(f"received signal {signum}")

    signal.signal(signal.SIGTERM, _terminate)
    try:
        train(cfg, args, device=args.device)
    except KeyboardInterrupt as e:
        # SIGTERM from Slurm (time limit / scancel) or Ctrl-C: train()'s finally already saved checkpoint.pt.
        notify(f":pause_button: **stopped** {RUN_STATUS['label']} ({e}) at step {RUN_STATUS['step']:,} of "
               f"{RUN_STATUS['total']:,}; checkpoint saved. Resubmit the same command to resume.")
        raise
    except BaseException:
        import traceback
        tail = "".join(traceback.format_exc().splitlines(keepends=True)[-12:])
        notify(f":x: **crashed** {RUN_STATUS['label']} during {RUN_STATUS['phase']} at step "
               f"{RUN_STATUS['step']:,}:\n```\n{tail}```")
        raise
