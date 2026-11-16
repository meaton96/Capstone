"""
@file channels.py
@brief Python-side ML-Agents side channel implementations.

Matches the C# GUIDs exactly:
  EpisodeConfigChannel:    b1e2c3d4-f5a6-7890-bcde-f01234567891
  EpisodeTelemetryChannel: c2f3d4e5-a6b7-8901-cdef-012345678902
  EpisodeSeedChannel:      d3a4b5c6-e7f8-9012-def0-123456789013

Usage in UnitySchedulingEnv:
  self.config_channel = EpisodeConfigChannel()
  self.telemetry_channel = EpisodeTelemetryChannel()
  self.env = UnityEnvironment(
      ...,
      side_channels=[self.engine_channel, self.config_channel, self.telemetry_channel]
  )

  # Before each reset, push a config dict:
  self.config_channel.send_config(my_fjssp_config_dict)
  obs = self.reset()

  # After episode ends, read telemetry:
  payload = self.telemetry_channel.pop_payload()
  ttfs = [e["ttf"] for e in payload["events"] if e["type"] == "machine_failure"]
"""

import uuid
import json
from typing import Optional
from mlagents_envs.side_channel.side_channel import SideChannel, IncomingMessage, OutgoingMessage

from channels.config_schema import validate_config, validate_scenario


class EpisodeConfigChannel(SideChannel):
    """
    Sends a full FJSSPConfig JSON blob to Unity before each episode reset.
    Unity's EpisodeConfigChannel.OnMessageReceived() deserialises it into
    a FJSSPConfig and makes it available via ConsumeConfig().

    Also carries scripted ScenarioLoader scenarios (see queue_scenarios): a queue, one item
    consumed per episode Unity starts, buffered ahead the same way EpisodeSeedChannel buffers
    seeds — Unity starts the next episode before Python sees the previous one end.

    Everything sent is validated first (config_schema) and raises ConfigValidationError instead
    of being sent: Unity rejects an invalid config by stopping the player, with no fallback to a
    default or previous config (thesis section 7.1).
    """

    CHANNEL_ID = uuid.UUID("b1e2c3d4-f5a6-7890-bcde-f01234567891")

    def __init__(self):
        super().__init__(self.CHANNEL_ID)

    def on_message_received(self, msg: IncomingMessage):
        # Config channel is send-only from Python — Unity never replies on this channel.
        pass

    def send_config(self, config: dict):
        """
        Serialise a config dict and queue it for Unity.
        Call this BEFORE env.reset() so Unity receives it in OnEpisodeBegin.

        Args:
            config: Dict matching FJSSPConfig fields. Minimal required keys:
                    jobCount, machinesPerType, machineTypes, agvCount.
                    Optional: stochastic block, procTimeParams, seed, name, etc.

        Example:
            channel.send_config({
                "name": "30j_15m_mf_low",
                "seed": 42,
                "jobCount": 30,
                "machinesPerType": 3,
                "machineTypes": ["Mill", "Lathe", "Weld", "Inspect", "Assemble"],
                "minProcTime": 15.0,
                "maxProcTime": 60.0,
                "minOpsPerJob": 4,
                "maxOpsPerJob": 6,
                "agvCount": 10,
                "stochastic": {
                    "machineFailuresEnabled": True,
                    "weibullK": 1.5,
                    "weibullLambda": 900.0,
                    "repairLogMu": 4.0,
                    "repairLogSigma": 0.5,
                }
            })
        """
        validate_config(config, name=f"config {config.get('name', '')!r}" if isinstance(config, dict) else "config")
        msg = OutgoingMessage()
        msg.write_string(json.dumps(config))
        super().queue_message_to_send(msg)

    def queue_scenarios(self, items, clear: bool = False):
        """
        Queue scripted scenarios; each episode Unity starts consumes one. Delivered with the
        next reset()/step(). When the queue runs dry, Unity keeps replaying whichever scenario
        it last consumed — so a single one-shot item behaves like the old sticky single-slot API.

        Args:
            items: list, each element either a dict (an inline scenario, ScenarioLoader JSON
                   schema) or a str (an absolute path to a scenario file).
            clear: empty Unity's queue first.
        """
        encoded = [item if isinstance(item, str) else dict(item) for item in items]
        for i, item in enumerate(encoded):
            if isinstance(item, str):
                with open(item) as f:   # Unity reads the same file; a missing one is an error there too
                    scenario = json.load(f)
                validate_scenario(scenario, name=f"scenario {i} ({item})")
            else:
                validate_scenario(item, name=f"scenario {i} ({item.get('name', 'inline')!r})")
        msg = OutgoingMessage()
        msg.write_string(json.dumps({"scenarios": encoded, "clear": bool(clear)}))
        super().queue_message_to_send(msg)

    def set_rule_override(self, rule):
        """
        Make the player step this fixed rule ("MDD_TECT") at every decision instead of the policy's (job head,
        machine head), until cleared with None (2026-10-10; Unity EpisodeConfigChannel.RuleOverrideIndex). Unity
        processes a step's side-channel data before that step's actions, so the message applies from the decision the
        accompanying step answers. A player whose RL heads are the v5 3 x 2 set knows the message (UnitySchedulingEnv
        checks the branch sizes); an unknown rule stops the player.
        """
        msg = OutgoingMessage()
        msg.write_string(json.dumps({"ruleOverride": None if rule is None else str(rule).upper().replace("-", "_")}))
        super().queue_message_to_send(msg)

    def send_pick(self, job: int, machine: int, decision: int, job_rule: str = "", machine_rule: str = ""):
        """
        Python rule mode (2026-10-11, env/rules_api; player launched with -pyrules): the job (and, at a routing decision,
        the machine) to apply to decision `decision` instead of the accompanying step's action. Unity applies it with
        FactoryOrchestrator.StepPick, which stops the player on a pick that is not a legal choice of that decision; the
        rule names go to decision_log.csv as "py:<name>". Per decision, not sticky.
        """
        msg = OutgoingMessage()
        msg.write_string(json.dumps({"pick": {"job": int(job), "machine": int(machine), "decision": int(decision),
                                              "jobRule": str(job_rule), "machineRule": str(machine_rule)}}))
        super().queue_message_to_send(msg)


class DecisionViewChannel(SideChannel):
    """
    Unity -> Python: the raw candidate view of each agent decision (JSON; Python rule mode, players launched with
    -pyrules; C# Channels.DecisionViewChannel). Unity queues one message per decision while collecting its observation,
    so after reset()/step() returns a decision the latest message is that decision's view
    (rules_api.unity_adapter.parse_view). take() returns it once.
    """

    CHANNEL_ID = uuid.UUID("d4a5b6c7-e8f9-4a0b-9c1d-2e3f4a5b6c7d")

    def __init__(self):
        super().__init__(self.CHANNEL_ID)
        self._latest = None
        self.received = 0

    def on_message_received(self, msg: IncomingMessage):
        self._latest = msg.read_string()
        self.received += 1

    def take(self) -> Optional[str]:
        """The latest view's JSON text, or None if none arrived since the last take()."""
        raw, self._latest = self._latest, None
        return raw


class TwinSyncChannel(SideChannel):
    """
    Unity -> Python: twin state snapshots (des_state/1 JSON) at the re-plan boundaries (2026-11-16, twin-sync-poc;
    players launched with -twinsync <seconds>; C# Channels.TwinSyncChannel, Logging.TwinStateExport). Unity queues one
    message per boundary tick; ML-Agents delivers queued messages with the next step, so after reset()/step() returns a
    decision, take_all() holds every snapshot taken since the previous one (several when boundaries passed without a
    decision), in order. Snapshots are kept as JSON text and parsed by the caller.
    """

    CHANNEL_ID = uuid.UUID("7b3e9f21-5c4d-4e8a-b1f6-2d9c0a7e4b53")

    def __init__(self):
        super().__init__(self.CHANNEL_ID)
        self._pending = []
        self.received = 0

    def on_message_received(self, msg: IncomingMessage):
        self._pending.append(msg.read_string())
        self.received += 1

    def take_all(self) -> list:
        """Every snapshot's JSON text received since the last call, oldest first."""
        out, self._pending = self._pending, []
        return out


class EpisodeTelemetryChannel(SideChannel):
    """
    Receives per-episode telemetry JSON from Unity at episode end.
    Unity's EpisodeTelemetryChannel.Flush() sends a payload containing:
      - events: list of failure/repair/arrival events with timing data
      - result: final episode metrics (makespan, reward, rule, stochastic tag)

    Access via pop_payload() after each episode terminates.
    """

    CHANNEL_ID = uuid.UUID("c2f3d4e5-a6b7-8901-cdef-012345678902")

    def __init__(self):
        super().__init__(self.CHANNEL_ID)
        self._payloads = []  # one entry per episode

    def on_message_received(self, msg: IncomingMessage):
        raw = msg.read_string()
        try:
            payload = json.loads(raw)
            self._payloads.append(payload)
        except json.JSONDecodeError as e:
            print(f"[TelemetryChannel] JSON decode error: {e}")

    def pop_payload(self) -> Optional[dict]:
        """
        Returns and removes the oldest queued episode payload (FIFO), or None if empty.
        Call after done=True is returned by env.step().

        Returns dict with structure:
        {
            "events": [
                {"type": "machine_failure", "machineId": 2, "ttf": 847.3,
                 "repairDuration": 58.2, "simTime": 847.3},
                {"type": "machine_repair_complete", "machineId": 2,
                 "repairDuration": 58.2, "simTime": 905.5},
                ...
            ],
            "result": {
                "makespan": 1923.4, "jobCount": 30, "machineCount": 15,
                "totalOps": 142, "decisions": 89, "totalReward": -0.342,
                "ruleName": "SPT_SMPT", "stochasticTag": "mf"
            }
        }
        """
        if not self._payloads:
            return None
        return self._payloads.pop(0)

    def pop_all_payloads(self) -> list:
        """Returns and clears all buffered payloads."""
        payloads = list(self._payloads)
        self._payloads.clear()
        return payloads

    def extract_machine_ttfs(self, payload: dict) -> list:
        """Convenience: extract all observed machine TTF values from a payload."""
        if payload is None:
            return []
        return [e["ttf"] for e in payload.get("events", [])
                if e["type"] == "machine_failure"]

    def extract_repair_durations(self, payload: dict) -> list:
        """Convenience: extract all machine repair durations from a payload."""
        if payload is None:
            return []
        return [e["repairDuration"] for e in payload.get("events", [])
                if e["type"] == "machine_failure"]

    def extract_inter_arrivals(self, payload: dict) -> list:
        """Convenience: extract Poisson inter-arrival times from a payload."""
        if payload is None:
            return []
        return [e["interArrivalTime"] for e in payload.get("events", [])
                if e["type"] == "job_arrival"]


class EpisodeSeedChannel(SideChannel):
    """
    Queues per-episode instance seeds in Unity. Each episode Unity starts consumes one
    seed; Unity reports the seed and its queue index back in the reward metrics
    (episode_seed / episode_seed_index), both -1 when the queue was empty.

    Message JSON: {"seeds": [int, ...], "clear": bool}. "clear" empties Unity's queue and
    restarts the index at 0 before appending.
    """

    CHANNEL_ID = uuid.UUID("d3a4b5c6-e7f8-9012-def0-123456789013")

    ## Seeds travel back as float32 metrics, exact only for integers below 2^24.
    MAX_SEED = 1 << 24

    def __init__(self):
        super().__init__(self.CHANNEL_ID)

    def on_message_received(self, msg: IncomingMessage):
        # Seed channel is send-only from Python.
        pass

    def queue_seeds(self, seeds, clear: bool = False):
        """Queue seeds for upcoming episodes; delivered with the next reset/step."""
        seeds = [int(s) for s in seeds]
        bad = [s for s in seeds if not 0 <= s < self.MAX_SEED]
        if bad:
            raise ValueError(f"Seeds must be in [0, {self.MAX_SEED}): {bad[:5]}")
        msg = OutgoingMessage()
        msg.write_string(json.dumps({"seeds": seeds, "clear": bool(clear)}))
        super().queue_message_to_send(msg)