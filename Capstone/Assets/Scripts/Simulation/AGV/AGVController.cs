using UnityEngine;
using Assets.Scripts.Simulation.Types;
using UnityEngine.AI;
using System.Collections.Generic;
using Assets.Scripts.Simulation.Machines;
using Assets.Scripts.Simulation.FactoryLayout;
using Assets.Scripts.Simulation.Logging;
using Assets.Scripts.Simulation.Jobs;
using Assets.Scripts.Simulation.Stochastic;
using Assets.Scripts.Simulation.Channels;
using TMPro;

namespace Assets.Scripts.Simulation.AGV
{
    /// @brief Defines the operational states of an AGV during its lifecycle.
    public enum AGVState
    {
        Idle,
        MovingToPickup,
        MovingToDropoff,
        ReturningToParking,
        MovingToPrePickup,
    }

    /// @brief Controls navigation and physical movement of a single Automated Guided Vehicle (AGV).
    ///
    /// @details Acts as a state-driven controller that interfaces with the @c NavMeshAgent 
    /// and @c TrafficZoneManager. This class follows an "orchestrator-flag" pattern: it 
    /// manages physical movement and sets status flags (@c PickedUpFlag, @c DeliveredFlag) 
    /// for a central supervisor to process, rather than triggering job state transitions directly.
    [RequireComponent(typeof(NavMeshAgent))]
    [DefaultExecutionOrder(FactoryOrchestrator.ExecutionOrderAGVs)]   // after the orchestrator and machines (H2)
    public class AGVController : MonoBehaviour
    {
        [Header("Settings")]
        [SerializeField] private Transform carryPos;
        [SerializeField] private float handshakeDuration = 1.5f;
        [SerializeField] private float moveSpeed = 3.5f;
        /// <summary>Travel speed in world units per sim-second (after any config override).</summary>
        public float MoveSpeed => moveSpeed;
        [SerializeField] private float turnSpeed = 180f;
        [SerializeField] private float pathTurnThreshold = 10f;
        [SerializeField] private float waypointArrivalDist = 0.4f;
        [SerializeField] private float dockArrivalDist = 0.3f;
        /// @brief ReleasePrevious: centre distance from a just-left zone before it is freed. Body diagonal (1.41)
        ///        plus the 0.4 a follower enters short of its centre.
        [SerializeField] private float releaseClearance = 1.8f;
        [SerializeField] private float alignmentThreshold = 3f;
        [SerializeField] private float reservationRetryInterval = 0.05f;
        [SerializeField] private float groundOffset = 0.5f;

        /// <summary>
        /// If a single zone reservation attempt keeps failing for longer than this (sim-seconds,
        /// same clock as SimTime — see Time.fixedTime), it's treated as a circular-wait deadlock
        /// (TrafficZoneManager.TryReserve has no backoff/priority/timeout of its own, so a true
        /// cycle never self-resolves) rather than ordinary congestion. Set well below
        /// FactoryOrchestrator.DEADLOCK_STALL_SECONDS (3000s) so per-AGV self-recovery gets many
        /// chances to break a cycle before the system-wide watchdog would otherwise kill the
        /// episode outright. See HandleZoneStall.
        /// </summary>
        [SerializeField] private float zoneStallTimeoutSeconds = 180f;

        [Header("Debug Label")]
        [SerializeField] private TextMeshProUGUI statusLabel;

        public int AgvId { get; private set; }
        /// <summary>Home tile on a tiled floor: the only tile it serves (phase 1), and where it parks; 0 untiled.</summary>
        public int TileId { get; set; }
        /// <summary>Tile whose input / output belt the current transport uses. The home tile unless the fleet is
        ///          pooled (linked tiles), where the dispatcher sets it per transport from the job.</summary>
        public int BeltTile { get; set; }
        public AGVState State { get; private set; } = AGVState.Idle;
        public int CurrentJobId { get; private set; } = -1;
        public int CurrentZoneId => currentZoneId;
        public bool IsIdle => State == AGVState.Idle;
        public int PreDispatchedJobId { get; private set; } = -1;
        public bool IsPreDispatched => State == AGVState.MovingToPrePickup;

        public bool PickedUpFlag { get; private set; }
        public bool DeliveredFlag { get; private set; }
        public int DeliveredJobId { get; private set; } = -1;
        public int DeliveredMachineId { get; private set; } = -1;

        /// <summary>
        /// Set when this AGV self-recovers from a suspected traffic-zone deadlock (see
        /// HandleZoneStall). Read by FlagHarvester.HarvestStalledAGVs, which owns returning
        /// StalledJobId's JobData to a re-dispatchable state — mirrors the PickedUpFlag/
        /// DeliveredFlag pattern so AGVController never touches JobData directly.
        /// </summary>
        public bool StalledFlag { get; private set; }
        public int StalledJobId { get; private set; } = -1;
        /// <summary>Why StalledJobId was handed back: "zone stall" (HandleZoneStall) or "breakdown"
        ///          (BreakDown). For FlagHarvester's log only; the job-side handling is the same.</summary>
        public string JobReleaseReason { get; private set; } = "";

        // ── Breakdowns (StochasticConfig.AGVFailuresEnabled) ─────────────────────
        // A failed AGV freezes where it is: it keeps its state, its zone reservations and any job
        // it carries, and does nothing until the repair is done. A job it was only on its way to
        // collect (MovingToPickup / MovingToPrePickup) is handed back through StalledFlag so another
        // AGV can take it, and the AGV heads to parking after the repair. Time to failure counts
        // operating time only (the same ticks as TimeTraveling + TimeLoading + TimeUnloading).

        /// <summary>True while this AGV is broken down and waiting out its repair.</summary>
        public bool IsBroken => _broken;
        /// <summary>True when the dispatcher may give this AGV a new transport: Idle, or
        ///          ReturningToParking (redirectable), and not broken.</summary>
        public bool IsAvailableForDispatch =>
            !IsOutOfService && (State == AGVState.Idle || State == AGVState.ReturningToParking);
        /// <summary>True while broken down, serving a stall-snap travel penalty, or off duty under the fleet schedule
        ///          (AGVPool.IsOffDuty, 2026-10-04): not dispatchable.</summary>
        public bool IsOutOfService => _broken || _snapPenaltyRemaining > 0.0
                                      || (AGVPool.Instance != null && AGVPool.Instance.IsOffDuty(this));
        /// <summary>True while blocked on a zone whose chain of holders ends at a broken AGV.</summary>
        public bool IsBlockedByFailure => waitingForZone && _blockedByFailure;
        /// <summary>One row per breakdown this episode (agv_failures.csv).</summary>
        public IReadOnlyList<AGVFailureRecord> FailureRecords => _failureRecords;

        // ── DES twin trace (DesTwinExport.Enabled, "-destrace") ─────────────────────
        // One row per transport milestone (agv_events.csv). Python's event-based twin (env/des_twin)
        // uses these to time each leg against its own free-flow estimate, so the delay the zone
        // reservations add (cum_wait) can be separated from the time the motion itself takes.

        /// <summary>Transport milestones this episode (agv_events.csv); empty unless DesTwinExport.Enabled.</summary>
        public IReadOnlyList<AGVEventRecord> EventRecords => _eventRecords;
        private readonly List<AGVEventRecord> _eventRecords = new List<AGVEventRecord>();

        /// <summary>Motion parameters the DES twin needs to reproduce free-flow travel (des_floor.json).</summary>
        public AGVKinematics Kinematics => new AGVKinematics
        {
            MoveSpeed = moveSpeed,
            TurnSpeed = turnSpeed,
            PathTurnThreshold = pathTurnThreshold,
            AlignmentThreshold = alignmentThreshold,
            WaypointArrivalDist = waypointArrivalDist,
            DockArrivalDist = dockArrivalDist,
            HandshakeDuration = handshakeDuration,
        };

        /// <summary>Records one milestone. job is the job concerned (-1 for none); source is the machine it is
        ///          collected from (-1 for the incoming belt or none); target is the machine it is bound for (-1
        ///          for the outgoing belt or none, -2 while a pre-dispatch does not know it yet).</summary>
        private void TraceEvent(string ev, int job, int source = -1, int target = -1)
        {
            if (!DesTwinExport.Enabled) return;
            Vector3 p = transform.position;
            _eventRecords.Add(new AGVEventRecord
            {
                SimTime = SimNow,
                AgvId = AgvId,
                Event = ev,
                JobId = job,
                SourceMachineId = source,
                TargetMachineId = target,
                ZoneId = currentZoneId,
                X = p.x,
                Z = p.z,
                Yaw = transform.eulerAngles.y,
                CumPathLength = _statTotalPathLength,
                CumWaitRoute = _statTimeWaitingRoute,
            });
        }

        /// <summary>
        /// Transit duration (sim-seconds) of the most recently completed pickup→dropoff trip.
        /// Read by FlagHarvester when processing DeliveredFlag to stamp JobData.OperationTravelTimes.
        /// </summary>
        public float LastTripDuration { get; private set; }

        /// @brief What a twin state snapshot needs beyond the public state (Logging.TwinStateExport, "-twinsync";
        /// 2026-11-16). Read-only copy of private fields.
        public sealed class SyncState
        {
            public int SourceMachineId, TargetMachineId;
            public Vector3 DropoffPos;
            public List<int> RemainingRoute;
            public bool WaitingForZone, AtPickupDock, AtDropoffDock, Broken;
            public float PickupTimer, DropoffTimer;
            public double SnapPenaltyRemaining;
        }

        public SyncState GetSyncState()
        {
            var route = new List<int>();
            for (int i = routeIndex; i < currentRoute.Count; i++) route.Add(currentRoute[i]);
            return new SyncState
            {
                SourceMachineId = sourceMachine != null ? sourceMachine.MachineId : -1,
                TargetMachineId = targetMachine != null ? targetMachine.MachineId : -1,
                DropoffPos = targetDropoffPos,
                RemainingRoute = route,
                WaitingForZone = waitingForZone,
                AtPickupDock = atPickupDock,
                AtDropoffDock = atDropoffDock,
                Broken = _broken,
                PickupTimer = pickupTimer,
                DropoffTimer = dropoffTimer,
                SnapPenaltyRemaining = _snapPenaltyRemaining,
            };
        }

        /// @brief Resets all completion flags and delivery metadata.
        public void ClearFlags()
        {
            PickedUpFlag = false;
            DeliveredFlag = false;
            DeliveredJobId = -1;
            DeliveredMachineId = -1;
            StalledFlag = false;
            StalledJobId = -1;
            JobReleaseReason = "";
        }
        /// <summary>
        /// Zeros all per-episode statistics. Called from Initialize() and from
        /// FactoryOrchestrator.StartEpisode() when the factory is reused.
        /// </summary>
        public void ResetEpisodeStats()
        {
            _statTimeIdle = 0.0;
            _statTimeWaitingRoute = 0.0;
            _statTimeTraveling = 0.0;
            _statTimeLoading = 0.0;
            _statTimeUnloading = 0.0;
            _statTotalPathLength = 0.0;
            _retreatReleaseZoneId = _retreatTargetZoneId = -1;
            _deferredReleaseZoneId = -1;
            _statPathReturning = 0.0;
            _statPathDeparture = 0.0;
            _dispatchedFromIdle = false;
            _statRerouteCount = 0;
            _statStallRecoveryCount = 0;
            _statStallSnapCount = 0;
            _statStallSnapPenaltySeconds = 0.0;
            _snapPenaltyRemaining = 0.0;
            _statTotalTrips = 0;
            _statTripAccumulator = 0.0;
            _statCurrentTripStart = 0.0;
            nextRetryTime = 0.0;
            _blockStartTime = -1.0;

            _broken = false;
            _repairRemaining = 0f;
            _ttfRemaining = double.PositiveInfinity;   // armed by InitializeStochastic when AGV failures are on
            _opAge = 0.0;
            _firstLifeIsResidual = false;
            _replanOnRepair = false;
            _beginWaypointOnRepair = false;
            _failRng = null;
            _lastOperatingTotal = 0.0;
            _blockedByFailure = false;
            _stallExemptTime = 0.0;
            _statFailureCount = 0;
            _statTimeBroken = 0.0;
            _statTimeBlockedByFailure = 0.0;
            _failureRecords.Clear();
            _eventRecords.Clear();
        }

        /// <summary>
        /// Arms this AGV's breakdown clock for the episode. Called by FactoryOrchestrator after
        /// StochasticEventManager.Initialize (so the per-AGV stream derives from this episode's seed)
        /// and after ResetEpisodeStats. The first time to failure is a residual life drawn from the
        /// equilibrium distribution (StochasticEventManager.SampleAGVResidualTTF), so the fleet starts
        /// mid-life rather than brand new; every later one is a full life after a repair.
        /// </summary>
        public void InitializeStochastic()
        {
            StochasticEventManager sem = StochasticEventManager.Instance;
            if (sem == null || !sem.AGVFailuresEnabled)
            {
                _failRng = null;
                _ttfRemaining = double.PositiveInfinity;
                return;
            }
            _failRng = sem.CreateAGVStream(AgvId);
            _ttfRemaining = sem.SampleAGVResidualTTF(_failRng);
            _opAge = 0.0;
            _firstLifeIsResidual = true;
        }

        /// <summary>
        /// Builds an AGVRecord snapshot from accumulated stats at episode end.
        /// Pass the episode makespan so derived fractions are well-defined.
        /// </summary>
        public Assets.Scripts.Simulation.Types.AGVRecord GetRecord(double makespan)
        {
            double meanTrip = _statTotalTrips > 0
                ? _statTripAccumulator / _statTotalTrips
                : 0.0;

            return new Assets.Scripts.Simulation.Types.AGVRecord
            {
                AgvId = AgvId,
                TotalTrips = _statTotalTrips,
                MeanTripDuration = meanTrip,
                TimeIdle = _statTimeIdle,
                TimeWaitingRoute = _statTimeWaitingRoute,
                TimeTraveling = _statTimeTraveling,
                TimeLoading = _statTimeLoading,
                TimeUnloading = _statTimeUnloading,
                TotalPathLength = _statTotalPathLength,
                PathReturningToParking = _statPathReturning,
                PathDepartureFromParking = _statPathDeparture,
                RerouteCount = _statRerouteCount,
                StallRecoveryCount = _statStallRecoveryCount,
                StallSnapCount = _statStallSnapCount,
                StallSnapPenaltySeconds = _statStallSnapPenaltySeconds,
                FailureCount = _statFailureCount,
                TimeBroken = _statTimeBroken,
                TimeBlockedByFailure = _statTimeBlockedByFailure,
                // The life still running at episode end, censored there. A broken AGV's next life has not
                // started (its failed life is already in FailureRecords), so it contributes age 0.
                CensoredOperatingAge = _broken ? 0.0 : _opAge,   // _opAge stays 0 when AGV failures are off
                CensoredLifeIsResidual = !_broken && _firstLifeIsResidual,
            };
        }


        private NavMeshAgent navAgent;
        private TrafficZoneManager trafficMgr;
        private System.Action onBecameIdle;

        private PhysicalMachine sourceMachine;
        private PhysicalMachine targetMachine;
        private Vector3 targetPickupPos;
        private Vector3 targetDropoffPos;
        private JobVisual loadedJobVisual;

        private int pickupZoneId = -1;
        private int dropoffZoneId = -1;
        private DockPoint pickupDock;
        private DockPoint dropoffDock;
        private DockPoint parkingDock;
        private int parkingZoneId = -1;

        private readonly List<int> currentRoute = new List<int>();
        private int routeIndex;
        private Vector3 currentWaypoint;

        private int currentZoneId = -1;
        private int previousZoneId = -1;

        private bool waitingForZone;
        private int pendingZoneId = -1;
        private double nextRetryTime;

        /// Episode clock for every AGV timer. Time.fixedTime is float32 and never reset, so after
        /// 2^17 s of player life a 0.25 s retry interval rounds to a different tick (audit K1).
        private static double SimNow =>
            FactoryOrchestrator.Instance != null ? FactoryOrchestrator.Instance.SimTime : Time.fixedTimeAsDouble;

        private float pickupTimer;
        private float dropoffTimer;
        private bool atPickupDock;
        private bool atDropoffDock;

        public void SetIdleCallback(System.Action callback) => onBecameIdle = callback;

        // ── Per-episode statistics ────────────────────────────────────────────────
        // Accumulated in FixedUpdate; reset by ResetEpisodeStats() each episode.
        // Collected by FactoryOrchestrator.FinaliseEpisode() via GetRecord().

        private double _statTimeIdle;
        private double _statTimeWaitingRoute;  // blocked waiting for zone clearance
        private double _statTimeTraveling;
        private double _statTimeLoading;       // handshake timer at pickup dock
        private double _statTimeUnloading;     // handshake timer at dropoff dock
        // Parking-cost split of the path length (thesis: what does centralised parking cost in distance?).
        //   returning  = distance driven in the ReturningToParking state (loop back to the bays)
        //   departure  = empty distance driven to the first pickup of a job the AGV was dispatched to
        //                FROM parking (dispatched while Idle); a dispatch that redirects a returning
        //                AGV is not counted, since that AGV was already away from parking.
        private double _statPathReturning;
        private double _statPathDeparture;
        private bool _dispatchedFromIdle;
        private double _statTotalPathLength;   // cumulative NavMesh distance
        private int _statRerouteCount;      // RedirectDropoff calls
        private int _statStallRecoveryCount; // HandleZoneStall calls (suspected deadlock self-recoveries)
        private int _statStallSnapCount;     // of those, recoveries that teleported to parking (no retreat possible; C2)
        private double _statStallSnapPenaltySeconds;   // out-of-service time served for those snaps
        private double _snapPenaltyRemaining;          // > 0 while serving a snap's travel penalty
        private int _statTotalTrips;        // complete pickup→dropoff cycles, counted at dropoff (G13)
        private double _statTripAccumulator;   // sum of completed trip durations
        private double _statCurrentTripStart;  // SimNow when current trip began (set in DoPickup)
        private double _blockStartTime = -1.0;  // SimNow when zone blocking began

        // Breakdown state (see "Breakdowns" above).
        private bool _broken;
        private float _repairRemaining;            // sim-seconds of repair left while broken
        private double _brokenSince;               // SimNow the current breakdown began
        private double _ttfRemaining = double.PositiveInfinity;  // operating seconds to the next failure
        private double _opAge;                     // operating seconds since the last repair (or episode start)
        private bool _firstLifeIsResidual;         // the current life was the equilibrium residual draw
        private bool _replanOnRepair;              // a job was handed back: head to parking once repaired
        private bool _beginWaypointOnRepair;       // a route was (re)planned while broken: start it once repaired
        private System.Random _failRng;            // this AGV's own breakdown stream
        private double _lastOperatingTotal;        // TimeTraveling + TimeLoading + TimeUnloading at the last tick
        private bool _blockedByFailure;            // last retry found a broken AGV at the end of the wait chain
        private double _stallExemptTime;           // part of the current block spent waiting on a broken AGV
        private int _statFailureCount;
        private double _statTimeBroken;
        private double _statTimeBlockedByFailure;  // waiting for a zone because of a broken AGV (part of TimeWaitingRoute)
        private readonly List<AGVFailureRecord> _failureRecords = new List<AGVFailureRecord>();


        /// @brief Sets up the AGV identity and initializes navigation components.
        /// @param moveSpeed  Overrides the prefab's serialized moveSpeed when set (see
        ///                   FJSSPConfig.AGVMoveSpeed). Null keeps the prefab's own value.
        /// @param handshakeDuration  Overrides the prefab's serialized handshakeDuration when
        ///                   set (see FJSSPConfig.AGVHandshakeDuration). Null keeps the
        ///                   prefab's own value.
        public void Initialize(int id, float? moveSpeed = null, float? handshakeDuration = null,
                               ReservationProtocol protocol = ReservationProtocol.HoldPrevious)
        {
            if (moveSpeed.HasValue) this.moveSpeed = moveSpeed.Value;
            if (handshakeDuration.HasValue) this.handshakeDuration = handshakeDuration.Value;

            _protocol = protocol;
            AgvId = id;
            navAgent = GetComponent<NavMeshAgent>();
            navAgent.updatePosition = false;
            navAgent.updateRotation = false;
            navAgent.isStopped = true;

            trafficMgr = FactoryLayoutManager.Instance.GetComponent<TrafficZoneManager>();

            Vector3 pos = transform.position;
            pos.y = groundOffset;
            transform.position = pos;

            currentZoneId = FindZoneAtSelf();
            if (currentZoneId >= 0)
                trafficMgr.TryReserve(currentZoneId, AgvId);

            State = AGVState.Idle;
            ClearFlags();
            ResetEpisodeStats();
        }
        /// @brief Aborts an in-progress dropoff when no redirect target is available.
        /// Detaches the job visual at the AGV's current position and returns to Idle
        /// so the job can be re-dispatched by the scheduler.
        public void AbortTransit()
        {
            TraceEvent("abort", CurrentJobId);
            if (State != AGVState.MovingToDropoff) return;

            if (loadedJobVisual != null)
                loadedJobVisual.DetachFromCarrier(transform.position);

            SimLogger.Low($"[AGV {AgvId}] AbortTransit — job {CurrentJobId} released at {transform.position}.");

            CurrentJobId = -1;
            _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
            loadedJobVisual = null;
            sourceMachine = null;
            targetMachine = null;

            CancelCurrentRoute();
            State = AGVState.ReturningToParking;
            BeginParkingRoute();
        }
        /// @brief Cancels an in-progress pickup route when the destination machine fails
        /// before the job has been loaded. AGV releases its zone reservations and
        /// returns to parking. The job will be re-dispatched by the scheduler.
        public void CancelPickup()
        {
            TraceEvent("cancel", CurrentJobId);
            if (State != AGVState.MovingToPickup)
            {
                SimLogger.Error($"[AGV {AgvId}] CancelPickup called in wrong state ({State}).");
                return;
            }

            SimLogger.Low($"[AGV {AgvId}] CancelPickup — abandoning pickup for job {CurrentJobId}.");

            CurrentJobId = -1;
            _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
            loadedJobVisual = null;
            sourceMachine = null;
            targetMachine = null;

            CancelCurrentRoute();
            State = AGVState.ReturningToParking;
            BeginParkingRoute();
        }

        /// @brief Abandons a pre-dispatch whose job no longer claims this AGV.
        /// @details A pre-dispatched AGV parks at its source machine's pickup dock holding that
        /// dock zone (plus the zone behind it) until FinalizePreDispatch. If the job's claim is
        /// cleared without telling the AGV (FailureCoordinator step 5 on a source-machine
        /// failure), nothing ever finalizes it, and because it is not waiting for a zone it never
        /// reaches HandleZoneStall either: it sits in the one-way lane forever and every AGV
        /// queued behind it gridlocks. See FlagHarvester.ReleaseOrphanedPreDispatches.
        /// @returns True if the AGV was released and is now heading to parking.
        public bool ReleaseOrphanedPrePickup()
        {
            TraceEvent("orphan", PreDispatchedJobId);
            if (State != AGVState.MovingToPrePickup) return false;

            SimLogger.Medium($"[AGV {AgvId}] Pre-dispatch for job {PreDispatchedJobId} orphaned — " +
                             $"releasing dock and returning to parking.");

            PreDispatchedJobId = -1;
            sourceMachine = null;
            targetMachine = null;
            atPickupDock = false;
            pickupZoneId = -1;
            CloseBlockWait();

            CancelCurrentRoute();
            State = AGVState.ReturningToParking;
            BeginParkingRoute();
            return true;
        }

        /// @brief True while this AGV is parked or moving through the parking alcove (Idle, or its
        ///        current/previous zone is a parking zone). Parking is an abstraction with no queueing
        ///        model, so AGVCollisionMonitor reports overlaps involving such an AGV separately and
        ///        keeps them out of the headline floor-collision counts.
        public bool IsParkingRelated
        {
            get
            {
                // Lane parking is fully reserved and physical, so it is counted like any other floor.
                if (trafficMgr != null && trafficMgr.ParkingIsBayed) return false;
                if (State == AGVState.Idle) return true;
                var ids = trafficMgr != null ? trafficMgr.ParkingZoneIds : null;
                if (ids == null) return false;
                for (int i = 0; i < ids.Count; i++)
                    if (ids[i] == currentZoneId || ids[i] == previousZoneId) return true;
                return false;
            }
        }

        /// @brief Navigation clearance radius (NavMeshAgent.radius, 1.18 on the prefab). Zone sizes
        ///        were designed around 2x this figure; it is NOT the physical body (see GetFootprint).
        public float ClearanceRadius => navAgent != null ? navAgent.radius : 1.18f;

        /// @brief Top-down oriented footprint of the AGV body for AGVCollisionMonitor: centre, unit
        ///        right/forward axes projected onto the floor plane, and half extents taken from the
        ///        root BoxCollider (size x lossyScale). The prefab body is ~1 x 1 units.
        public void GetFootprint(out Vector2 centre, out Vector2 axisRight, out Vector2 axisForward, out Vector2 half)
        {
            Vector3 p = transform.position;
            centre = new Vector2(p.x, p.z);
            Vector3 r = transform.right; Vector3 f = transform.forward;
            axisRight = new Vector2(r.x, r.z).normalized;
            axisForward = new Vector2(f.x, f.z).normalized;
            if (_bodyHalf.x <= 0f)
            {
                var box = GetComponent<BoxCollider>();
                Vector3 s = transform.lossyScale;
                _bodyHalf = box != null
                    ? new Vector2(box.size.x * s.x * 0.5f, box.size.z * s.z * 0.5f)
                    : new Vector2(0.5f, 0.5f);
            }
            half = _bodyHalf;
        }
        private Vector2 _bodyHalf;

        /// @brief Number of HandleZoneStall self-recoveries so far this episode.
        public int StallRecoveryCount => _statStallRecoveryCount;

        /// @brief One-line state dump for FactoryOrchestrator's gridlock snapshot.
        public string DebugSummary()
        {
            string Z(int id) => id < 0 ? "-" : (trafficMgr?.GetZone(id)?.Name ?? id.ToString());
            double blockedFor = _blockStartTime >= 0f ? SimNow - _blockStartTime : 0f;
            return $"AGV{AgvId} state={State} job={CurrentJobId} preJob={PreDispatchedJobId} " +
                   $"cur={Z(currentZoneId)} prev={Z(previousZoneId)} " +
                   $"wantsZone={(waitingForZone ? Z(pendingZoneId) : "-")} blockedFor={blockedFor:F0}s " +
                   $"atPickupDock={atPickupDock} atDropoffDock={atDropoffDock} " +
                   $"stalls={_statStallRecoveryCount} broken={_broken} failures={_statFailureCount}";
        }

        /// @brief Route-level detail for overlap diagnostics: the zone ahead, the waypoint being driven to, and
        ///        the zones still on the route.
        public string DebugRoute()
        {
            string Z(int id) => id < 0 ? "-" : (trafficMgr?.GetZone(id)?.Name ?? id.ToString());
            var rest = new System.Text.StringBuilder();
            for (int i = routeIndex; i < currentRoute.Count && i < routeIndex + 4; i++)
                rest.Append(i == routeIndex ? "" : ">").Append(Z(currentRoute[i]));
            return $"ahead={(routeIndex < currentRoute.Count ? Z(currentRoute[routeIndex]) : "-")} waiting={waitingForZone} " +
                   $"wp=({currentWaypoint.x:F1},{currentWaypoint.z:F1}) route=[{rest}] " +
                   $"pos=({transform.position.x:F2},{transform.position.z:F2})";
        }

        /// @brief Terminates the active route and releases future traffic zone reservations.
        private void CancelCurrentRoute()
        {
            if (!waitingForZone && routeIndex < currentRoute.Count)
            {
                int aheadZoneId = currentRoute[routeIndex];
                if (aheadZoneId != currentZoneId)
                {
                    TrafficZone ahead = trafficMgr.GetZone(aheadZoneId);
                    if (ahead != null && ahead.Contains(transform.position))
                    {
                        // Already inside the zone reserved ahead (it only counts as entered at its centre).
                        // Releasing it here freed a zone the AGV was physically in: a follower reserved and
                        // entered it, and the redirected AGV then reversed against the one-way flow through it
                        // (AGVCollisionMonitor: the RightVert_Row1 overlaps with no stall involved). Commit the
                        // entry instead, so the AGV keeps the zone and is re-planned from where it really is.
                        OnEnteredZone(aheadZoneId);
                        routeIndex++;
                    }
                    else
                        trafficMgr.Release(aheadZoneId, AgvId);
                }
            }

            currentRoute.Clear();
            routeIndex = 0;
            CloseBlockWait();
            waitingForZone = false;
            pendingZoneId = -1;
            parkingZoneId = -1;
            _retreatReleaseZoneId = _retreatTargetZoneId = -1;   // route abandoned mid-retreat: currentZone stays held
        }
        /// @brief Redirects an AGV that is already carrying a job to a new dropoff machine.
        /// Called when the original destination machine fails mid-transit.
        /// Safe to call from MovingToDropoff state only.
        /// @returns True if the redirect succeeded and the AGV is now routed to the new
        /// target. False if it failed (wrong state, or no route to the new target) — the AGV
        /// has already been reset (FullReset) and no longer owns the job in that case, so the
        /// caller (FailureCoordinator) is responsible for returning the job's own state to
        /// NeedsRouting; otherwise it would be left stranded InTransit with a stale
        /// TargetMachineId and no owning AGV forever.
        public bool RedirectDropoff(Vector3 newDropoffPos, PhysicalMachine newTarget, JobVisual visual)
        {
            // The new target in target_machine (2026-10-09; it used to be -1).
            TraceEvent("redirect", CurrentJobId, sourceMachine != null ? sourceMachine.MachineId : -1,
                       newTarget != null ? newTarget.MachineId : -1);
            if (State != AGVState.MovingToDropoff)
            {
                SimLogger.Error($"[AGV {AgvId}] RedirectDropoff called in wrong state ({State}).");
                return false;
            }

            // Cancel the current route and any pending zone reservation
            CancelCurrentRoute();
            _statRerouteCount++;

            targetMachine = newTarget;
            targetDropoffPos = newDropoffPos;
            loadedJobVisual = visual ?? loadedJobVisual;

            atDropoffDock = false;
            dropoffTimer = handshakeDuration;

            (dropoffZoneId, dropoffDock) = newTarget != null
                ? FindDockForMachine(newTarget.MachineId, currentZoneId, newDropoffPos)
                : FindSpecialDock(TrafficZoneManager.OutgoingDockKey(BeltTile));

            if (dropoffZoneId < 0 || !PlanRoute(currentZoneId, dropoffZoneId))
            {
                SimLogger.Error($"[AGV {AgvId}] RedirectDropoff: no route to new target for job {CurrentJobId}. FullReset.");
                FullReset();
                return false;
            }

            BeginNextWaypoint();
            SimLogger.High($"[AGV {AgvId}] Redirected job {CurrentJobId} dropoff → machine {newTarget?.MachineId ?? -1}.");
            return true;
        }

        /// @brief Commands the AGV to move to a pickup zone before a job is finished.
        public void PreDispatch(int jobId, Vector3 pickupPos, PhysicalMachine source)
        {
            if (State != AGVState.Idle && State != AGVState.ReturningToParking)
            {
                SimLogger.Error($"[AGV {AgvId}] PreDispatch while unavailable (state={State}).");
                return;
            }
            _dispatchedFromIdle = State == AGVState.Idle;

            if (State == AGVState.ReturningToParking)
            {
                CancelCurrentRoute();
            }

            PreDispatchedJobId = jobId;
            sourceMachine = source;
            targetPickupPos = pickupPos;
            targetMachine = null;
            loadedJobVisual = null;

            atPickupDock = false;
            atDropoffDock = false;
            pickupTimer = handshakeDuration;
            dropoffTimer = handshakeDuration;
            CloseBlockWait();
            waitingForZone = false;
            pendingZoneId = -1;
            PickedUpFlag = false;

            if (currentZoneId < 0)
            {
                currentZoneId = FindZoneAtSelf();
                if (currentZoneId >= 0) trafficMgr.TryReserve(currentZoneId, AgvId);
            }

            if (source != null)
                (pickupZoneId, pickupDock) = FindDockForMachine(source.MachineId, currentZoneId, pickupPos);
            else
                (pickupZoneId, pickupDock) = FindSpecialDock(TrafficZoneManager.IncomingDockKey(BeltTile));

            if (pickupZoneId < 0 || !PlanRoute(currentZoneId, pickupZoneId))
            {
                SimLogger.Error($"[AGV {AgvId}] Cannot pre-dispatch to machine for job {jobId}.");
                PreDispatchedJobId = -1;
                return;
            }

            State = AGVState.MovingToPrePickup;
            TraceEvent(_dispatchedFromIdle ? "predispatch_idle" : "predispatch_return", jobId, sourceMachine != null ? sourceMachine.MachineId : -1, -2);
            BeginNextWaypoint();
            SimLogger.High($"[AGV {AgvId}] Pre-dispatched for job {jobId} — heading to pickup zone.");
        }

        /// @brief Upgrades a pre-dispatched AGV to a full pickup and delivery task.
        public void FinalizePreDispatch(int jobId, Vector3 dropoffPos,
                                         PhysicalMachine target, JobVisual visual)
        {
            if (PreDispatchedJobId != jobId)
            {
                SimLogger.Error($"[AGV {AgvId}] FinalizePreDispatch job mismatch (expected {PreDispatchedJobId}, got {jobId}).");
                return;
            }

            CurrentJobId = jobId;
            targetMachine = target;
            targetDropoffPos = dropoffPos;
            loadedJobVisual = visual;
            PreDispatchedJobId = -1;

            State = AGVState.MovingToPickup;
            TraceEvent("finalize", jobId, sourceMachine != null ? sourceMachine.MachineId : -1, targetMachine != null ? targetMachine.MachineId : -1);
            if (atPickupDock)
            {
                pickupTimer = handshakeDuration;
                SimLogger.High($"[AGV {AgvId}] Finalized pre-dispatch for job {jobId} — starting handshake.");
            }
            else
            {
                SimLogger.High($"[AGV {AgvId}] Finalized pre-dispatch for job {jobId} — en-route.");
            }
        }

        /// @brief Assigns a complete pickup and dropoff task to an idle AGV.
        public void Dispatch(int jobId, Vector3 pickupPos, Vector3 dropoffPos,
                             PhysicalMachine source, PhysicalMachine target,
                             JobVisual visual)
        {
            if (State != AGVState.Idle && State != AGVState.ReturningToParking)
            {
                SimLogger.Error($"[AGV {AgvId}] Dispatch while busy (state={State}).");
                return;
            }
            _dispatchedFromIdle = State == AGVState.Idle;

            if (State == AGVState.ReturningToParking)
            {
                CancelCurrentRoute();
                SimLogger.High($"[AGV {AgvId}] Redirected from parking to job {jobId}.");
            }

            CurrentJobId = jobId;
            loadedJobVisual = visual;
            sourceMachine = source;
            targetMachine = target;
            targetPickupPos = pickupPos;
            targetDropoffPos = dropoffPos;

            atPickupDock = false;
            atDropoffDock = false;
            pickupTimer = handshakeDuration;
            dropoffTimer = handshakeDuration;
            CloseBlockWait();
            waitingForZone = false;
            pendingZoneId = -1;
            PickedUpFlag = false;

            if (currentZoneId < 0)
            {
                currentZoneId = FindZoneAtSelf();
                if (currentZoneId >= 0) trafficMgr.TryReserve(currentZoneId, AgvId);
            }

            if (sourceMachine != null)
                (pickupZoneId, pickupDock) = FindDockForMachine(sourceMachine.MachineId, currentZoneId, pickupPos);
            else
                (pickupZoneId, pickupDock) = FindSpecialDock(TrafficZoneManager.IncomingDockKey(BeltTile));

            if (pickupZoneId < 0 || !PlanRoute(currentZoneId, pickupZoneId))
            {
                SimLogger.Error($"[AGV {AgvId}] Cannot reach pickup for job {jobId}.");
                FullReset();
                return;
            }

            State = AGVState.MovingToPickup;
            TraceEvent(_dispatchedFromIdle ? "dispatch_idle" : "dispatch_return", jobId, sourceMachine != null ? sourceMachine.MachineId : -1, targetMachine != null ? targetMachine.MachineId : -1);
            SimLogger.High($"[AGV] {AgvId} dispatched to pickup job {CurrentJobId} from machine {(targetMachine != null ? targetMachine.MachineId : -1)}");
            BeginNextWaypoint();
        }

        /// @brief Primary state machine loop executing logic based on @c AGVState.
        private void FixedUpdate()
        {
            float dt = Time.fixedDeltaTime;
            if (_broken)
            {
                // Frozen in place: no movement, no handshake progress, reservations kept.
                TickRepair(dt);
                navAgent.nextPosition = transform.position;
                UpdateStatusLabel();
                return;
            }
            if (_snapPenaltyRemaining > 0.0)
            {
                // Stall-snap travel penalty (see RetreatFromStall): parked but out of service for the time the
                // drive back would have taken. Counted as travel; shown as ReturningToParking.
                _snapPenaltyRemaining -= dt;
                _statTimeTraveling += dt;
                _statStallSnapPenaltySeconds += dt;
                navAgent.nextPosition = transform.position;
                if (_snapPenaltyRemaining <= 0.0)
                {
                    _snapPenaltyRemaining = 0.0;
                    ArriveAtParking();
                }
                UpdateStatusLabel();
                return;
            }
            PollDeferredRelease();

            switch (State)
            {
                case AGVState.Idle:
                    _statTimeIdle += dt;    // ← NEW
                    break;

                case AGVState.MovingToPickup:
                    // Time accounting: waiting-for-zone takes priority, then loading, then traveling
                    if (waitingForZone)
                        _statTimeWaitingRoute += dt;    // ← NEW
                    else if (atPickupDock && pickupTimer > 0f)
                        _statTimeLoading += dt;          // ← NEW
                    else
                        _statTimeTraveling += dt;        // ← NEW

                    UpdateMovement();
                    if (!waitingForZone && ReachedDock(pickupDock))
                    {
                        if (!atPickupDock) { atPickupDock = true; TraceEvent("arrive_pickup", CurrentJobId, sourceMachine != null ? sourceMachine.MachineId : -1, targetMachine != null ? targetMachine.MachineId : -1); AlignToDock(pickupDock); }
                        if (IsFacingDock(pickupDock))
                        {
                            pickupTimer -= Time.fixedDeltaTime;
                            if (pickupTimer <= 0f) DoPickup();
                        }
                        else AlignToDock(pickupDock);
                    }
                    break;

                case AGVState.MovingToDropoff:
                    if (waitingForZone)
                        _statTimeWaitingRoute += dt;    // ← NEW
                    else if (atDropoffDock && dropoffTimer > 0f)
                        _statTimeUnloading += dt;        // ← NEW
                    else
                        _statTimeTraveling += dt;        // ← NEW

                    UpdateMovement();
                    if (!waitingForZone && ReachedDock(dropoffDock))
                    {
                        if (!atDropoffDock) { atDropoffDock = true; TraceEvent("arrive_dropoff", CurrentJobId, -1, targetMachine != null ? targetMachine.MachineId : -1); AlignToDock(dropoffDock); }
                        if (IsFacingDock(dropoffDock))
                        {
                            dropoffTimer -= Time.fixedDeltaTime;
                            if (dropoffTimer <= 0f) DoDropoff();
                        }
                        else AlignToDock(dropoffDock);
                    }
                    break;

                case AGVState.ReturningToParking:
                    if (waitingForZone)
                        _statTimeWaitingRoute += dt;    // ← NEW
                    else
                        _statTimeTraveling += dt;        // ← NEW

                    UpdateMovement();
                    if (!waitingForZone && ReachedParking()) ArriveAtParking();
                    break;

                case AGVState.MovingToPrePickup:
                    if (waitingForZone)
                        _statTimeWaitingRoute += dt;     // ← NEW
                    else if (atPickupDock)
                        _statTimeIdle += dt;             // ← NEW — waiting for job to finish
                    else
                        _statTimeTraveling += dt;        // ← NEW

                    UpdateMovement();
                    if (!waitingForZone && ReachedDock(pickupDock))
                    {
                        if (!atPickupDock)
                        {
                            atPickupDock = true;
                            TraceEvent("arrive_prepickup", PreDispatchedJobId, sourceMachine != null ? sourceMachine.MachineId : -1, -2);
                            AlignToDock(pickupDock);
                            SimLogger.High($"[AGV {AgvId}] At pre-pickup dock for job {PreDispatchedJobId}.");
                        }
                    }
                    break;
            }

            if (waitingForZone && _blockedByFailure)
            {
                _statTimeBlockedByFailure += dt;
                _stallExemptTime += dt;   // waiting on a breakdown is not a deadlock (see TryResumeFromWait)
            }
            TickFailureClock();

            navAgent.nextPosition = transform.position;
            UpdateStatusLabel();
        }

        // ── Breakdowns ────────────────────────────────────────────────────────────

        /// @brief Ages the AGV by the operating time this tick added and breaks it down when its time to
        ///        failure runs out. Runs after the state machine, so a pickup or delivery finished this tick
        ///        has already set its flag and changed State; BreakDown sees the post-tick state.
        private void TickFailureClock()
        {
            double operating = _statTimeTraveling + _statTimeLoading + _statTimeUnloading;
            double delta = operating - _lastOperatingTotal;
            _lastOperatingTotal = operating;
            if (delta <= 0.0 || double.IsPositiveInfinity(_ttfRemaining)) return;

            _opAge += delta;
            _ttfRemaining -= delta;
            if (_ttfRemaining <= 0.0) BreakDown();
        }

        /// @brief Stops the AGV where it is for a lognormal repair. A job it carries stays on board; a job it
        ///        was only going to collect is handed back (StalledFlag, harvested by
        ///        FlagHarvester.HarvestStalledAGVs, the same path as a zone-stall recovery) and the AGV
        ///        returns to parking after the repair.
        private void BreakDown()
        {
            TraceEvent("breakdown", CurrentJobId >= 0 ? CurrentJobId : PreDispatchedJobId);
            StochasticEventManager sem = StochasticEventManager.Instance;
            float repair = sem != null && _failRng != null ? sem.SampleAGVRepair(_failRng) : 0f;
            AGVState stateAtFailure = State;
            int jobAtFailure = CurrentJobId >= 0 ? CurrentJobId : PreDispatchedJobId;
            bool released = false;

            switch (State)
            {
                case AGVState.MovingToPickup when CurrentJobId >= 0:
                    StalledFlag = true;
                    StalledJobId = CurrentJobId;
                    JobReleaseReason = "breakdown";
                    CurrentJobId = -1;
                    _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
                    loadedJobVisual = null;
                    sourceMachine = null;
                    targetMachine = null;
                    atPickupDock = false;
                    pickupZoneId = -1;
                    State = AGVState.ReturningToParking;
                    _replanOnRepair = true;
                    released = true;
                    break;

                case AGVState.MovingToPrePickup:
                    // Job still Processing at its source machine; only the pre-dispatch claim is released.
                    StalledFlag = true;
                    StalledJobId = PreDispatchedJobId;
                    JobReleaseReason = "breakdown";
                    PreDispatchedJobId = -1;
                    sourceMachine = null;
                    targetMachine = null;
                    atPickupDock = false;
                    pickupZoneId = -1;
                    State = AGVState.ReturningToParking;
                    _replanOnRepair = true;
                    released = true;
                    break;
            }

            _broken = true;
            _repairRemaining = repair;
            _brokenSince = SimNow;
            _statFailureCount++;

            string zoneName = currentZoneId >= 0 ? (trafficMgr?.GetZone(currentZoneId)?.Name ?? currentZoneId.ToString()) : "-";
            _failureRecords.Add(new AGVFailureRecord
            {
                AgvId = AgvId,
                SimTime = SimNow,
                OperatingAge = _opAge,
                ResidualLife = _firstLifeIsResidual,
                RepairDuration = repair,
                State = stateAtFailure.ToString(),
                Zone = zoneName,
                JobId = jobAtFailure,
                JobHandedBack = released,
            });
            EpisodeTelemetryChannel.Instance?.RecordAGVFailure(AgvId, (float)_opAge, repair);
            SimLogger.Medium($"[AGV {AgvId}] Breakdown after {_opAge:F0} operating-s in {stateAtFailure} at {zoneName} " +
                             $"(job {jobAtFailure}{(released ? ", handed back" : "")}); repair {repair:F0}s.");
        }

        /// @brief Counts down the repair while broken.
        private void TickRepair(float dt)
        {
            _statTimeBroken += dt;
            _repairRemaining -= dt;
            if (_repairRemaining <= 0f) CompleteRepair();
        }

        /// @brief Returns a repaired AGV to service as good as new, with a fresh full-life time to failure.
        private void CompleteRepair()
        {
            _broken = false;
            StochasticEventManager sem = StochasticEventManager.Instance;
            _ttfRemaining = sem != null && _failRng != null ? sem.SampleAGVTTF(_failRng) : double.PositiveInfinity;
            _opAge = 0.0;
            _firstLifeIsResidual = false;

            // Its own wait, if it broke while blocked, must not count toward HandleZoneStall.
            if (waitingForZone) _stallExemptTime += SimNow - _brokenSince;

            SimLogger.Medium($"[AGV {AgvId}] Repaired after {SimNow - _brokenSince:F0}s (state={State}).");

            if (_replanOnRepair)
            {
                _replanOnRepair = false;
                _beginWaypointOnRepair = false;
                CloseBlockWait();
                CancelCurrentRoute();
                _stallExemptTime = 0.0;
                _blockedByFailure = false;
                BeginParkingRoute();   // State is already ReturningToParking
            }
            else if (_beginWaypointOnRepair)
            {
                _beginWaypointOnRepair = false;
                BeginNextWaypoint();
            }
        }

        /// @brief True if the zone this AGV waits for is held by a broken AGV, or by an AGV that is itself
        ///        waiting on a chain that ends at one (a queue behind a breakdown).
        private bool WaitChainReachesBrokenAGV()
        {
            if (!waitingForZone || AGVPool.Instance == null) return false;
            var fleet = AGVPool.Instance.AllAGVs;
            AGVController cur = this;
            for (int hop = 0; hop < fleet.Count; hop++)
            {
                TrafficZone zone = trafficMgr.GetZone(cur.pendingZoneId);
                if (zone == null) return false;
                AGVController next = null;
                foreach (int id in zone.OccupantAgvIds)
                {
                    AGVController holder = AGVPool.Instance.GetById(id);
                    if (holder == null || holder == cur) continue;
                    if (holder._broken) return true;
                    if (next == null && holder.waitingForZone) next = holder;
                }
                if (next == null || next == this) return false;
                cur = next;
            }
            return false;
        }


        /// @brief Executes physical loading from a machine or belt and initiates movement to dropoff.
        private void DoPickup()
        {
            if (sourceMachine != null)
            {
                sourceMachine.RemoveFromOutgoing(CurrentJobId);
                sourceMachine.RecordDockHandoff(true, pickupDock.HandshakePosition);
            }
            else
                FactoryLayoutManager.Instance.IncomingBeltOf(BeltTile)?.RemoveJob(CurrentJobId);

            if (loadedJobVisual != null)
                loadedJobVisual.AttachToCarrier(carryPos);

            if (targetMachine != null)
                (dropoffZoneId, dropoffDock) = FindDockForMachine(targetMachine.MachineId, currentZoneId, targetDropoffPos);
            else
                (dropoffZoneId, dropoffDock) = FindSpecialDock(TrafficZoneManager.OutgoingDockKey(BeltTile));

            if (dropoffZoneId < 0 || !PlanRoute(currentZoneId, dropoffZoneId))
            {
                SimLogger.Error($"[AGV {AgvId}] Cannot reach dropoff for job {CurrentJobId}.");
                FullReset();
                return;
            }

            PickedUpFlag = true;
            TraceEvent("pickup", CurrentJobId, sourceMachine != null ? sourceMachine.MachineId : -1, targetMachine != null ? targetMachine.MachineId : -1);
            _statCurrentTripStart = SimNow;     // trip counted at dropoff (audit G13), as in the DES twin

            State = AGVState.MovingToDropoff;
            atPickupDock = false;
            dropoffTimer = handshakeDuration;
            BeginNextWaypoint();
        }

        /// @brief Physical unloading logic that updates delivery flags and routes the AGV to parking.
        private void DoDropoff()
        {
            if (loadedJobVisual != null)
                loadedJobVisual.DetachFromCarrier(dropoffDock.HandshakePosition);

            if (targetMachine != null)
            {
                targetMachine.PlaceOnIncoming(CurrentJobId, loadedJobVisual);
                targetMachine.RecordDockHandoff(false, dropoffDock.HandshakePosition);
            }
            else
                FactoryLayoutManager.Instance.OutgoingBeltOf(BeltTile)?.TryEnqueue(CurrentJobId, loadedJobVisual);

            TraceEvent("dropoff", CurrentJobId, -1, targetMachine != null ? targetMachine.MachineId : -1);
            DeliveredFlag = true;
            DeliveredJobId = CurrentJobId;
            DeliveredMachineId = targetMachine != null ? targetMachine.MachineId : -1;

            CurrentJobId = -1;
            loadedJobVisual = null;
            sourceMachine = null;
            targetMachine = null;
            pickupZoneId = -1;
            dropoffZoneId = -1;
            atDropoffDock = false;
            if (_statCurrentTripStart > 0)
            {
                LastTripDuration = (float)(SimNow - _statCurrentTripStart);
                _statTripAccumulator += LastTripDuration;
                _statTotalTrips++;
                _statCurrentTripStart = 0;
            }


            State = AGVState.ReturningToParking;
            BeginParkingRoute();
        }

        /// @brief Determines the return path to the assigned @c AGVPool parking station.
        private void BeginParkingRoute(int fromZoneOverride = -2)
        {
            Vector3 parkPos = AGVPool.Instance.GetParkingPosition(AgvId);
            TrafficZone parkZone = trafficMgr.GetZoneAtPosition(parkPos);
            parkingZoneId = parkZone?.ZoneId ?? -1;

            if (parkZone != null)
            {
                parkingDock = new DockPoint
                {
                    HandshakePosition = parkPos,
                    ApproachPosition = parkPos,
                    FacingDirection = Vector3.forward
                };
            }

            int fromZone = fromZoneOverride == -2 ? currentZoneId : fromZoneOverride;
            TraceEvent("return", -1);
            if (parkingZoneId < 0 || !PlanRoute(fromZone, parkingZoneId))
            {
                SimLogger.Error($"[AGV {AgvId}] No route to parking — resetting in place.");
                ArriveAtParking();
                return;
            }

            BeginNextWaypoint();
        }

        /// @brief Seconds to drive from the current position via zone @p fromZone to @p parkPos along the zone
        /// graph (zone centre to zone centre, over MoveSpeed). Straight-line distance if there is no route.
        private double EstimateDriveSeconds(int fromZone, Vector3 parkPos)
        {
            if (moveSpeed <= 0f) return 0.0;
            Vector3 here = transform.position;
            TrafficZone parkZone = trafficMgr.GetZoneAtPosition(parkPos);
            List<int> route = fromZone >= 0 && parkZone != null ? trafficMgr.GetRoute(fromZone, parkZone.ZoneId) : null;
            float length = 0f;
            if (route != null && route.Count > 0)
            {
                Vector3 p = FlatY(here);
                foreach (int z in route)
                {
                    Vector3 c = FlatY(trafficMgr.GetZone(z).Centre);
                    length += Vector3.Distance(p, c);
                    p = c;
                }
                length += Vector3.Distance(p, FlatY(parkPos));
            }
            else
                length = Vector3.Distance(FlatY(here), FlatY(parkPos));
            return length / moveSpeed;
        }

        /// @brief Checks if the AGV has physically arrived at its parking coordinate.
        private bool ReachedParking()
        {
            Vector3 parkPos = AGVPool.Instance.GetParkingPosition(AgvId);
            return FlatDistance(transform.position, parkPos) <= waypointArrivalDist;
        }

        /// @brief Cleanup function to release final zone reservations and return to @c Idle state.
        private void ArriveAtParking()
        {
            _retreatReleaseZoneId = _retreatTargetZoneId = -1;
            if (previousZoneId >= 0) { trafficMgr.Release(previousZoneId, AgvId); previousZoneId = -1; }
            if (trafficMgr.ParkingIsBayed)
            {
                // Parking lane: an idle AGV keeps its own bay reserved (nobody else routes into it).
                TrafficZone bay = trafficMgr.GetZoneAtPosition(AGVPool.Instance.GetParkingPosition(AgvId));
                int bayId = bay?.ZoneId ?? -1;
                if (currentZoneId >= 0 && currentZoneId != bayId) trafficMgr.Release(currentZoneId, AgvId);
                currentZoneId = bayId;
                if (bayId >= 0) trafficMgr.TryReserve(bayId, AgvId);
            }
            else if (currentZoneId >= 0) { trafficMgr.Release(currentZoneId, AgvId); currentZoneId = -1; }
            currentRoute.Clear();
            routeIndex = 0;
            CloseBlockWait();
            waitingForZone = false;
            pendingZoneId = -1;
            parkingZoneId = -1;
            State = AGVState.Idle;
            TraceEvent("park", -1);
            onBecameIdle?.Invoke();
        }

        /// @brief Emergency recovery method to clear active job data and attempt a return to home.
        private void FullReset()
        {
            TraceEvent("reset", CurrentJobId);
            SimLogger.Error($"[AGV {AgvId}] FullReset for job {CurrentJobId}.");
            CurrentJobId = -1;
            _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
            loadedJobVisual = null;
            sourceMachine = null;
            targetMachine = null;
            ClearFlags();

            if (previousZoneId >= 0) { trafficMgr.Release(previousZoneId, AgvId); previousZoneId = -1; }

            Vector3 parkPos = AGVPool.Instance.GetParkingPosition(AgvId);
            TrafficZone parkZone = trafficMgr.GetZoneAtPosition(parkPos);
            parkingZoneId = parkZone?.ZoneId ?? -1;

            if (parkingZoneId >= 0 && PlanRoute(currentZoneId, parkingZoneId))
            {
                State = AGVState.ReturningToParking;
                BeginNextWaypoint();
            }
            else
            {
                State = AGVState.Idle;
                onBecameIdle?.Invoke();
            }
        }

        public void SetCarryVisual(JobVisual visual) => loadedJobVisual = visual;

        /// @brief Handles incremental movement toward the active waypoint or traffic zone center.
        private void UpdateMovement()
        {
            if (waitingForZone)
            {
                TryResumeFromWait();
                return;
            }

            float dist = FlatDistance(transform.position, currentWaypoint);
            bool pastRoute = routeIndex >= currentRoute.Count;
            float threshold = pastRoute ? dockArrivalDist : waypointArrivalDist;

            if (dist <= threshold)
            {
                if (pastRoute) return;

                OnEnteredZone(currentRoute[routeIndex]);
                routeIndex++;
                BeginNextWaypoint();
            }
            else
            {
                MoveToward(currentWaypoint);
            }
        }

        /// @brief Logic for attempting to reserve and navigate into the next @c TrafficZone in the route.
        private void BeginNextWaypoint()
        {
            if (_broken)
            {
                // A route planned while broken (e.g. FailureCoordinator redirecting the job it carries) starts
                // after the repair; reserving the next zone now would hold it for the whole repair.
                _beginWaypointOnRepair = true;
                return;
            }
            if (routeIndex < currentRoute.Count)
            {
                int nextZoneId = currentRoute[routeIndex];

                if (nextZoneId == currentZoneId)
                {
                    routeIndex++;
                    BeginNextWaypoint();
                    return;
                }

                if (!trafficMgr.TryReserve(nextZoneId, AgvId))
                {
                    waitingForZone = true;
                    pendingZoneId = nextZoneId;
                    trafficMgr.RecordBlockStart(nextZoneId);
                    nextRetryTime = SimNow + reservationRetryInterval;
                    _blockStartTime = SimNow;
                    _stallExemptTime = 0.0;
                    _blockedByFailure = WaitChainReachesBrokenAGV();
                    return;
                }

                TrafficZone zone = trafficMgr.GetZone(nextZoneId);
                currentWaypoint = FlatY(zone.Centre);
            }
            else
            {
                DockPoint finalDock = State switch
                {
                    AGVState.MovingToPickup => pickupDock,
                    AGVState.MovingToDropoff => dropoffDock,
                    AGVState.ReturningToParking => parkingDock,
                    _ => pickupDock
                };
                currentWaypoint = FlatY(finalDock.ApproachPosition);
            }
        }

        /// @brief Ends the current zone wait, if one is open, and charges its duration to the zone
        /// that blocked it. Called wherever a wait ends (reservation, stall, redispatch, cancel,
        /// orphan release) and at episode end, so every wait is counted once (audit G4).
        private void CloseBlockWait()
        {
            if (_blockStartTime >= 0.0 && pendingZoneId >= 0 && trafficMgr != null)
                trafficMgr.RecordBlockTime(pendingZoneId, (float)(SimNow - _blockStartTime));
            _blockStartTime = -1.0;
        }

        /// @brief Charges a wait still open at episode end (FactoryOrchestrator.FinaliseEpisode).
        public void FlushBlockWait() => CloseBlockWait();

        /// @brief Polls the @c TrafficZoneManager for a previously blocked zone reservation.
        private void TryResumeFromWait()
        {
            if (SimNow < nextRetryTime) return;

            if (trafficMgr.TryReserve(pendingZoneId, AgvId))
            {
                CloseBlockWait();

                TrafficZone zone = trafficMgr.GetZone(pendingZoneId);
                currentWaypoint = FlatY(zone.Centre);
                waitingForZone = false;
                pendingZoneId = -1;
                _blockedByFailure = false;
                _stallExemptTime = 0.0;
            }

            else
            {
                nextRetryTime = SimNow + reservationRetryInterval;
                // Time spent queued behind a broken AGV is excluded: that wait ends when the repair does, so it
                // is not the circular wait HandleZoneStall exists to break (and its retreat can snap an AGV to
                // parking, which would be a teleport here).
                _blockedByFailure = WaitChainReachesBrokenAGV();
                if (_blockStartTime >= 0f &&
                    SimNow - _blockStartTime - _stallExemptTime > zoneStallTimeoutSeconds)
                    HandleZoneStall();
            }
        }

        /// @brief Recovery for an AGV that has failed to acquire the same zone for longer than
        /// zoneStallTimeoutSeconds — TrafficZoneManager.TryReserve has no backoff, priority, or
        /// timeout, so a genuine circular-wait deadlock never self-resolves; this is the
        /// signature of one. Releases any job in progress for redispatch (StalledFlag, so
        /// JobData only ever changes through FlagHarvester, never directly from here), then
        /// hands off to RetreatFromStall for the physical recovery.
        ///
        /// NOTE: this does NOT call CancelPickup/AbortTransit — those clean up job state but
        /// then immediately call BeginParkingRoute() from the SAME currentZoneId this AGV is
        /// stuck in, which just re-enters the same jam wanting a different destination. A
        /// stalled AGV was blocked trying to reserve the NEXT zone; it never lost its CURRENT
        /// one, so re-planning alone changes nothing. RetreatFromStall is what actually frees
        /// the zone.
        private void HandleZoneStall()
        {
            TraceEvent("stall", CurrentJobId >= 0 ? CurrentJobId : PreDispatchedJobId);
            SimLogger.Error($"[AGV {AgvId}] Zone {pendingZoneId} reservation stalled past " +
                             $"{zoneStallTimeoutSeconds:F0}s (state={State}) — likely circular-wait " +
                             $"deadlock. Releasing job and retreating.");
            CloseBlockWait();
            _stallExemptTime = 0.0;
            _blockedByFailure = false;
            _statStallRecoveryCount++;
            JobReleaseReason = "zone stall";

            switch (State)
            {
                case AGVState.MovingToPickup:
                    // Not yet attached to the carrier — nothing to detach physically.
                    StalledFlag = true;
                    StalledJobId = CurrentJobId;
                    CurrentJobId = -1;
                    _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
                    loadedJobVisual = null;
                    sourceMachine = null;
                    targetMachine = null;
                    break;

                case AGVState.MovingToDropoff:
                    if (loadedJobVisual != null)
                        loadedJobVisual.DetachFromCarrier(transform.position);
                    StalledFlag = true;
                    StalledJobId = CurrentJobId;
                    CurrentJobId = -1;
                    _statCurrentTripStart = 0;   // trip abandoned: not counted, not timed (G13)
                    loadedJobVisual = null;
                    sourceMachine = null;
                    targetMachine = null;
                    break;

                case AGVState.MovingToPrePickup:
                    // Job hasn't been picked up yet — it's still Processing at its source
                    // machine, untouched by this abandonment. Only the pre-dispatch claim
                    // needs releasing so a fresh AGV can be pre-dispatched normally later.
                    StalledFlag = true;
                    StalledJobId = PreDispatchedJobId;
                    PreDispatchedJobId = -1;
                    break;

                case AGVState.ReturningToParking:
                    break;  // no job at stake — just needs to physically get unstuck
            }

            RetreatFromStall();
        }

        /// @brief Physically frees the zone this AGV currently occupies. Backs it up into the
        /// zone it just came from if that's free — the only thing that actually removes it
        /// from a wait-for cycle, since it still holds its current reservation throughout the
        /// whole stall. If the previous zone is ALSO occupied (a bumper-to-bumper queue with no
        /// free slot in any direction), force-releases every reservation this AGV holds and
        /// snaps it directly to parking as a last resort — accepting a one-time fidelity
        /// compromise to guarantee the deadlock actually breaks rather than just relocating.
        private void RetreatFromStall()
        {
            currentRoute.Clear();
            routeIndex = 0;
            CloseBlockWait();
            waitingForZone = false;
            pendingZoneId = -1;
            parkingZoneId = -1;

            if (previousZoneId >= 0 && previousZoneId != currentZoneId &&
                trafficMgr.TryReserve(previousZoneId, AgvId))
            {
                // The AGV is still physically inside currentZone and needs a moment to drive back into the
                // previous zone. Releasing currentZone now (as this used to) let a follower reserve and enter
                // it on top of the retreating AGV (AGVCollisionMonitor: the RightVert_Row1 overlaps, every one
                // right after a stall recovery). So keep it reserved, plan the way to parking from the
                // previous zone (route[0] = previous zone = the retreat leg) and free currentZone in
                // OnEnteredZone once the previous zone's centre is reached.
                int backZone = previousZoneId;
                _retreatReleaseZoneId = currentZoneId;
                _retreatTargetZoneId = backZone;

                State = AGVState.ReturningToParking;
                BeginParkingRoute(backZone);
                return;
            }

            SimLogger.Error($"[AGV {AgvId}] Cannot retreat — previous zone also occupied. " +
                             $"Forcing release and snapping to parking.");
            _statStallSnapCount++;   // the non-physical fallback; retreats = StallRecoveryCount - this (audit C2)
            Vector3 parkPos = AGVPool.Instance.GetParkingPosition(AgvId);
            // The snap itself is instant, but the AGV is then held out of service for the time the drive back
            // to its bay would take (route length over speed, ignoring congestion), so a teleport does not
            // hand back an AGV for free. Abstracts the multi-AGV recovery a real floor would need (10-03).
            double penalty = EstimateDriveSeconds(currentZoneId, parkPos);
            trafficMgr.ReleaseAll(AgvId);
            currentZoneId = -1;
            previousZoneId = -1;
            Vector3 pos = parkPos; pos.y = groundOffset;
            transform.position = pos;
            if (penalty > 0.0)
            {
                _snapPenaltyRemaining = penalty;
                State = AGVState.ReturningToParking;
                TraceEvent("snap", -1);
                return;
            }
            ArriveAtParking();
        }

        /// <summary>
        /// See ReservationProtocol. Set per fleet from FJSSPConfig.reservationProtocol (AGVPool).
        /// ReleasePrevious releases the zone just left as soon as the next zone's centre is reached
        /// instead of one zone later; previousZoneId is still tracked (unreserved) so
        /// RetreatFromStall can back into it if free.
        /// </summary>
        private ReservationProtocol _protocol = ReservationProtocol.ReleasePrevious;

        /// @brief Manages the transition of reservations when crossing zone boundaries.
        private void OnEnteredZone(int newZoneId)
        {
            bool retreatDone = _retreatReleaseZoneId >= 0 && newZoneId == _retreatTargetZoneId;
            int retreatFreed = _retreatReleaseZoneId;

            if (previousZoneId >= 0 && previousZoneId != newZoneId)
                trafficMgr.Release(previousZoneId, AgvId);
            _deferredReleaseZoneId = -1;

            if (_protocol == ReservationProtocol.ReleasePrevious && currentZoneId >= 0 && currentZoneId != newZoneId)
            {
                // A follower drives to the centre of the zone freed here, so freeing it while this AGV is still
                // within a body length of that centre overlaps them. Normal entry (0.4 short of the new centre) is
                // always far enough; a mid-zone commit (CancelCurrentRoute) is not, so it waits for the gap.
                TrafficZone left = trafficMgr.GetZone(currentZoneId);
                if (left != null && FlatDistance(transform.position, left.Centre) < releaseClearance)
                    _deferredReleaseZoneId = currentZoneId;
                else
                    trafficMgr.Release(currentZoneId, AgvId);
            }

            previousZoneId = currentZoneId;
            currentZoneId = newZoneId;

            if (retreatDone)
            {
                // Retreat leg complete: the AGV is out of the zone it stalled in, so free it now.
                trafficMgr.Release(retreatFreed, AgvId);
                if (previousZoneId == retreatFreed) previousZoneId = -1;
                _retreatReleaseZoneId = _retreatTargetZoneId = -1;
            }
        }

        /// @brief ReleasePrevious only: the zone just left, still reserved until this AGV is releaseClearance
        ///        clear of its centre (or enters the next zone, which flushes it).
        private int _deferredReleaseZoneId = -1;

        private void PollDeferredRelease()
        {
            if (_deferredReleaseZoneId < 0) return;
            if (_deferredReleaseZoneId != previousZoneId) { _deferredReleaseZoneId = -1; return; }   // route reset released it
            TrafficZone z = trafficMgr.GetZone(_deferredReleaseZoneId);
            if (z == null || FlatDistance(transform.position, z.Centre) >= releaseClearance)
            {
                trafficMgr.Release(_deferredReleaseZoneId, AgvId);
                _deferredReleaseZoneId = -1;
            }
        }

        // RetreatFromStall bookkeeping: the zone still held until the AGV reaches _retreatTargetZoneId.
        private int _retreatReleaseZoneId = -1;
        private int _retreatTargetZoneId = -1;

        /// @brief Requests a list of zone IDs from the @c TrafficZoneManager to form a navigation path.
        private bool PlanRoute(int fromZone, int toZone)
        {
            currentRoute.Clear();
            routeIndex = 0;
            if (fromZone < 0 || toZone < 0) return false;

            List<int> route = trafficMgr.GetRoute(fromZone, toZone);
            if (route == null || route.Count == 0) return false;

            currentRoute.AddRange(route);
            return true;
        }

        /// @brief Translates and rotates the AGV toward a world-space coordinate.
        private void MoveToward(Vector3 target)
        {
            Vector3 dir = target - transform.position;
            dir.y = 0f;
            if (dir.sqrMagnitude < 0.001f) return;

            float angle = Vector3.Angle(transform.forward, dir);
            if (angle > pathTurnThreshold)
                RotateToward(dir.normalized);
            else
            {
                transform.rotation = Quaternion.LookRotation(dir.normalized, Vector3.up);
                float step = moveSpeed * Time.fixedDeltaTime;
                transform.position = Vector3.MoveTowards(transform.position, target, step);
                _statTotalPathLength += step;    // ← NEW
                if (State == AGVState.ReturningToParking) _statPathReturning += step;
                else if (_dispatchedFromIdle &&
                         (State == AGVState.MovingToPickup || State == AGVState.MovingToPrePickup))
                    _statPathDeparture += step;
            }

        }

        /// @brief Helper to rotate the AGV to face a specific direction vector.
        private void RotateToward(Vector3 flatDir)
        {
            Quaternion goal = Quaternion.LookRotation(flatDir, Vector3.up);
            transform.rotation = Quaternion.RotateTowards(transform.rotation, goal, turnSpeed * Time.fixedDeltaTime);
        }

        /// @brief Aligns the AGV's forward vector to the required @c FacingDirection of a dock.
        private void AlignToDock(DockPoint dock)
        {
            Vector3 desired = dock.FacingDirection;
            desired.y = 0f;
            if (desired.sqrMagnitude > 0.001f)
                RotateToward(desired.normalized);
        }

        /// @brief Checks if the AGV's current orientation is within the @c alignmentThreshold.
        private bool IsFacingDock(DockPoint dock)
        {
            Vector3 desired = dock.FacingDirection;
            desired.y = 0f;
            if (desired.sqrMagnitude < 0.001f) return true;
            return Vector3.Angle(transform.forward, desired) <= alignmentThreshold;
        }

        /// @brief Utility to check if the AGV is within arrival distance of a dock's approach point.
        private bool ReachedDock(DockPoint dock)
        {
            return FlatDistance(transform.position, dock.ApproachPosition) <= dockArrivalDist;
        }

        /// @brief Searches available traffic zones to find the optimal dock for a specific machine ID.
        private (int zoneId, DockPoint dock) FindDockForMachine(int machineId, int fromZoneId, Vector3 targetConveyorPos)
        {
            List<int> candidates = trafficMgr.GetZonesForMachine(machineId);
            int bestZone = -1;
            DockPoint bestDock = default;
            float closestDist = float.MaxValue;

            foreach (int zId in candidates)
            {
                if (!trafficMgr.TryGetDockPoint(zId, machineId, out DockPoint d)) continue;
                float dist = Vector3.Distance(d.HandshakePosition, targetConveyorPos);
                if (dist < closestDist)
                {
                    closestDist = dist;
                    bestZone = zId;
                    bestDock = d;
                }
            }
            return (bestZone, bestDock);
        }

        /// @brief Finds specific static docks (e.g., incoming/outgoing factory belts).
        private (int zoneId, DockPoint dock) FindSpecialDock(int specialId)
        {
            foreach (TrafficZone zone in trafficMgr.Zones)
            {
                if (zone.DockPoints.TryGetValue(specialId, out DockPoint d))
                    return (zone.ZoneId, d);
            }
            return (-1, default);
        }

        /// @brief Queries the @c TrafficZoneManager for the zone ID at the AGV's current position.
        private int FindZoneAtSelf()
        {
            TrafficZone z = trafficMgr.GetZoneAtPosition(transform.position);
            return z?.ZoneId ?? -1;
        }

        /// @brief Calculates the Euclidean distance between two points on the XZ plane.
        private static float FlatDistance(Vector3 a, Vector3 b)
        {
            float dx = a.x - b.x;
            float dz = a.z - b.z;
            return Mathf.Sqrt(dx * dx + dz * dz);
        }

        /// @brief Returns a copy of a position vector snapped to the AGV's @c groundOffset.
        private Vector3 FlatY(Vector3 pos)
        {
            pos.y = groundOffset;
            return pos;
        }

        /// @brief Updates the TextMeshPro debug overlay with state and navigation info.
        private void UpdateStatusLabel()
        {
            if (statusLabel == null) return;

            string jobStr = CurrentJobId >= 0 ? $"J{CurrentJobId}" : "-";
            string target = targetMachine != null ? $"M{targetMachine.MachineId}" : "belt";
            string waitStr = waitingForZone ? $" [BLOCKED z{pendingZoneId}]" : "";
            if (_broken)
            {
                statusLabel.text = $"AGV{AgvId} [BROKEN {Mathf.Max(0f, _repairRemaining):F0}s]\n{jobStr}";
                statusLabel.color = Color.magenta;
                return;
            }

            statusLabel.text = State switch
            {
                AGVState.Idle => $"AGV{AgvId} [Idle]\nwaiting",
                AGVState.MovingToPickup => $"AGV{AgvId} [Pickup]{waitStr}\n {jobStr}",
                AGVState.MovingToDropoff => $"AGV{AgvId} [Dropoff]{waitStr}\n{jobStr}  {target}",
                AGVState.ReturningToParking => $"AGV{AgvId} [Parking]{waitStr}\n",
                AGVState.MovingToPrePickup => atPickupDock
                                               ? $"AGV{AgvId} [PreWait]{waitStr}\nJ{PreDispatchedJobId}"
                                               : $"AGV{AgvId} [PreRoute]{waitStr}\nJ{PreDispatchedJobId}",
                _ => $"AGV{AgvId}"
            };

            statusLabel.color = State switch
            {
                AGVState.Idle => Color.white,
                AGVState.ReturningToParking => Color.cyan,
                AGVState.MovingToPrePickup => Color.green,
                _ when waitingForZone => Color.red,
                _ => Color.yellow
            };
        }

        /// @brief Visualizes the planned path and current target in the Unity Editor.
        private void OnDrawGizmosSelected()
        {
            if (currentRoute == null || currentRoute.Count == 0 || trafficMgr == null) return;

            Gizmos.color = State == AGVState.MovingToPickup
                ? new Color(0.3f, 1f, 0.3f, 0.7f)
                : new Color(1f, 0.6f, 0.2f, 0.7f);

            Vector3 prev = transform.position;
            for (int i = routeIndex; i < currentRoute.Count; i++)
            {
                TrafficZone z = trafficMgr.GetZone(currentRoute[i]);
                if (z == null) continue;
                Gizmos.DrawLine(prev, z.Centre);
                Gizmos.DrawWireSphere(z.Centre, 0.25f);
                prev = z.Centre;
            }

            Gizmos.color = Color.cyan;
            Gizmos.DrawWireSphere(currentWaypoint, 0.2f);
            Gizmos.DrawLine(transform.position, currentWaypoint);
        }
    }
}