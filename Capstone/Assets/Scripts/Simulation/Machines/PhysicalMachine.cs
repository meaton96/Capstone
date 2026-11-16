using UnityEngine;
using Assets.Scripts.Simulation.Jobs;
using Assets.Scripts.Simulation.Stochastic;
using Assets.Scripts.Simulation.Logging;
using Assets.Scripts.Simulation.Channels;
using System.Collections.Generic;

namespace Assets.Scripts.Simulation.Machines
{
    /// @brief Represents a physical processing unit within the factory simulation.
    ///
    /// @details Manages processing timers, state flags, and (when stochastic mode is
    /// active) a Weibull time-to-failure countdown and a log-normal repair timer.
    ///
    /// This component is strictly passive: it never initiates state transitions or
    /// communicates directly with the orchestrator. @c SimulationBridge polls
    /// @c FinishedFlag, @c FailedFlag, and @c RepairCompleteFlag each frame to drive
    /// the factory lifecycle. All mutation of @c JobData remains in SimulationBridge.
    ///
    /// Failure lifecycle (stochastic mode only):
    ///   1. @c _ttfCountdown reaches zero in @c Update.
    ///   2. Repair duration is sampled immediately; @c FailedFlag is raised.
    ///   3. @c SimulationBridge detects @c FailedFlag, handles the queued jobs and AGV
    ///      re-routing, then calls @c AcknowledgeFailure() to move to Repairing. The job in
    ///      process stays on the machine with its countdown stopped (preempt-resume, since
    ///      2026-10-28); with "-failurerestart" it is handed back for re-routing and restarts.
    ///   4. @c _repairCountdown counts down in @c Update; @c RepairCompleteFlag is raised.
    ///   5. @c SimulationBridge calls @c AcknowledgeRepairComplete(); machine samples a
    ///      fresh TTF (age reset to zero post-repair) and returns to Operational. A held job's
    ///      countdown continues from where it stopped.
    [RequireComponent(typeof(Collider))]
    [RequireComponent(typeof(Rigidbody))]
    [DefaultExecutionOrder(FactoryOrchestrator.ExecutionOrderMachines)]   // after the orchestrator (H2)
    public class PhysicalMachine : MonoBehaviour
    {
        // ── Identity ─────────────────────────────────────────────────────────

        /// @brief The unique identifier for this machine instance.
        public int MachineId { get; private set; }

        /// @brief The primary functional type of this machine.
        public MachineType PrimaryType { get; private set; }

        /// @brief The set of machine types this machine is capable of processing.
        public HashSet<MachineType> Capabilities { get; private set; }

        /// @brief Checks whether this machine can process the specified operation type.
        ///
        /// @param opType The @c MachineType to check.
        /// @return True if the machine's @c Capabilities set contains @p opType.
        public bool CanProcess(MachineType opType) => Capabilities.Contains(opType);

        // ── Normal processing state ──────────────────────────────────────────

        /// @brief True when the machine is idle and available to accept new jobs.
        public bool IsIdle { get; private set; } = true;

        /// @brief Set to true when the active job is complete. Polled by @c SimulationBridge.
        public bool FinishedFlag { get; private set; }

        /// @brief The ID of the job currently being processed, or -1 if idle.
        public int ActiveJobId { get; private set; } = -1;

        /// @brief Set to true when the active job is nearing completion (within @c PreDispatchLeadTime).
        public bool AlmostDoneFlag { get; private set; }

        /// @brief The ID of the job that is nearing completion.
        public int AlmostDoneJobId { get; private set; } = -1;

        /// @brief Remaining time to complete the current job.
        private float remainingTime;

        /// @brief Total time required for the current job.
        private float totalDuration;

        /// @brief True if the @c AlmostDoneFlag has already been fired for the current job.
        private bool almostDoneFired;

        // ── Health state machine ──────────────────────────────────────────────

        /// @brief Current health state of the machine.
        ///
        /// @details Encoded as a 4th channel in the spatial occupancy tensor:
        ///   Operational = 0.0,  Repairing = 0.5,  Failed = 1.0
        public MachineHealthState HealthState { get; private set; } = MachineHealthState.Operational;

        /// @brief Set to true when the time-to-failure (TTF) countdown expires.
        ///
        /// @details Polled by @c SimulationBridge, which handles job return and AGV
        /// re-routing before calling @c AcknowledgeFailure() to transition to Repairing.
        public bool FailedFlag { get; private set; }

        /// @brief Set to true when the repair countdown reaches zero.
        ///
        /// @details Polled by @c SimulationBridge, which calls @c AcknowledgeRepairComplete()
        /// to transition back to Operational.
        public bool RepairCompleteFlag { get; private set; }

        /// @brief Repair duration sampled at the moment of failure using a log-normal distribution.
        ///
        /// @details Available immediately once @c FailedFlag is raised, so the observation
        /// builder can read it before @c AcknowledgeFailure() is called.
        public float SampledRepairDuration { get; private set; }

        /// @brief Remaining repair time in seconds. Counts down in @c Update while @c HealthState is Repairing.
        ///
        /// @details Normalize against @c SampledRepairDuration for the Global Scalars observation channel.
        public float RemainingRepairTime { get; private set; }

        /// @brief Remaining processing time of the current operation in seconds (0 when idle).
        /// @details Read by ObservationBuilder's machine table.
        public float RemainingProcessingTime => IsIdle ? 0f : Mathf.Max(remainingTime, 0f);

        /// @brief Twin state snapshot (Logging.TwinStateExport, "-twinsync"; read-only): the raw float32 countdown, the
        /// value it started from, and whether the almost-done flag has fired for the current job.
        public float RemainingTimeRaw => remainingTime;
        public float TotalDuration => totalDuration;
        public bool AlmostDoneFired => almostDoneFired;

        /// @brief True when this machine can accept new work.
        ///
        /// @details Use this property to filter routing candidates and dispatch decisions
        /// in @c SimulationBridge. Returns false when the machine is Failed or Repairing.
        public bool IsAvailableForWork => HealthState == MachineHealthState.Operational;

        /// @brief Returns the health state encoded as a float for the spatial occupancy tensor.
        ///
        /// @details Operational → 0.0f, Repairing → 0.5f, Failed → 1.0f.
        public float HealthStateEncoded => HealthState switch
        {
            MachineHealthState.Failed => 1.0f,
            MachineHealthState.Repairing => 0.5f,
            _ => 0.0f,
        };

        /// @brief Time-to-failure (TTF) countdown in seconds. When at @c float.MaxValue,
        /// the machine is effectively failure-free.
        private float _ttfCountdown = float.MaxValue;

        /// @brief Accumulated operational time since the last repair completion.
        private float _ageSinceLastRepair = 0f;

        // ── Visual & conveyor references ──────────────────────────────────────

        /// @brief Serialized references to connected conveyor belts (used for job visual management).
        [Header("Conveyor Belts (visual only)")]
        [SerializeField] private ConveyorBelt incomingConveyor;
        [SerializeField] private ConveyorBelt outgoingConveyor;
        [SerializeField] private ConveyorBelt secondaryIncomingConveyor;
        [SerializeField] private ConveyorBelt secondaryOutgoingConveyor;

        // ── Handoff statistics (belt / dock usage survey) ─────────────────────

        /// @brief Per-episode counts of which belt and which dock side AGV handoffs actually used.
        ///
        /// @details Count-only; nothing here feeds back into the simulation. "Belt" counters record where
        /// the job physically went/came from, "dock" counters record which side of the machine the AGV
        /// handshook on (north = +z). Reset each episode via @c ResetHandoffStats.
        public struct HandoffStats
        {
            public int PickupBeltPrimary, PickupBeltSecondary;
            public int DropoffBeltPrimary, DropoffBeltSecondary, DropoffBeltFull;
            /// A delivery is placed twice (AGVController.DoDropoff, then FlagHarvester). Redundant = the second
            /// call, rejected as a duplicate. DoublePlaced = the second call landed on the OTHER belt (job on both).
            public int DropoffRedundant, DropoffDoublePlaced;
            public int OutPlacedPrimary, OutPlacedSecondary, OutBeltFull;
            public int PickupDockNorth, PickupDockSouth;
            public int DropoffDockNorth, DropoffDockSouth;
        }

        private HandoffStats handoffs;

        public HandoffStats Handoffs => handoffs;

        /// @brief True when this prefab carries a second in/out belt pair (interior, double-sided machines).
        public bool HasSecondaryBelts => secondaryIncomingConveyor != null || secondaryOutgoingConveyor != null;

        /// @brief True when the primary belts sit on the +z (north) side of the machine.
        public bool PrimaryBeltsNorth
        {
            get
            {
                ConveyorBelt b = incomingConveyor != null ? incomingConveyor : outgoingConveyor;
                return b != null && b.InputEndPosition.z > transform.position.z;
            }
        }

        /// @brief Selects which two of the 4-belt prefab's belts are active, for the passthrough layouts.
        /// @details The prefab has a primary in/out pair on the north side and a secondary pair on the south
        ///          side. This keeps the input belt on @p inputSide and the output belt on @p outputSide,
        ///          makes them the machine's only belts (so @ref HasSecondaryBelts becomes false and every
        ///          handoff uses them), and deactivates the other two. Call right after Instantiate, before
        ///          Initialize. Requires the 4-belt prefab.
        /// @param inputSide  'N' or 'S': side AGVs deliver jobs to.
        /// @param outputSide 'N' or 'S': side AGVs collect finished jobs from.
        public void ConfigureBelts(char inputSide, char outputSide)
        {
            if (secondaryIncomingConveyor == null || secondaryOutgoingConveyor == null ||
                incomingConveyor == null || outgoingConveyor == null)
                throw new System.InvalidOperationException(
                    $"{name}: ConfigureBelts needs the 4-belt machine prefab (primary and secondary belt pairs).");

            ConveyorBelt input = inputSide == 'N' ? incomingConveyor : secondaryIncomingConveyor;
            ConveyorBelt output = outputSide == 'N' ? outgoingConveyor : secondaryOutgoingConveyor;

            foreach (ConveyorBelt b in new[] { incomingConveyor, outgoingConveyor, secondaryIncomingConveyor, secondaryOutgoingConveyor })
                if (b != input && b != output) b.gameObject.SetActive(false);

            incomingConveyor = input;
            outgoingConveyor = output;
            secondaryIncomingConveyor = null;
            secondaryOutgoingConveyor = null;
        }

        /// @brief Clears the handoff counters. Called at the start of each episode.
        public void ResetHandoffStats() => handoffs = default;

        /// @brief Records which side of the machine an AGV handshook on.
        /// @param isPickup True for a pickup from this machine, false for a dropoff to it.
        /// @param dockHandshakePosition World position of the dock's handshake point.
        public void RecordDockHandoff(bool isPickup, Vector3 dockHandshakePosition)
        {
            bool north = dockHandshakePosition.z > transform.position.z;
            if (isPickup) { if (north) handoffs.PickupDockNorth++; else handoffs.PickupDockSouth++; }
            else          { if (north) handoffs.DropoffDockNorth++; else handoffs.DropoffDockSouth++; }
        }

        /// @brief Reference to the paired visual layer component.
        private MachineVisual visualLayer;

        // ── Initialisation ────────────────────────────────────────────────────

        /// @brief Initializes the machine with its identity, capabilities, and visual layer.
        ///
        /// @details Resets all processing and health state flags to their initial values.
        /// The capabilities set defaults to a single-element set containing @p primary
        /// if no explicit capabilities are provided.
        ///
        /// @param id Unique identifier for the machine instance.
        /// @param primary The functional @c MachineType (e.g., Mill, Lathe).
        /// @param capabilities Optional set of additional machine types this machine can process.
        public void Initialize(int id, MachineType primary,
                        IEnumerable<MachineType> capabilities = null)
        {
            MachineId = id;
            PrimaryType = primary;
            Capabilities = capabilities != null
                ? new HashSet<MachineType>(capabilities)
                : new HashSet<MachineType> { primary };
            IsIdle = true;
            FinishedFlag = false;
            ActiveJobId = -1;
            HealthState = MachineHealthState.Operational;
            FailedFlag = false;
            RepairCompleteFlag = false;
            _ttfCountdown = float.MaxValue;
            RemainingRepairTime = 0f;
            SampledRepairDuration = 0f;

            visualLayer = GetComponent<MachineVisual>();
            visualLayer?.Initialise(id, PrimaryType);
            ClearConveyors();
        }

#if UNITY_EDITOR
        /// @brief Forces an immediate machine failure for editor testing.
        ///
        /// @details Sets the TTF countdown to zero so that @c TickTTF fires on the
        /// next Update. Only operates when the machine is currently Operational.
        public void DEBUG_ForceFailure()
        {
            if (HealthState != MachineHealthState.Operational) return;
            _ttfCountdown = 0f; // TickTTF will fire on the next Update
        }
#endif

        /// @brief Seeds this machine's time-to-failure (TTF) countdown for the current episode.
        ///
        /// @details Called by @c SimulationBridge.StartEpisode() after the job store
        /// is initialized. Applies initial age randomization: each machine starts at a
        /// random point in its first wear-out cycle rather than all failing simultaneously
        /// after one full TTF.
        ///
        /// When @c StochasticEventManager.Instance.MachineFailuresEnabled is false, the
        /// countdown is set to @c float.MaxValue, making the machine effectively immortal
        /// for that episode.
        public void InitializeStochastic()
        {
            // Reset health to operational in case this is a new episode after a previous
            // stochastic one that ended mid-repair.
            HealthState = MachineHealthState.Operational;
            FailedFlag = false;
            RepairCompleteFlag = false;
            RemainingRepairTime = 0f;
            SampledRepairDuration = 0f;

            if (StochasticEventManager.Instance == null ||
                !StochasticEventManager.Instance.MachineFailuresEnabled)
            {
                _ttfCountdown = float.MaxValue;
                return;
            }

            // A scenario failureSchedule gives the initial countdown (residual life) explicitly; no draw from either
            // stream (2026-10-09, results/dev-csharp-failures).
            float? scheduled = StochasticEventManager.Instance.InitialMachineCountdown(MachineId);
            if (scheduled.HasValue)
            {
                _ttfCountdown = scheduled.Value;
                _ageSinceLastRepair = 0f;
                return;
            }

            // Sample a full Weibull TTF, then draw the starting countdown from
            // Uniform(0, fullTtf) so machines are not all fresh at episode start.
            // This prevents the policy from exploiting a failure-free warmup period.
            float fullTtf = StochasticEventManager.Instance.SampleMachineTTF();
            _ttfCountdown = Random.Range(0f, fullTtf);
            _ageSinceLastRepair = fullTtf - _ttfCountdown;
        }

        // ── Processing control ────────────────────────────────────────────────

        /// @brief Begins processing a specific job for a defined duration.
        ///
        /// @details Removes the job from any incoming conveyor, snaps the visual to
        /// the machine position, and notifies the visual layer. The processing timer
        /// begins counting down in @c TickProcessing.
        ///
        /// @param jobId The identifier of the job being processed.
        /// @param duration The time in simulation seconds to complete the operation.
        /// @param visual The 3D representation of the job to be snapped to the machine.
        public void StartJob(int jobId, float duration, JobVisual visual = null)
        {
            ActiveJobId = jobId;
            remainingTime = duration;
            totalDuration = duration;
            IsIdle = false;
            FinishedFlag = false;
            AlmostDoneFlag = false;
            AlmostDoneJobId = -1;
            almostDoneFired = false;

            RemoveFromAnyIncoming(jobId);

            if (visual != null)
            {
                visual.SetOnConveyor(false);
                visual.SnapToPosition(transform.position);
            }
            visualLayer.BeginOperation(jobId, Time.time, duration);
        }

        /// @brief Clears the finished flag and resets processing state after the orchestrator acknowledges completion.
        ///
        /// @details Called by @c SimulationBridge after a job is removed from the machine.
        /// Resets @c IsIdle, @c ActiveJobId, and notifies the visual layer.
        public void ClearFinished()
        {
            FinishedFlag = false;
            IsIdle = true;
            ActiveJobId = -1;
            visualLayer?.CompleteOperation(-1);
        }

        /// @brief Clears the pre-dispatch signaling flags after the near-complete job has been handled.
        ///
        /// @details Called by @c SimulationBridge after processing the @c AlmostDoneFlag.
        public void ClearAlmostDone()
        {
            AlmostDoneFlag = false;
            AlmostDoneJobId = -1;
        }

        // ── Failure acknowledgement (called by SimulationBridge) ─────────────

        /// @brief Transitions the machine from Failed to Repairing state.
        ///
        /// @details Called by @c SimulationBridge after it has handled the queued jobs
        /// and AGV re-routing. The repair countdown (already sampled into @c SampledRepairDuration)
        /// begins here. The machine is unavailable for new work until repair completes.
        ///
        /// @param keepActiveJob True (preempt-resume, the default since 2026-10-28): the job in process
        /// stays on the machine and @c remainingTime is kept; @c TickProcessing is stopped while the
        /// machine is down, so the operation continues from where it stopped after the repair. The
        /// almost-done flag is re-armed, so a pre-dispatch cleared by the failure fires again then.
        /// False ("-failurerestart"): the job has been returned for re-routing and the machine is left idle.
        ///
        /// @post @c FailedFlag is cleared, @c HealthState is set to Repairing,
        /// and @c visualLayer.BeginRepair() is called with the sampled duration.
        public void AcknowledgeFailure(bool keepActiveJob = false)
        {
            FailedFlag = false;
            HealthState = MachineHealthState.Repairing;
            SimLogger.Medium($"[PhysicalMachine] Machine [{MachineId}] failure");
            FinishedFlag = false;
            AlmostDoneFlag = false;
            AlmostDoneJobId = -1;
            almostDoneFired = false;
            if (!keepActiveJob || IsIdle)
            {
                // Clear any processing state — the active job has been returned by SimulationBridge.
                IsIdle = true;
                ActiveJobId = -1;
                remainingTime = 0f;
            }


            // exposes a repair animation (e.g. a maintenance icon / colour tint).
            visualLayer?.CompleteOperation(-1); // at minimum, stop the processing animation
            visualLayer?.BeginRepair(SampledRepairDuration);
            SimLogger.Medium($"[PhysicalMachine] Machine [{MachineId}] begin repair");
        }

        /// @brief Transitions the machine from Repairing to Operational and arms the next TTF countdown.
        ///
        /// @details Called by @c SimulationBridge after detecting @c RepairCompleteFlag.
        /// The machine's age is considered zero post-repair, so a fresh Weibull TTF
        /// is sampled rather than resuming accumulated lifetime.
        ///
        /// @post @c RepairCompleteFlag is cleared, @c HealthState is set to Operational,
        /// @c _ageSinceLastRepair is reset to zero, and a new TTF is sampled.
        public void AcknowledgeRepairComplete()
        {
            RepairCompleteFlag = false;
            RemainingRepairTime = 0f;
            HealthState = MachineHealthState.Operational;

            // Fresh TTF from repaired state — age counter resets to zero.
            _ttfCountdown = StochasticEventManager.Instance != null
                ? StochasticEventManager.Instance.SampleMachineTTF(MachineId)
                : float.MaxValue;
            float actualRepair = SampledRepairDuration - RemainingRepairTime; // already 0 here, so use SampledRepairDuration
            EpisodeTelemetryChannel.Instance?.RecordMachineRepairComplete(MachineId, SampledRepairDuration);
            _ageSinceLastRepair = 0f;   // age resets — machine is "new" post-repair

            SimLogger.Medium($"Machine [{MachineId}] repair complete");
            visualLayer?.EndRepair();
            if (!IsIdle && visualLayer != null)
            {
                // A job held through the repair resumes (TickProcessing runs again from this tick).
                visualLayer.BeginOperation(ActiveJobId, Time.time, remainingTime);
                visualLayer.UpdateProgress(1f - (remainingTime / Mathf.Max(totalDuration, 0.001f)));
            }
        }

        // ── Conveyor helpers ──────────────────────────────────────────────────

        /// @brief Places a job visual onto the most appropriate available incoming conveyor belt.
        ///
        /// @details Prefers @ref incomingConveyor, falls back to @ref secondaryIncomingConveyor.
        /// The job visual is flagged as being on a conveyor.
        ///
        /// Idempotent: a job already on either incoming belt is not placed again. A delivery reaches this twice,
        /// from @c AGVController.DoDropoff and again from @c FlagHarvester.HarvestAGVFlags. Before 2026-10-10 the
        /// second call checked only the belt @c PickIncomingBelt chose, so when the first placement had filled the
        /// primary belt of a two-belt machine (layout A interior machines) the copy went onto the secondary belt and
        /// was never removed (@c StartJob removes one entry): the belt stayed fuller than it was and sent later
        /// deliveries to the other dock. One-belt machines (layout D) are unaffected: there the second call was
        /// already a no-op, counted as @c DropoffRedundant, and still is. @c DropoffDoublePlaced is now always 0
        /// (column kept for the CSV format).
        ///
        /// @param jobId The ID of the job to place.
        /// @param visual The visual component to enqueue.
        public void PlaceOnIncoming(int jobId, JobVisual visual)
        {
            ConveyorBelt belt = PickIncomingBelt();
            if (belt != null && visual != null)
            {
                bool alreadyOnBelt = (incomingConveyor != null && incomingConveyor.Contains(jobId))
                                  || (secondaryIncomingConveyor != null && secondaryIncomingConveyor.Contains(jobId));
                bool placed = !alreadyOnBelt && belt.TryEnqueue(jobId, visual);
                if (alreadyOnBelt) handoffs.DropoffRedundant++;
                else if (!placed) handoffs.DropoffBeltFull++;
                else if (belt == secondaryIncomingConveyor) handoffs.DropoffBeltSecondary++;
                else handoffs.DropoffBeltPrimary++;
                visual.SetOnConveyor(true);
            }
        }

        /// @brief Frees a job's incoming-belt slot when the job is re-routed off this machine without being started
        ///        (a queued job on a machine that failed, or a delivery that landed as it failed, audit B3).
        ///
        /// @details Before 2026-10-09 only @c StartJob freed the slot, so a re-routed job kept it for the rest of the
        /// episode: the belt counted as fuller than it was and @c GetDropoffPosition could send later deliveries to
        /// the secondary belt. The job is collected from this machine's pickup dock, so its visual is moved there.
        /// No effect on a job that is not on an incoming belt.
        ///
        /// @param jobId The re-routed job.
        /// @return True if the job held an incoming slot.
        public bool ReleaseIncomingSlot(int jobId)
        {
            JobVisual visual = null;
            bool held = false;
            if (incomingConveyor != null && incomingConveyor.Contains(jobId))
            {
                visual = incomingConveyor.RemoveJob(jobId);
                held = true;
            }
            else if (secondaryIncomingConveyor != null && secondaryIncomingConveyor.Contains(jobId))
            {
                visual = secondaryIncomingConveyor.RemoveJob(jobId);
                held = true;
            }
            if (visual != null) visual.SnapToPosition(GetPickupPosition());
            return held;
        }

        /// @brief Removes a job from the outgoing conveyor belt systems.
        ///
        /// @details Checks both @ref outgoingConveyor and @ref secondaryOutgoingConveyor.
        ///
        /// @param jobId The ID of the job to remove.
        public void RemoveFromOutgoing(int jobId)
        {
            if (outgoingConveyor != null && outgoingConveyor.Contains(jobId))
            {
                outgoingConveyor.RemoveJob(jobId);
                handoffs.PickupBeltPrimary++;
            }
            else if (secondaryOutgoingConveyor != null && secondaryOutgoingConveyor.Contains(jobId))
            {
                secondaryOutgoingConveyor.RemoveJob(jobId);
                handoffs.PickupBeltSecondary++;
            }
        }

        /// @brief Transfers a finished job visual from the machine center to an outgoing conveyor belt.
        ///
        /// @details Prefers @ref outgoingConveyor, falls back to @ref secondaryOutgoingConveyor.
        /// The job visual is flagged as being on a conveyor.
        ///
        /// @param jobId The ID of the job to place.
        /// @param visual The visual component to enqueue.
        public void PlaceOnOutgoing(int jobId, JobVisual visual)
        {
            ConveyorBelt belt = PickOutgoingBelt();
            if (belt != null && visual != null)
            {
                bool placed = belt.TryEnqueue(jobId, visual);
                if (!placed) handoffs.OutBeltFull++;
                else if (belt == secondaryOutgoingConveyor) handoffs.OutPlacedSecondary++;
                else handoffs.OutPlacedPrimary++;
                visual.SetOnConveyor(true);
            }
        }

        /// @brief Returns the world position where AGVs should drop off jobs for this machine.
        ///
        /// @details Uses the input conveyor's @c InputEndPosition if available,
        /// otherwise returns a default position behind the machine.
        ///
        /// @return The world-space drop-off position for AGVs.
        public Vector3 GetDropoffPosition()
        {
            ConveyorBelt belt = PickIncomingBelt();
            if (belt != null) return belt.InputEndPosition;
            return transform.position + transform.TransformDirection(new Vector3(-2.5f, 0.5f, 0f));
        }

        /// @brief Returns the world position where AGVs should pick up completed jobs from this machine.
        ///
        /// @details Uses the outgoing conveyor's @c OutputEndPosition if available,
        /// otherwise returns a default position in front of the machine.
        ///
        /// @return The world-space pickup position for AGVs.
        public Vector3 GetPickupPosition()
        {
            if (outgoingConveyor != null) return outgoingConveyor.OutputEndPosition;
            if (secondaryOutgoingConveyor != null) return secondaryOutgoingConveyor.OutputEndPosition;
            return transform.position + transform.TransformDirection(new Vector3(2.5f, 0.5f, 0f));
        }

        /// @brief Updates the numerical UI labels for the machine's current queue state.
        ///
        /// @param incomingCount The number of jobs waiting to enter this machine.
        /// @param outgoingCount The number of jobs waiting at the machine's output.
        public void RefreshQueueLabels(int incomingCount, int outgoingCount)
        {
            visualLayer.UpdateIncomingQueueLabel(incomingCount);
            visualLayer.UpdateOutgoingQueueLabel(outgoingCount);
        }

        // ── Reset ─────────────────────────────────────────────────────────────

        /// @brief Performs a full reset of the machine for episode teardown.
        ///
        /// @details Resets all processing state, health state, and conveyor belts.
        /// The machine returns to Operational/Idle with an infinite TTF countdown.
        public void FullReset()
        {
            IsIdle = true;
            FinishedFlag = false;
            ActiveJobId = -1;
            remainingTime = 0f;
            HealthState = MachineHealthState.Operational;
            FailedFlag = false;
            RepairCompleteFlag = false;
            _ttfCountdown = float.MaxValue;
            RemainingRepairTime = 0f;
            SampledRepairDuration = 0f;
            ClearConveyors();
        }

        // ── Update ────────────────────────────────────────────────────────────

        /// @brief Unity FixedUpdate loop. Ticks all time-based countdowns each fixed step.
        ///
        /// @details Runs on FixedUpdate (constant Time.fixedDeltaTime) rather than Update
        /// (variable, real-wall-clock-dependent Time.deltaTime) so processing/failure/repair
        /// timing is a pure function of tick count — reproducible for a given seed regardless
        /// of real-world CPU scheduling during any one tick. Mirrors FactoryOrchestrator's
        /// own SimTime clock, which ticks on the same schedule.
        private void FixedUpdate()
        {
            TickTTF();
            TickProcessing();
            TickRepair();
        }

        /// @brief Decrements the time-to-failure (TTF) countdown while the machine is Operational.
        ///
        /// @details Runs regardless of whether the machine is idle or processing —
        /// a machine can fail mid-job or while idle. When the countdown expires:
        ///   - Repair duration is sampled immediately so it is available to the
        ///     observation builder before @c SimulationBridge processes the flag.
        ///   - @c FailedFlag is set; processing halts until @c AcknowledgeFailure().
        private void TickTTF()
        {
            if (HealthState != MachineHealthState.Operational) return;

            _ttfCountdown -= Time.fixedDeltaTime;
            if (_ttfCountdown > 0f) return;

            // Clamp to prevent multiple triggers if SimulationBridge is slow to poll.
            _ttfCountdown = float.MaxValue;
            _ageSinceLastRepair += Time.fixedDeltaTime;

            // Sample repair duration now so the observation can read it in the same frame.
            SampledRepairDuration = StochasticEventManager.Instance != null
                ? StochasticEventManager.Instance.SampleMachineRepair(MachineId)
                : 0f;
            RemainingRepairTime = SampledRepairDuration;

            HealthState = MachineHealthState.Failed;
            FailedFlag = true;
            visualLayer?.BeginFailure();
            EpisodeTelemetryChannel.Instance?.RecordMachineFailure(
                MachineId,
                observedTtf: _ageSinceLastRepair,
                repairDuration: SampledRepairDuration
            );


        }

        /// @brief Advances the active job's processing timer when Operational and busy.
        ///
        /// @details Decrements @c remainingTime, updates the visual progress bar, fires
        /// the @c AlmostDoneFlag when within @c PreDispatchLeadTime, and sets @c FinishedFlag
        /// when processing completes. Guarded by health state so processing halts
        /// the frame a failure occurs.
        private void TickProcessing()
        {
            if (HealthState != MachineHealthState.Operational) return;
            if (IsIdle || FinishedFlag) return;

            remainingTime -= Time.fixedDeltaTime;

            if (visualLayer != null && remainingTime > 0f)
                visualLayer.UpdateProgress(1f - (remainingTime / Mathf.Max(totalDuration, 0.001f)));

            if (!almostDoneFired && remainingTime <= FactoryOrchestrator.Instance.PreDispatchLeadTime)
            {
                almostDoneFired = true;
                AlmostDoneFlag = true;
                AlmostDoneJobId = ActiveJobId;
            }

            if (remainingTime <= 0f)
                FinishedFlag = true;
        }

        /// @brief Decrements the repair countdown while the machine is in Repairing state.
        ///
        /// @details Updates the visual progress bar to show repair progress and sets
        /// @c RepairCompleteFlag when the countdown reaches zero.
        private void TickRepair()
        {
            if (HealthState != MachineHealthState.Repairing) return;

            RemainingRepairTime -= Time.fixedDeltaTime;

            if (visualLayer != null && SampledRepairDuration > 0f)
            {
                visualLayer.UpdateProgress(1f - (RemainingRepairTime / SampledRepairDuration));
            }

            if (RemainingRepairTime <= 0f)
            {
                RemainingRepairTime = 0f;
                RepairCompleteFlag = true;
            }
        }

        // ── Private helpers ───────────────────────────────────────────────────

        /// @brief Removes a job from any incoming conveyor belt.
        ///
        /// @param jobId The ID of the job to remove.
        private void RemoveFromAnyIncoming(int jobId)
        {
            if (incomingConveyor != null && incomingConveyor.Contains(jobId))
                incomingConveyor.RemoveJob(jobId);
            else if (secondaryIncomingConveyor != null && secondaryIncomingConveyor.Contains(jobId))
                secondaryIncomingConveyor.RemoveJob(jobId);
        }

        /// @brief Incoming belts in PickIncomingBelt's preference order (primary first), for DesTwinExport.
        public List<ConveyorBelt> IncomingBeltsInOrder()
        {
            var belts = new List<ConveyorBelt>();
            if (incomingConveyor != null) belts.Add(incomingConveyor);
            if (secondaryIncomingConveyor != null) belts.Add(secondaryIncomingConveyor);
            return belts;
        }

        /// @brief Picks the most appropriate incoming conveyor belt.
        ///
        /// @details Prefers @ref incomingConveyor, falls back to @ref secondaryIncomingConveyor.
        /// Returns null if neither is assigned.
        ///
        /// @return The selected conveyor belt, or null if none available.
        private ConveyorBelt PickIncomingBelt()
        {
            if (incomingConveyor != null && !incomingConveyor.IsFull) return incomingConveyor;
            if (secondaryIncomingConveyor != null && !secondaryIncomingConveyor.IsFull) return secondaryIncomingConveyor;
            return incomingConveyor ?? secondaryIncomingConveyor;
        }

        /// @brief Picks the most appropriate outgoing conveyor belt.
        ///
        /// @details Prefers @ref outgoingConveyor, falls back to @ref secondaryOutgoingConveyor.
        /// Returns null if neither is assigned.
        ///
        /// @return The selected conveyor belt, or null if none available.
        private ConveyorBelt PickOutgoingBelt()
        {
            if (outgoingConveyor != null && !outgoingConveyor.IsFull) return outgoingConveyor;
            if (secondaryOutgoingConveyor != null && !secondaryOutgoingConveyor.IsFull) return secondaryOutgoingConveyor;
            return outgoingConveyor ?? secondaryOutgoingConveyor;
        }

        /// @brief Clears all connected conveyor belts.
        private void ClearConveyors()
        {
            incomingConveyor?.Clear();
            outgoingConveyor?.Clear();
            secondaryIncomingConveyor?.Clear();
            secondaryOutgoingConveyor?.Clear();
        }
    }
}