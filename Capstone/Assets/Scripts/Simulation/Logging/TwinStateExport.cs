using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using UnityEngine;
using Assets.Scripts.Simulation.AGV;
using Assets.Scripts.Simulation.FactoryLayout;
using Assets.Scripts.Simulation.Jobs;
using Assets.Scripts.Simulation.Machines;
using Assets.Scripts.Simulation.Types;

namespace Assets.Scripts.Simulation.Logging
{
    /// <summary>
    /// Twin state snapshots (2026-11-16, twin-sync-poc; results/twin-sync-poc/README.md §1). With the launch flag
    /// "-twinsync &lt;seconds&gt;" the orchestrator exports the plant's full state at the top of each re-plan boundary tick
    /// K_j = BoundaryTick(warm-up end + j x interval), j = 0 .. round(window / interval) - 1, before any harvest: the
    /// state after every tick before K_j, which is what the twin planner's pause gives it (env/des_twin/sync.py,
    /// schema des_state/1). The JSON goes to Python over Channels.TwinSyncChannel with the next decision request;
    /// snapshot 0 of an episode also carries the floor (des_floor/1) and the job list (des_jobs/1).
    ///
    /// Read-only: nothing here changes the simulation, so a run with the flag plays exactly as one without it.
    /// </summary>
    public static class TwinStateExport
    {
        public const string Schema = "des_state/1";

        /// <summary>Re-plan interval in seconds from "-twinsync &lt;seconds&gt;"; 0 = off.</summary>
        public static readonly double Interval = ParseInterval();

        public static bool Enabled => Interval > 0.0;

        private static double ParseInterval()
        {
            string[] args = Environment.GetCommandLineArgs();
            int i = Array.IndexOf(args, "-twinsync");
            if (i < 0) return 0.0;
            if (i + 1 >= args.Length ||
                !double.TryParse(args[i + 1], NumberStyles.Float, CultureInfo.InvariantCulture, out double v) || v <= 0.0)
                throw new ArgumentException("-twinsync needs a positive interval in seconds");
            return v;
        }

        /// <summary>The fixed timestep as the twin reads it from des_floor.json (the float's shortest decimal,
        /// 0.02 rather than 0.0199999995...), so both sides compute the same boundary ticks.</summary>
        public static double TwinDt =>
            double.Parse(Time.fixedDeltaTime.ToString("R", CultureInfo.InvariantCulture), CultureInfo.InvariantCulture);

        /// <summary>The first tick k with k x dt &gt;= t - 1e-9 (des_twin.sync.boundary_tick; Twin.pause_at stops
        /// before it).</summary>
        public static long BoundaryTick(double t, double dt)
        {
            long k = Math.Max(1L, (long)Math.Ceiling((t - 1e-9) / dt));
            while (k > 1 && (k - 1) * dt >= t - 1e-9) k--;
            while (k * dt < t - 1e-9) k++;
            return k;
        }

        private static float[] XZ(Vector3 v) => new[] { v.x, v.z };

        /// <summary>The des_state/1 JSON of the current state. @p floorAndJobs adds the floor and job list
        /// (snapshot 0 of an episode).</summary>
        public static string Build(int j, long tick, double simTime, double warmupEnd, double tSync,
                                   FJSSPConfig config, int seed, int seedIndex, JobStore jobs,
                                   FactoryLayoutManager layout, TrafficZoneManager traffic, AGVPool pool,
                                   int preDispatchLead, IEnumerable<FJSSPJobDefinition> jobDefs, bool floorAndJobs)
        {
            var exited = new List<object>();
            var live = new List<object>();
            foreach (JobData job in jobs.AllJobs)
            {
                if (job.State == JobState.Exited)
                {
                    exited.Add(new object[] { job.JobId, (double)job.ExitTime });
                    continue;
                }
                live.Add(new
                {
                    id = job.JobId,
                    state = job.State.ToString(),
                    op = job.CurrentOpIndex,
                    done = job.CompletedOps,
                    loc = job.LocationMachineId,
                    target = job.TargetMachineId,
                    agv = job.AssignedAgvId,
                    pre_agv = job.PreDispatchedAgvId,
                    since = job.StateEntryTime,
                });
            }

            var machines = layout.Machines.Select(m => new
            {
                id = m.MachineId,
                idle = m.IsIdle,
                job = m.IsIdle ? -1 : m.ActiveJobId,
                start_tick = -1,                       // derived in Python from dur and remaining (float32 countdown)
                dur = m.IsIdle ? 0f : m.TotalDuration,
                remaining = m.IsIdle ? 0f : m.RemainingTimeRaw,
                almost_fired = !m.IsIdle && m.AlmostDoneFired,
                almost_flag = m.AlmostDoneFlag,
                finished_flag = m.FinishedFlag,
                belts = m.IncomingBeltsInOrder().Select(b => b.GetJobIds().ToArray()).ToArray(),
                busy = 0.0,
                down = m.HealthState != MachineHealthState.Operational,
            }).ToArray();

            var agvs = pool.AllAGVs.Select(a =>
            {
                AGVController.SyncState s = a.GetSyncState();
                return new
                {
                    id = a.AgvId,
                    state = a.State.ToString(),
                    job = a.CurrentJobId,
                    pre_job = a.PreDispatchedJobId,
                    source = s.SourceMachineId,
                    target = s.TargetMachineId,
                    drop_pos = XZ(s.DropoffPos),
                    pos = XZ(a.transform.position),
                    yaw = a.transform.eulerAngles.y,
                    zone = a.CurrentZoneId,
                    route = s.RemainingRoute.ToArray(),
                    waiting = s.WaitingForZone,
                    at_pickup = s.AtPickupDock,
                    at_dropoff = s.AtDropoffDock,
                    pickup_timer = s.PickupTimer,
                    dropoff_timer = s.DropoffTimer,
                    picked_flag = a.PickedUpFlag,
                    delivered_flag = a.DeliveredFlag,
                    delivered_job = a.DeliveredJobId,
                    delivered_machine = a.DeliveredMachineId,
                    snap_penalty = s.SnapPenaltyRemaining,
                    broken = s.Broken,
                };
            }).ToArray();

            var snap = new JObject
            {
                ["schema"] = Schema,
                ["source"] = "unity",
                ["instance"] = config?.Name,
                ["seed"] = seed,
                ["seed_index"] = seedIndex,
                ["j"] = j,
                ["tick"] = tick,
                ["time"] = tick * TwinDt,
                ["sim_time"] = simTime,
                ["warmup_end"] = warmupEnd,
                ["t_sync"] = tSync,
                ["interval"] = Interval,
                ["exited"] = JArray.FromObject(exited),
                ["jobs"] = JArray.FromObject(live),
                ["machines"] = JArray.FromObject(machines),
                ["agvs"] = JArray.FromObject(agvs),
            };
            if (floorAndJobs)
            {
                var floor = JObject.FromObject(DesTwinExport.BuildFloor(config, layout, traffic, pool, preDispatchLead));
                if (config.PtimeRule != null)
                {
                    PtimeRuleParams pt = config.PtimeRule;
                    floor["ptime_rule"] = JObject.FromObject(new
                    {
                        alpha = pt.Alpha, shape = pt.Shape, tau = pt.Tau, reroute = pt.Reroute, avail = pt.Avail,
                    });
                }
                snap["floor"] = floor;
                snap["jobs_data"] = JObject.FromObject(DesTwinExport.BuildJobs(config, jobDefs, seed));
            }
            return snap.ToString(Formatting.None);
        }
    }
}
