using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;

namespace Assets.Scripts.Demo.WhichAgv
{
    /// @brief The "Which AGV?" decision as an ML-Agents agent: one decision per episode (a contextual bandit).
    ///
    /// @details Behavior name @c WhichAgv. Observation (10): which of the 6 machines has the job (one-hot) and
    /// where A and B wait (x, z / 10). Action: one discrete branch of 2 (0 = A, 1 = B). Reward: minus the
    /// chosen AGV's route length / 60 m, given at once, then the episode ends. Requests its own decisions
    /// (no DecisionRequester): the arena asks when a job appears. Heuristic (no trainer, no model): a coin
    /// flip, i.e. an untrained policy.
    public class WhichAgvAgent : Agent
    {
        public const string BehaviorName = "WhichAgv";
        public const int ObservationSize = WhichAgvArena.StationCount + 4;

        public WhichAgvArena Arena { get; set; }

        public override void CollectObservations(VectorSensor sensor) => Arena.WriteObservations(sensor);

        public override void OnActionReceived(ActionBuffers actions)
        {
            SetReward(Arena.Choose(actions.DiscreteActions[0]));
            EndEpisode();
        }

        public override void Heuristic(in ActionBuffers actionsOut)
        {
            var d = actionsOut.DiscreteActions;
            d[0] = Random.value < 0.5f ? 0 : 1;
        }
    }
}
