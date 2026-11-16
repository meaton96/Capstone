using Unity.MLAgents;
using Unity.MLAgents.SideChannels;
using UnityEngine;

namespace Assets.Scripts.Simulation.Channels
{
    public class SideChannelRegistrar : MonoBehaviour
    {
        private EpisodeConfigChannel _configChannel;
        private EpisodeTelemetryChannel _telemetryChannel;
        private EpisodeSeedChannel _seedChannel;
        private DecisionViewChannel _viewChannel;   // Python rule mode only (-pyrules)
        private TwinSyncChannel _syncChannel;       // twin state snapshots only (-twinsync)

        private void Awake()
        {
            _configChannel = new EpisodeConfigChannel();
            _telemetryChannel = new EpisodeTelemetryChannel();
            _seedChannel = new EpisodeSeedChannel();

            SideChannelManager.RegisterSideChannel(_configChannel);
            SideChannelManager.RegisterSideChannel(_telemetryChannel);
            SideChannelManager.RegisterSideChannel(_seedChannel);

            if (PyRules.Enabled)
            {
                _viewChannel = new DecisionViewChannel();
                SideChannelManager.RegisterSideChannel(_viewChannel);
            }

            if (Logging.TwinStateExport.Enabled)
            {
                _syncChannel = new TwinSyncChannel();
                SideChannelManager.RegisterSideChannel(_syncChannel);
            }
        }

        private void OnDestroy()
        {
            SideChannelManager.UnregisterSideChannel(_configChannel);
            SideChannelManager.UnregisterSideChannel(_telemetryChannel);
            SideChannelManager.UnregisterSideChannel(_seedChannel);
            if (_viewChannel != null) SideChannelManager.UnregisterSideChannel(_viewChannel);
            if (_syncChannel != null) SideChannelManager.UnregisterSideChannel(_syncChannel);
        }
    }
}
