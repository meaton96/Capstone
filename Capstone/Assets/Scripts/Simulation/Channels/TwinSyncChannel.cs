using System;
using Unity.MLAgents.SideChannels;

namespace Assets.Scripts.Simulation.Channels
{
    /// <summary>
    /// Unity -> Python: twin state snapshots (des_state/1 JSON) at the re-plan boundaries (2026-11-16, twin-sync-poc;
    /// Logging.TwinStateExport). Registered only with "-twinsync &lt;seconds&gt;". ML-Agents sends queued side-channel
    /// messages with the next step, so a snapshot taken at a boundary tick reaches Python with the first decision
    /// request at or after it (env/channels/channels.py TwinSyncChannel). Python never sends on this channel.
    /// </summary>
    public class TwinSyncChannel : SideChannel
    {
        public static readonly Guid ChannelGuid = new Guid("7b3e9f21-5c4d-4e8a-b1f6-2d9c0a7e4b53");

        public static TwinSyncChannel Instance { get; private set; }

        public TwinSyncChannel()
        {
            Instance = this;
            ChannelId = ChannelGuid;
        }

        protected override void OnMessageReceived(IncomingMessage msg) { }

        public void SendSnapshot(string json)
        {
            using (var msg = new OutgoingMessage())
            {
                msg.WriteString(json);
                QueueMessageToSend(msg);
            }
        }
    }
}
