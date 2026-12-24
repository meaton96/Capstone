#if UNITY_EDITOR
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace Assets.Scripts.Editor
{
    /// @brief Builds the presentation demos as their own players (menu Capstone > Demo).
    ///
    /// @details Each build lists its scene explicitly, so Build Settings (which the linux_server build reads)
    /// and the project's player settings are left alone. Output goes to builds/demo/ (gitignored).
    /// The macOS build needs Unity Hub's "Mac Build Support (Mono)" module for this editor version; it is a
    /// universal (Apple silicon + Intel) app. Copied to a Mac it is quarantined: run `xattr -cr WhichAgv.app`.
    public static class DemoBuild
    {
        private const string WhichAgvScene = "Assets/Scenes/WhichAgvDemo.unity";

        [MenuItem("Capstone/Demo/Build Which AGV (macOS)")]
        public static void WhichAgvMac() => Build(BuildTarget.StandaloneOSX, "../builds/demo/macos/WhichAgv.app");

        [MenuItem("Capstone/Demo/Build Which AGV (Linux)")]
        public static void WhichAgvLinux() => Build(BuildTarget.StandaloneLinux64, "../builds/demo/linux/WhichAgv.x86_64");

        /// The race (demo/race/race.py): the full simulation scene as a graphical player. Its RaceDirector stays
        /// dormant unless the player is launched with -race, so it otherwise plays as the experiment player does.
        private const string RaceScene = "Assets/Scenes/SimulationGrid.unity";

        [MenuItem("Capstone/Demo/Build Race (macOS)")]
        public static void RaceMac() => Build(BuildTarget.StandaloneOSX, "../builds/demo/macos/Race.app", RaceScene);

        [MenuItem("Capstone/Demo/Build Race (Linux)")]
        public static void RaceLinux() => Build(BuildTarget.StandaloneLinux64, "../builds/demo/linux_race/Race.x86_64", RaceScene);

        /// The talk's intro video (demo/cinematic/): the same scene; its CinematicDirector stays dormant unless the
        /// player is launched with -cinematic. Its own folder, so the race build is left alone.
        [MenuItem("Capstone/Demo/Build Cinematic (Linux)")]
        public static void CinematicLinux() => Build(BuildTarget.StandaloneLinux64, "../builds/demo/linux_cinematic/Cinematic.x86_64", RaceScene);

        private static void Build(BuildTarget target, string outputPath, string scene = WhichAgvScene)
        {
            if (!BuildPipeline.IsBuildTargetSupported(BuildTargetGroup.Standalone, target))
            {
                Debug.LogError($"[DemoBuild] {target} is not installed for this editor. In Unity Hub: Installs > " +
                               $"{Application.unityVersion} > Add modules > " +
                               (target == BuildTarget.StandaloneOSX ? "Mac Build Support (Mono)." : "the matching build support."));
                return;
            }
            if (target == BuildTarget.StandaloneOSX)
                EditorUserBuildSettings.SetPlatformSettings(BuildPipeline.GetBuildTargetName(target), "Architecture", "x64ARM64");

            // Building for another target switches the editor to it; put back what the linux_server build expects.
            BuildTarget prevTarget = EditorUserBuildSettings.activeBuildTarget;
            StandaloneBuildSubtarget prevSubtarget = EditorUserBuildSettings.standaloneBuildSubtarget;

            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions
            {
                scenes = new[] { scene },
                locationPathName = outputPath,
                target = target,
                targetGroup = BuildTargetGroup.Standalone,
                // A normal (graphical) player. Without this the build inherits the editor's last subtarget,
                // which the linux_server build leaves at Server: no shaders, nothing drawn.
                subtarget = (int)StandaloneBuildSubtarget.Player,
                options = BuildOptions.None,
            });
            Debug.Log($"[DemoBuild] {report.summary.result} -> {Path.GetFullPath(outputPath)} " +
                      $"({report.summary.totalErrors} errors, {report.summary.totalTime})");

            EditorUserBuildSettings.standaloneBuildSubtarget = prevSubtarget;
            if (EditorUserBuildSettings.activeBuildTarget != prevTarget)
                EditorUserBuildSettings.SwitchActiveBuildTarget(BuildTargetGroup.Standalone, prevTarget);
            if (report.summary.result != BuildResult.Succeeded && Application.isBatchMode)
                EditorApplication.Exit(1);
        }
    }
}
#endif
