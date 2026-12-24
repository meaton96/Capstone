using System;
using System.Collections;
using System.Globalization;
using System.IO;
using Assets.Scripts.Simulation;
using Assets.Scripts.Simulation.AGV;
using Assets.Scripts.UI;
using TMPro;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;

namespace Assets.Scripts.Demo.Cinematic
{
    /// @brief Camera fly-through of the floor for the final talk's intro video (demo/cinematic/).
    ///
    /// @details Dormant unless the player is launched with @c -cinematic, so experiment and race runs never see it.
    /// The player then starts its own run through the start menu (layout D: 15 machines, 7 AGVs, the menu's
    /// defaults otherwise; no Python, the heuristic rule decides), runs a warm-up at full speed behind a black
    /// screen so the floor is busy, and plays one camera move: a keyframed fly-over, then a blend into following
    /// an AGV that is carrying a job. Visual only: it never touches a decision.
    ///
    /// The shot file (@c -cineshot path, JSON; demo/cinematic/shot.json) holds the run settings and the keyframes,
    /// so the move can be tuned without a rebuild. Two ways to record:
    ///  - live, for OBS: after the warm-up the player holds on black; Space rolls, R rolls again, Esc quits.
    ///  - @c -cinecapture dir: the camera renders off-screen at exactly @c -cinesize (default 1920x1080) times
    ///    @c -cinescale, one JPEG per frame at a fixed step of 1/@c -cinefps (default 60), then the player quits;
    ///    ffmpeg makes the video (demo/cinematic/run_cinematic.sh). Exact size and smooth on any machine.
    public class CinematicDirector : MonoBehaviour
    {
        [Serializable]
        private class Key
        {
            public float t;
            public float[] pos;
            public float[] look;
        }

        [Serializable]
        private class Shot
        {
            public int jobs = 60, machinesPerType = 3, agvs = 7, seed = 42;
            public float warmupSimSeconds = 600f;   // sim time run behind black before the camera rolls
            public float speed = 4f;                // time scale while rolling
            public float fov = 50f;
            public float fadeIn = 1f, fadeOut = 1f;
            public float followAt = 21f, followBlend = 3f, followFor = 10f;
            public float[] followOffset = { 0f, 3.5f, -6.5f };
            public float followDamping = 0.35f;     // SmoothDamp time (real seconds) of the follow camera
            public float followTurnDamping = 1.2f;  // ... of its heading, so an AGV's turn is a slow swing
            public float easeFraction = 0.15f;      // share of the path spent speeding up (and slowing down)
            public Key[] keys;
        }

        private enum Stage { Starting, Warmup, Waiting, Rolling, Done }

        private Stage stage = Stage.Starting;
        private Shot shot;
        private string captureDir;
        private int captureFps = 60, captureScale = 1, width = 1920, height = 1080, frameIndex;
        private float clock;

        private Camera cam;
        private bool camReady;
        private RenderTexture rt;
        private Texture2D readback;

        private Image black;
        private TextMeshProUGUI hint;

        private AGVController target;
        private Vector3 followPos, followVel, lookPos, lookVel;
        private float followYaw, followYawVel;

        /// @brief Creates the director in a player launched with -cinematic; no scene holds one.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Boot()
        {
            if (Array.IndexOf(Environment.GetCommandLineArgs(), "-cinematic") < 0) return;
            if (FindFirstObjectByType<CinematicDirector>() != null) return;
            var go = new GameObject("CinematicDirector");
            DontDestroyOnLoad(go);
            go.AddComponent<CinematicDirector>();
        }

        private static string Arg(string[] a, string key, string fallback)
        {
            int i = Array.IndexOf(a, key);
            return i >= 0 && i + 1 < a.Length ? a[i + 1] : fallback;
        }

        private IEnumerator Start()
        {
            string[] a = Environment.GetCommandLineArgs();
            shot = LoadShot(Arg(a, "-cineshot", null));
            captureDir = Arg(a, "-cinecapture", null);
            if (int.TryParse(Arg(a, "-cinefps", ""), out int fps) && fps > 0) captureFps = fps;
            if (int.TryParse(Arg(a, "-cinescale", ""), out int sc) && sc > 0) captureScale = sc;
            string[] size = Arg(a, "-cinesize", "1920x1080").Split('x');
            if (size.Length == 2 && int.TryParse(size[0], out int w) && int.TryParse(size[1], out int h))
            {
                width = w;
                height = h;
            }
            if (captureDir != null) Directory.CreateDirectory(captureDir);

            Application.runInBackground = true;
            Application.targetFrameRate = 60;
            QualitySettings.SetQualityLevel(QualitySettings.names.Length - 1, true);
            if (UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline is
                UnityEngine.Rendering.Universal.UniversalRenderPipelineAsset urp)
                urp.renderScale = 1f;
            // Live (OBS) mode records the window itself: make it exactly the video size.
            if (captureDir == null) Screen.SetResolution(width, height, FullScreenMode.Windowed);
            BuildOverlay();
            SetBlack(1f);

            yield return null; // let the start menu initialise its fields first
            var menu = FindFirstObjectByType<SimulationMenuUI>();
            if (menu == null)
            {
                Debug.LogError("[Cinematic] No SimulationMenuUI in the scene; cannot start a run.");
                yield break;
            }
            menu.AutoStart(shot.jobs, shot.machinesPerType, shot.agvs, shot.seed);
            stage = Stage.Warmup;
            Debug.Log($"[Cinematic] run started: {shot.jobs} jobs, {shot.machinesPerType} machines per type, " +
                      $"{shot.agvs} AGVs; warm-up {shot.warmupSimSeconds} sim-s; " +
                      (captureDir != null ? $"capturing {width * captureScale}x{height * captureScale} at {captureFps} fps to {captureDir}"
                                          : $"live, window {Screen.width}x{Screen.height}"));
        }

        private void Update()
        {
            var kb = Keyboard.current;
            if (kb != null && kb.escapeKey.wasPressedThisFrame)
            {
                Application.Quit();
                return;
            }
            if (Time.frameCount % 30 == 0) HideOldUi();

            var orch = FactoryOrchestrator.Instance;
            switch (stage)
            {
                case Stage.Warmup:
                    Time.captureFramerate = 0;
                    Time.timeScale = 100f;
                    if (orch != null && orch.IsEpisodeActive && orch.SimTime >= shot.warmupSimSeconds)
                    {
                        Time.timeScale = 0f; // hold the floor until the roll
                        stage = Stage.Waiting;
                        if (captureDir != null) Roll();
                        else hint.gameObject.SetActive(true);
                    }
                    break;
                case Stage.Waiting:
                    Time.timeScale = 0f;
                    if (kb != null && kb.spaceKey.wasPressedThisFrame) Roll();
                    break;
                case Stage.Rolling:
                case Stage.Done:
                    Time.timeScale = shot.speed;
                    if (captureDir == null && kb != null && kb.rKey.wasPressedThisFrame) Roll();
                    break;
            }
        }

        private void Roll()
        {
            clock = 0f;
            target = null;
            stage = Stage.Rolling;
            hint.gameObject.SetActive(false);
            if (captureDir != null && rt == null)
            {
                int w = width * captureScale, h = height * captureScale;
                rt = new RenderTexture(w, h, 24, RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
                readback = new Texture2D(w, h, TextureFormat.RGB24, false);
                if (cam != null) cam.targetTexture = rt;
                Time.captureFramerate = captureFps;
                StartCoroutine(CaptureLoop());
            }
        }

        private void LateUpdate()
        {
            if (cam == null) cam = Camera.main;
            if (cam == null || shot == null) return;
            if (!camReady)
            {
                foreach (var mb in cam.GetComponents<MonoBehaviour>())
                    if (mb.GetType().Name is "OrbitCamera" or "CameraController" or "AGVFollowCamera") mb.enabled = false;
                cam.fieldOfView = shot.fov;
                if (rt != null) cam.targetTexture = rt;
                camReady = true;
            }

            if (stage != Stage.Rolling && stage != Stage.Done)
            {
                SamplePath(0f, out Vector3 p0, out Vector3 l0);
                cam.transform.position = p0;
                cam.transform.LookAt(l0);
                return;
            }

            float dt = captureDir != null ? 1f / captureFps : Time.unscaledDeltaTime;
            clock += dt;
            Pose(clock, dt);

            float end = shot.followAt + shot.followBlend + shot.followFor;
            float alpha = shot.fadeIn > 0f ? 1f - Mathf.Clamp01(clock / shot.fadeIn) : 0f;
            if (clock > end) alpha = shot.fadeOut > 0f ? Mathf.Clamp01((clock - end) / shot.fadeOut) : 1f;
            SetBlack(alpha);
            if (stage == Stage.Rolling && clock >= end + shot.fadeOut) stage = Stage.Done;
        }

        /// @brief Camera pose at roll time t: the eased keyframe path, blended into a damped follow of one AGV.
        private void Pose(float t, float dt)
        {
            float pathEnd = shot.keys[shot.keys.Length - 1].t;
            float s = pathEnd > 0f ? Mathf.Clamp01(t / pathEnd) : 1f;
            SamplePath(Ease(s, shot.easeFraction) * pathEnd, out Vector3 pathPos, out Vector3 pathLook);

            Vector3 pos = pathPos, look = pathLook;
            if (t >= shot.followAt)
            {
                if (target == null) PickTarget(pathLook);
                if (target != null)
                {
                    Vector3 agv = target.transform.position;
                    Vector3 offset = new Vector3(shot.followOffset[0], shot.followOffset[1], shot.followOffset[2]);
                    followYaw = Mathf.SmoothDampAngle(followYaw, target.transform.eulerAngles.y, ref followYawVel,
                                                      shot.followTurnDamping, Mathf.Infinity, dt);
                    Vector3 wantPos = agv + Quaternion.Euler(0f, followYaw, 0f) * offset;
                    Vector3 wantLook = agv + Vector3.up * 1.0f;
                    followPos = Vector3.SmoothDamp(followPos, wantPos, ref followVel, shot.followDamping, Mathf.Infinity, dt);
                    lookPos = Vector3.SmoothDamp(lookPos, wantLook, ref lookVel, shot.followDamping * 0.5f, Mathf.Infinity, dt);
                    float u = shot.followBlend > 0f ? Mathf.Clamp01((t - shot.followAt) / shot.followBlend) : 1f;
                    float wgt = u * u * (3f - 2f * u);
                    pos = Vector3.Lerp(pathPos, followPos, wgt);
                    look = Vector3.Lerp(pathLook, lookPos, wgt);
                }
            }
            cam.transform.position = pos;
            cam.transform.LookAt(look);
        }

        /// @brief Follows the AGV nearest the shot's focus, preferring one carrying a job, then one fetching one.
        private void PickTarget(Vector3 focus)
        {
            var pool = FindFirstObjectByType<AGVPool>();
            if (pool == null || pool.AllAGVs == null || pool.AllAGVs.Count == 0) return;
            AGVController best = null;
            float bestScore = float.MaxValue;
            foreach (var agv in pool.AllAGVs)
            {
                if (agv == null) continue;
                float penalty = agv.State switch
                {
                    AGVState.MovingToDropoff => 0f,
                    AGVState.MovingToPickup => 25f,
                    AGVState.MovingToPrePickup => 25f,
                    _ => 1000f,
                };
                float score = Vector3.Distance(agv.transform.position, focus) + penalty;
                if (score < bestScore)
                {
                    bestScore = score;
                    best = agv;
                }
            }
            target = best;
            if (target == null) return;
            Vector3 agvPos = target.transform.position;
            Vector3 offset = new Vector3(shot.followOffset[0], shot.followOffset[1], shot.followOffset[2]);
            followYaw = target.transform.eulerAngles.y;
            followYawVel = 0f;
            followPos = agvPos + Quaternion.Euler(0f, followYaw, 0f) * offset;
            lookPos = agvPos + Vector3.up * 1.0f;
            followVel = lookVel = Vector3.zero;
            Debug.Log($"[Cinematic] following {target.name} ({target.State})");
        }

        /// @brief Catmull-Rom through the keyframes (positions and look targets), clamped at both ends.
        private void SamplePath(float t, out Vector3 pos, out Vector3 look)
        {
            Key[] k = shot.keys;
            if (k.Length == 1 || t <= k[0].t)
            {
                pos = V(k[0].pos);
                look = V(k[0].look);
                return;
            }
            int i = 0;
            while (i < k.Length - 2 && t > k[i + 1].t) i++;
            float span = Mathf.Max(1e-4f, k[i + 1].t - k[i].t);
            float u = Mathf.Clamp01((t - k[i].t) / span);
            Key a = k[Mathf.Max(i - 1, 0)], b = k[i], c = k[i + 1], d = k[Mathf.Min(i + 2, k.Length - 1)];
            pos = CatmullRom(V(a.pos), V(b.pos), V(c.pos), V(d.pos), u);
            look = CatmullRom(V(a.look), V(b.look), V(c.look), V(d.look), u);
        }

        private static Vector3 V(float[] f) => new Vector3(f[0], f[1], f[2]);

        /// @brief Trapezoidal velocity profile: accelerate over the first r of the path, cruise, slow over the last r.
        private static float Ease(float s, float r)
        {
            r = Mathf.Clamp(r, 0.001f, 0.5f);
            float k = 2f * r * (1f - r);
            if (s < r) return s * s / k;
            if (s > 1f - r) return 1f - (1f - s) * (1f - s) / k;
            return (s - r / 2f) / (1f - r);
        }

        private static Vector3 CatmullRom(Vector3 p0, Vector3 p1, Vector3 p2, Vector3 p3, float u)
        {
            float u2 = u * u, u3 = u2 * u;
            return 0.5f * (2f * p1 + (p2 - p0) * u + (2f * p0 - 5f * p1 + 4f * p2 - p3) * u2 +
                           (3f * p1 - p0 - 3f * p2 + p3) * u3);
        }

        private IEnumerator CaptureLoop()
        {
            var wait = new WaitForEndOfFrame();
            while (true)
            {
                yield return wait;
                var prev = RenderTexture.active;
                RenderTexture.active = rt;
                readback.ReadPixels(new Rect(0, 0, rt.width, rt.height), 0, 0, false);
                RenderTexture.active = prev;
                File.WriteAllBytes(Path.Combine(captureDir, $"f{frameIndex:D5}.jpg"), readback.EncodeToJPG(95));
                frameIndex++;
                if (stage == Stage.Done)
                {
                    Debug.Log($"[Cinematic] wrote {frameIndex} frames to {captureDir}");
                    Application.Quit();
                    yield break;
                }
            }
        }

        private Shot LoadShot(string path)
        {
            Shot s = null;
            if (!string.IsNullOrEmpty(path))
            {
                try
                {
                    s = JsonUtility.FromJson<Shot>(File.ReadAllText(path));
                    Debug.Log($"[Cinematic] shot file {path}");
                }
                catch (Exception e)
                {
                    Debug.LogError($"[Cinematic] could not read {path}: {e.Message}; using the built-in shot.");
                }
            }
            s ??= new Shot();
            if (s.keys == null || s.keys.Length == 0)
                s.keys = new[]
                {
                    new Key { t = 0f, pos = new[] { -34f, 30f, -44f }, look = new[] { 0f, 0f, 0f } },
                    new Key { t = 7f, pos = new[] { -22f, 18f, -32f }, look = new[] { -2f, 0f, -4f } },
                    new Key { t = 13f, pos = new[] { -4f, 9f, -27f }, look = new[] { 0f, 1f, -10f } },
                    new Key { t = 19f, pos = new[] { 11f, 6f, -16f }, look = new[] { 2f, 1f, 0f } },
                    new Key { t = 24f, pos = new[] { 14f, 7f, -2f }, look = new[] { 0f, 1f, 6f } },
                };
            if (s.followOffset == null || s.followOffset.Length != 3) s.followOffset = new[] { 0f, 3.5f, -6.5f };
            return s;
        }

        /// @brief Full-screen black for the warm-up and the fades, and the key hint shown while holding (live mode).
        private void BuildOverlay()
        {
            var go = new GameObject("CinematicOverlay");
            DontDestroyOnLoad(go);
            var canvas = go.AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 32000;
            go.AddComponent<CanvasScaler>();

            var img = new GameObject("Black").AddComponent<Image>();
            img.transform.SetParent(go.transform, false);
            img.color = Color.black;
            img.raycastTarget = false;
            var r = img.rectTransform;
            r.anchorMin = Vector2.zero;
            r.anchorMax = Vector2.one;
            r.offsetMin = r.offsetMax = Vector2.zero;
            black = img;

            hint = new GameObject("Hint").AddComponent<TextMeshProUGUI>();
            hint.transform.SetParent(go.transform, false);
            hint.text = "Space: roll    R: roll again    Esc: quit";
            hint.fontSize = 18;
            hint.color = new Color(1f, 1f, 1f, 0.45f);
            hint.alignment = TextAlignmentOptions.Bottom;
            var hr = hint.rectTransform;
            hr.anchorMin = new Vector2(0f, 0f);
            hr.anchorMax = new Vector2(1f, 0f);
            hr.pivot = new Vector2(0.5f, 0f);
            hr.anchoredPosition = new Vector2(0f, 24f);
            hr.sizeDelta = new Vector2(0f, 40f);
            hint.gameObject.SetActive(false);
        }

        private void SetBlack(float alpha)
        {
            if (black != null) black.color = new Color(0f, 0f, 0f, alpha);
        }

        /// @brief The simulation's own HUD and start menu.
        private static void HideOldUi()
        {
            foreach (var n in new[] { "HUD", "StartMenu" })
            {
                var go = GameObject.Find(n);
                if (go != null && go.TryGetComponent(out Canvas c) && c.enabled) c.enabled = false;
            }
        }

        private void OnDestroy()
        {
            if (rt != null) rt.Release();
        }
    }
}
