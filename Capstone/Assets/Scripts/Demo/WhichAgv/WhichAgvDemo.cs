using System;
using System.Collections.Generic;
using TMPro;
using Unity.Barracuda;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Policies;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
using UnityEngine.UI;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace Assets.Scripts.Demo.WhichAgv
{
    /// @brief Live-learning demo: PPO learns which of two AGVs to send for a job, on a small one-way floor.
    ///
    /// @details Builds one large "hero" floor the audience watches and a grid of background copies that
    /// learn alongside it (all share one policy, behavior @c WhichAgv), plus the panel on the right: a bar
    /// chart of short vs long routes over the last @ref window picks, starting near 50/50 and moving to
    /// ~100/0 as PPO learns. Train with @c mlagents-learn (see demo/whichagv/README.md); without a trainer
    /// the agents flip coins.
    ///
    /// Keys: Space pause, Up/Down speed, H panel, M copies view, R reset the chart and clock, F fullscreen,
    /// P trained policy on/off (only without a trainer).
    /// Command line: @c -arenas N (floors incl. the hero, default 16), @c -demospeed X (time scale, default 2).
    public class WhichAgvDemo : MonoBehaviour
    {
        [SerializeField] private FactoryArt art;

        [Tooltip("Trained policy (exported by mlagents-learn), used when the demo runs without a trainer and " +
                 "'pretrained' is on: P key or -pretrained. A fallback if Python is unavailable.")]
        [SerializeField] private NNModel trainedModel;
        [SerializeField] private bool pretrained;

        [Header("Demo")]
        [Tooltip("Floors, including the one shown large. The others learn in the background (minimap).")]
        [SerializeField, Min(1)] private int arenas = 16;
        [Tooltip("Time scale. Training speed scales with it.")]
        [SerializeField] private float demoSpeed = 2f;
        [SerializeField] private float heroAgvSpeed = 4f;
        [SerializeField] private float copyAgvSpeed = 12f;
        [Tooltip("Background copies run their non-driving phases (part coming out, handoff, reset) this much faster.")]
        [SerializeField] private float copyPace = 0.35f;
        [Tooltip("Debug: pause when the big floor's next handoff reaches this fraction (0 = off). For screenshots.")]
        [Range(0f, 1f)] public float pauseAtHandoff = 0f;
        /// @brief Pauses the demo (Space resumes).
        public void Pause() => paused = true;

        [Tooltip("The chart shows the share of short routes over this many most recent picks.")]
        [SerializeField, Min(10)] private int window = 80;

        // Palette (Kenney kit colours).
        public static readonly Color FloorColor = new Color(0.30f, 0.32f, 0.38f);
        public static readonly Color LaneColor = new Color(0.40f, 0.43f, 0.51f);
        public static readonly Color Good = new Color(0.38f, 0.80f, 0.55f);
        public static readonly Color Bad = new Color(0.90f, 0.36f, 0.33f);
        public static readonly Color Faint = new Color(0.62f, 0.64f, 0.75f);
        public static readonly Color Highlight = new Color(1f, 0.80f, 0.30f);
        private static readonly Color Background = new Color(0.15f, 0.15f, 0.2f);

        public FactoryArt Art => art;
        public Camera HeroCamera { get; private set; }

        private readonly List<WhichAgvArena> floors = new();
        private readonly List<WhichAgvAgent> agents = new();
        private readonly Queue<bool> recent = new();
        private int picks, recentShort;
        private float clockStart = -1f;
        private bool paused, panelOn = true, minimapOn = true;
        private Camera minimap;

        // HUD
        private Canvas canvas;
        private RectTransform barShort, barLong;
        private TextMeshProUGUI pctShort, pctLong, stats, speedLabel, minimapCaption, subtitle;
        private float shownShort = 0.5f;
        private const float BarMax = 290f, BarBase = 66f, BarX = 92f, BarWidth = 124f;
        private static readonly Rect MinimapRect = new Rect(0.715f, 0.03f, 0.27f, 0.27f);

        // ── Setup ────────────────────────────────────────────────────────────

        private void Awake()
        {
            string[] args = Environment.GetCommandLineArgs();
            if (Array.IndexOf(args, "-pretrained") >= 0) pretrained = true;
            for (int i = 0; i < args.Length - 1; i++)
            {
                if (args[i] == "-arenas" && int.TryParse(args[i + 1], out int n)) arenas = Mathf.Max(1, n);
                if (args[i] == "-demospeed" && float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                        System.Globalization.CultureInfo.InvariantCulture, out float s)) demoSpeed = Mathf.Clamp(s, 0.1f, 20f);
            }
        }

        private void Start()
        {
            Application.targetFrameRate = 60;
            Application.runInBackground = true;   // keep learning while the slides have focus
            if (art == null || !art.IsComplete)
            {
                Debug.LogError("[WhichAgv] The LowPoly Factory packs are missing (Asset Store content, not in git). " +
                               "Install them into Capstone/Assets/ and reopen the scene.");
                enabled = false;
                return;
            }
            FactoryKit.Init(art);
            SceneLook();

            int cols = Mathf.Max(1, Mathf.CeilToInt(Mathf.Sqrt(arenas - 1)));
            for (int i = 0; i < arenas; i++)
            {
                Vector3 at = i == 0 ? Vector3.zero : new Vector3(60f + ((i - 1) % cols) * 20f, 0f, ((i - 1) / cols) * 18f);
                floors.Add(MakeFloor(i, at));
            }

            Cameras(cols, Mathf.CeilToInt((arenas - 1) / (float)cols));
            BuildHud();
        }

        private WhichAgvArena MakeFloor(int index, Vector3 position)
        {
            var go = new GameObject(index == 0 ? "Floor_Hero" : $"Floor_{index:00}");
            go.SetActive(false);   // configure the behavior before the Agent initialises
            go.transform.position = position;

            var bp = go.AddComponent<BehaviorParameters>();
            bp.BehaviorName = WhichAgvAgent.BehaviorName;
            bp.BrainParameters.VectorObservationSize = WhichAgvAgent.ObservationSize;
            bp.BrainParameters.ActionSpec = ActionSpec.MakeDiscrete(2);
            bp.BehaviorType = BehaviorType.Default;
            if (pretrained && trainedModel != null) bp.Model = trainedModel;   // used only when no trainer connects

            var agent = go.AddComponent<WhichAgvAgent>();
            var arena = go.AddComponent<WhichAgvArena>();
            agent.Arena = arena;
            agents.Add(agent);
            go.SetActive(true);   // build while active: TextMeshPro needs its Awake before styling
            bool hero = index == 0;
            arena.Build(this, agent, hero, hero ? heroAgvSpeed : copyAgvSpeed, hero ? 1f : copyPace);
            return arena;
        }

        private void Cameras(int cols, int rows)
        {
            HeroCamera = Camera.main;
            if (HeroCamera == null)
            {
                HeroCamera = new GameObject("Main Camera").AddComponent<Camera>();
                HeroCamera.tag = "MainCamera";
            }
            HeroCamera.rect = new Rect(0f, 0f, 0.7f, 1f);
            HeroCamera.fieldOfView = 40f;
            HeroCamera.transform.position = new Vector3(0.6f, 17.5f, -14.5f);
            HeroCamera.transform.LookAt(new Vector3(0.6f, 0f, -0.6f));
            Dress(HeroCamera);

            if (arenas <= 1) { minimapOn = false; return; }
            minimap = new GameObject("Copies Camera").AddComponent<Camera>();
            minimap.orthographic = true;
            minimap.rect = MinimapRect;
            minimap.depth = HeroCamera.depth + 1;
            minimap.transform.rotation = Quaternion.Euler(90f, 0f, 0f);
            float w = cols * 20f, h = rows * 18f;
            minimap.transform.position = new Vector3(60f + (cols - 1) * 10f + 0.5f, 60f, (rows - 1) * 9f);
            float aspect = MinimapRect.width * Screen.width / Mathf.Max(1f, MinimapRect.height * Screen.height);
            minimap.orthographicSize = Mathf.Max(h / 2f, w / 2f / aspect) * 1.02f;
            minimap.nearClipPlane = 1f;
            minimap.farClipPlane = 100f;
            Dress(minimap);
        }

        private static void Dress(Camera cam)
        {
            cam.clearFlags = CameraClearFlags.SolidColor;
            cam.backgroundColor = Background;
            if (!cam.TryGetComponent(out UniversalAdditionalCameraData urp))
                urp = cam.gameObject.AddComponent<UniversalAdditionalCameraData>();
            urp.renderPostProcessing = true;
        }

        private void SceneLook()
        {
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.62f, 0.62f, 0.75f);
            RenderSettings.ambientEquatorColor = new Color(0.45f, 0.45f, 0.55f);
            RenderSettings.ambientGroundColor = new Color(0.25f, 0.25f, 0.3f);
            RenderSettings.fog = false;

            Light sun = null;
            foreach (var l in FindObjectsByType<Light>(FindObjectsSortMode.None)) if (l.type == LightType.Directional) sun = l;
            if (sun == null) sun = new GameObject("Sun").AddComponent<Light>();
            sun.type = LightType.Directional;
            sun.transform.rotation = Quaternion.Euler(52f, -30f, 0f);
            sun.shadows = LightShadows.Soft;
            sun.shadowStrength = 0.55f;
            sun.intensity = 1.1f;
            sun.color = new Color(1f, 0.96f, 0.9f);

            var volume = gameObject.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.profile = ScriptableObject.CreateInstance<VolumeProfile>();
            var bloom = volume.profile.Add<Bloom>(true);
            bloom.threshold.Override(1.0f);
            bloom.intensity.Override(1.2f);
            bloom.scatter.Override(0.6f);
            volume.profile.Add<Vignette>(true).intensity.Override(0.2f);
        }

        // ── Rounds and the tally ─────────────────────────────────────────────

        /// @brief The machine whose output belt gets the next job (uniform over the six).
        public int NextStation() => UnityEngine.Random.Range(0, WhichAgvArena.StationCount);

        /// @brief Counts one pick (any floor) towards the chart.
        public void RecordPick(WhichAgvArena floor, bool shortPick)
        {
            if (clockStart < 0f) clockStart = Time.unscaledTime;
            picks++;
            recent.Enqueue(shortPick);
            if (shortPick) recentShort++;
            while (recent.Count > window)
                if (recent.Dequeue()) recentShort--;
        }

        /// @brief A double-sided glowing material for route lines.
        public static Material LineMaterial(Color c)
        {
            if (lineMats.TryGetValue(c, out var m) && m != null) return m;
            m = new Material(FactoryKit.Flat(c, 0.45f)) { name = "RouteLine_" + ColorUtility.ToHtmlStringRGB(c) };
            m.SetFloat("_Cull", (float)CullMode.Off);
            lineMats[c] = m;
            return m;
        }
        private static readonly Dictionary<Color, Material> lineMats = new();

        // ── Per frame ────────────────────────────────────────────────────────

        private void Update()
        {
            if (canvas == null) return;   // Start failed; its exception is in the log
            var kb = Keyboard.current;
            if (kb != null)
            {
                if (kb.spaceKey.wasPressedThisFrame) paused = !paused;
                if (kb.upArrowKey.wasPressedThisFrame) demoSpeed = Mathf.Min(16f, demoSpeed * 1.5f);
                if (kb.downArrowKey.wasPressedThisFrame) demoSpeed = Mathf.Max(0.25f, demoSpeed / 1.5f);
                if (kb.hKey.wasPressedThisFrame) { panelOn = !panelOn; canvas.enabled = panelOn; }
                if (kb.mKey.wasPressedThisFrame && minimap != null) minimapOn = !minimapOn;
                if (kb.pKey.wasPressedThisFrame && trainedModel != null) SetPretrained(!pretrained);
                if (kb.fKey.wasPressedThisFrame)
                    Screen.fullScreenMode = Screen.fullScreenMode == FullScreenMode.Windowed
                        ? FullScreenMode.FullScreenWindow : FullScreenMode.Windowed;
                if (kb.rKey.wasPressedThisFrame) { recent.Clear(); recentShort = 0; picks = 0; clockStart = -1f; shownShort = 0.5f; }
            }
            // When the trainer connects it sets its own time scale and a 60 fps capture frame rate, which ties
            // sim time to the frame count: at 10 fps (an editor in the background, or a slow laptop) the
            // demo then runs at a sixth of the speed. Keep sim time on the wall clock instead, and step physics
            // (the only thing that talks to Python) every 0.1 s: the demo has no physics, and fewer exchanges
            // keep the frame rate up. Decisions wait at most one step (0.05 s at speed 2).
            Time.timeScale = paused ? 0f : demoSpeed;
            Time.captureFramerate = 0;
            Time.fixedDeltaTime = 0.1f;
            Application.targetFrameRate = 60;
            if (minimap != null) minimap.enabled = minimapOn && panelOn;
            HeroCamera.rect = panelOn ? new Rect(0f, 0f, 0.7f, 1f) : new Rect(0f, 0f, 1f, 1f);
            UpdateHud();

            // Progress line every 5 s of wall-clock time (Editor console / Player.log), for timing rehearsals.
            if (clockStart >= 0f && Time.unscaledTime >= nextLog)
            {
                nextLog = Time.unscaledTime + 5f;
                float secs = Time.unscaledTime - clockStart;
                float share = recent.Count > 0 ? 100f * recentShort / recent.Count : 50f;
                Debug.Log($"[WhichAgv] t={secs:0}s picks={picks} short(last {recent.Count})={share:0}% speed={demoSpeed:0.##}");
            }
        }
        private float nextLog;

        // ── HUD ──────────────────────────────────────────────────────────────

        private void BuildHud()
        {
            canvas = new GameObject("Panel").AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 10;
            var scaler = canvas.gameObject.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(1920f, 1080f);
            scaler.matchWidthOrHeight = 0.5f;
            var root = (RectTransform)canvas.transform;

            // Right-hand panel, 30% of the width.
            var panel = Box(root, "Panel", new Color(0.11f, 0.11f, 0.15f, 0.96f));
            Anchor(panel, new Vector2(0.7f, 0f), new Vector2(1f, 1f), Vector2.zero, Vector2.zero);

            var title = Label(panel, "Which AGV goes?", 50, Color.white, TextAlignmentOptions.Left, FontStyles.Bold);
            Top(title, 40f, 34f, 64f);
            var sub = subtitle = Label(panel, "PPO, learning live.  Reward = − metres driven.", 24, new Color(0.7f, 0.72f, 0.82f), TextAlignmentOptions.Left);
            Top(sub, 40f, 104f, 34f);

            // Bar chart.
            var chart = Box(panel, "Chart", new Color(1f, 1f, 1f, 0.035f));
            Top(chart, 40f, 160f, 430f);
            barShort = Bar(chart, -BarX, BarBase, Good, "Short route", out pctShort);
            barLong = Bar(chart, BarX, BarBase, Bad, "Long route", out pctLong);
            var half = Box(chart, "Half", new Color(1f, 1f, 1f, 0.4f));
            half.anchorMin = half.anchorMax = new Vector2(0.5f, 0f);
            half.sizeDelta = new Vector2(2f * BarX + BarWidth + 30f, 2f);
            half.anchoredPosition = new Vector2(0f, BarBase + BarMax / 2f);
            var halfLabel = Label(chart, "50%\ncoin flip", 17, new Color(1f, 1f, 1f, 0.65f), TextAlignmentOptions.Right);
            halfLabel.rectTransform.anchorMin = halfLabel.rectTransform.anchorMax = new Vector2(1f, 0f);
            halfLabel.rectTransform.pivot = new Vector2(1f, 0.5f);
            halfLabel.rectTransform.sizeDelta = new Vector2(90f, 50f);
            halfLabel.rectTransform.anchoredPosition = new Vector2(-10f, BarBase + BarMax / 2f);

            stats = Label(panel, "", 26, Color.white, TextAlignmentOptions.Left);
            Top(stats, 40f, 602f, 36f);
            var note = Label(panel,
                "Long route: the AGV has to go the long way round the one-way loop. " +
                "Sending whichever AGV looks closer is right only half the time, like the coin flip.",
                17, new Color(0.7f, 0.72f, 0.82f), TextAlignmentOptions.TopLeft);
            note.textWrappingMode = TextWrappingModes.Normal;
            Top(note, 40f, 642f, 66f);

            if (arenas > 1)
            {
                minimapCaption = Label(panel, $"{arenas - 1} more copies learning at the same time", 18, new Color(0.7f, 0.72f, 0.82f), TextAlignmentOptions.Left);
                minimapCaption.rectTransform.anchorMin = new Vector2(0f, 0f);
                minimapCaption.rectTransform.anchorMax = new Vector2(1f, 0f);
                minimapCaption.rectTransform.pivot = new Vector2(0f, 0f);
                minimapCaption.rectTransform.offsetMin = new Vector2(40f, (MinimapRect.yMax + 0.005f) * 1080f);
                minimapCaption.rectTransform.offsetMax = new Vector2(-40f, (MinimapRect.yMax + 0.005f) * 1080f + 28f);
            }

            // Legend over the floor view, bottom left.
            var legend = Box(root, "Legend", new Color(0.11f, 0.11f, 0.15f, 0.8f));
            Anchor(legend, Vector2.zero, Vector2.zero, new Vector2(24f, 24f), new Vector2(24f + 560f, 24f + 54f));
            var legendText = Label(legend,
                $"<color=#{ColorUtility.ToHtmlStringRGB(FactoryKit.Teal)}><b>A</b></color> and " +
                $"<color=#FF9E45><b>B</b></color> wait in their bays.   " +
                $"<color=#{ColorUtility.ToHtmlStringRGB(Highlight)}>▲</color> arrows: one-way lanes", 20, Color.white, TextAlignmentOptions.Left);
            Anchor(legendText.rectTransform, Vector2.zero, Vector2.one, new Vector2(16f, 0f), new Vector2(-12f, 0f));

            speedLabel = Label(root, "", 22, new Color(1f, 1f, 1f, 0.7f), TextAlignmentOptions.Left);
            Anchor(speedLabel.rectTransform, new Vector2(0f, 1f), new Vector2(0f, 1f), new Vector2(24f, -60f), new Vector2(400f, -20f));
        }

        /// @brief Switches between the trained model and none (coin flips). A connected trainer overrides both.
        private void SetPretrained(bool on)
        {
            pretrained = on;
            foreach (var a in agents) a.SetModel(WhichAgvAgent.BehaviorName, on ? trainedModel : null, InferenceDevice.CPU);
            foreach (var f in floors) f.RerequestIfDeciding();
        }

        private void UpdateHud()
        {
            bool live = Academy.IsInitialized && Academy.Instance.IsCommunicatorOn;
            subtitle.text = live ? "PPO, learning live.  Reward = \u2212 metres driven."
                : pretrained && trainedModel != null ? "Trained policy, playing back (not learning)."
                : "Untrained: every pick is a coin flip.  (P: trained policy)";
            float target = recent.Count > 0 ? recentShort / (float)recent.Count : 0.5f;
            shownShort = Mathf.MoveTowards(shownShort, target, Time.unscaledDeltaTime * 0.6f);
            barShort.sizeDelta = new Vector2(BarWidth, BarMax * shownShort);
            barLong.sizeDelta = new Vector2(BarWidth, BarMax * (1f - shownShort));
            pctShort.text = $"{shownShort * 100f:0}%";
            pctLong.text = $"{(1f - shownShort) * 100f:0}%";
            pctShort.rectTransform.anchoredPosition = new Vector2(-BarX, BarBase + BarMax * shownShort + 6f);
            pctLong.rectTransform.anchoredPosition = new Vector2(BarX, BarBase + BarMax * (1f - shownShort) + 6f);

            float secs = clockStart < 0f ? 0f : Time.unscaledTime - clockStart;
            stats.text = $"{picks} picks   ·   {(int)secs / 60}:{(int)secs % 60:00}   ·   last {Mathf.Min(window, recent.Count)} shown";
            speedLabel.text = paused ? "PAUSED" : Mathf.Approximately(demoSpeed, 2f) ? "" : $"speed ×{demoSpeed:0.##}";
        }

        private RectTransform Bar(RectTransform chart, float x, float baseY, Color color, string caption, out TextMeshProUGUI pct)
        {
            var bar = Box(chart, caption, color);
            bar.anchorMin = bar.anchorMax = new Vector2(0.5f, 0f);
            bar.pivot = new Vector2(0.5f, 0f);
            bar.anchoredPosition = new Vector2(x, baseY);
            bar.sizeDelta = new Vector2(BarWidth, BarMax * 0.5f);

            pct = Label(chart, "50%", 44, color, TextAlignmentOptions.Bottom, FontStyles.Bold);
            pct.rectTransform.anchorMin = pct.rectTransform.anchorMax = new Vector2(0.5f, 0f);
            pct.rectTransform.pivot = new Vector2(0.5f, 0f);
            pct.rectTransform.sizeDelta = new Vector2(200f, 56f);

            var cap = Label(chart, caption, 26, Color.white, TextAlignmentOptions.Top);
            cap.rectTransform.anchorMin = cap.rectTransform.anchorMax = new Vector2(0.5f, 0f);
            cap.rectTransform.pivot = new Vector2(0.5f, 1f);
            cap.rectTransform.sizeDelta = new Vector2(200f, 40f);
            cap.rectTransform.anchoredPosition = new Vector2(x, baseY - 10f);
            return bar;
        }

        private static RectTransform Box(RectTransform parent, string name, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            go.GetComponent<Image>().color = color;
            return (RectTransform)go.transform;
        }

        private static TextMeshProUGUI Label(RectTransform parent, string text, float size, Color color,
                                             TextAlignmentOptions align, FontStyles style = FontStyles.Normal)
        {
            var go = new GameObject("Text", typeof(RectTransform));
            go.transform.SetParent(parent, false);
            var t = go.AddComponent<TextMeshProUGUI>();
            t.text = text;
            t.fontSize = size;
            t.color = color;
            t.alignment = align;
            t.fontStyle = style;
            t.textWrappingMode = TextWrappingModes.NoWrap;
            t.raycastTarget = false;
            return t;
        }

        private static void Anchor(RectTransform r, Vector2 min, Vector2 max, Vector2 offMin, Vector2 offMax)
        {
            r.anchorMin = min; r.anchorMax = max; r.offsetMin = offMin; r.offsetMax = offMax;
        }

        /// @brief Full-width row hanging @p top px below the parent's top edge, @p height tall, @p pad px side margins.
        private static void Top(Component c, float pad, float top, float height)
        {
            var r = c as RectTransform ?? c.GetComponent<RectTransform>();
            r.anchorMin = new Vector2(0f, 1f);
            r.anchorMax = new Vector2(1f, 1f);
            r.pivot = new Vector2(0.5f, 1f);
            r.offsetMin = new Vector2(pad, -top - height);
            r.offsetMax = new Vector2(-pad, -top);
        }

#if UNITY_EDITOR
        private void OnValidate() => FillArt();
        private void Reset() => FillArt();

        private void FillArt()
        {
            if (art == null) art = AssetDatabase.LoadAssetAtPath<FactoryArt>("Assets/Art/FactoryArt.asset");
            if (trainedModel == null) trainedModel = AssetDatabase.LoadAssetAtPath<NNModel>("Assets/Models/WhichAgv.onnx");
        }
#endif
    }
}
