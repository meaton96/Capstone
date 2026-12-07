using System;
using System.Globalization;
using System.IO;
using Assets.Scripts.Simulation;
using TMPro;
using UnityEngine;
using UnityEngine.UI;

namespace Assets.Scripts.Demo.Race
{
    /// @brief One side of the side-by-side race demo (demo/race/race.py): this player's window, pace and panel.
    ///
    /// @details Dormant unless the player is launched with @c -race. race.py starts two players on the same scenario
    /// and seed, one per rule (FIFO and the evolved GP rule), each driven by the experiments' own evaluate.py. Each
    /// player then:
    ///  - takes the left or right half of the screen (@c -raceside);
    ///  - runs the warm-up at full speed (identical on both floors: same seed, same warm-up rule), then holds at the
    ///    start of the scored window and writes @c ready_<side> into the shared race folder (@c -racedir);
    ///  - starts when race.py writes @c go (Enter in the terminal), at @c -racespeed x real time, and stays within
    ///    @ref MaxLead sim-seconds of the other floor (it reads the other side's @c live_<side>.json);
    ///  - freezes @c -racewindow sim-seconds into the window, shows the result and writes @c done_<side>.json.
    ///    race.py asks for an episode longer than the race window, so the episode never ends on its own and the
    ///    windows stay up until race.py closes them.
    ///
    /// Numbers are those of the tardiness reward the GP rule was scored on (RewardMetrics, via
    /// FactoryOrchestrator.WriteRewardMetrics), counted from the start of the window: lateness = growth of
    /// tardiness_sum (hours past due over all jobs, open ones included), late finishes, jobs finished, jobs on the
    /// floor. Visual and pacing only: it never touches a decision.
    public class RaceDirector : MonoBehaviour
    {
        private const float MaxLead = 20f;          // sim-seconds one floor may get ahead of the other
        private const float WarmupScale = 100f;     // Unity's maximum time scale

        private enum Stage { Starting, Warmup, Ready, Racing, Finished }

        private string label = "", subtitle = "", side = "left", dir;
        private Color accent = Color.white;
        private float speed = 60f, raceWindow = 7200f;
        private bool place = true;

        private Stage stage = Stage.Starting;
        private readonly float[] m = new float[RewardMetrics.Count];
        private int iTard, iExited, iExitedLate, iLateNow, iWip, iSeed;
        private double windowStart, tardAtStart, exitedAtStart, exitedLateAtStart;
        private float nextWrite, placedAt = -1f;
        private Live mine, theirs;

        // Panel
        private Canvas canvas;
        private TextMeshProUGUI clock, banner, statFinished, statLate, statLateness, statWip, compareText;
        private RectTransform progressFill, barMine, barTheirs;
        private TextMeshProUGUI barMineLabel, barTheirsLabel;
        private Image dim;

        [Serializable]
        private class Live
        {
            public string label, side, stage;
            public double simTime, windowTime;
            public double latenessHours;
            public int finished, lateFinishes, lateNow, wip;
        }

        /// @brief Creates the director in a player launched with -race; no scene holds one, so other runs never see it.
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        private static void Boot()
        {
            if (Array.IndexOf(Environment.GetCommandLineArgs(), "-race") < 0) return;
            if (FindFirstObjectByType<RaceDirector>() != null) return;
            var go = new GameObject("RaceDirector");
            DontDestroyOnLoad(go);
            go.AddComponent<RaceDirector>();
        }

        private void Awake()
        {
            string[] a = Environment.GetCommandLineArgs();
            if (Array.IndexOf(a, "-race") < 0) { enabled = false; return; }
            string Arg(string key, string fallback)
            {
                int i = Array.IndexOf(a, key);
                return i >= 0 && i + 1 < a.Length ? a[i + 1] : fallback;
            }
            float Num(string key, float fallback) =>
                float.TryParse(Arg(key, ""), NumberStyles.Float, CultureInfo.InvariantCulture, out float v) ? v : fallback;

            label = Arg("-race", "Rule");
            subtitle = Arg("-racesubtitle", "");
            side = Arg("-raceside", "left");
            dir = Arg("-racedir", Path.Combine(Path.GetTempPath(), "capstone_race"));
            speed = Mathf.Clamp(Num("-racespeed", 60f), 1f, 100f);
            raceWindow = Mathf.Max(60f, Num("-racewindow", 7200f));
            place = Arg("-raceplace", "on") != "off";
            if (ColorUtility.TryParseHtmlString("#" + Arg("-racecolor", "ffffff"), out var c)) accent = c;
            Directory.CreateDirectory(dir);

            iTard = Array.IndexOf(RewardMetrics.Names, "tardiness_sum");
            iExited = Array.IndexOf(RewardMetrics.Names, "jobs_exited");
            iExitedLate = Array.IndexOf(RewardMetrics.Names, "jobs_exited_late");
            iLateNow = Array.IndexOf(RewardMetrics.Names, "jobs_late");
            iWip = Array.IndexOf(RewardMetrics.Names, "wip");
            iSeed = Array.IndexOf(RewardMetrics.Names, "episode_seed");
            mine = new Live { label = label, side = side, stage = "starting" };
        }

        private void Start()
        {
            if (!enabled) return;
            Application.runInBackground = true;
            QualitySettings.SetQualityLevel(QualitySettings.names.Length - 1, true);
            // Two players share the machine with Python; drawing at 75% resolution leaves more time for the simulation.
            if (UnityEngine.Rendering.GraphicsSettings.currentRenderPipeline is UnityEngine.Rendering.Universal.UniversalRenderPipelineAsset urp)
                urp.renderScale = 0.75f;
            HideOldUi();
            BuildPanel();
        }

        /// @brief The simulation's own HUD and start menu (the menu only hides itself in batch mode).
        private static void HideOldUi()
        {
            foreach (var n in new[] { "HUD", "StartMenu" })
            {
                var go = GameObject.Find(n);
                if (go != null && go.TryGetComponent(out Canvas c) && c.enabled) c.enabled = false;
            }
        }

        private void Update()
        {
            if (!enabled) return;
            if (Time.frameCount % 30 == 0) HideOldUi();
            PlaceWindow();
            FrameCamera();
            // The trainer sets a 60 fps capture rate on connect, tying sim time to frames; keep it on the wall clock.
            Time.captureFramerate = 0;
            Application.targetFrameRate = 60;

            var orch = FactoryOrchestrator.Instance;
            bool running = orch != null && orch.IsEpisodeActive && orch.CurrentConfig != null;
            // The player first runs the scene's default episode (seed -1) until the trainer sends the scenario: only an
            // episode with a seed is the race.
            if (running)
            {
                orch.WriteRewardMetrics(m);
                running = m[iSeed] >= 0f;
            }
            double now = running ? orch.SimTime : 0.0;
            double warmupEnd = running ? orch.CurrentConfig.Stochastic?.WarmupSeconds ?? 0.0 : 0.0;

            switch (stage)
            {
                case Stage.Starting:
                    Time.timeScale = WarmupScale;
                    if (running) stage = Stage.Warmup;
                    break;
                case Stage.Warmup:
                    Time.timeScale = WarmupScale;
                    if (running && now >= warmupEnd)
                    {
                        Time.timeScale = 0f;
                        orch.WriteRewardMetrics(m);
                        windowStart = now;
                        tardAtStart = m[iTard];
                        exitedAtStart = m[iExited];
                        exitedLateAtStart = m[iExitedLate];
                        stage = Stage.Ready;
                        // The process id lets race.py close this window when the audience has seen the result.
                        File.WriteAllText(Path.Combine(dir, "ready_" + side),
                            System.Diagnostics.Process.GetCurrentProcess().Id.ToString(CultureInfo.InvariantCulture));
                    }
                    break;
                case Stage.Ready:
                    Time.timeScale = 0f;
                    if (File.Exists(Path.Combine(dir, "go"))) stage = Stage.Racing;
                    break;
                case Stage.Racing:
                    // Stay level with the other floor, so the running totals compare like with like.
                    bool ahead = theirs != null && theirs.stage == "racing" && mine.windowTime - theirs.windowTime > MaxLead;
                    Time.timeScale = ahead ? 0f : speed;
                    if (running && now - windowStart >= raceWindow)
                    {
                        Time.timeScale = 0f;
                        stage = Stage.Finished;
                    }
                    break;
                case Stage.Finished:
                    Time.timeScale = 0f;
                    break;
            }

            if (stage == Stage.Racing && running)
            {
                // Speed actually achieved (sim seconds per real second), smoothed: the target may be out of reach.
                float dtReal = Time.unscaledDeltaTime;
                if (lastSimForSpeed >= 0.0 && dtReal > 0f)
                    achieved = Mathf.Lerp(achieved, (float)((now - lastSimForSpeed) / dtReal), Mathf.Clamp01(dtReal * 0.5f));
                lastSimForSpeed = now;
                if (Time.unscaledTime >= nextSpeedLog)
                {
                    nextSpeedLog = Time.unscaledTime + 10f;
                    Debug.Log($"[Race] {label}: window {mine.windowTime:0}s, {achieved:0.0}x real time, " +
                              $"{mine.latenessHours:0.0} h late, {mine.lateFinishes} late finishes, {mine.finished} finished, {mine.wip} on the floor");
                }
            }
            if (running && stage >= Stage.Ready)
            {
                orch.WriteRewardMetrics(m);
                mine.simTime = now;
                mine.windowTime = now - windowStart;
                mine.latenessHours = (m[iTard] - tardAtStart) / 3600.0;
                mine.finished = (int)Math.Round(m[iExited] - exitedAtStart);
                mine.lateFinishes = (int)Math.Round(m[iExitedLate] - exitedLateAtStart);
                mine.lateNow = (int)m[iLateNow];
                mine.wip = (int)m[iWip];
            }
            mine.stage = stage.ToString().ToLowerInvariant();

            if (Time.unscaledTime >= nextWrite || stage == Stage.Finished)
            {
                nextWrite = Time.unscaledTime + 0.25f;
                WriteJson(Path.Combine(dir, $"live_{side}.json"), mine);
                if (stage == Stage.Finished && !File.Exists(Path.Combine(dir, $"done_{side}.json")))
                    WriteJson(Path.Combine(dir, $"done_{side}.json"), mine);
                theirs = ReadJson(Path.Combine(dir, $"live_{(side == "left" ? "right" : "left")}.json"));
            }

            UpdatePanel(running, now, warmupEnd);

            // Screenshot on request: race.py (or anyone) writes a tag into <dir>/shot; each side saves shot_<tag>_<side>.png.
            string req = Path.Combine(dir, "shot");
            if (Time.unscaledTime >= nextShotCheck)
            {
                nextShotCheck = Time.unscaledTime + 0.5f;
                if (File.Exists(req))
                {
                    string tag = File.ReadAllText(req).Trim();
                    if (tag.Length > 0 && tag != lastShot)
                    {
                        lastShot = tag;
                        ScreenCapture.CaptureScreenshot(Path.Combine(dir, $"shot_{tag}_{side}.png"));
                    }
                }
            }
        }
        private float nextShotCheck;
        private double lastSimForSpeed = -1.0;
        private float nextSpeedLog;
        private float achieved;
        private string lastShot = "";

        // ── Window and camera ────────────────────────────────────────────────

        /// @brief Half the screen, left or right. Repeated a few times early on: the player may still be settling.
        private void PlaceWindow()
        {
            if (!place || placedAt > 6f || Time.unscaledTime < 0.5f) return;
            if (placedAt >= 0f && Time.unscaledTime - placedAt < 2f) return;
            placedAt = placedAt < 0f ? Time.unscaledTime : placedAt + 2f;
            var display = Screen.mainWindowDisplayInfo;
            RectInt area = display.workArea.width > 0 ? display.workArea : new RectInt(0, 0, display.width, display.height);
            int w = area.width / 2, h = area.height - 40;
            Screen.SetResolution(w, h, FullScreenMode.Windowed);
            Screen.MoveMainWindowTo(display, new Vector2Int(side == "left" ? area.x : area.x + w, area.y));
        }

        private bool framed;
        private void FrameCamera()
        {
            var cam = Camera.main;
            if (cam == null) return;
            if (!framed)
            {
                foreach (var mb in cam.GetComponents<MonoBehaviour>())
                    if (mb.GetType().Name is "OrbitCamera" or "CameraController" or "AGVFollowCamera") mb.enabled = false;
                framed = true;
            }
            // The 15-machine floor with its input and output belts spans about z -19..20 (x -14..14). Seen steeply
            // from the south, it fits the band between the header and the footer (about 61% of the window height,
            // centred a little above the middle); a wide window needs less height, so it can come closer.
            bool tall = cam.aspect < 1.2f;
            cam.fieldOfView = 52f;
            float distance = tall ? 67f : 52f;
            var target = new Vector3(0f, 0f, -1.6f);
            cam.transform.position = target + distance * new Vector3(0f, Mathf.Sin(70f * Mathf.Deg2Rad), -Mathf.Cos(70f * Mathf.Deg2Rad));
            cam.transform.LookAt(target);
        }

        // ── Panel ────────────────────────────────────────────────────────────

        private void BuildPanel()
        {
            canvas = new GameObject("RacePanel").AddComponent<Canvas>();
            canvas.renderMode = RenderMode.ScreenSpaceOverlay;
            canvas.sortingOrder = 20;
            var scaler = canvas.gameObject.AddComponent<CanvasScaler>();
            scaler.uiScaleMode = CanvasScaler.ScaleMode.ScaleWithScreenSize;
            scaler.referenceResolution = new Vector2(960f, 1040f);
            scaler.matchWidthOrHeight = 0.5f;
            var root = (RectTransform)canvas.transform;

            dim = Box(root, "Dim", new Color(0.08f, 0.08f, 0.11f, 0.55f));
            Stretch(dim.rectTransform);

            // Header: rule name, what it is, clock and progress.
            var head = Box(root, "Head", new Color(0.09f, 0.09f, 0.12f, 0.92f)).rectTransform;
            Band(head, top: true, 0f, 170f);
            var accentBar = Box(head, "Accent", accent).rectTransform;
            Band(accentBar, top: true, 0f, 8f);
            var name = Label(head, label, 54, accent, TextAlignmentOptions.TopLeft, FontStyles.Bold);
            Place(name.rectTransform, 28f, 16f, 900f, 62f);
            var sub = Label(head, subtitle, 24, new Color(0.75f, 0.77f, 0.85f), TextAlignmentOptions.TopLeft);
            Place(sub.rectTransform, 30f, 78f, 900f, 32f);
            clock = Label(head, "", 26, Color.white, TextAlignmentOptions.TopLeft);
            Place(clock.rectTransform, 30f, 112f, 900f, 32f);
            var track = Box(head, "Track", new Color(1f, 1f, 1f, 0.12f)).rectTransform;
            Place(track, 30f, 152f, 900f, 8f);
            progressFill = Box(track, "Fill", accent).rectTransform;
            progressFill.anchorMin = Vector2.zero; progressFill.anchorMax = new Vector2(0f, 1f);
            progressFill.pivot = new Vector2(0f, 0.5f);
            progressFill.offsetMin = progressFill.offsetMax = Vector2.zero;

            // Footer: the four numbers and the comparison of lateness.
            var foot = Box(root, "Foot", new Color(0.09f, 0.09f, 0.12f, 0.92f)).rectTransform;
            Band(foot, top: false, 0f, 236f);
            statLateness = Stat(foot, 0, "hours late (total)");
            statLate = Stat(foot, 1, "late finishes");
            statFinished = Stat(foot, 2, "jobs finished");
            statWip = Stat(foot, 3, "jobs on the floor");
            barMine = CompareBar(foot, 118f, accent, out barMineLabel);
            barTheirs = CompareBar(foot, 154f, new Color(0.6f, 0.62f, 0.7f), out barTheirsLabel);
            compareText = Label(foot, "", 24, Color.white, TextAlignmentOptions.TopLeft, FontStyles.Bold);
            Place(compareText.rectTransform, 30f, 192f, 900f, 34f);

            banner = Label(root, "", 40, Color.white, TextAlignmentOptions.Center, FontStyles.Bold);
            banner.textWrappingMode = TextWrappingModes.Normal;
            var br = banner.rectTransform;
            br.anchorMin = new Vector2(0.06f, 0.4f); br.anchorMax = new Vector2(0.94f, 0.6f);
            br.offsetMin = br.offsetMax = Vector2.zero;
        }

        private void UpdatePanel(bool running, double now, double warmupEnd)
        {
            if (canvas == null) return;
            float progress = stage >= Stage.Racing ? Mathf.Clamp01((float)(mine.windowTime / raceWindow)) : 0f;
            progressFill.anchorMax = new Vector2(progress, 1f);
            clock.text = stage >= Stage.Ready
                ? $"Shift clock  {Hms(mine.windowTime)} / {Hms(raceWindow)}" +
                  (stage == Stage.Racing && achieved > 0.5f ? $"   ·   {achieved:0}× real time" : "")
                : running ? $"Warm-up  {Hms(now)} / {Hms(warmupEnd)}" : "Starting the simulator…";

            switch (stage)
            {
                case Stage.Starting: banner.text = "Starting…"; break;
                case Stage.Warmup:
                    banner.text = "Warming up the shift\n<size=60%>same jobs, same floor, same start on both sides</size>";
                    break;
                case Stage.Ready: banner.text = "Ready\n<size=60%>press Enter in the terminal to start</size>"; break;
                case Stage.Racing: banner.text = ""; break;
                case Stage.Finished: banner.text = $"Time!\n<size=60%>{Hours(mine.latenessHours)} hours late in total</size>"; break;
            }
            dim.enabled = stage != Stage.Racing && stage != Stage.Finished;

            statLateness.text = stage >= Stage.Ready ? Hours(mine.latenessHours) : "–";
            statLate.text = stage >= Stage.Ready ? $"{mine.lateFinishes}" : "–";
            statFinished.text = stage >= Stage.Ready ? $"{mine.finished}" : "–";
            statWip.text = stage >= Stage.Ready ? $"{mine.wip}" : "–";

            double a = mine.latenessHours, b = theirs != null ? theirs.latenessHours : 0.0;
            double top = Math.Max(1.0, Math.Max(a, b));
            SetBar(barMine, barMineLabel, a / top, $"{label}  {Hours(a)} h");
            SetBar(barTheirs, barTheirsLabel, theirs != null ? b / top : 0.0, theirs != null ? $"{theirs.label}  {Hours(b)} h" : "");
            if (stage >= Stage.Racing && theirs != null && a > 0.5 && b > 0.5)
            {
                double diff = (a - b) / b * 100.0;
                compareText.text = diff <= 0
                    ? $"<color=#{ColorUtility.ToHtmlStringRGB(accent)}>{-diff:0}% less late than {theirs.label}</color>"
                    : $"{diff:0}% more late than {theirs.label}";
            }
            else compareText.text = "";
        }

        private static void SetBar(RectTransform bar, TextMeshProUGUI text, double frac, string caption)
        {
            bar.anchorMax = new Vector2((float)Math.Clamp(frac, 0.0, 1.0), 1f);
            text.text = caption;
        }

        private TextMeshProUGUI Stat(RectTransform parent, int index, string caption)
        {
            float x = 30f + index * 226f;
            var value = Label(parent, "–", 48, Color.white, TextAlignmentOptions.TopLeft, FontStyles.Bold);
            Place(value.rectTransform, x, 12f, 220f, 58f);
            var cap = Label(parent, caption, 20, new Color(0.75f, 0.77f, 0.85f), TextAlignmentOptions.TopLeft);
            Place(cap.rectTransform, x, 70f, 220f, 30f);
            return value;
        }

        private RectTransform CompareBar(RectTransform parent, float y, Color color, out TextMeshProUGUI caption)
        {
            var track = Box(parent, "BarTrack", new Color(1f, 1f, 1f, 0.06f)).rectTransform;
            Place(track, 30f, y, 900f, 30f);
            var fill = Box(track, "BarFill", color).rectTransform;
            fill.anchorMin = Vector2.zero; fill.anchorMax = new Vector2(0f, 1f);
            fill.pivot = new Vector2(0f, 0.5f);
            fill.offsetMin = fill.offsetMax = Vector2.zero;
            caption = Label(track, "", 20, Color.white, TextAlignmentOptions.Left, FontStyles.Bold);
            Stretch(caption.rectTransform);
            caption.rectTransform.offsetMin = new Vector2(10f, 0f);
            return fill;
        }

        private static Image Box(RectTransform parent, string name, Color color)
        {
            var go = new GameObject(name, typeof(RectTransform), typeof(Image));
            go.transform.SetParent(parent, false);
            var img = go.GetComponent<Image>();
            img.color = color;
            img.raycastTarget = false;
            return img;
        }

        private static TextMeshProUGUI Label(RectTransform parent, string text, float size, Color color,
                                             TextAlignmentOptions align, FontStyles style = FontStyles.Normal)
        {
            var go = new GameObject("Text", typeof(RectTransform));
            go.transform.SetParent(parent, false);
            var t = go.AddComponent<TextMeshProUGUI>();
            t.text = text; t.fontSize = size; t.color = color; t.alignment = align; t.fontStyle = style;
            t.textWrappingMode = TextWrappingModes.NoWrap;
            t.raycastTarget = false;
            return t;
        }

        private static void Stretch(RectTransform r)
        {
            r.anchorMin = Vector2.zero; r.anchorMax = Vector2.one; r.offsetMin = r.offsetMax = Vector2.zero;
        }

        /// @brief A full-width band @p height tall at the top or bottom of @p r's parent.
        private static void Band(RectTransform r, bool top, float offset, float height)
        {
            r.anchorMin = new Vector2(0f, top ? 1f : 0f);
            r.anchorMax = new Vector2(1f, top ? 1f : 0f);
            r.pivot = new Vector2(0.5f, top ? 1f : 0f);
            r.sizeDelta = new Vector2(0f, height);
            r.anchoredPosition = new Vector2(0f, top ? -offset : offset);
        }

        /// @brief Top-left placement inside the parent: @p x, @p y px from its top-left corner.
        private static void Place(RectTransform r, float x, float y, float w, float h)
        {
            r.anchorMin = r.anchorMax = new Vector2(0f, 1f);
            r.pivot = new Vector2(0f, 1f);
            r.anchoredPosition = new Vector2(x, -y);
            r.sizeDelta = new Vector2(w, h);
        }

        private static string Hours(double h) => h < 10.0 ? h.ToString("0.0", CultureInfo.InvariantCulture) : h.ToString("0", CultureInfo.InvariantCulture);

        private static string Hms(double seconds)
        {
            int s = Math.Max(0, (int)seconds);
            return $"{s / 3600}:{s / 60 % 60:00}:{s % 60:00}";
        }

        private static void WriteJson(string path, Live live)
        {
            try
            {
                string tmp = path + ".tmp";
                File.WriteAllText(tmp, JsonUtility.ToJson(live));
                File.Copy(tmp, path, true);
                File.Delete(tmp);
            }
            catch (IOException) { }
        }

        private static Live ReadJson(string path)
        {
            try { return File.Exists(path) ? JsonUtility.FromJson<Live>(File.ReadAllText(path)) : null; }
            catch (Exception) { return null; }
        }
    }
}
