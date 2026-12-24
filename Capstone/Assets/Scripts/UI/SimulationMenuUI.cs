using System;
using System.Collections.Generic;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.UI;
using TMPro;
using Assets.Scripts.Simulation.FactoryLayout;
using Assets.Scripts.Simulation.Machines;
using Assets.Scripts.Simulation.Types;
using Assets.Scripts.Simulation;
using Assets.Scripts.Simulation.Logging;

namespace Assets.Scripts.UI
{
    /// <summary>Inspector dropdown for the start menu's layout; names match LayoutSpec.PresetNames (all fifteen built; append only, the scene stores the index).</summary>
    public enum LayoutChoice { A, B, C, D, E, F, G, H, I, J, K, L, M, N, O }


    [System.Serializable]
    public class MachineTypeProcRow
    {
        /// @brief Display label (not editable at runtime — just a hint in the Inspector).
        public string TypeName;
        public TMP_InputField MuInput;
        public TMP_InputField SigmaInput;
    }

    public class SimulationMenuUI : MonoBehaviour
    {
        [Header("References")]
        //[SerializeField] private FactoryOrchestrator bridge;
        [SerializeField] private SchedulingAgent agent;

        [Tooltip("Parking layout for runs started from this menu. Lane = reserved parking lane with one " +
                 "dedicated bay per AGV (default). Single / Multiple = the older abstract alcoves, kept " +
                 "for comparison.")]
        [SerializeField] private ParkingMethod parkingMethodChoice = ParkingMethod.Lane;
        [SerializeField] private IoDockMethod ioDocksChoice = IoDockMethod.Corner;

        [Tooltip("Factory layout for runs started from this menu (see docs/LAYOUT_CONFIGURATION_SCOPE.md): " +
                 "A = current/legacy, B = all machines face north, C = all face south, D = passthrough input " +
                 "north / output south (default, chosen 2026-09-22), E = passthrough input south / output " +
                 "north, F-J = A-E with two-way aisles. Change it in the Inspector (also while playing), then " +
                 "press Spawn again to rebuild the floor with the new layout.")]
        [SerializeField] private LayoutChoice layoutChoice = LayoutChoice.D;

        [Tooltip("Tiled floor (docs/features/TILED_LAYOUT_SCOPE.md): this many copies of the layout side by side, each " +
                 "with its own belts, parking lane and AGVs; jobs stay in their home tile. 1 = one floor. Machines " +
                 "per type and the AGV count must both divide by it, e.g. 7 tiles = 21 machines per type (105 " +
                 "machines) and 35 or 49 AGVs. Needs Lane parking and Corner io docks. Press Spawn again to rebuild.")]
        [SerializeField, Min(1)] private int tiles = 1;
        [Tooltip("Tiled floors: which tile an arriving job enters.")]
        [SerializeField] private ReleaseRule tileReleaseRule = ReleaseRule.RoundRobin;
        [Tooltip("Tiled floors: link the tiles (TILED_LAYOUT_SCOPE.md section 10). Seam bridges join the spines, any " +
                 "AGV serves any tile and any job can use any machine (jobScope open, pooled AGVs).")]
        [SerializeField] private bool linkedTiles = false;

        [Tooltip("Probability that a machine can also run each other operation type (0 = every machine runs only its " +
                 "own type). Sampled per machine from the seed; copied per tile position on tiled floors.")]
        [SerializeField, Range(0f, 1f)] private float machineFlexibility = 0f;
        [Tooltip("Processing-time factor when a machine runs an operation of a type other than its own (1 = as fast " +
                 "as a dedicated machine).")]
        [SerializeField, Min(0.01f)] private float secondaryTimeMultiplier = 1f;
        [SerializeField] private GameObject panel;

        // ── General parameters ────────────────────────────────────────────────
        [Header("General Input Fields")]
        [SerializeField] private TMP_InputField jobCountInput;
        [SerializeField] private TMP_InputField machinesPerTypeInput;
        [SerializeField] private TMP_InputField agvCountInput;
        [SerializeField] private TMP_InputField minOpsInput;
        [SerializeField] private TMP_InputField maxOpsInput;
        [SerializeField] private TMP_InputField arrivalWindowInput;
        [SerializeField] private TMP_InputField seedInput;
        //[SerializeField] private TMP_InputField configNameInput;

        // ── Dispatching Rule ──────────────────────────────────────────────────
        [Header("Heuristics")]
        [SerializeField] private TMP_Dropdown dispatchRuleDropdown; // <-- ADDED THIS

        // ── Per-type proc-time distribution ──────────────────────────────────
        /// <summary>
        /// One entry per MachineType, ordered to match the MachineType enum.
        /// E.g. index 0 → Mill, 1 → Lathe, 2 → Weld, 3 → Inspect, 4 → Assemble.
        /// </summary>
        [Header("Per-Type Processing Time (mu / sigma)")]
        [SerializeField] private MachineTypeProcRow[] procTimeRows;

        // ── Optional labels / totals ──────────────────────────────────────────
        [Header("Optional")]
        [SerializeField] private TextMeshProUGUI statusText;
        [SerializeField] private TextMeshProUGUI totalMachinesText;

        [Header("Buttons")]
        [SerializeField] private Button spawnButton;
        [SerializeField] private Button startButton;


        private static readonly (float mu, float sigma)[] DefaultProcParams =
        {
            (90f,  10f),   // Mill
            (75f,  10f),   // Lathe
            (150f, 25f),   // Weld
            (60f,  10f),   // Inspect
            (240f, 40f),   // Assemble
        };

        private MachineType[] allMachineTypes;
        private bool panelVisible = true;

        // ─────────────────────────────────────────────────────────────────────
        //  Unity lifecycle
        // ─────────────────────────────────────────────────────────────────────

        private void Awake()
        {
            allMachineTypes = (MachineType[])Enum.GetValues(typeof(MachineType));
        }

        private void Start()
        {
            if (Application.isBatchMode || (FactoryOrchestrator.Instance != null && FactoryOrchestrator.Instance.AutoStartOnPlay))
            {
                HidePanel();
                return;
            }

            PopulateDefaults();
            WireCallbacks();
            RefreshButtonStates();
            ShowPanel();
        }

        private void OnEnable()
        {
            if (FactoryOrchestrator.Instance != null)
            {
                FactoryOrchestrator.Instance.OnFactorySpawned.AddListener(OnFactorySpawned);
                FactoryOrchestrator.Instance.OnEpisodeFinished.AddListener(OnEpisodeFinished);
            }
        }

        private void OnDisable()
        {
            if (FactoryOrchestrator.Instance != null)
            {
                FactoryOrchestrator.Instance.OnFactorySpawned.RemoveListener(OnFactorySpawned);
                FactoryOrchestrator.Instance.OnEpisodeFinished.RemoveListener(OnEpisodeFinished);
            }
        }

        private void Update()
        {
            if (Keyboard.current != null && Keyboard.current.escapeKey.wasPressedThisFrame)
            {
                if (panelVisible) HidePanel();
                else ShowPanel();
            }

            RefreshButtonStates();
        }

        // ─────────────────────────────────────────────────────────────────────
        //  Initialisation
        // ─────────────────────────────────────────────────────────────────────

        /// @brief Fills every input field with sensible starting values.
        private void PopulateDefaults()
        {
            SetInput(jobCountInput, "20");
            SetInput(machinesPerTypeInput, "3");
            SetInput(agvCountInput, "3");
            SetInput(minOpsInput, "3");
            SetInput(maxOpsInput, "7");
            SetInput(arrivalWindowInput, "0");
            SetInput(seedInput, "42");

            // <-- ADDED DROPDOWN POPULATION -->
            if (dispatchRuleDropdown != null)
            {
                dispatchRuleDropdown.ClearOptions();
                var ruleNames = new List<string>(Enum.GetNames(typeof(DispatchingRule)));
                dispatchRuleDropdown.AddOptions(ruleNames);
                dispatchRuleDropdown.value = (int)DispatchingRule.SRT_SRWT; // Sensible default
            }

            // Per-type mu/sigma rows
            if (procTimeRows != null)
            {
                for (int i = 0; i < procTimeRows.Length && i < DefaultProcParams.Length; i++)
                {
                    SetInput(procTimeRows[i].MuInput, DefaultProcParams[i].mu.ToString("F1"));
                    SetInput(procTimeRows[i].SigmaInput, DefaultProcParams[i].sigma.ToString("F1"));
                }
            }

            UpdateTotalMachinesLabel();
        }

        private void WireCallbacks()
        {
            if (spawnButton != null) spawnButton.onClick.AddListener(OnSpawnClicked);
            if (startButton != null) startButton.onClick.AddListener(OnStartClicked);

            // Recompute the total-machine label whenever machines-per-type changes
            if (machinesPerTypeInput != null)
                machinesPerTypeInput.onValueChanged.AddListener(_ => UpdateTotalMachinesLabel());
        }

        // ─────────────────────────────────────────────────────────────────────
        //  Button handlers
        // ─────────────────────────────────────────────────────────────────────

        private void OnSpawnClicked()
        {
            if (FactoryOrchestrator.Instance == null) return;
            FJSSPConfig config;
            try { config = BuildConfig(); }
            catch (Exception ex) when (ex is ArgumentException || ex is NotSupportedException)
            {
                // e.g. a layout that is named but not built yet: report it, keep the current floor.
                SetStatus($"<color=#FF5555>{ex.Message}</color>");
                SimLogger.LogError($"[SimulationMenu] {ex.Message}");
                return;
            }
            SimLogger.Low($"[SimulationMenu] Spawning factory with config: {config.Name} " +
                          $"jobs={config.JobCount} machines={config.TotalMachines} " +
                          $"agvs={config.AGVCount} " +
                          $"stochastic={config.Stochastic?.Tag ?? "none"} " +
                          $"parkingMethod={config.parkingMethod} layout={config.Layout.Id} " +
                          $"preDispatchingMethod={config.preDispatchingMethod}");
            FactoryOrchestrator.Instance.LoadConfig(config);
            FactoryOrchestrator.Instance.SpawnFactory();
        }

        private void OnStartClicked()
        {
            if (agent == null) return;
            agent.ArmAndStart();
            SetStatus("Simulation running…");
            HidePanel();
        }

        /// @brief Spawns and starts a run with the menu's defaults, without showing the panel. Used by the talk's
        /// intro video (Demo/Cinematic/CinematicDirector, players launched with -cinematic); call it after Start.
        public void AutoStart(int jobs, int machinesPerType, int agvs, int seed)
        {
            var inv = System.Globalization.CultureInfo.InvariantCulture;
            SetInput(jobCountInput, jobs.ToString(inv));
            SetInput(machinesPerTypeInput, machinesPerType.ToString(inv));
            SetInput(agvCountInput, agvs.ToString(inv));
            SetInput(seedInput, seed.ToString(inv));
            // One plain floor whatever the scene's menu was last set to (it may hold a tiling test).
            layoutChoice = LayoutChoice.D;
            tiles = 1;
            linkedTiles = false;
            HidePanel();
            OnSpawnClicked();
            StartCoroutine(StartWhenReady());
        }

        private System.Collections.IEnumerator StartWhenReady()
        {
            while (FactoryOrchestrator.Instance != null && !FactoryOrchestrator.Instance.IsFactoryReady) yield return null;
            OnStartClicked();
        }

        private void RefreshButtonStates()
        {
            if (FactoryOrchestrator.Instance == null) return;

            if (spawnButton != null)
                spawnButton.interactable = !FactoryOrchestrator.Instance.IsEpisodeActive;

            if (startButton != null)
            {
                bool canStart = FactoryOrchestrator.Instance.IsFactoryReady && !FactoryOrchestrator.Instance.IsEpisodeActive;
                startButton.interactable = canStart;
                startButton.gameObject.SetActive(canStart);
            }
        }

        // ─────────────────────────────────────────────────────────────────────
        //  Bridge events
        // ─────────────────────────────────────────────────────────────────────

        private void OnFactorySpawned()
        {
            SetStatus($"Factory ready — {FactoryOrchestrator.Instance.CurrentConfig.TotalMachines} machines. Press Start.");
        }

        private void OnEpisodeFinished(EpisodeRecord record)
        {
            SetStatus($"<color=#00FF00>SUCCESS!</color>\n" +
                      $"Final Makespan: <b>{record.Makespan:F1}s</b>\n" +
                      $"Decisions Made: <b>{record.DecisionPoints}</b>");
            ShowPanel();
        }

        // ─────────────────────────────────────────────────────────────────────
        //  Config builder
        // ─────────────────────────────────────────────────────────────────────

        private FJSSPConfig BuildConfig()
        {
            int mpt = ParseInt(machinesPerTypeInput, 3);

            var layout = new MachineType[allMachineTypes.Length * mpt];
            for (int t = 0; t < allMachineTypes.Length; t++)
                for (int m = 0; m < mpt; m++)
                    layout[t * mpt + m] = allMachineTypes[t];

            string name = $"{ParseInt(jobCountInput, 20)}j_{layout.Length}m";

            // Build per-type proc-time params from the UI rows
            var procParams = new System.Collections.Generic.Dictionary<MachineType, (float mu, float sigma)>();
            if (procTimeRows != null)
            {
                for (int i = 0; i < procTimeRows.Length && i < allMachineTypes.Length; i++)
                {
                    float mu = ParseFloat(procTimeRows[i].MuInput, DefaultProcParams[i].mu);
                    float sigma = ParseFloat(procTimeRows[i].SigmaInput, DefaultProcParams[i].sigma);
                    procParams[allMachineTypes[i]] = (mu, sigma);
                }
            }

            DispatchingRule selectedRule = DispatchingRule.SRT_SRWT;
            if (dispatchRuleDropdown != null)
            {
                selectedRule = (DispatchingRule)dispatchRuleDropdown.value;
            }

            var config = new FJSSPConfig
            {
                Name = name,
                Seed = ParseInt(seedInput, 42),
                JobCount = ParseInt(jobCountInput, 20),
                MachinesPerType = mpt,
                MachineTypeLayout = layout,
                AGVCount = ParseInt(agvCountInput, 5),
                MinOpsPerJob = ParseInt(minOpsInput, 3),
                MaxOpsPerJob = ParseInt(maxOpsInput, 7),
                ProcTimeParams = procParams,
                dispatchingRule = selectedRule,
                // Fallback uniform bounds — only used for types missing from procParams
                MinProcTime = 1f,
                MaxProcTime = 30f,
                Stochastic = BuildStochasticConfig(),
                parkingMethod = parkingMethodChoice.ToString().ToLowerInvariant(),
                ioDocks = ioDocksChoice.ToString().ToLowerInvariant(),
                Layout = LayoutSpec.FromPreset(layoutChoice.ToString()),
                Tiling = tiles <= 1 ? TilingSpec.Single
                    // The menu has no weights field: "weighted" here means equal weights (a deterministic round-robin).
                    : TilingSpec.Single.WithTiles(tiles).WithRelease(tileReleaseRule,
                        tileReleaseRule == ReleaseRule.Weighted ? Array.ConvertAll(new float[tiles], _ => 1f) : null)
                        .WithScope(linkedTiles ? "open" : null, null),
                MachineFlexibilityProbability = machineFlexibility,
                SecondaryTimeMultiplier = secondaryTimeMultiplier,
                preDispatchingMethod = "fixed",

            };
            // Check here so a bad combination shows in the menu status instead of throwing mid-spawn.
            config.Tiling.Validate(config.MachineTypeLayout, config.AGVCount, config.parkingMethod, config.ioDocks);
            config.ValidateFlexibility();
            return config;
        }
        private StochasticConfig BuildStochasticConfig()
        {
            return new StochasticConfig
            {
                MachineFailuresEnabled = true,
                WeibullK = 1.5f,
                WeibullLambda = 2700.0f,
                RepairLogMu = 4.0f,
                RepairLogSigma = 0.5f,
                // AgvFailuresEnabled = false,
                DynamicArrivalsEnabled = false
            };
        }

        // ─────────────────────────────────────────────────────────────────────
        //  UI helpers
        // ─────────────────────────────────────────────────────────────────────

        private void ShowPanel()
        {
            panelVisible = true;
            if (panel != null) panel.SetActive(true);
        }

        private void HidePanel()
        {
            panelVisible = false;
            if (panel != null) panel.SetActive(false);
        }

        private void SetStatus(string msg)
        {
            if (statusText != null) statusText.text = msg;
        }

        private void UpdateTotalMachinesLabel()
        {
            if (totalMachinesText == null) return;
            int mpt = ParseInt(machinesPerTypeInput, 1);
            int typeCount = allMachineTypes.Length;
            int total = typeCount * mpt;
            totalMachinesText.text = $"{total} machines ({typeCount} types × {mpt})";
        }

        private static void SetInput(TMP_InputField field, string value)
        {
            if (field != null) field.text = value;
        }

        private static int ParseInt(TMP_InputField field, int fallback)
        {
            if (field == null) return fallback;
            return int.TryParse(field.text, out int v) ? v : fallback;
        }

        private static float ParseFloat(TMP_InputField field, float fallback)
        {
            if (field == null) return fallback;
            return float.TryParse(field.text,
                System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture,
                out float v) ? v : fallback;
        }
    }
}