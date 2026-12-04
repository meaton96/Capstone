using System.Collections.Generic;
using System.Reflection;
using Assets.Scripts.Simulation;
using Assets.Scripts.Simulation.AGV;
using Assets.Scripts.Simulation.FactoryLayout;
using Assets.Scripts.Simulation.Jobs;
using Assets.Scripts.Simulation.Machines;
using Assets.Scripts.Simulation.Visuals;
using UnityEngine;
using UnityEngine.InputSystem;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;
#if UNITY_EDITOR
using UnityEditor;
#endif

namespace Assets.Scripts.Demo
{
    /// @brief Dresses the spawned floor in EK Studio's LowPoly Factory art (demo visuals).
    ///
    /// @details Acts only when @c VisualController.UseKenneyVisuals is on (the simulation's art toggle:
    /// inspector, or @c -kenneyvisuals), checked at every factory spawn, so experiment runs are untouched.
    /// Purely visual: it hides primitive renderers and adds model children; it never moves, resizes or
    /// disables a simulation transform, collider or component. Lives in Assembly-CSharp, not the Simulation
    /// assembly, so @c Simulation.dll (recorded per run by the lab) does not change.
    ///
    /// What it builds:
    ///  - each machine: a Vol 1 passthrough machine whose own belt spans the belt line out to the aisle edges;
    ///    its animations (robots, presses, gears) run only while the machine is Busy, and its roof lamp shows
    ///    the machine's status colour
    ///  - AGVs: @c FactoryAgvModel; at each handoff the deck lifts to belt height, a roller bridge extends to
    ///    the belt end and the box rolls across (see @ref AnimateAgvs)
    ///  - jobs as wooden crates; barriers for the aisle walls; chevrons for lane directions; parking bays;
    ///    conveyors with pallets of crates for the floor's input and output; a tiled ground
    ///  - labels hidden (toggle with L)
    public class FactorySkin : MonoBehaviour
    {
        [SerializeField] private FactoryArt art;

        [Header("Fit (world metres)")]
        [SerializeField] private float boxSize = 0.42f;
        [SerializeField] private float chevronSize = 1.0f;

        [Header("Scene look")]
        [SerializeField] private Color backgroundColor = new Color(0.15f, 0.15f, 0.2f);
        [SerializeField] private bool labelsVisible = false;

        [Header("Debug")]
        [Tooltip("Freeze time (timeScale 0) when the next AGV handoff reaches this fraction (0 = off). For screenshots.")]
        [Range(0f, 1f)] public float pauseAtHandoff = 0f;
        /// @brief The AGV whose handoff triggered the last debug pause.
        public AGVController PausedAgv { get; private set; }

        private readonly List<(MachineVisual visual, FactoryKit.Machine model, Renderer indicator)> machines = new();
        private readonly HashSet<int> skinnedAgvs = new();
        private readonly HashSet<int> skinnedJobs = new();
        private readonly List<(Transform job, Transform box)> jobBoxes = new();
        private readonly Dictionary<Transform, Transform> boxOf = new();
        private readonly List<(AGVController agv, FactoryAgvModel model)> agvModels = new();
        // Box positions set by an AGV handoff this frame, keyed by job transform; they win over the rest position.
        private readonly Dictionary<Transform, Vector3> handoffBoxes = new();
        private readonly List<Canvas> labelCanvases = new();
        private Transform floorSlab;
        private float beltTop = 0.57f;
        private float nextScan;
        private bool active;

        private const string SkinName = "FactorySkin";

        private static bool ArtOn => VisualController.Instance != null && VisualController.Instance.UseKenneyVisuals;

        /// @brief True once the skin has dressed a floor (art visuals on).
        public bool IsActive => active;

        private void Start()
        {
            if (FactoryOrchestrator.Instance != null)
                FactoryOrchestrator.Instance.OnFactorySpawned.AddListener(SkinFloor);
            SkinFloor();   // a floor spawned before Start (auto-start runs) still gets dressed
        }

        private void OnDestroy()
        {
            if (FactoryOrchestrator.Instance != null)
                FactoryOrchestrator.Instance.OnFactorySpawned.RemoveListener(SkinFloor);
        }

        private void Update()
        {
            if (!active) return;
            if (Keyboard.current != null && Keyboard.current.lKey.wasPressedThisFrame)
            {
                labelsVisible = !labelsVisible;
                SetLabels();
            }
        }

        private void LateUpdate()
        {
            if (!active) return;
            // AGVs and jobs come and go with episodes and pooling; pick up new ones a few times a second.
            if (Time.unscaledTime >= nextScan)
            {
                nextScan = Time.unscaledTime + 0.25f;
                SkinAgvs();
                SkinJobs();
            }
            AnimateAgvs();
            SeatJobBoxes();

            // Machines work (animate) only while busy; the roof lamp shows the status light's colour.
            for (int i = machines.Count - 1; i >= 0; i--)
            {
                var (visual, model, indicator) = machines[i];
                if (visual == null || model.Root == null) { machines.RemoveAt(i); continue; }
                model.SetWorking(visual.CurrentState == MachineState.Busy);
                if (model.Alert != null && indicator != null && model.Alert.sharedMaterial != indicator.sharedMaterial)
                    model.Alert.sharedMaterial = indicator.sharedMaterial;
            }
        }

        // ── Floor ────────────────────────────────────────────────────────────

        /// @brief Dresses everything the layout manager just built. Safe to call again after a respawn.
        public void SkinFloor()
        {
            if (!ArtOn) return;
            if (art == null || !art.IsComplete)
            {
                Debug.LogWarning("[FactorySkin] Art visuals are on but the LowPoly Factory packs are missing " +
                                 "(Asset Store content, not in git); keeping the primitive floor.");
                return;
            }
            FactoryKit.Init(art);
            if (!active) { active = true; ApplySceneLook(); }
            machines.Clear();
            labelCanvases.Clear();

            foreach (var pm in FindObjectsByType<PhysicalMachine>(FindObjectsSortMode.None))
                SkinMachine(pm);

            // Belts not owned by a machine: the floor's input and output belts.
            foreach (var belt in FindObjectsByType<ConveyorBelt>(FindObjectsSortMode.None))
                if (belt.GetComponentInParent<PhysicalMachine>() == null)
                    SkinIoBelt(belt);

            var layout = FindFirstObjectByType<FactoryLayoutManager>();
            if (layout != null)
            {
                foreach (Transform child in layout.transform)
                {
                    if (child.name.StartsWith("Wall_")) SkinWall(child);
                    else if (child.name.StartsWith("Arrow_")) SkinArrow(child);
                }
                SkinParking(layout);
                FitFloor(layout.transform);
            }

            skinnedAgvs.Clear();
            SkinAgvs();
            SetLabels();
        }

        private void SkinMachine(PhysicalMachine pm)
        {
            Transform t = pm.transform;
            if (t.Find(SkinName) != null) return;

            // Hide the primitive body, belts, status light and any older art; keep labels (canvases).
            foreach (var r in pm.GetComponentsInChildren<MeshRenderer>(true)) HideRenderer(r);

            var root = SkinRoot(t);
            root.position = new Vector3(t.position.x, 0f, t.position.z);   // floor level under the machine

            // The model's own belt spans the line out to the aisle edges (the docks' handshake points).
            var layout = FactoryLayoutManager.Instance;
            float reach = layout != null ? layout.MachineDepth / 2f + layout.ConveyorReach : 2.25f;
            bool flowSouth = InputSideZ(pm) >= 0f;   // input belt on the north side: material flows south
            var model = FactoryKit.PlaceMachine(art.Machine((int)pm.PrimaryType), root, Vector3.zero, 2f * reach, flowSouth);
            beltTop = model.BeltTop;

            var indicator = t.Find("StatusIndicator")?.GetComponent<Renderer>();
            if (model.Alert == null && indicator != null)
            {
                // No roof lamp on this model: add one.
                var bulb = FactoryKit.Primitive(PrimitiveType.Sphere, root, FactoryKit.Amber, 1.8f);
                bulb.localPosition = new Vector3(0f, 1.75f, 0f);
                bulb.localScale = Vector3.one * 0.28f;
                model.Alert = bulb.GetComponent<Renderer>();
            }
            model.SetWorking(false);
            machines.Add((pm.GetComponent<MachineVisual>(), model, indicator));
            CollectLabels(t);
        }

        /// @brief Machine-local z of the input belt (+ = north), from where its jobs come from.
        private static float InputSideZ(PhysicalMachine pm)
        {
            foreach (var belt in pm.GetComponentsInChildren<ConveyorBelt>(false))
            {
                Vector3 c = pm.transform.position;
                float dIn = Vector3.Distance(Flat(belt.InputEndPosition), Flat(c));
                float dOut = Vector3.Distance(Flat(belt.OutputEndPosition), Flat(c));
                if (dIn > dOut) return pm.transform.InverseTransformPoint(belt.InputEndPosition).z;   // feeds the machine
            }
            return 1f;
        }

        private void SkinIoBelt(ConveyorBelt belt)
        {
            if (belt.transform.Find(SkinName) != null) return;
            foreach (var r in belt.GetComponentsInChildren<MeshRenderer>(true))
                if (r.GetComponentInParent<JobVisual>() == null) HideRenderer(r);
            var root = SkinRoot(belt.transform);

            Vector3 a = Flat(belt.InputEndPosition), b = Flat(belt.OutputEndPosition);
            Vector3 dir = (b - a).normalized;
            a -= dir * 0.4f; b += dir * 0.4f;
            float scale = 0.555f;
            FactoryKit.PlaceConveyor(art.conveyor, root, root.InverseTransformPoint(a), root.InverseTransformPoint(b), scale);

            // A pallet of crates where jobs enter the floor, another where they leave it.
            bool isInput = belt.name.StartsWith("Incoming");
            Vector3 end = isInput ? a - dir * 0.9f : b + dir * 1.1f;
            var pallet = FactoryKit.Spawn(art.pallet, root).transform;
            pallet.position = end;
            pallet.rotation = Quaternion.LookRotation(dir, Vector3.up) * Quaternion.Euler(0f, 90f, 0f);
            pallet.localScale = Vector3.one * 0.6f;
            for (int i = 0; i < (isInput ? 2 : 3); i++)
            {
                var crate = FactoryKit.Spawn(art.box, pallet).transform;
                crate.localPosition = new Vector3(-0.5f + 0.55f * i, 0.25f, 0f);
                crate.localRotation = Quaternion.Euler(0f, 8f * i, 0f);
                crate.localScale = Vector3.one * 0.42f;
            }
        }

        private void SkinWall(Transform wall)
        {
            if (wall.Find(SkinName) != null) return;
            HideRenderer(wall.GetComponent<MeshRenderer>());
            if (art.barrier == null) return;
            var root = SkinRoot(wall);
            Vector3 size = wall.lossyScale;
            bool alongX = size.x >= size.z;
            float length = alongX ? size.x : size.z;

            // The barrier is 1.27 m along its local x.
            int pieces = Mathf.Max(1, Mathf.RoundToInt(length / 1.3f));
            float pieceLength = length / pieces;
            Vector3 axis = alongX ? Vector3.right : Vector3.forward;
            Vector3 start = Flat(wall.position) - axis * (length / 2f);
            for (int i = 0; i < pieces; i++)
            {
                var piece = FactoryKit.Spawn(art.barrier, root).transform;
                piece.position = start + axis * (pieceLength * (i + 0.5f));
                piece.rotation = Quaternion.Euler(0f, alongX ? 0f : 90f, 0f);
                piece.localScale = new Vector3(pieceLength / 1.27f, 0.75f, 0.75f);
            }
        }

        private void SkinArrow(Transform arrow)
        {
            if (arrow.Find(SkinName) != null) return;
            HideRenderer(arrow.GetComponent<MeshRenderer>());
            var root = SkinRoot(arrow);
            root.rotation = Quaternion.identity;
            // The primitive arrow points along its +z; the chevron points along its +x.
            var holder = new GameObject("ChevronAt").transform;
            holder.SetParent(root, false);
            holder.position = Flat(arrow.position);
            FactoryKit.Chevron(holder, Vector3.zero, arrow.eulerAngles.y - 90f, chevronSize, FactoryKit.Orange);
        }

        private void SkinParking(FactoryLayoutManager layout)
        {
            var old = layout.transform.Find(SkinName + "_Parking");
            if (old != null) Destroy(old.gameObject);
            var root = SkinRoot(layout.transform);
            root.name = SkinName + "_Parking";
            for (int tile = 0; tile < layout.TileCount; tile++)
            {
                FactoryLayoutManager.ParkingLaneShape lane;
                try { lane = layout.LaneShapeOf(tile); } catch { continue; }
                if (lane?.BayCentres == null) continue;
                foreach (var c in lane.BayCentres)
                {
                    var holder = new GameObject("BayAt").transform;
                    holder.SetParent(root, false);
                    holder.position = Flat(c);
                    FactoryKit.Bay(holder, Vector3.zero, 0f, 1.1f, 1.6f, art);
                }
            }
        }

        /// @brief Replaces the oversized ground plane (it runs ~7 m past the factory at both ends) with a tiled
        ///        slab that just covers what was built. The plane keeps its collider and NavMesh; only its
        ///        renderer is hidden.
        private void FitFloor(Transform layout)
        {
            var grid = GameObject.Find("FactoryGrid");
            if (grid != null && grid.TryGetComponent(out Renderer gridRenderer)) HideRenderer(gridRenderer);

            bool any = false;
            Bounds b = default;
            foreach (var r in layout.GetComponentsInChildren<Renderer>())
            {
                if (!r.enabled || r is not MeshRenderer) continue;
                if (!any) { b = r.bounds; any = true; } else b.Encapsulate(r.bounds);
            }
            if (!any) return;

            const float margin = 1.5f;
            Vector2 size = new Vector2(b.size.x + 2f * margin, b.size.z + 2f * margin);
            if (floorSlab != null) Destroy(floorSlab.gameObject);
            floorSlab = FactoryKit.Ground(art, transform, b.center, size);
            floorSlab.name = SkinName + "_Floor";
            // Under a scaled parent the ground would stretch: keep it at unit world scale.
            Vector3 s = transform.lossyScale;
            floorSlab.localScale = new Vector3(1f / s.x, 1f / s.y, 1f / s.z);
            floorSlab.position = new Vector3(b.center.x, 0f, b.center.z);
        }

        // ── AGVs and jobs ────────────────────────────────────────────────────

        private void SkinAgvs()
        {
            if (AGVPool.Instance == null) return;
            foreach (var agv in AGVPool.Instance.AllAGVs)
            {
                if (agv == null || !skinnedAgvs.Add(agv.GetInstanceID())) continue;
                Transform t = agv.transform;
                if (t.Find(SkinName) != null) continue;
                foreach (var r in agv.GetComponentsInChildren<MeshRenderer>(true))
                    if (r.GetComponentInParent<JobVisual>() == null) HideRenderer(r);

                var root = SkinRoot(t);
                root.position = Flat(t.position);
                agvModels.Add((agv, FactoryAgvModel.Build(root)));
                CollectLabels(t);
            }
            SetLabels();
        }

        // Private AGVController state read for the handoff animation. Reflection keeps this visual code out of
        // the Simulation assembly; if a field is renamed the lookup returns null and the animation just stops.
        private const BindingFlags Private = BindingFlags.NonPublic | BindingFlags.Instance;
        private static readonly FieldInfo FAtPickup = typeof(AGVController).GetField("atPickupDock", Private);
        private static readonly FieldInfo FAtDropoff = typeof(AGVController).GetField("atDropoffDock", Private);
        private static readonly FieldInfo FPickupTimer = typeof(AGVController).GetField("pickupTimer", Private);
        private static readonly FieldInfo FDropoffTimer = typeof(AGVController).GetField("dropoffTimer", Private);
        private static readonly FieldInfo FDuration = typeof(AGVController).GetField("handshakeDuration", Private);
        private static readonly FieldInfo FJob = typeof(AGVController).GetField("loadedJobVisual", Private);
        private static readonly FieldInfo FCarryPos = typeof(AGVController).GetField("carryPos", Private);
        private static readonly FieldInfo FPickupDock = typeof(AGVController).GetField("pickupDock", Private);
        private static readonly FieldInfo FDropoffDock = typeof(AGVController).GetField("dropoffDock", Private);
        private static readonly bool CanAnimateHandoff =
            FAtPickup != null && FAtDropoff != null && FPickupTimer != null && FDropoffTimer != null && FDuration != null &&
            FJob != null && FCarryPos != null && FPickupDock != null && FDropoffDock != null;

        /// @brief Lamp colour, lift, bridge, roller spin and box path for every AGV.
        /// @details The sim's handshake: the AGV parks facing the belt end (1.5 m short of it), a 1.5 s timer
        ///          counts down while it is aligned, then the job changes hands in one step (picked up onto the
        ///          lift, or dropped at the belt end). Over the countdown this plays
        ///          @ref FactoryAgvModel.HandoffPose: deck up to belt height, bridge out, box rolls between belt
        ///          end and deck, bridge in, deck down. The box ends where the sim puts the job at the transfer,
        ///          so nothing jumps.
        private void AnimateAgvs()
        {
            handoffBoxes.Clear();
            float dt = Time.deltaTime;
            float liftHeight = Mathf.Max(0f, beltTop - FactoryAgvModel.DeckTop);
            for (int i = agvModels.Count - 1; i >= 0; i--)
            {
                var (agv, model) = agvModels[i];
                if (agv == null || model == null) { agvModels.RemoveAt(i); continue; }

                model.SetLamp(agv.IsOutOfService ? FactoryKit.Red
                    : agv.State is AGVState.Idle or AGVState.ReturningToParking ? FactoryKit.Green
                    : FactoryKit.Amber);

                float p = 0f;
                bool pickup = false;
                DockPoint dock = null;
                if (CanAnimateHandoff)
                {
                    float duration = Mathf.Max(1e-3f, (float)FDuration.GetValue(agv));
                    if (agv.State == AGVState.MovingToPickup && (bool)FAtPickup.GetValue(agv))
                    {
                        p = 1f - Mathf.Clamp01((float)FPickupTimer.GetValue(agv) / duration);
                        pickup = true;
                        dock = FPickupDock.GetValue(agv) as DockPoint;
                    }
                    else if (agv.State == AGVState.MovingToDropoff && (bool)FAtDropoff.GetValue(agv))
                    {
                        p = 1f - Mathf.Clamp01((float)FDropoffTimer.GetValue(agv) / duration);
                        dock = FDropoffDock.GetValue(agv) as DockPoint;
                    }
                }
                if (dock == null || p <= 0f)
                {
                    model.SetLift(0f);
                    model.SetBridge(0f);
                    continue;
                }

                Vector3 fwd = Flat(agv.transform.forward).normalized;
                Vector3 nose = Flat(model.transform.TransformPoint(0f, 0f, FactoryAgvModel.DeckFront));
                Vector3 beltEnd = Flat(dock.HandshakePosition);
                float reach = Mathf.Max(0f, Vector3.Dot(beltEnd - nose, fwd));
                var (lift, bridge) = FactoryAgvModel.HandoffPose(p, liftHeight, reach);
                model.SetLift(lift);
                model.SetBridge(bridge);

                if (pauseAtHandoff > 0f && p >= pauseAtHandoff)
                {
                    pauseAtHandoff = 0f;
                    PausedAgv = agv;
                    Time.timeScale = 0f;
                }

                float t = FactoryAgvModel.RollProgress(p);
                model.SpinRollers(p > 0.3f && p < 0.75f ? (pickup ? -1.2f : 1.2f) : 0f, dt);

                var job = FJob.GetValue(agv) as JobVisual;
                var carry = FCarryPos.GetValue(agv) as Transform;
                if (job == null || carry == null || !boxOf.ContainsKey(job.transform)) continue;
                Vector3 deck = Flat(carry.position) + Vector3.up * (FactoryAgvModel.DeckTop + lift);
                Vector3 end = beltEnd + Vector3.up * beltTop;
                Vector3 pos;
                if (pickup)
                {
                    // From the head of the belt, along it to its end, over the bridge onto the deck. A job arriving
                    // on the floor's input belt is kept hidden by the sim until the transfer; it rolls in from one
                    // slot up the belt.
                    bool staged = job.transform.position.y < -1f;
                    Vector3 start = staged ? end + fwd * 0.5f : RestPosition(job.transform, false);
                    float d1 = Vector3.Distance(start, end), d2 = Vector3.Distance(end, deck);
                    float s = t * (d1 + d2);
                    pos = s <= d1 ? Vector3.Lerp(start, end, d1 > 0f ? s / d1 : 1f)
                                  : Vector3.Lerp(end, deck, d2 > 0f ? (s - d1) / d2 : 1f);
                }
                else pos = Vector3.Lerp(deck, end, t);
                handoffBoxes[job.transform] = pos;
            }
        }

        /// @brief Gives each job a wooden crate. JobVisual tints its own renderer by state; that one is hidden and
        ///        the crate added here rides along as its child, so it moves, hides and parents as the job does.
        private void SkinJobs()
        {
            foreach (var job in FindObjectsByType<JobVisual>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (!skinnedJobs.Add(job.GetInstanceID())) continue;
                Transform t = job.transform;
                foreach (var r in job.GetComponentsInChildren<Renderer>(true)) HideRenderer(r);
                var box = FactoryKit.Spawn(art.box, t).transform;
                box.name = SkinName;
                box.localRotation = Quaternion.identity;
                Vector3 s0 = t.lossyScale;
                float k = boxSize / 1.26f;   // the crate is 1.26 m
                box.localScale = new Vector3(k / s0.x, k / s0.y, k / s0.z);
                box.localPosition = Vector3.zero;
                jobBoxes.Add((t, box));
                boxOf[t] = box;
            }
        }

        /// @brief Where a job's crate rests: on the AGV deck when carried, else on the belt (on a belt, or at a
        ///        machine's centre while processing).
        private Vector3 RestPosition(Transform job, bool carried)
        {
            Vector3 p = job.position;
            p.y = carried ? FactoryAgvModel.DeckTop : beltTop;
            return p;
        }

        /// @brief Places every visible crate: on the path of a handoff in progress, else at its rest position.
        ///        Only the crate moves; the job token stays where the simulation put it.
        private void SeatJobBoxes()
        {
            for (int i = jobBoxes.Count - 1; i >= 0; i--)
            {
                var (job, box) = jobBoxes[i];
                if (job == null || box == null) { boxOf.Remove(job); jobBoxes.RemoveAt(i); continue; }
                if (handoffBoxes.TryGetValue(job, out var p)) { box.position = p; continue; }
                if (!job.gameObject.activeInHierarchy || job.position.y < -1f)   // staged below the floor
                {
                    box.localPosition = Vector3.zero;   // back under the floor with it, in case a handoff left it up
                    continue;
                }
                bool carried = job.parent != null && job.parent.name == "CarryPos";
                box.position = RestPosition(job, carried);
            }
        }

        // ── Labels, scene, helpers ───────────────────────────────────────────

        private void CollectLabels(Transform t)
        {
            foreach (var c in t.GetComponentsInChildren<Canvas>(true))
                if (c.renderMode == RenderMode.WorldSpace) labelCanvases.Add(c);
        }

        private void SetLabels()
        {
            for (int i = labelCanvases.Count - 1; i >= 0; i--)
            {
                if (labelCanvases[i] == null) { labelCanvases.RemoveAt(i); continue; }
                labelCanvases[i].enabled = labelsVisible;
            }
        }

        private void ApplySceneLook()
        {
            var cam = Camera.main;
            if (cam != null)
            {
                cam.clearFlags = CameraClearFlags.SolidColor;
                cam.backgroundColor = backgroundColor;
                if (cam.TryGetComponent(out UniversalAdditionalCameraData urp)) urp.renderPostProcessing = true;
            }

            // Mild bloom so the status lamps glow. Built at runtime: no scene or asset change.
            var volume = gameObject.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.profile = ScriptableObject.CreateInstance<VolumeProfile>();
            var bloom = volume.profile.Add<Bloom>(true);
            bloom.threshold.Override(1.0f);
            bloom.intensity.Override(1.0f);
            bloom.scatter.Override(0.6f);
            volume.profile.Add<Vignette>(true).intensity.Override(0.2f);

            RenderSettings.skybox = null;
            RenderSettings.ambientMode = AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.66f, 0.68f, 0.76f);
            RenderSettings.ambientEquatorColor = new Color(0.48f, 0.49f, 0.55f);
            RenderSettings.ambientGroundColor = new Color(0.26f, 0.26f, 0.3f);
            RenderSettings.fog = false;

            foreach (var light in FindObjectsByType<Light>(FindObjectsSortMode.None))
            {
                if (light.type != LightType.Directional) continue;
                light.shadows = LightShadows.Soft;
                light.shadowStrength = 0.6f;
                light.intensity = 1.15f;
                light.color = new Color(1f, 0.96f, 0.9f);
            }
        }

        private static void HideRenderer(Renderer r)
        {
            if (r != null) r.enabled = false;
        }

        /// @brief A child of @p parent with unit world scale, so models under it keep their proportions
        ///        whatever the parent's (often squashed) scale. Parents are only ever turned about y.
        private static Transform SkinRoot(Transform parent)
        {
            var go = new GameObject(SkinName);
            go.transform.SetParent(parent, false);
            Vector3 s = parent.lossyScale;
            go.transform.localScale = new Vector3(1f / s.x, 1f / s.y, 1f / s.z);
            return go.transform;
        }

        private static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0f, v.z);

#if UNITY_EDITOR
        private void OnValidate()
        {
            if (art == null) art = AssetDatabase.LoadAssetAtPath<FactoryArt>("Assets/Art/FactoryArt.asset");
        }
        private void Reset() => OnValidate();
#endif
    }
}
