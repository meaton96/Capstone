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
    /// @brief Dresses the spawned floor in the Kenney factory kit (demo visuals).
    ///
    /// @details Acts only when @c VisualController.UseKenneyVisuals is on (inspector toggle or
    /// @c -kenneyvisuals), checked at every factory spawn, so experiment runs are untouched. Purely visual:
    /// it hides primitive renderers and adds model children; it never moves, resizes or disables a
    /// simulation transform, collider or component. Lives in Assembly-CSharp, not the Simulation assembly,
    /// so @c Simulation.dll (recorded per run by the lab) does not change.
    ///
    /// What it builds:
    ///  - each machine: a Kenney model per machine type straddling its belts, a conveyor under each active
    ///    belt (input on one side, output on the other in passthrough layouts) joined by a piece through the
    ///    machine, and a roof beacon that mirrors the status light
    ///  - AGVs: a roller-top AGV (@c KenneyAgvModel) with a status lamp; at each handoff a roller bridge
    ///    extends to the belt end and the box rolls across while the rollers turn (see @ref AnimateAgvs)
    ///  - machine belts drawn out to the aisle edge, where AGVs hand jobs over
    ///  - aisle walls as barriers, lane arrows as floor decals, parking bays as hatched pads,
    ///    a hopper at the floor's input belt and a box pile at its output belt
    ///  - dark floor and background; machine and AGV labels hidden (toggle with L)
    public class KenneySkin : MonoBehaviour
    {
        [Header("Machine models, one per type (auto-filled in the editor)")]
        [SerializeField] private GameObject millModel;
        [SerializeField] private GameObject latheModel;
        [SerializeField] private GameObject weldModel;
        [SerializeField] private GameObject inspectModel;
        [SerializeField] private GameObject assembleModel;

        [Header("Other models (auto-filled in the editor)")]
        [SerializeField] private GameObject conveyorModel;
        [SerializeField] private GameObject beaconModel;
        [SerializeField] private GameObject agvChassisModel;
        [SerializeField] private GameObject agvConsoleModel;
        [SerializeField] private Material kenneyMaterial;
        [SerializeField] private GameObject barrierModel;
        [SerializeField] private GameObject arrowDecalModel;
        [SerializeField] private GameObject parkingDecalModel;
        [SerializeField] private GameObject hopperModel;
        [SerializeField] private GameObject boxPileModel;
        [SerializeField] private GameObject jobBoxModel;

        [Header("Fit to the simulation's geometry (world metres)")]
        [Tooltip("Belt top height; job boxes on belts (and inside machines) sit at this height.")]
        [SerializeField] private float beltTop = 0.25f;
        [SerializeField] private float beltWidth = 0.5f;
        [SerializeField] private float machineScale = 0.85f;
        [SerializeField] private float arrowScale = 0.9f;

        [Header("Scene look")]
        [SerializeField] private Color floorColor = new Color(0.27f, 0.28f, 0.36f);
        [SerializeField] private Color backgroundColor = new Color(0.15f, 0.15f, 0.2f);
        [SerializeField] private bool labelsVisible = false;

        [Header("Debug")]
        [Tooltip("Freeze time (timeScale 0) when the next AGV handoff reaches this fraction (0 = off). For screenshots.")]
        [Range(0f, 1f)] public float pauseAtHandoff = 0f;
        /// @brief The AGV whose handoff triggered the last debug pause.
        public AGVController PausedAgv { get; private set; }

        private readonly List<(Renderer source, Renderer beacon)> beacons = new();
        private readonly HashSet<int> skinnedAgvs = new();
        private readonly HashSet<int> skinnedJobs = new();
        private readonly List<(Transform job, Transform box, Vector3 baseLocal)> jobBoxes = new();
        private readonly List<(AGVController agv, KenneyAgvModel model)> agvModels = new();
        // Box positions set by an AGV handoff this frame, keyed by job transform; they win over the box's rest position.
        private readonly Dictionary<Transform, Vector3> handoffBoxes = new();
        private readonly List<Canvas> labelCanvases = new();
        private Material floorMaterial;
        private Transform floorSlab;
        private float nextScan;
        private bool active;

        private const string SkinName = "KenneySkin";

        private static bool KenneyOn => VisualController.Instance != null && VisualController.Instance.UseKenneyVisuals;

        /// @brief True once the skin has dressed a floor (Kenney visuals on).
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

            for (int i = beacons.Count - 1; i >= 0; i--)
            {
                var (source, beacon) = beacons[i];
                if (source == null || beacon == null) { beacons.RemoveAt(i); continue; }
                if (beacon.sharedMaterial != source.sharedMaterial) beacon.sharedMaterial = source.sharedMaterial;
            }
        }

        // ── Floor ────────────────────────────────────────────────────────────

        /// @brief Dresses everything the layout manager just built. Safe to call again after a respawn.
        public void SkinFloor()
        {
            if (!KenneyOn) return;
            if (!active) { active = true; ApplySceneLook(); }
            beacons.Clear();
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

        private GameObject MachineModel(MachineType type) => type switch
        {
            MachineType.Lathe => latheModel,
            MachineType.Weld => weldModel,
            MachineType.Inspect => inspectModel,
            MachineType.Assemble => assembleModel,
            _ => millModel,
        };

        private void SkinMachine(PhysicalMachine pm)
        {
            Transform t = pm.transform;
            if (t.Find(SkinName) != null) return;

            HideRenderer(pm.GetComponent<MeshRenderer>());
            // The older Kenney prefab variant carries its own machine model; hide it too.
            foreach (var r in pm.GetComponentsInChildren<MeshRenderer>(true))
                if (r.transform != t && r.GetComponentInParent<ConveyorBelt>() == null && r.name != "StatusIndicator")
                    HideRenderer(r);

            var root = SkinRoot(t);
            root.position = new Vector3(t.position.x, 0f, t.position.z);   // floor level under the machine

            // The models' belt axis is their local x; the sim's belts run along the machine's local z.
            var body = Spawn(MachineModel(pm.PrimaryType), root);
            body.localRotation = Quaternion.Euler(0f, 90f, 0f);
            body.localScale = Vector3.one * machineScale;

            // A conveyor under every active belt, and one piece through the machine joining them.
            // Each belt's outer end is drawn out to the aisle edge, where AGVs hand jobs over (the dock's
            // handshake point, machine depth / 2 + conveyor reach from the machine centre).
            var belts = pm.GetComponentsInChildren<ConveyorBelt>(false);
            var layout = FactoryLayoutManager.Instance;
            float dockReach = layout != null ? layout.MachineDepth / 2f + layout.ConveyorReach : 0f;
            float inner = float.MaxValue;
            foreach (var belt in belts)
            {
                HideBeltPrimitive(belt);
                BuildConveyor(belt, root, beltWidth, t, dockReach);
                Vector3 local = t.InverseTransformPoint(belt.transform.position);
                inner = Mathf.Min(inner, Mathf.Abs(local.z));
            }
            if (belts.Length > 0)
                AddConveyorPiece(root, root.position - t.forward * inner, root.position + t.forward * inner, 1.0f);

            // Beacon on the roof, mirroring the status light's material every frame.
            var indicator = t.Find("StatusIndicator");
            if (indicator != null && indicator.TryGetComponent(out Renderer indicatorRenderer))
            {
                HideRenderer(indicatorRenderer);
                const float poleScale = 0.55f;
                var pole = Spawn(beaconModel, root);
                pole.localPosition = new Vector3(-0.42f, 1.27f * machineScale - 0.03f, 0f);
                pole.localScale = Vector3.one * poleScale;
                var bulb = Primitive(PrimitiveType.Sphere, root, "Bulb");
                bulb.localPosition = pole.localPosition + Vector3.up * (1.17f * poleScale);
                bulb.localScale = Vector3.one * 0.27f;
                var bulbRenderer = bulb.GetComponent<Renderer>();
                bulbRenderer.sharedMaterial = indicatorRenderer.sharedMaterial;
                beacons.Add((indicatorRenderer, bulbRenderer));
            }

            CollectLabels(t);
        }

        private void SkinIoBelt(ConveyorBelt belt)
        {
            if (belt.transform.Find(SkinName) != null) return;
            HideBeltPrimitive(belt);
            var root = SkinRoot(belt.transform);
            BuildConveyor(belt, root, beltWidth + 0.15f);

            // Hopper where jobs enter the floor, a pile of boxes where they leave it.
            bool isInput = belt.name.StartsWith("Incoming");
            Vector3 dir = Flat(belt.OutputEndPosition - belt.InputEndPosition).normalized;
            Vector3 end = Flat(isInput ? belt.InputEndPosition : belt.OutputEndPosition);
            var prop = Spawn(isInput ? hopperModel : boxPileModel, root);
            prop.position = end + dir * (isInput ? -0.75f : 0.9f);
            prop.rotation = Quaternion.LookRotation(dir, Vector3.up);
            prop.localScale = Vector3.one * (isInput ? 0.9f : 0.8f);
        }

        /// @brief Lays Kenney conveyor pieces along one belt, from half a slot before its input end to half a
        ///        slot past its output end. With @p machine, the end farther from the machine is drawn out to
        ///        @p reach metres from the machine's centre (along the belt) if it falls short of that.
        private void BuildConveyor(ConveyorBelt belt, Transform parent, float width, Transform machine = null, float reach = 0f)
        {
            Vector3 a = Flat(belt.InputEndPosition), b = Flat(belt.OutputEndPosition);
            Vector3 dir = (b - a).normalized;
            const float halfSlot = 0.25f;
            a -= dir * halfSlot; b += dir * halfSlot;
            if (machine != null && reach > 0f)
            {
                Vector3 c = Flat(machine.position);
                float da = Mathf.Abs(Vector3.Dot(a - c, dir)), db = Mathf.Abs(Vector3.Dot(b - c, dir));
                if (da > db && da < reach) a -= dir * (reach - da);
                else if (db >= da && db < reach) b += dir * (reach - db);
            }
            int pieces = Mathf.Max(1, Mathf.RoundToInt(Vector3.Distance(a, b) / 2f));
            for (int i = 0; i < pieces; i++)
                AddConveyorPiece(parent, Vector3.Lerp(a, b, (float)i / pieces), Vector3.Lerp(a, b, (float)(i + 1) / pieces), width);
        }

        /// @brief One conveyor-long piece (2 m along its local x, 1 m wide, 0.4 m tall) stretched from a to b.
        private void AddConveyorPiece(Transform parent, Vector3 a, Vector3 b, float width)
        {
            Vector3 d = Flat(b - a);
            if (d.sqrMagnitude < 1e-4f) return;
            var piece = Spawn(conveyorModel, parent);
            piece.position = Flat((a + b) * 0.5f);
            piece.rotation = Quaternion.LookRotation(d.normalized, Vector3.up) * Quaternion.Euler(0f, 90f, 0f);
            piece.localScale = new Vector3(d.magnitude / 2f, beltTop / 0.4f, width);
        }

        private void SkinWall(Transform wall)
        {
            if (wall.Find(SkinName) != null) return;
            HideRenderer(wall.GetComponent<MeshRenderer>());
            var root = SkinRoot(wall);
            Vector3 size = wall.lossyScale;
            bool alongX = size.x >= size.z;
            float length = alongX ? size.x : size.z;

            // structure-yellow-short: a beam between two posts, 1.1 m along its local z, 0.5 m tall.
            int pieces = Mathf.Max(1, Mathf.RoundToInt(length / 1.2f));
            float pieceLength = length / pieces;
            Vector3 axis = alongX ? Vector3.right : Vector3.forward;
            Vector3 start = Flat(wall.position) - axis * (length / 2f);
            for (int i = 0; i < pieces; i++)
            {
                var piece = Spawn(barrierModel, root);
                piece.position = start + axis * (pieceLength * (i + 0.5f));
                piece.rotation = Quaternion.Euler(0f, alongX ? 90f : 0f, 0f);
                piece.localScale = new Vector3(1f, 1f, pieceLength / 1.1f);
            }
        }

        private void SkinArrow(Transform arrow)
        {
            if (arrow.Find(SkinName) != null) return;
            HideRenderer(arrow.GetComponent<MeshRenderer>());
            var root = SkinRoot(arrow);
            var decal = Spawn(arrowDecalModel, root);
            // The primitive arrow points along its +z; the decal's arrow points along its +x.
            decal.position = new Vector3(arrow.position.x, 0.015f, arrow.position.z);
            decal.rotation = Quaternion.Euler(0f, arrow.eulerAngles.y - 90f, 0f);
            decal.localScale = Vector3.one * arrowScale;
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
                    var pad = Spawn(parkingDecalModel, root);
                    pad.position = new Vector3(c.x, 0.012f, c.z);
                    pad.localScale = Vector3.one * 1.1f;
                }
            }
        }

        /// @brief Replaces the oversized ground plane (it runs ~7 m past the factory at both ends) with a slab
        ///        that just covers what was built. The plane keeps its collider and NavMesh; only its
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

            if (floorSlab == null)
            {
                floorSlab = Primitive(PrimitiveType.Cube, transform, SkinName + "_Floor");
                floorSlab.GetComponent<Renderer>().sharedMaterial = floorMaterial;
            }
            const float margin = 1.5f, thickness = 0.3f;
            floorSlab.position = new Vector3(b.center.x, -thickness / 2f, b.center.z);
            floorSlab.rotation = Quaternion.identity;
            floorSlab.localScale = Vector3.Scale(new Vector3(b.size.x + 2f * margin, thickness, b.size.z + 2f * margin),
                                                 new Vector3(1f / transform.lossyScale.x, 1f / transform.lossyScale.y, 1f / transform.lossyScale.z));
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
                HideRenderer(agv.GetComponent<MeshRenderer>());
                foreach (var r in agv.GetComponentsInChildren<MeshRenderer>(true))
                    if (r.GetComponentInParent<JobVisual>() == null) HideRenderer(r);

                var root = SkinRoot(t);
                root.position = Flat(t.position);
                var model = KenneyAgvModel.Build(root, new KenneyAgvModel.Parts
                {
                    Base = agvChassisModel, Console = agvConsoleModel, Pole = beaconModel, Kenney = kenneyMaterial,
                });
                agvModels.Add((agv, model));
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

        /// @brief Lamp colour, roller spin, bridge and box path for every AGV.
        /// @details The sim's handshake: the AGV parks facing the belt end (1.5 m short of it), a 1.5 s timer
        ///          counts down while it is aligned, then the job changes hands in one step (picked up onto the
        ///          lift, or dropped at the belt end). Over the countdown this plays: bridge out (first 18%),
        ///          box rolls between belt end and deck (20-80%), bridge in (last 16%). The box ends where the
        ///          sim puts the job at the transfer, so nothing jumps.
        private void AnimateAgvs()
        {
            handoffBoxes.Clear();
            float dt = Time.deltaTime;
            for (int i = agvModels.Count - 1; i >= 0; i--)
            {
                var (agv, model) = agvModels[i];
                if (agv == null || model == null) { agvModels.RemoveAt(i); continue; }

                model.SetLamp(agv.IsOutOfService ? KenneyAgvModel.Red
                    : agv.State is AGVState.Idle or AGVState.ReturningToParking ? KenneyAgvModel.Green
                    : KenneyAgvModel.Amber);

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
                    model.SetBridge(0f);
                    continue;
                }

                // Bridge reaches from the deck's front edge to the belt end.
                Vector3 fwd = Flat(agv.transform.forward).normalized;
                Vector3 nose = Flat(model.transform.TransformPoint(0f, 0f, KenneyAgvModel.DeckFront));
                Vector3 beltEnd = Flat(dock.HandshakePosition);
                float reach = Mathf.Max(0f, Vector3.Dot(beltEnd - nose, fwd));
                float extend = p < 0.5f ? Mathf.SmoothStep(0f, 1f, p / 0.18f) : 1f - Mathf.SmoothStep(0f, 1f, (p - 0.84f) / 0.16f);
                model.SetBridge(reach * extend);

                // Box path and roller spin.
                float t = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.2f, 0.8f, p));
                var job = FJob.GetValue(agv) as JobVisual;
                var carry = FCarryPos.GetValue(agv) as Transform;
                if (job == null || carry == null || !boxOf.TryGetValue(job.transform, out var entry)) continue;
                Vector3 deck = Flat(carry.position) + Vector3.up * KenneyAgvModel.DeckTop;
                Vector3 end = beltEnd + Vector3.up * beltTop;
                Vector3 pos;
                if (pickup)
                {
                    // From its place at the head of the belt, along the belt to its end, then over the bridge.
                    // A job arriving on the floor's input belt is kept hidden under the floor by the sim until
                    // the transfer; it rolls in from one slot up the belt.
                    bool staged = entry.job.position.y < -1f;
                    Vector3 start = staged ? end + fwd * 0.5f : RestPosition(entry.job, entry.baseLocal, false);
                    float d1 = Vector3.Distance(start, end), d2 = Vector3.Distance(end, deck);
                    float s = t * (d1 + d2);
                    pos = s <= d1 ? Vector3.Lerp(start, end, d1 > 0f ? s / d1 : 1f)
                                  : Vector3.Lerp(end, deck, d2 > 0f ? (s - d1) / d2 : 1f);
                }
                else pos = Vector3.Lerp(deck, end, t);
                handoffBoxes[job.transform] = pos;

                if (pauseAtHandoff > 0f && p >= pauseAtHandoff)
                {
                    pauseAtHandoff = 0f;
                    PausedAgv = agv;
                    Time.timeScale = 0f;
                }

                bool rolling = p > 0.2f && p < 0.8f;
                float speed = rolling ? (pickup ? -1.2f : 1.2f) : 0f;
                model.SpinRollers(speed, dt);
            }
        }

        /// @brief Gives each job an untinted Kenney box, lifted onto the belt / AGV plate.
        /// @details JobVisual tints its renderer by job state, which turns the brown box nearly black; that
        ///          renderer is hidden and the box added here rides along as a sibling, so it moves, hides and
        ///          parents exactly as the job does.
        private void SkinJobs()
        {
            foreach (var job in FindObjectsByType<JobVisual>(FindObjectsInactive.Include, FindObjectsSortMode.None))
            {
                if (!skinnedJobs.Add(job.GetInstanceID())) continue;
                Transform t = job.transform;
                var model = t.Find("KenneyVisual");
                foreach (var r in job.GetComponentsInChildren<Renderer>(true)) HideRenderer(r);

                var box = Spawn(jobBoxModel, t);
                box.name = SkinName;
                if (model != null)
                {
                    box.localPosition = model.localPosition;
                    box.localRotation = model.localRotation;
                    box.localScale = model.localScale;
                }
                else
                {
                    // Primitive job prefab: a 0.4 m box centred on the token.
                    Vector3 s0 = t.lossyScale;
                    box.localScale = new Vector3(0.4f / 0.6f / s0.x, 0.4f / 0.55f / s0.y, 0.4f / 0.5f / s0.z);
                }
                var entry = (t, box, box.localPosition);
                jobBoxes.Add(entry);
                boxOf[t] = entry;
            }
        }

        private readonly Dictionary<Transform, (Transform job, Transform box, Vector3 baseLocal)> boxOf = new();

        /// @brief Where a job's box rests: on the AGV deck when carried, else on the belt (on a belt, or at a
        ///        machine's centre while processing).
        private Vector3 RestPosition(Transform job, Vector3 baseLocal, bool carried)
        {
            Vector3 p = job.TransformPoint(baseLocal);
            p.y = carried ? KenneyAgvModel.DeckTop : beltTop;
            return p;
        }

        /// @brief Places every visible box: on the path of a handoff in progress, else at its rest position.
        ///        Only the box model moves; the job token stays where the simulation put it.
        private void SeatJobBoxes()
        {
            for (int i = jobBoxes.Count - 1; i >= 0; i--)
            {
                var (job, box, baseLocal) = jobBoxes[i];
                if (job == null || box == null) { boxOf.Remove(job); jobBoxes.RemoveAt(i); continue; }
                if (handoffBoxes.TryGetValue(job, out var p)) { box.position = p; continue; }
                if (!job.gameObject.activeInHierarchy || job.position.y < -1f)   // staged below the floor
                {
                    box.localPosition = baseLocal;   // back under the floor with it, in case a handoff left it up
                    continue;
                }
                bool carried = job.parent != null && job.parent.name == "CarryPos";
                box.position = RestPosition(job, baseLocal, carried);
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

            // Mild bloom so the (already emissive) status lamps glow. Built at runtime: no scene or asset change.
            var volume = gameObject.AddComponent<Volume>();
            volume.isGlobal = true;
            volume.profile = ScriptableObject.CreateInstance<VolumeProfile>();
            var bloom = volume.profile.Add<Bloom>(true);
            bloom.threshold.Override(1.0f);
            bloom.intensity.Override(1.2f);
            bloom.scatter.Override(0.6f);
            var vignette = volume.profile.Add<Vignette>(true);
            vignette.intensity.Override(0.22f);
            RenderSettings.skybox = null;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Trilight;
            RenderSettings.ambientSkyColor = new Color(0.62f, 0.62f, 0.75f);
            RenderSettings.ambientEquatorColor = new Color(0.45f, 0.45f, 0.55f);
            RenderSettings.ambientGroundColor = new Color(0.25f, 0.25f, 0.3f);
            RenderSettings.fog = false;

            foreach (var light in FindObjectsByType<Light>(FindObjectsSortMode.None))
            {
                if (light.type != LightType.Directional) continue;
                light.shadows = LightShadows.Soft;
                light.shadowStrength = 0.55f;
                light.intensity = 1.1f;
                light.color = new Color(1f, 0.96f, 0.9f);
            }

            var floor = GameObject.Find("FactoryGrid");
            if (floor != null && floor.TryGetComponent(out Renderer fr))
                floorMaterial = new Material(fr.sharedMaterial) { name = "KenneySkin_Floor", color = floorColor };
        }

        /// @brief Hides the belt's primitive slab. Called before the skin adds anything under the belt.
        private static void HideBeltPrimitive(ConveyorBelt belt)
        {
            foreach (var r in belt.GetComponentsInChildren<MeshRenderer>(true))
                if (r.GetComponentInParent<JobVisual>() == null) HideRenderer(r);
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

        private Transform Spawn(GameObject model, Transform parent)
        {
            var go = Instantiate(model, parent, false);
            // Removed at once, not at end of frame: nothing the skin adds may ever touch physics or the NavMesh bake.
            foreach (var c in go.GetComponentsInChildren<Collider>()) DestroyImmediate(c);
            return go.transform;
        }

        private static Transform Primitive(PrimitiveType type, Transform parent, string name)
        {
            var go = GameObject.CreatePrimitive(type);
            go.name = name;
            DestroyImmediate(go.GetComponent<Collider>());
            go.transform.SetParent(parent, false);
            return go.transform;
        }

        private static Vector3 Flat(Vector3 v) => new Vector3(v.x, 0f, v.z);

#if UNITY_EDITOR
        private const string Kit = "Assets/Art/kenney_factory-kit_3.0/Models/FBX format/";

        private void OnValidate() => FillModels();
        private void Reset() => FillModels();

        /// @brief Fills empty model slots from the Kenney kit, so the component works when added by hand.
        private void FillModels()
        {
            GameObject Load(string name) => AssetDatabase.LoadAssetAtPath<GameObject>(Kit + name + ".fbx");
            if (millModel == null) millModel = Load("machine");
            if (latheModel == null) latheModel = Load("machine-window");
            if (weldModel == null) weldModel = Load("machine-connection-pipe");
            if (inspectModel == null) inspectModel = Load("scanner-high");
            if (assembleModel == null) assembleModel = Load("machine-connection-hole");
            if (conveyorModel == null) conveyorModel = Load("conveyor-long-stripe-sides");
            if (beaconModel == null) beaconModel = Load("warning-orange");
            if (agvChassisModel == null) agvChassisModel = Load("button-floor-square");
            if (agvConsoleModel == null) agvConsoleModel = Load("screen-small");
            if (kenneyMaterial == null) kenneyMaterial = AssetDatabase.LoadAssetAtPath<Material>("Assets/Art/Mats/Kenney_Colormap.mat");
            if (barrierModel == null) barrierModel = Load("structure-short");
            if (arrowDecalModel == null) arrowDecalModel = Load("indicator-special-arrow");
            if (parkingDecalModel == null) parkingDecalModel = Load("indicator-special-area");
            if (hopperModel == null) hopperModel = Load("hopper-square");
            if (boxPileModel == null) boxPileModel = Load("box-large");
            if (jobBoxModel == null) jobBoxModel = Load("box-small");
        }
#endif
    }
}
