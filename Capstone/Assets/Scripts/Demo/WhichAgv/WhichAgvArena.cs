using System.Collections.Generic;
using TMPro;
using UnityEngine;

namespace Assets.Scripts.Demo.WhichAgv
{
    /// @brief One copy of the "Which AGV?" floor: a small layout-D factory, two AGVs, and the round loop.
    ///
    /// @details The floor is a 2 x 3 machine version of layout D: passthrough machines (input belt north,
    /// output belt south), a clockwise one-way perimeter loop and a westbound middle aisle. Each round a
    /// finished job comes out on one machine's output belt; the agent picks AGV A or B; the chosen AGV drives
    /// the shortest legal route to that belt's end, hands the box over its roller bridge, and both AGVs go
    /// back to their bays. Reward = - route length / @ref MaxRoute, known at the moment of the choice, so the
    /// episode (one decision) ends there and the drive is only shown.
    ///
    /// A waits in a bay beside the middle aisle, B in a bay off the right side of the loop. Routes (m):
    /// <code>
    ///   job at      A      B     closer-looking   right pick
    ///   M0 (-4,0)    1.5   55.9   A                A
    ///   M1 ( 0,0)   34.5   51.9   A                A
    ///   M2 ( 4,0)   30.5   47.9   B   (trap)       A
    ///   R0 (-4,-6)  44.5   12.9   A   (trap)       B
    ///   R1 ( 0,-6)  40.5    8.9   A   (trap)       B
    ///   R2 ( 4,-6)  36.5    4.9   B                B
    /// </code>
    /// (plus ~2 m to pull out of the bay). Sending the closer-looking AGV is right for half the jobs, the
    /// same as a coin flip; every wrong pick costs 17 m or more.
    public class WhichAgvArena : MonoBehaviour
    {
        public const int StationCount = 6;
        public const float MaxRoute = 60f;

        // ── Floor geometry (arena-local metres; +z north, +x east) ──────────
        private static readonly float[] Cols = { -4f, 0f, 4f };
        private const float Row0 = 3f, Row1 = -3f;     // machine row centres
        private const float Strip = 1.75f;             // machine centre to aisle edge (belt end)
        private const float TopSpine = 6f, BotSpine = -6f, VertX = 6.25f;
        private const float LaneHalf = 1.25f;
        private float beltTop = 0.44f;                 // set from the fitted machine model
        private const float CarryAhead = 0.6f;         // where the box rides on the AGV deck, ahead of its centre

        private static readonly Vector3[] BayPos = { new Vector3(-2f, 0f, 1.95f), new Vector3(7.75f, 0f, -2.5f) };
        private static readonly float[] BayYaw = { -90f, 180f };        // A faces west, B faces south
        private static readonly Color[] AgvColor = { FactoryKit.Teal, new Color(1f, 0.62f, 0.27f) };
        public static readonly string[] AgvName = { "A", "B" };

        // Lane graph. Docks sit on the lanes; the two merge points are where A and B join traffic.
        private const int TL = 0, TR = 1, MR = 2, BM = 3, BR = 4, BL = 5, ML = 6, M2 = 7, M1 = 8, AM = 9, M0 = 10, R2 = 11, R1 = 12, R0 = 13;
        private static readonly Vector3[] Node =
        {
            P(-VertX, TopSpine), P(VertX, TopSpine), P(VertX, 0f), P(VertX, -3.4f), P(VertX, BotSpine), P(-VertX, BotSpine),
            P(-VertX, 0f), P(4f, 0f), P(0f, 0f), P(-2.6f, 0f), P(-4f, 0f), P(4f, BotSpine), P(0f, BotSpine), P(-4f, BotSpine),
        };
        private static readonly (int from, int to)[] Edges =
        {
            (TL, TR), (TR, MR), (MR, BM), (BM, BR),                 // top spine east, right side south
            (BR, R2), (R2, R1), (R1, R0), (R0, BL),                 // bottom spine west
            (BL, ML), (ML, TL),                                     // left side north
            (MR, M2), (M2, M1), (M1, AM), (AM, M0), (M0, ML),       // middle aisle west
        };
        private static readonly int[] StationNode = { M0, M1, M2, R0, R1, R2 };
        private static readonly int[] MergeNode = { AM, BM };

        private static List<Vector3>[,] routes;   // [agv, station] arena-local waypoints, bay first, dock last
        private static float[,] routeLength;

        /// @brief Route length (m) for @p agv to reach @p station.
        public static float RouteLength(int agv, int station) { EnsureRoutes(); return routeLength[agv, station]; }
        /// @brief The AGV with the shorter route to @p station.
        public static int ShortPick(int station) => RouteLength(0, station) <= RouteLength(1, station) ? 0 : 1;
        /// @brief The AGV that looks closer (straight-line distance from its bay to the dock).
        public static int CloserLooking(int station)
        {
            Vector3 dock = Node[StationNode[station]];
            return Vector3.Distance(BayPos[0], dock) <= Vector3.Distance(BayPos[1], dock) ? 0 : 1;
        }

        // ── Per-arena state ──────────────────────────────────────────────────
        private enum Phase { Waiting, Emerging, Deciding, Driving, Docking, Handoff, Holding }

        private WhichAgvDemo demo;
        private WhichAgvAgent agent;
        private bool hero;
        private float speed;            // AGV m/s (sim time)
        private float paceScale;        // < 1 makes the non-driving phases quicker (background copies)

        private readonly Transform[] agvs = new Transform[2];
        private readonly FactoryAgvModel[] models = new FactoryAgvModel[2];
        private readonly LineRenderer[] lines = new LineRenderer[2];
        private readonly TextMeshPro[] labels = new TextMeshPro[2];
        private Transform box, ring;
        private TextMeshPro popup;

        private Phase phase = Phase.Waiting;
        private float phaseTime, phaseLength;
        private int station = -1, chosen = -1, waypoint;
        private List<Vector3> route;

        public bool IsHero => hero;
        public int Station => station;

        // ── Build ────────────────────────────────────────────────────────────

        /// @brief Builds the floor, AGVs and markers under this transform.
        public void Build(WhichAgvDemo owner, WhichAgvAgent a, bool isHero, float agvSpeed, float pace)
        {
            demo = owner; agent = a; hero = isHero; speed = agvSpeed; paceScale = pace;
            EnsureRoutes();
            var art = owner.Art;

            // Tiled ground, lighter lane strips, painted chevrons for the one-way lanes.
            FactoryKit.Ground(art, transform, new Vector3(0.5f, 0f, 0f), new Vector2(17f, 15.8f));
            Color lane = WhichAgvDemo.LaneColor;
            Slab(P(0f, TopSpine) + Vector3.up * 0.003f, new Vector3(2f * VertX + 2f * LaneHalf, 0.006f, 2f * LaneHalf), lane);
            Slab(P(0f, BotSpine) + Vector3.up * 0.003f, new Vector3(2f * VertX + 2f * LaneHalf, 0.006f, 2f * LaneHalf), lane);
            Slab(P(-VertX, 0f) + Vector3.up * 0.003f, new Vector3(2f * LaneHalf, 0.006f, 2f * TopSpine + 2f * LaneHalf), lane);
            Slab(P(VertX, 0f) + Vector3.up * 0.003f, new Vector3(2f * LaneHalf, 0.006f, 2f * TopSpine + 2f * LaneHalf), lane);
            Slab(P(0f, 0f) + Vector3.up * 0.003f, new Vector3(2f * (VertX - LaneHalf), 0.006f, 2f * LaneHalf), lane);
            foreach (var (x, z, yaw) in new[]
                     {
                         (-2f, TopSpine, 90f), (2f, TopSpine, 90f),                    // east
                         (VertX, 3f, 180f), (VertX, -4.9f, 180f),                       // south
                         (-2f, BotSpine, -90f), (2f, BotSpine, -90f),                   // west
                         (-VertX, -3f, 0f), (-VertX, 3f, 0f),                           // north
                         (2f, 0f, -90f), (-0.9f, 0f, -90f),                             // west (middle aisle)
                     })
                FactoryKit.Chevron(transform, P(x, z), yaw - 90f, 0.9f, FactoryKit.Orange);   // chevron points along +x

            // Passthrough machines (input north, output south, layout D); their own belts run aisle edge to aisle
            // edge. They keep working (animating): this floor is about the AGVs, not processing.
            for (int s = 0; s < StationCount; s++)
            {
                var m = FactoryKit.PlaceMachine(art.Machine(s), transform, MachinePos(s), 2f * Strip, true);
                m.SetWorking(true);
                if (m.Alert != null) m.Alert.sharedMaterial = FactoryKit.Flat(FactoryKit.Green, 1.6f);
                beltTop = m.BeltTop;
            }

            // Bays, AGVs, labels, route lines.
            for (int i = 0; i < 2; i++)
            {
                FactoryKit.Bay(transform, BayPos[i], BayYaw[i] + 180f, 1.2f, 1.8f, art);

                agvs[i] = new GameObject("AGV_" + AgvName[i]).transform;
                agvs[i].SetParent(transform, false);
                models[i] = FactoryAgvModel.Build(agvs[i]);
                models[i].SetAccent(AgvColor[i]);

                lines[i] = new GameObject("Route_" + AgvName[i]).AddComponent<LineRenderer>();
                lines[i].transform.SetParent(transform, false);
                lines[i].useWorldSpace = true;
                lines[i].alignment = LineAlignment.TransformZ;
                lines[i].transform.rotation = Quaternion.Euler(90f, 0f, 0f);   // lie flat on the floor
                lines[i].numCornerVertices = 3;
                lines[i].numCapVertices = 2;
                lines[i].shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                lines[i].enabled = false;

                if (hero)
                {
                    labels[i] = Text(AgvName[i], 5.5f, AgvColor[i]);
                    labels[i].fontStyle = FontStyles.Bold;
                }
            }

            box = Spawn(art.box, transform);
            box.localScale = Vector3.one * (0.42f / 1.26f);   // the crate is 1.26 m
            box.gameObject.SetActive(false);

            ring = Primitive(PrimitiveType.Cylinder, transform, WhichAgvDemo.Highlight, false);
            ring.GetComponent<Renderer>().sharedMaterial = FactoryKit.Flat(WhichAgvDemo.Highlight, 0.35f);
            ring.localScale = new Vector3(1.1f, 0.004f, 1.1f);
            ring.gameObject.SetActive(false);

            if (hero)
            {
                popup = Text("", 5f, Color.white);
                popup.gameObject.SetActive(false);
            }

            ResetAgvs();
            StartWaiting(0.3f);
        }

        // ── Round loop ───────────────────────────────────────────────────────

        private void Update()
        {
            if (demo == null) return;
            float dt = Time.deltaTime;
            phaseTime += dt;
            switch (phase)
            {
                case Phase.Waiting:
                    if (phaseTime >= phaseLength) StartRound();
                    break;
                case Phase.Emerging:
                {
                    // The finished part slides out of the machine to the head of its output belt.
                    float t = Mathf.SmoothStep(0f, 1f, phaseTime / phaseLength);
                    box.localPosition = Vector3.Lerp(MachinePos(station) + Vector3.up * beltTop, BeltHead(station), t);
                    if (phaseTime >= phaseLength)
                    {
                        phase = Phase.Deciding;
                        agent.RequestDecision();
                    }
                    break;
                }
                case Phase.Driving:
                    Drive(dt);
                    break;
                case Phase.Docking:
                    if (TurnToward(agvs[chosen], Vector3.forward, dt)) { phase = Phase.Handoff; phaseTime = 0f; phaseLength = Pace(0.9f); }
                    break;
                case Phase.Handoff:
                    Handoff();
                    break;
                case Phase.Holding:
                    if (phaseTime >= phaseLength) { ResetAgvs(); StartWaiting(Pace(0.25f)); }
                    break;
            }

            if (ring.gameObject.activeSelf)
            {
                float pulse = 1f + 0.12f * Mathf.Sin(Time.time * 8f);
                ring.localScale = new Vector3(1.1f * pulse, 0.004f, 1.1f * pulse);
            }
        }

        private void LateUpdate()
        {
            if (!hero) return;
            var cam = demo.HeroCamera;
            if (cam == null) return;
            for (int i = 0; i < 2; i++)
                Billboard(labels[i], agvs[i].position + Vector3.up * 1.5f, cam);
            if (popup.gameObject.activeSelf) Billboard(popup, transform.TransformPoint(BeltHead(station)) + Vector3.up * 2.1f, cam);
        }

        private void StartWaiting(float seconds)
        {
            phase = Phase.Waiting; phaseTime = 0f; phaseLength = seconds;
        }

        private void StartRound()
        {
            station = demo.NextStation();
            box.gameObject.SetActive(true);
            box.localRotation = Quaternion.identity;
            box.localPosition = MachinePos(station) + Vector3.up * beltTop;
            // Pulsing marker on the floor where the AGV will have to stop.
            ring.localPosition = P(Cols[station % 3], (station < 3 ? Row0 : Row1) - Strip - 0.7f) + Vector3.up * 0.02f;
            ring.gameObject.SetActive(true);
            phase = Phase.Emerging; phaseTime = 0f; phaseLength = Pace(0.5f);
        }

        /// @brief The agent's choice for the current job: score it, show both routes, start the drive.
        /// @return The reward for the choice.
        public float Choose(int agv)
        {
            chosen = Mathf.Clamp(agv, 0, 1);
            float mine = RouteLength(chosen, station), other = RouteLength(1 - chosen, station);
            bool shortPick = mine <= other;
            demo.RecordPick(this, shortPick);

            ShowRoute(chosen, shortPick ? WhichAgvDemo.Good : WhichAgvDemo.Bad, hero ? 0.32f : 0.45f);
            if (hero) ShowRoute(1 - chosen, WhichAgvDemo.Faint, 0.12f);
            if (hero)
            {
                popup.text = $"{AgvName[chosen]}: {mine:0} m\n<size=70%>{(shortPick ? "short route" : $"long way round (+{mine - other:0} m)")}</size>";
                popup.color = shortPick ? WhichAgvDemo.Good : WhichAgvDemo.Bad;
                popup.gameObject.SetActive(true);
            }

            route = routes[chosen, station];
            waypoint = 1;
            phase = Phase.Driving; phaseTime = 0f;
            return -mine / MaxRoute;
        }

        /// @brief Asks again for a decision that a policy switch (Agent.SetModel) may have dropped.
        public void RerequestIfDeciding()
        {
            if (phase == Phase.Deciding) agent.RequestDecision();
        }

        /// @brief Observation: which machine has the job (one-hot), and where A and B wait.
        public void WriteObservations(Unity.MLAgents.Sensors.VectorSensor sensor)
        {
            for (int s = 0; s < StationCount; s++) sensor.AddObservation(s == station ? 1f : 0f);
            for (int i = 0; i < 2; i++)
            {
                sensor.AddObservation(BayPos[i].x / 10f);
                sensor.AddObservation(BayPos[i].z / 10f);
            }
        }

        // Turn-then-move along the route, as the simulation's AGVs do.
        private void Drive(float dt)
        {
            var agv = agvs[chosen];
            Vector3 target = route[waypoint];
            Vector3 to = target - agv.localPosition;
            to.y = 0f;
            float step = speed * dt;
            if (to.magnitude > 1e-3f && !TurnToward(agv, to, dt)) return;
            if (to.magnitude <= step)
            {
                agv.localPosition = target;
                if (++waypoint >= route.Count) { phase = Phase.Docking; phaseTime = 0f; }
            }
            else agv.localPosition += to.normalized * step;
        }

        // Deck up to belt height, bridge out, box across from the belt to the deck while the rollers turn,
        // bridge in, deck down (FactoryAgvModel.HandoffPose).
        private void Handoff()
        {
            float p = Mathf.Clamp01(phaseTime / phaseLength);
            var agv = agvs[chosen];
            var model = models[chosen];

            Vector3 beltEnd = P(Cols[station % 3], (station < 3 ? Row0 : Row1) - Strip);
            float nose = agv.localPosition.z + FactoryAgvModel.DeckFront;
            float reach = Mathf.Max(0f, beltEnd.z - nose);
            var (lift, bridge) = FactoryAgvModel.HandoffPose(p, Mathf.Max(0f, beltTop - FactoryAgvModel.DeckTop), reach);
            model.SetLift(lift);
            model.SetBridge(bridge);

            float t = FactoryAgvModel.RollProgress(p);
            Vector3 head = BeltHead(station), end = beltEnd + Vector3.up * beltTop;
            Vector3 deck = agv.localPosition + Vector3.forward * CarryAhead + Vector3.up * (FactoryAgvModel.DeckTop + lift);
            float d1 = Vector3.Distance(head, end), d2 = Vector3.Distance(end, deck);
            float s = t * (d1 + d2);
            box.localPosition = s <= d1 ? Vector3.Lerp(head, end, s / d1) : Vector3.Lerp(end, deck, (s - d1) / Mathf.Max(1e-3f, d2));
            model.SpinRollers(p > 0.3f && p < 0.75f ? -1.2f : 0f, Time.deltaTime);
            if (hero && demo.pauseAtHandoff > 0f && p >= demo.pauseAtHandoff)
            {
                demo.pauseAtHandoff = 0f;
                demo.Pause();
            }

            if (p >= 1f)
            {
                model.SetLift(0f);
                model.SetBridge(0f);
                ring.gameObject.SetActive(false);
                box.SetParent(agv, true);   // ride along for the hold
                phase = Phase.Holding; phaseTime = 0f; phaseLength = Pace(0.45f);
            }
        }

        private void ResetAgvs()
        {
            if (box != null)
            {
                box.SetParent(transform, true);
                box.gameObject.SetActive(false);
            }
            for (int i = 0; i < 2; i++)
            {
                agvs[i].localPosition = BayPos[i];
                agvs[i].localRotation = Quaternion.Euler(0f, BayYaw[i], 0f);
                models[i].SetLift(0f);
                models[i].SetBridge(0f);
                lines[i].enabled = false;
            }
            if (popup != null) popup.gameObject.SetActive(false);
            ring.gameObject.SetActive(false);
            chosen = -1;
        }

        private void ShowRoute(int agv, Color color, float width)
        {
            var pts = routes[agv, station];
            var line = lines[agv];
            line.positionCount = pts.Count;
            for (int k = 0; k < pts.Count; k++)
                line.SetPosition(k, transform.TransformPoint(pts[k] + Vector3.up * (agv == chosen ? 0.03f : 0.02f)));
            line.widthMultiplier = width;
            line.sharedMaterial = WhichAgvDemo.LineMaterial(color);
            line.enabled = true;
        }

        private bool TurnToward(Transform t, Vector3 dir, float dt)
        {
            dir.y = 0f;
            if (dir.sqrMagnitude < 1e-6f) return true;
            var want = Quaternion.LookRotation(dir.normalized, Vector3.up);
            t.localRotation = Quaternion.RotateTowards(t.localRotation, want, 540f * dt);
            return Quaternion.Angle(t.localRotation, want) < 0.5f;
        }

        private float Pace(float heroSeconds) => heroSeconds * paceScale;

        // ── Routing (static: every arena has the same floor) ─────────────────

        private static void EnsureRoutes()
        {
            if (routes != null) return;
            routes = new List<Vector3>[2, StationCount];
            routeLength = new float[2, StationCount];
            for (int a = 0; a < 2; a++)
                for (int s = 0; s < StationCount; s++)
                {
                    var nodes = ShortestPath(MergeNode[a], StationNode[s]);
                    var pts = new List<Vector3> { BayPos[a] };
                    foreach (int n in nodes) pts.Add(Node[n]);
                    float len = 0f;
                    for (int k = 1; k < pts.Count; k++) len += Vector3.Distance(pts[k - 1], pts[k]);
                    routes[a, s] = pts;
                    routeLength[a, s] = len;
                }
        }

        /// @brief Dijkstra on the one-way lane graph (14 nodes).
        private static List<int> ShortestPath(int from, int to)
        {
            int n = Node.Length;
            var dist = new float[n];
            var prev = new int[n];
            var done = new bool[n];
            for (int i = 0; i < n; i++) { dist[i] = float.MaxValue; prev[i] = -1; }
            dist[from] = 0f;
            for (int iter = 0; iter < n; iter++)
            {
                int u = -1;
                for (int i = 0; i < n; i++) if (!done[i] && (u < 0 || dist[i] < dist[u])) u = i;
                if (u < 0 || dist[u] == float.MaxValue) break;
                done[u] = true;
                foreach (var (f, t) in Edges)
                {
                    if (f != u) continue;
                    float d = dist[u] + Vector3.Distance(Node[f], Node[t]);
                    if (d < dist[t]) { dist[t] = d; prev[t] = u; }
                }
            }
            var path = new List<int>();
            for (int v = to; v >= 0; v = prev[v]) path.Insert(0, v);
            if (path.Count == 0 || path[0] != from) throw new System.InvalidOperationException($"No route from {from} to {to}");
            return path;
        }

        // ── Construction helpers ─────────────────────────────────────────────

        private static Vector3 P(float x, float z) => new Vector3(x, 0f, z);
        private static Vector3 MachinePos(int s) => P(Cols[s % 3], s < 3 ? Row0 : Row1);
        private Vector3 BeltHead(int s) => P(Cols[s % 3], (s < 3 ? Row0 : Row1) - Strip + 0.35f) + Vector3.up * beltTop;

        private Transform Slab(Vector3 centre, Vector3 size, Color color)
        {
            var s = Primitive(PrimitiveType.Cube, transform, color, false);
            s.localPosition = centre;
            s.localScale = size;
            return s;
        }

        private static Transform Spawn(GameObject model, Transform parent) => FactoryKit.Spawn(model, parent).transform;

        private static Transform Primitive(PrimitiveType type, Transform parent, Color color, bool emissive)
        {
            var go = GameObject.CreatePrimitive(type);
            DestroyImmediate(go.GetComponent<Collider>());
            go.transform.SetParent(parent, false);
            go.GetComponent<Renderer>().sharedMaterial = FactoryKit.Flat(color, emissive ? 1.8f : 0f);
            return go.transform;
        }

        private TextMeshPro Text(string text, float size, Color color)
        {
            var go = new GameObject("Label");
            go.transform.SetParent(transform, false);
            var tmp = go.AddComponent<TextMeshPro>();
            tmp.text = text;
            tmp.fontSize = size;
            tmp.color = color;
            tmp.alignment = TextAlignmentOptions.Center;
            tmp.textWrappingMode = TextWrappingModes.NoWrap;
            tmp.outlineWidth = 0.2f;
            tmp.outlineColor = new Color32(20, 20, 30, 255);
            return tmp;
        }

        private static void Billboard(TextMeshPro t, Vector3 worldPos, Camera cam)
        {
            if (t == null) return;
            t.transform.position = worldPos;
            t.transform.rotation = Quaternion.LookRotation(t.transform.position - cam.transform.position, cam.transform.up);
        }
    }
}
