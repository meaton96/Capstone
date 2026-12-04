using System.Collections.Generic;
using UnityEngine;

namespace Assets.Scripts.Demo
{
    /// @brief Builders shared by the demo visuals: fitted machines and belts, floor markings, flat palette colours.
    ///
    /// @details Everything returned is visual only: colliders on spawned models are removed at once, so nothing
    /// here can touch physics or a NavMesh bake.
    public static class FactoryKit
    {
        // Palette of the LowPoly Factory packs (sampled from their render).
        public static readonly Color Steel = Hex(0x606877);
        public static readonly Color Slate = Hex(0x4a5263);
        public static readonly Color Dark = Hex(0x2f3542);
        public static readonly Color Panel = Hex(0x596171);
        public static readonly Color BeltBlue = Hex(0x7489ad);
        public static readonly Color Orange = Hex(0xde9720);
        public static readonly Color Cyan = Hex(0x85d2eb);
        public static readonly Color Teal = Hex(0x4fc9b0);
        public static readonly Color Green = Hex(0x5ccf7f);
        public static readonly Color Amber = Hex(0xffc23d);
        public static readonly Color Red = Hex(0xe0524a);

        private static Material template;
        private static readonly Dictionary<(Color, float), Material> flats = new();

        /// @brief Must be called once with the art asset before anything else here is used.
        public static void Init(FactoryArt art)
        {
            if (art != null && art.palette != null) template = art.palette;
        }

        /// @brief A flat colour on the pack's lit material (same lighting as the models). @p glow > 0 adds emission.
        public static Material Flat(Color c, float glow = 0f)
        {
            if (flats.TryGetValue((c, glow), out var m) && m != null) return m;
            m = template != null ? new Material(template) : new Material(Shader.Find("Universal Render Pipeline/Lit"));
            m.name = $"Flat_{ColorUtility.ToHtmlStringRGB(c)}{(glow > 0f ? $"_glow{glow:0.#}" : "")}";
            m.mainTexture = null;
            m.color = c;
            if (glow > 0f)
            {
                m.EnableKeyword("_EMISSION");
                m.SetColor("_EmissionColor", c * glow);
            }
            flats[(c, glow)] = m;
            return m;
        }

        /// @brief A passthrough machine fitted to a belt line.
        public class Machine
        {
            public Transform Root;
            public Animator[] Animators;
            public Renderer Alert;      ///< the roof lamp, or null
            public float BeltTop;       ///< height of the belt surface (m)

            /// @brief Runs or freezes the machine's own animations (robots, presses, gears...).
            public void SetWorking(bool on)
            {
                foreach (var a in Animators) if (a != null) a.speed = on ? 1f : 0f;
            }
        }

        /// @brief Places a passthrough machine so its built-in belt spans @p length metres centred on @p centre
        ///        (parent-local), running along the parent's z axis.
        /// @param flowToMinusZ True when material moves toward -z (south), as in layout D.
        public static Machine PlaceMachine(GameObject prefab, Transform parent, Vector3 centre, float length, bool flowToMinusZ)
        {
            var go = Spawn(prefab, parent);
            var t = go.transform;
            t.localPosition = Vector3.zero;
            t.localRotation = Quaternion.identity;
            t.localScale = Vector3.one;

            // The belt surface is the part drawn with the scrolling-texture shader; measure it unrotated.
            Bounds belt = default; bool any = false;
            foreach (var r in go.GetComponentsInChildren<Renderer>())
            {
                if (!IsBelt(r)) continue;
                var b = LocalBounds(r, t);
                if (!any) { belt = b; any = true; } else belt.Encapsulate(b);
            }
            if (!any) belt = new Bounds(Vector3.zero, new Vector3(length, 1f, 1f));
            float s = length / Mathf.Max(0.01f, belt.size.x);   // the pack's machines run their belt along local x

            // Prefab +x is the flow direction (the chevrons on the belt point that way).
            t.localRotation = Quaternion.Euler(0f, flowToMinusZ ? 90f : -90f, 0f);
            t.localScale = Vector3.one * s;
            Vector3 offset = t.localRotation * (new Vector3(belt.center.x, 0f, belt.center.z) * s);
            t.localPosition = new Vector3(centre.x, 0f, centre.z) - offset;

            Renderer alert = null;
            foreach (var r in go.GetComponentsInChildren<Renderer>(true))
                if (r.name.StartsWith("Alert")) { alert = r; break; }
            return new Machine
            {
                Root = t,
                Animators = go.GetComponentsInChildren<Animator>(true),
                Alert = alert,
                BeltTop = belt.max.y * s,
            };
        }

        /// @brief Lays the pack's straight conveyor from @p a to @p b (parent-local, material flows a to b),
        ///        @p scale x its native width and height.
        public static Transform PlaceConveyor(GameObject prefab, Transform parent, Vector3 a, Vector3 b, float scale)
        {
            var go = Spawn(prefab, parent);
            var t = go.transform;
            Vector3 d = b - a; d.y = 0f;
            float nativeLength = 8.11f;
            var bounds = default(Bounds); bool any = false;
            t.localPosition = Vector3.zero; t.localRotation = Quaternion.identity; t.localScale = Vector3.one;
            foreach (var r in go.GetComponentsInChildren<Renderer>())
            {
                var bb = LocalBounds(r, t);
                if (!any) { bounds = bb; any = true; } else bounds.Encapsulate(bb);
            }
            if (any) nativeLength = bounds.size.z;
            // The conveyor's belt runs along its local z; its chevrons point to -z.
            t.localRotation = Quaternion.LookRotation(-d.normalized, Vector3.up);
            t.localScale = new Vector3(scale, scale, d.magnitude / nativeLength);
            t.localPosition = (a + b) * 0.5f;
            t.localPosition = new Vector3(t.localPosition.x, 0f, t.localPosition.z);
            return t;
        }

        /// @brief The pack's ground plane cut to @p size (x by z) centred on @p centre, on a dark slab 0.3 m thick so
        ///        the floor reads as an island. Returns the root (move or resize it as one).
        public static Transform Ground(FactoryArt art, Transform parent, Vector3 centre, Vector2 size)
        {
            var root = new GameObject("Ground").transform;
            root.SetParent(parent, false);
            root.localPosition = new Vector3(centre.x, 0f, centre.z);
            var slab = Cube(root, Dark);
            slab.localPosition = new Vector3(0f, -0.151f, 0f);
            slab.localScale = new Vector3(size.x, 0.3f, size.y);
            if (art != null && art.ground != null)
            {
                var plane = Spawn(art.ground, root).transform;
                plane.localPosition = new Vector3(0f, 0.001f, 0f);
                plane.localRotation = Quaternion.identity;
                plane.localScale = new Vector3(size.x / art.groundSize, 1f, size.y / art.groundSize);
            }
            return root;
        }

        /// @brief A flat chevron painted on the floor, pointing along local +x rotated by @p yaw (degrees).
        public static void Chevron(Transform parent, Vector3 pos, float yaw, float size, Color color)
        {
            var root = new GameObject("Chevron").transform;
            root.SetParent(parent, false);
            root.localPosition = new Vector3(pos.x, 0.012f, pos.z);
            root.localRotation = Quaternion.Euler(0f, yaw, 0f);
            foreach (float side in new[] { -1f, 1f })
            {
                var bar = Cube(root, color);
                bar.localRotation = Quaternion.Euler(0f, side * 45f, 0f);
                bar.localPosition = new Vector3(-0.18f * size, 0f, side * 0.18f * size);
                bar.localScale = new Vector3(0.56f * size, 0.008f, 0.16f * size);
            }
        }

        /// @brief A parking bay: a painted outline of @p width x @p length (local x by z) with a cone at the front.
        public static void Bay(Transform parent, Vector3 pos, float yaw, float width, float length, FactoryArt art)
        {
            var root = new GameObject("Bay").transform;
            root.SetParent(parent, false);
            root.localPosition = new Vector3(pos.x, 0.011f, pos.z);
            root.localRotation = Quaternion.Euler(0f, yaw, 0f);
            const float w = 0.07f;
            foreach (float sx in new[] { -1f, 1f })
            {
                var side = Cube(root, Amber);
                side.localPosition = new Vector3(sx * width / 2f, 0f, 0f);
                side.localScale = new Vector3(w, 0.006f, length);
            }
            var back = Cube(root, Amber);
            back.localPosition = new Vector3(0f, 0f, -length / 2f);
            back.localScale = new Vector3(width + w, 0.006f, w);
            if (art != null && art.cone != null)
            {
                var cone = Spawn(art.cone, root).transform;
                cone.localPosition = new Vector3(width / 2f + 0.2f, 0f, -length / 2f + 0.1f);
                cone.localScale = Vector3.one * 0.55f;
            }
        }

        public static GameObject Spawn(GameObject model, Transform parent)
        {
            var go = Object.Instantiate(model, parent, false);
            foreach (var c in go.GetComponentsInChildren<Collider>(true)) Object.DestroyImmediate(c);
            foreach (var rb in go.GetComponentsInChildren<Rigidbody>(true)) Object.DestroyImmediate(rb);
            return go;
        }

        public static Transform Cube(Transform parent, Color color, float glow = 0f) =>
            Primitive(PrimitiveType.Cube, parent, color, glow);

        public static Transform Primitive(PrimitiveType type, Transform parent, Color color, float glow = 0f)
        {
            var go = GameObject.CreatePrimitive(type);
            Object.DestroyImmediate(go.GetComponent<Collider>());
            go.transform.SetParent(parent, false);
            go.GetComponent<Renderer>().sharedMaterial = Flat(color, glow);
            return go.transform;
        }

        private static bool IsBelt(Renderer r)
        {
            foreach (var m in r.sharedMaterials)
                if (m != null && m.shader != null && m.shader.name.Contains("TextureAnimation")) return true;
            return false;
        }

        /// @brief A renderer's bounds in @p space's local frame (space unrotated, unit scale).
        private static Bounds LocalBounds(Renderer r, Transform space)
        {
            var b = r.bounds;
            return new Bounds(space.InverseTransformPoint(b.center), b.size);
        }

        private static Color Hex(int rgb) =>
            new Color(((rgb >> 16) & 0xff) / 255f, ((rgb >> 8) & 0xff) / 255f, (rgb & 0xff) / 255f);
    }
}
