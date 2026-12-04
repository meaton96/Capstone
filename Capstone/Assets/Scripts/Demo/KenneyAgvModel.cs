using System.Collections.Generic;
using UnityEngine;

namespace Assets.Scripts.Demo
{
    /// @brief A roller-top AGV built from Kenney factory-kit parts and the kit's colour palette.
    ///
    /// @details Visual only, no colliders. Built under a unit-scale root at floor level whose +z is the
    /// vehicle's front. The front half is a roller deck (the load rides there); a telescoping roller
    /// bridge slides out of the deck's front edge to reach a belt during a handoff. Callers drive the
    /// animation: @ref SetBridge, @ref SpinRollers, @ref SetLamp. Used by @c KenneySkin on the simulation's
    /// AGVs and reusable by other demo scenes.
    public class KenneyAgvModel : MonoBehaviour
    {
        /// @brief Parts the model is assembled from.
        public struct Parts
        {
            public GameObject Base;      ///< button-floor-square (1 x 0.18 x 1 bevelled plate)
            public GameObject Console;   ///< screen-small (rear control console)
            public GameObject Pole;      ///< warning-orange (lamp mast)
            public Material Kenney;      ///< the kit's colormap material; palette colours are derived from it
        }

        /// @brief Height of the top of the rollers: a carried box sits here.
        public const float DeckTop = 0.31f;
        /// @brief Local z of the deck's front edge, where the bridge comes out.
        public const float DeckFront = 0.88f;

        // Kenney palette (sampled from the kit's colormap).
        public static readonly Color Body = Hex(0x5967a5);
        public static readonly Color Orange = Hex(0xe4a35e);
        public static readonly Color Dark = Hex(0x4d4d69);
        public static readonly Color Darker = Hex(0x323245);
        public static readonly Color Roller = Hex(0xa0a8c9);
        public static readonly Color RollerStripe = Hex(0x6e7aaf);
        public static readonly Color Teal = Hex(0x61c8af);
        public static readonly Color Green = Hex(0x61cb8b);
        public static readonly Color Amber = Hex(0xffc044);
        public static readonly Color Red = Hex(0xcf534f);

        private const float BaseHeight = 0.22f;
        private const float RollerRadius = 0.045f;
        private const float BridgeWidth = 0.56f;
        private const int BridgeRollers = 4;

        private static readonly Dictionary<(Color, bool), Material> palette = new();
        private static Material kenneyBase;

        private readonly List<Transform> rollers = new();
        private readonly List<Transform> bridgeRollers = new();
        private Transform bridge, bridgeBody;
        private Renderer bulb;
        private float rollerAngle;

        /// @brief Builds the model under @p parent (unit world scale, floor level, +z forward).
        public static KenneyAgvModel Build(Transform parent, Parts parts)
        {
            kenneyBase = parts.Kenney;
            var root = new GameObject("KenneyAgv").transform;
            root.SetParent(parent, false);
            var m = root.gameObject.AddComponent<KenneyAgvModel>();

            // Body: the bevelled plate stretched to run from the back of the sim's 1 m body to under its lift.
            // Painted the machines' blue, over an orange foot strip like the machine models have.
            var body = Part(parts.Base, root);
            body.localPosition = new Vector3(0f, 0.04f, 0.18f);
            body.localScale = new Vector3(0.92f, (BaseHeight - 0.04f) / 0.18f, 1.4f);
            foreach (var r in body.GetComponentsInChildren<Renderer>()) r.sharedMaterial = Palette(Body, false);
            var foot = Box(PrimitiveType.Cube, root, Orange, false);
            foot.localPosition = new Vector3(0f, 0.025f, 0.18f);
            foot.localScale = new Vector3(0.88f, 0.05f, 1.36f);

            // Rear console and lamp mast.
            var console = Part(parts.Console, root);
            console.localPosition = new Vector3(0.08f, BaseHeight - 0.01f, -0.3f);
            console.localScale = Vector3.one * 0.42f;
            var pole = Part(parts.Pole, root);
            pole.localPosition = new Vector3(-0.3f, BaseHeight - 0.01f, -0.38f);
            pole.localScale = Vector3.one * 0.38f;
            var bulbT = Box(PrimitiveType.Sphere, root, Amber, true);
            bulbT.localPosition = pole.localPosition + Vector3.up * (1.17f * 0.38f);
            bulbT.localScale = Vector3.one * 0.17f;
            m.bulb = bulbT.GetComponent<Renderer>();

            // Headlights: a hint of a face, and they show which end is the front.
            foreach (float x in new[] { -0.2f, 0.2f })
            {
                var eye = Box(PrimitiveType.Cube, root, Teal, true);
                eye.localPosition = new Vector3(x, 0.115f, 0.887f);
                eye.localScale = new Vector3(0.15f, 0.05f, 0.02f);
            }

            // Roller deck on the front of the body.
            foreach (float x in new[] { -0.41f, 0.41f })
            {
                var rail = Box(PrimitiveType.Cube, root, Dark, false);
                rail.localPosition = new Vector3(x, DeckTop - 0.02f, 0.44f);
                rail.localScale = new Vector3(0.06f, 0.07f, 0.9f);
            }
            for (int i = 0; i < 6; i++)
                m.rollers.Add(RollerAt(root, new Vector3(0f, DeckTop - RollerRadius, 0.04f + 0.16f * i), 0.76f));

            // Telescoping bridge, hidden until a handoff.
            m.bridge = new GameObject("Bridge").transform;
            m.bridge.SetParent(root, false);
            m.bridge.localPosition = new Vector3(0f, 0f, DeckFront);
            m.bridgeBody = new GameObject("Body").transform;
            m.bridgeBody.SetParent(m.bridge, false);
            var plate = Box(PrimitiveType.Cube, m.bridgeBody, Darker, false);
            plate.localPosition = new Vector3(0f, DeckTop - 2f * RollerRadius - 0.015f, 0.5f);
            plate.localScale = new Vector3(BridgeWidth, 0.03f, 1f);
            foreach (float x in new[] { -BridgeWidth / 2f, BridgeWidth / 2f })
            {
                var rail = Box(PrimitiveType.Cube, m.bridgeBody, Dark, false);
                rail.localPosition = new Vector3(x, DeckTop - 0.03f, 0.5f);
                rail.localScale = new Vector3(0.04f, 0.05f, 1f);
            }
            for (int i = 0; i < BridgeRollers; i++)
                m.bridgeRollers.Add(RollerAt(m.bridge, new Vector3(0f, DeckTop - RollerRadius, 0f), BridgeWidth - 0.06f));
            m.SetBridge(0f);
            return m;
        }

        /// @brief Extends the bridge @p length metres out of the deck's front edge (0 hides it).
        public void SetBridge(float length)
        {
            bool show = length > 0.02f;
            bridge.gameObject.SetActive(show);
            if (!show) return;
            bridgeBody.localScale = new Vector3(1f, 1f, length);
            for (int i = 0; i < bridgeRollers.Count; i++)
                bridgeRollers[i].localPosition = new Vector3(0f, DeckTop - RollerRadius, length * (i + 0.5f) / bridgeRollers.Count);
        }

        /// @brief Turns the deck and bridge rollers as if moving a load at @p speed m/s (+ = toward the front).
        public void SpinRollers(float speed, float dt)
        {
            rollerAngle += speed * dt / RollerRadius * Mathf.Rad2Deg;
            var spin = Quaternion.Euler(0f, 0f, 90f) * Quaternion.AngleAxis(-rollerAngle, Vector3.up);
            foreach (var r in rollers) r.localRotation = spin;
            foreach (var r in bridgeRollers) r.localRotation = spin;
        }

        /// @brief Sets the lamp colour (emissive, so it glows under bloom).
        public void SetLamp(Color c)
        {
            var mat = Palette(c, true);
            if (bulb.sharedMaterial != mat) bulb.sharedMaterial = mat;
        }

        // ── Construction helpers ─────────────────────────────────────────────

        private static Transform RollerAt(Transform parent, Vector3 localPos, float length)
        {
            var roller = Box(PrimitiveType.Cylinder, parent, Roller, false);
            roller.localPosition = localPos;
            roller.localRotation = Quaternion.Euler(0f, 0f, 90f);   // cylinder axis (local y) along x
            roller.localScale = new Vector3(2f * RollerRadius, length / 2f, 2f * RollerRadius);
            // A flat stripe on the surface, so a turning roller is visibly turning.
            var stripe = Box(PrimitiveType.Cube, roller, RollerStripe, false);
            stripe.localPosition = new Vector3(0.44f, 0f, 0f);
            stripe.localScale = new Vector3(0.16f, 0.96f, 0.4f);
            return roller;
        }

        private static Transform Part(GameObject model, Transform parent)
        {
            var go = Instantiate(model, parent, false);
            foreach (var c in go.GetComponentsInChildren<Collider>()) DestroyImmediate(c);
            return go.transform;
        }

        private static Transform Box(PrimitiveType type, Transform parent, Color color, bool emissive)
        {
            var go = GameObject.CreatePrimitive(type);
            DestroyImmediate(go.GetComponent<Collider>());
            go.transform.SetParent(parent, false);
            go.GetComponent<Renderer>().sharedMaterial = Palette(color, emissive);
            return go.transform;
        }

        /// @brief A flat palette colour on the kit's own material (same shader and lighting as the models).
        public static Material Palette(Color c, bool emissive)
        {
            if (palette.TryGetValue((c, emissive), out var m) && m != null) return m;
            m = kenneyBase != null ? new Material(kenneyBase) : new Material(Shader.Find("Universal Render Pipeline/Lit"));
            m.name = "KenneyPalette_" + ColorUtility.ToHtmlStringRGB(c) + (emissive ? "_glow" : "");
            m.mainTexture = null;
            m.color = c;
            if (emissive)
            {
                m.EnableKeyword("_EMISSION");
                m.SetColor("_EmissionColor", c * 1.8f);
            }
            palette[(c, emissive)] = m;
            return m;
        }

        private static Color Hex(int rgb) =>
            new Color(((rgb >> 16) & 0xff) / 255f, ((rgb >> 8) & 0xff) / 255f, (rgb & 0xff) / 255f);
    }
}
