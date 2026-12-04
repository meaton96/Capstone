using System.Collections.Generic;
using UnityEngine;

namespace Assets.Scripts.Demo
{
    /// @brief A roller-top AGV in the LowPoly Factory style, with a lift and a telescoping bridge for handoffs.
    ///
    /// @details The packs have no vehicle, so it is built from flat-shaded blocks in their palette. Visual only,
    /// no colliders. Built under a unit-scale root at floor level whose +z is the vehicle's front. The front is a
    /// roller deck (the load rides there) on a lift that rises to belt height for a handoff; a roller bridge
    /// slides out of the deck's front edge to reach the belt. Callers drive the animation with @ref SetLift,
    /// @ref SetBridge, @ref SpinRollers and @ref SetLamp. Used by @c FactorySkin on the simulation's AGVs and by
    /// the "Which AGV?" demo.
    public class FactoryAgvModel : MonoBehaviour
    {
        /// @brief Height of the top of the rollers with the lift down: a carried box sits here.
        public const float DeckTop = 0.31f;
        /// @brief Local z of the deck's front edge, where the bridge comes out.
        public const float DeckFront = 0.88f;

        private const float BaseHeight = 0.22f;
        private const float RollerRadius = 0.045f;
        private const float BridgeWidth = 0.56f;
        private const int BridgeRollers = 4;

        private readonly List<Transform> rollers = new();
        private readonly List<Transform> bridgeRollers = new();
        private Transform lift, column, bridge, bridgeBody;
        private Renderer bulb, foot;
        private float rollerAngle;

        /// @brief Current lift height above @ref DeckTop (m).
        public float Lift { get; private set; }

        /// @brief Builds the model under @p parent (unit world scale, floor level, +z forward).
        public static FactoryAgvModel Build(Transform parent)
        {
            var root = new GameObject("FactoryAgv").transform;
            root.SetParent(parent, false);
            var m = root.gameObject.AddComponent<FactoryAgvModel>();

            // Chassis: dark skirt with an orange strip, steel body, darker top plate.
            var skirt = FactoryKit.Cube(root, FactoryKit.Dark);
            skirt.localPosition = new Vector3(0f, 0.04f, 0.18f);
            skirt.localScale = new Vector3(0.86f, 0.08f, 1.32f);
            var footT = FactoryKit.Cube(root, FactoryKit.Orange);
            footT.localPosition = new Vector3(0f, 0.1f, 0.18f);
            footT.localScale = new Vector3(0.93f, 0.05f, 1.42f);
            m.foot = footT.GetComponent<Renderer>();
            var body = FactoryKit.Cube(root, FactoryKit.Steel);
            body.localPosition = new Vector3(0f, 0.165f, 0.18f);
            body.localScale = new Vector3(0.9f, 0.09f, 1.38f);

            // Rear console with a screen, and the lamp mast.
            var console = FactoryKit.Cube(root, FactoryKit.Panel);
            console.localPosition = new Vector3(0.1f, BaseHeight + 0.16f, -0.36f);
            console.localScale = new Vector3(0.5f, 0.32f, 0.24f);
            var screen = FactoryKit.Cube(root, FactoryKit.Cyan, 0.6f);
            screen.localPosition = new Vector3(0.1f, BaseHeight + 0.19f, -0.484f);
            screen.localScale = new Vector3(0.36f, 0.16f, 0.01f);
            var pole = FactoryKit.Primitive(PrimitiveType.Cylinder, root, FactoryKit.Dark);
            pole.localPosition = new Vector3(-0.3f, BaseHeight + 0.2f, -0.4f);
            pole.localScale = new Vector3(0.05f, 0.2f, 0.05f);
            var bulbT = FactoryKit.Primitive(PrimitiveType.Sphere, root, FactoryKit.Amber, 1.8f);
            bulbT.localPosition = new Vector3(-0.3f, BaseHeight + 0.45f, -0.4f);
            bulbT.localScale = Vector3.one * 0.15f;
            m.bulb = bulbT.GetComponent<Renderer>();

            // Headlights: a hint of a face, and they show which end is the front.
            foreach (float x in new[] { -0.22f, 0.22f })
            {
                var eye = FactoryKit.Cube(root, FactoryKit.Cyan, 1.4f);
                eye.localPosition = new Vector3(x, 0.165f, 0.875f);
                eye.localScale = new Vector3(0.15f, 0.05f, 0.02f);
            }

            // Lift: a column under the deck that grows as the deck rises.
            m.column = FactoryKit.Cube(root, FactoryKit.Dark);
            m.column.localPosition = new Vector3(0f, BaseHeight, 0.44f);
            m.column.localScale = new Vector3(0.5f, 0.001f, 0.5f);
            m.lift = new GameObject("Lift").transform;
            m.lift.SetParent(root, false);

            // Roller deck on the lift.
            foreach (float x in new[] { -0.41f, 0.41f })
            {
                var rail = FactoryKit.Cube(m.lift, FactoryKit.Dark);
                rail.localPosition = new Vector3(x, DeckTop - 0.02f, 0.44f);
                rail.localScale = new Vector3(0.06f, 0.07f, 0.9f);
            }
            var tray = FactoryKit.Cube(m.lift, FactoryKit.Orange);
            tray.localPosition = new Vector3(0f, DeckTop - 2f * RollerRadius - 0.01f, 0.44f);
            tray.localScale = new Vector3(0.82f, 0.02f, 0.9f);
            for (int i = 0; i < 6; i++)
                m.rollers.Add(RollerAt(m.lift, new Vector3(0f, DeckTop - RollerRadius, 0.04f + 0.16f * i), 0.76f));

            // Telescoping bridge, hidden until a handoff.
            m.bridge = new GameObject("Bridge").transform;
            m.bridge.SetParent(m.lift, false);
            m.bridge.localPosition = new Vector3(0f, 0f, DeckFront);
            m.bridgeBody = new GameObject("Body").transform;
            m.bridgeBody.SetParent(m.bridge, false);
            var plate = FactoryKit.Cube(m.bridgeBody, FactoryKit.Dark);
            plate.localPosition = new Vector3(0f, DeckTop - 2f * RollerRadius - 0.015f, 0.5f);
            plate.localScale = new Vector3(BridgeWidth, 0.03f, 1f);
            foreach (float x in new[] { -BridgeWidth / 2f, BridgeWidth / 2f })
            {
                var rail = FactoryKit.Cube(m.bridgeBody, FactoryKit.Orange);
                rail.localPosition = new Vector3(x, DeckTop - 0.03f, 0.5f);
                rail.localScale = new Vector3(0.04f, 0.05f, 1f);
            }
            for (int i = 0; i < BridgeRollers; i++)
                m.bridgeRollers.Add(RollerAt(m.bridge, new Vector3(0f, DeckTop - RollerRadius, 0f), BridgeWidth - 0.06f));
            m.SetBridge(0f);
            return m;
        }

        /// @brief Raises the deck (and the bridge with it) @p height metres above its rest position.
        public void SetLift(float height)
        {
            Lift = Mathf.Max(0f, height);
            lift.localPosition = new Vector3(0f, Lift, 0f);
            float colTop = DeckTop - 2f * RollerRadius - 0.02f + Lift;
            column.localScale = new Vector3(0.5f, Mathf.Max(0.001f, colTop - BaseHeight), 0.5f);
            column.localPosition = new Vector3(0f, (BaseHeight + colTop) / 2f, 0.44f);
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

        /// @brief Paints the trim strip and lamp in one colour, to tell vehicles apart (e.g. AGV A and B).
        public void SetAccent(Color c)
        {
            foot.sharedMaterial = FactoryKit.Flat(c);
            SetLamp(c);
        }

        /// @brief Sets the lamp colour (emissive, so it glows under bloom).
        public void SetLamp(Color c)
        {
            var mat = FactoryKit.Flat(c, 1.8f);
            if (bulb.sharedMaterial != mat) bulb.sharedMaterial = mat;
        }

        /// @brief The standard handoff motion over a handshake: lift up, bridge out, (load rolls), bridge in,
        ///        lift down. Returns the lift height and bridge length at progress @p p (0-1) for a lift of
        ///        @p liftHeight and a bridge reach of @p reach. The load should roll over [0.3, 0.75].
        public static (float lift, float bridge) HandoffPose(float p, float liftHeight, float reach)
        {
            float up = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0f, 0.15f, p)) * (1f - Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.88f, 1f, p)));
            float outward = Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.15f, 0.3f, p)) * (1f - Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.75f, 0.88f, p)));
            return (up * liftHeight, outward * reach);
        }

        /// @brief Load roll progress (0-1) at handoff progress @p p.
        public static float RollProgress(float p) => Mathf.SmoothStep(0f, 1f, Mathf.InverseLerp(0.3f, 0.75f, p));

        private static Transform RollerAt(Transform parent, Vector3 localPos, float length)
        {
            var roller = FactoryKit.Primitive(PrimitiveType.Cylinder, parent, FactoryKit.BeltBlue);
            roller.localPosition = localPos;
            roller.localRotation = Quaternion.Euler(0f, 0f, 90f);   // cylinder axis (local y) along x
            roller.localScale = new Vector3(2f * RollerRadius, length / 2f, 2f * RollerRadius);
            // A stripe on the surface, so a turning roller is visibly turning.
            var stripe = FactoryKit.Cube(roller, FactoryKit.Dark);
            stripe.localPosition = new Vector3(0.44f, 0f, 0f);
            stripe.localScale = new Vector3(0.16f, 0.96f, 0.4f);
            return roller;
        }
    }
}
