using UnityEngine;

namespace Assets.Scripts.Demo
{
    /// @brief The art used by the demo visuals: EK Studio's LowPoly Factory Machine Packs (Vol 1-3).
    ///
    /// @details One asset (Assets/Art/FactoryArt.asset) shared by @c FactorySkin (the simulation floor) and the
    /// "Which AGV?" demo, so both look the same. The machines are Vol 1's passthrough machines: each has its
    /// own belt running straight through it, which matches the simulation's passthrough layouts.
    [CreateAssetMenu(menuName = "Capstone/Factory Art", fileName = "FactoryArt")]
    public class FactoryArt : ScriptableObject
    {
        [Tooltip("Passthrough machines. 0-4 follow MachineType (Mill, Lathe, Weld, Inspect, Assemble); extras after.")]
        public GameObject[] machines;
        [Tooltip("Straight conveyor (belt along its local z), used for the floor's input and output belts.")]
        public GameObject conveyor;
        public GameObject box;
        public GameObject barrier;
        public GameObject cone;
        public GameObject pallet;
        public GameObject barrel;
        [Tooltip("Lit material the flat palette colours are made from (the pack's colour-palette material).")]
        public Material palette;
        [Tooltip("Flat ground plane (the pack's Ground prefab); its UVs pick one floor colour from the palette.")]
        public GameObject ground;
        [Tooltip("Width of the ground prefab's plane (m).")]
        public float groundSize = 140.58f;

        /// @brief True when the referenced pack models are present (they are Asset Store content, not in git).
        public bool IsComplete => machines != null && machines.Length > 0 && System.Array.TrueForAll(machines, m => m != null)
                                  && conveyor != null && box != null && palette != null;

        /// @brief Machine model for a type index (MachineType order), wrapping round the list.
        public GameObject Machine(int index) => machines[((index % machines.Length) + machines.Length) % machines.Length];
    }
}
