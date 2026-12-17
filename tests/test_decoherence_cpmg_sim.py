"""Pruebas unitarias para la simulacion comparativa FID/Hahn/CPMG, isotopia enriquecida y barrido de T1."""

import unittest

from src.quantum_core.decoherence_cpmg_sim import (
    DecoherenceConfig,
    summarize_coherence_comparison,
    sweep_t1_coherence,
)


class TestDecoherenceCPMGSim(unittest.TestCase):
    def test_cpmg_and_isotopic_enrichment_extend_coherence_monotonically(self) -> None:
        summary = summarize_coherence_comparison()
        keys = ["FID", "Hahn_n1", "CPMG_n4", "CPMG_n8", "CPMG_n16", "CPMG_n32"]

        nat_vals = [summary[k]["t2_natural_s"] for k in keys]
        iso_vals = [summary[k]["t2_enriched_s"] for k in keys]

        self.assertEqual(nat_vals, sorted(nat_vals))
        self.assertEqual(iso_vals, sorted(iso_vals))
        for k in keys:
            self.assertGreater(summary[k]["t2_enriched_s"], summary[k]["t2_natural_s"])
            self.assertLessEqual(summary[k]["t2_enriched_s"], 2.0 * DecoherenceConfig().t1_s + 1e-6)

    def test_t1_sweep_caps_cpmg_coherence_below_2t1(self) -> None:
        rows = sweep_t1_coherence(t1_values_s=(10.0e-6, 50.0e-6, 100.0e-6))
        self.assertEqual(len(rows), 3)
        cpmg32_vals = [row["summary"]["CPMG_n32"]["t2_enriched_s"] for row in rows]
        self.assertEqual(cpmg32_vals, sorted(cpmg32_vals))
        for row in rows:
            self.assertLessEqual(
                row["summary"]["CPMG_n32"]["t2_enriched_s"],
                row["t2_ceiling_s"] + 1e-6,
            )

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            summarize_coherence_comparison(config=DecoherenceConfig(t1_s=-1.0e-6))
        with self.assertRaises(ValueError):
            summarize_coherence_comparison(config=DecoherenceConfig(isotopic_noise_factor=1.5))
        with self.assertRaises(ValueError):
            sweep_t1_coherence(t1_values_s=(0.0,))


if __name__ == "__main__":
    unittest.main()
