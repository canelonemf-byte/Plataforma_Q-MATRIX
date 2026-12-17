"""Pruebas unitarias para validacion de recompensas medidas (P_c, C_ODMR, T2) en h-BN/WS2."""

import unittest

import numpy as np

from src.algorithms.hybrid_optimizer import (
    compare_measured_vs_model_convergence,
    evaluate_measured_heterostructure_reward,
)


class TestHybridMeasuredConvergence(unittest.TestCase):
    def test_invalid_measured_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            evaluate_measured_heterostructure_reward(
                e_hz=45.0e6, p_c=1.2, c_odmr=0.10, t2_s=120.0e-6
            )
        with self.assertRaises(ValueError):
            evaluate_measured_heterostructure_reward(
                e_hz=45.0e6, p_c=0.5, c_odmr=-0.05, t2_s=120.0e-6
            )
        with self.assertRaises(ValueError):
            evaluate_measured_heterostructure_reward(
                e_hz=45.0e6, p_c=0.5, c_odmr=0.10, t2_s=-1.0e-6
            )

    def test_measured_convergence_aligns_with_theoretical_strain_zone(self) -> None:
        # Puntos sinteticos consistentes con maximo de coherencia en torno a ~40-50 MHz
        e_grid = [10.0e6, 25.0e6, 40.0e6, 55.0e6, 80.0e6, 120.0e6]
        measured = []
        for e_val in e_grid:
            t2_val = 190.0e-6 * np.exp(-((e_val - 45.0e6) / 60.0e6) ** 2)
            c_val = 0.14 * np.exp(-((e_val - 40.0e6) / 70.0e6) ** 2)
            p_c_val = 0.80 * np.exp(-((e_val - 48.0e6) / 90.0e6) ** 2)
            measured.append((float(e_val), float(p_c_val), float(c_val), float(t2_val)))

        comp = compare_measured_vs_model_convergence(measured_points=measured, e_init_hz=80.0e6)
        self.assertTrue(comp["converged_near_model"])
        self.assertLessEqual(comp["delta_e_hz"], 40.0e6)
        self.assertGreater(comp["r_opt_measured"], 0.30)


if __name__ == "__main__":
    unittest.main()
