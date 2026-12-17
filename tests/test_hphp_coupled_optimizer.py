"""Pruebas unitarias del puente acoplado HPhP + recompensa RL + maestro_multiescala."""

from __future__ import annotations

import math
import unittest

from src.algorithms.hphp_coupled_optimizer import optimize_hphp_coupled_loop


class TestHPhPCoupledOptimizer(unittest.TestCase):
    def test_strong_coupling_constraint_drives_thickness_into_g_gt_gamma(self) -> None:
        # Espesor inicial 35 nm (> d_ref=20 nm) viola g > Gamma_dec; el optimizador debe adelgazar d
        res = optimize_hphp_coupled_loop(
            e_init_hz=60.0e6,
            d_init_m=35.0e-9,
            g_ref_inv_s=1.2e12,
            gamma_dec_inv_s=1.0e12,
            d_ref_m=20.0e-9,
        )
        self.assertTrue(res.strong_coupling_achieved)
        self.assertGreater(res.ratio_g_gamma, 1.0)
        self.assertGreater(res.g_rate_final_inv_s, res.gamma_dec_inv_s)
        self.assertLess(res.d_opt_m, 35.0e-9)
        self.assertTrue(math.isfinite(res.loop_result.objective_final))
        self.assertIn("g_hphp [s^-1]", res.loop_result.unconfirmed_vars)
        self.assertIn("gamma_dec [s^-1]", res.loop_result.unconfirmed_vars)

    def test_invalid_positive_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            optimize_hphp_coupled_loop(e_init_hz=0.0)
        with self.assertRaises(ValueError):
            optimize_hphp_coupled_loop(d_init_m=-1e-9)


if __name__ == "__main__":
    unittest.main()
