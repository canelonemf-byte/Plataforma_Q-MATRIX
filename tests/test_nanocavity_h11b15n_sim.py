"""Pruebas para ventana magnetica 180-350 mT en h11B15N y nanocavidades hiperbolicas HPhP."""

import unittest

from src.quantum_core.nanocavity_h11b15n_sim import (
    h11b15n_magnetic_window_eval,
    hyperbolic_nanocavity_coupling_eval,
)


class TestNanocavityH11B15NSim(unittest.TestCase):
    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            h11b15n_magnetic_window_eval(b_tesla=-0.01)
        with self.assertRaises(ValueError):
            h11b15n_magnetic_window_eval(b_tesla=0.25, e_hz=250.0e6)
        with self.assertRaises(ValueError):
            hyperbolic_nanocavity_coupling_eval(q_factor=0.0)
        with self.assertRaises(ValueError):
            hyperbolic_nanocavity_coupling_eval(v_eff_lambda3=-1.0e-7)

    def test_h11b15n_window_180_to_350_mt_and_zeeman_splitting(self) -> None:
        inside = h11b15n_magnetic_window_eval(b_tesla=0.250, e_hz=60.0e6)
        below = h11b15n_magnetic_window_eval(b_tesla=0.050, e_hz=60.0e6)
        above = h11b15n_magnetic_window_eval(b_tesla=0.500, e_hz=60.0e6)

        self.assertTrue(inside["in_optimal_window"])
        self.assertFalse(below["in_optimal_window"])
        self.assertFalse(above["in_optimal_window"])
        self.assertAlmostEqual(
            inside["f_plus_hz"] - inside["f_minus_hz"],
            inside["zeeman_splitting_hz"],
            places=3,
        )

    def test_hyperbolic_nanocavity_q600_and_strong_coupling(self) -> None:
        res = hyperbolic_nanocavity_coupling_eval(
            q_factor=600.0,
            v_eff_lambda3=1.0e-7,
            dipole_debye=1.0,
            g_rate_s=1.5e12,
            gamma_dec_s=2.0e11,
        )
        self.assertGreater(res["purcell_enhancement_proxy"], 1.0e8)
        self.assertTrue(res["strong_coupling_achieved"])
        self.assertGreater(res["ratio_g_gamma"], 1.0)


if __name__ == "__main__":
    unittest.main()
