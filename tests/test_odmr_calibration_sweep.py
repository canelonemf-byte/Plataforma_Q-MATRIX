"""Pruebas unitarias para la calibracion parametrica de sensibilidad ODMR y T1/CPMG."""

import unittest

from src.algorithms.odmr_calibration_sweep import run_odmr_calibration_grid


class TestODMRCalibrationSweep(unittest.TestCase):
    def test_higher_contrast_and_photons_improve_sensitivity(self) -> None:
        pts = run_odmr_calibration_grid(
            t1_values_s=(100.0e-6,),
            c_odmr_values=(0.02, 0.15),
            n_eff_values=(1.0e3, 1.0e5),
            isotopic_options=(False, True),
            protocols=("FID", "CPMG_n32"),
        )
        self.assertEqual(len(pts), 16)
        low = [p for p in pts if not p.isotopic_enriched and p.protocol == "FID" and p.c_odmr == 0.02 and p.n_eff_photons == 1.0e3][0]
        high = [p for p in pts if p.isotopic_enriched and p.protocol == "CPMG_n32" and p.c_odmr == 0.15 and p.n_eff_photons == 1.0e5][0]
        self.assertLess(high.delta_b_min_tesla, low.delta_b_min_tesla)
        self.assertLess(high.eta_b_t_sqrt_hz, low.eta_b_t_sqrt_hz)
        self.assertGreater(high.bnct_snr_proxy, low.bnct_snr_proxy)

    def test_invalid_grid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            run_odmr_calibration_grid(t1_values_s=())
        with self.assertRaises(ValueError):
            run_odmr_calibration_grid(t1_values_s=(-1.0e-6,))
        with self.assertRaises(ValueError):
            run_odmr_calibration_grid(protocols=("NO_EXISTE",))


if __name__ == "__main__":
    unittest.main()
