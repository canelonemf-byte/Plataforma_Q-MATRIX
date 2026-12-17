"""Pruebas unitarias para sensibilidad magnetica ODMR y detectabilidad BNCT++ en coupled_models."""

import unittest

from src.chem_bio_meta.coupled_models import (
    biosensor_bnct_detectability,
    odmr_magnetic_sensitivity,
)


class TestBiosensorSensitivity(unittest.TestCase):
    def test_longer_coherence_improves_sensitivity_and_bnct_snr(self) -> None:
        fid_res = biosensor_bnct_detectability(delta_b_10b_tesla=1.0e-6, t2_s=2.49e-6)
        cpmg_iso_res = biosensor_bnct_detectability(delta_b_10b_tesla=1.0e-6, t2_s=187.82e-6)

        self.assertLess(cpmg_iso_res["linewidth_hz"], fid_res["linewidth_hz"])
        self.assertLess(cpmg_iso_res["delta_b_min_tesla"], fid_res["delta_b_min_tesla"])
        self.assertLess(cpmg_iso_res["eta_b_t_sqrt_hz"], fid_res["eta_b_t_sqrt_hz"])
        self.assertGreater(cpmg_iso_res["shift_to_linewidth_ratio"], fid_res["shift_to_linewidth_ratio"])
        self.assertGreater(cpmg_iso_res["snr_proxy"], fid_res["snr_proxy"])

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            odmr_magnetic_sensitivity(t2_s=0.0)
        with self.assertRaises(ValueError):
            biosensor_bnct_detectability(delta_b_10b_tesla=-1.0e-6, t2_s=10.0e-6)


if __name__ == "__main__":
    unittest.main()
