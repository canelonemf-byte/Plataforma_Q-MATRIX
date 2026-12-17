"""Pruebas unitarias para maestro_multiescala (SI, evidencia, log_reg, Armijo, to_csv y convergencia)."""

from __future__ import annotations

import csv
import math
import tempfile
import unittest
from pathlib import Path

from src.algorithms.maestro_multiescala import (
    LoopConfig,
    ParameterSpec,
    log_regularization,
    maestro_multiescala,
    validate_parameters,
)


def _quadratic_coupled_model(targets: list[float]):
    """Modelo acoplado de prueba: devuelve (loss_obs, cons_residual, grad_obs, grad_cons)."""

    def _eval(theta: list[float]) -> tuple[float, float, list[float], list[float]]:
        loss_obs = 0.5 * sum((a - b) ** 2 for a, b in zip(theta, targets))
        diff = sum(theta) - sum(targets)
        cons_res = 0.5 * (diff ** 2) * 1e-3
        grad_obs = [a - b for a, b in zip(theta, targets)]
        grad_cons = [diff * 1e-3 for _ in theta]
        return loss_obs, cons_res, grad_obs, grad_cons

    return _eval


class TestMaestroMultiescala(unittest.TestCase):
    def test_si_unit_validation_blocks_missing_or_invalid_units(self) -> None:
        params = [
            ParameterSpec("bad_unit", 1.0, "", "MODELO"),
            ParameterSpec("whitespace_unit", 2.0, "   ", "HECHO"),
            ParameterSpec("valid_dimless", 0.5, "1", "MODELO"),
        ]
        issues, unconfirmed = validate_parameters(params)
        self.assertEqual(len(issues), 2)
        self.assertTrue(any("[UNIDAD]" in msg and "bad_unit" in msg for msg in issues))
        self.assertTrue(any("[UNIDAD]" in msg and "whitespace_unit" in msg for msg in issues))
        self.assertEqual(unconfirmed, [])

        res = maestro_multiescala(
            params=params,
            theta_init=[1.0],
            theta_ref=[1.0],
            eval_coupled_model=_quadratic_coupled_model([1.0]),
            config=LoopConfig(max_iter=10),
        )
        self.assertFalse(res.converged)
        self.assertEqual(res.iterations, 0)
        self.assertTrue(math.isnan(res.objective_final))
        self.assertEqual(len(res.validation_issues), 2)

    def test_no_confirmed_tag_tracks_symbolic_variable_without_blocking(self) -> None:
        params = [
            ParameterSpec("k_r", None, "s^-1", "NO_CONFIRMADO"),
            ParameterSpec("T_loc", None, "K", "NO_CONFIRMADO"),
            ParameterSpec("lambda_log", 1e-3, "1", "MODELO", min_val=0.0),
        ]
        issues, unconfirmed = validate_parameters(params)
        self.assertEqual(issues, [])
        self.assertEqual(unconfirmed, ["k_r [s^-1]", "T_loc [K]"])

        res = maestro_multiescala(
            params=params,
            theta_init=[1.0, 1.0],
            theta_ref=[1.0, 1.0],
            eval_coupled_model=_quadratic_coupled_model([0.8, 1.2]),
            config=LoopConfig(max_iter=200, tol_x=1e-6, tol_j=1e-6, tol_cons=1e-5),
        )
        self.assertEqual(res.validation_issues, [])
        self.assertEqual(res.unconfirmed_vars, ["k_r [s^-1]", "T_loc [K]"])
        self.assertTrue(res.converged)

    def test_invalid_evidence_tag_or_none_without_no_confirmed_fails(self) -> None:
        bad_tag_param = ParameterSpec("alpha", 1.0, "1", "INVENTADO")
        none_without_tag = ParameterSpec("beta", None, "mol*m^-3", "MODELO")

        issues, _ = validate_parameters([bad_tag_param, none_without_tag])
        self.assertEqual(len(issues), 2)
        self.assertTrue(any("[EVIDENCIA]" in msg and "alpha" in msg for msg in issues))
        self.assertTrue(any("[EVIDENCIA]" in msg and "beta" in msg for msg in issues))

    def test_log_regularization_values_and_domain_checks(self) -> None:
        self.assertAlmostEqual(log_regularization([1.5, 2.5], [1.5, 2.5], lambda_log=5.0), 0.0)
        reg = log_regularization([math.e, 1.0 / math.e], [1.0, 1.0], lambda_log=2.0)
        self.assertAlmostEqual(reg, 4.0)

        with self.assertRaisesRegex(ValueError, "theta_m > 0"):
            log_regularization([0.0, 1.0], [1.0, 1.0], lambda_log=1.0)

        with self.assertRaisesRegex(ValueError, "misma longitud"):
            log_regularization([1.0, 2.0], [1.0], lambda_log=1.0)

    def test_convergence_and_residual_tracking(self) -> None:
        params = [ParameterSpec("lambda_log", 1e-4, "1", "MODELO", min_val=0.0)]
        targets = [0.6, 1.4]
        cfg = LoopConfig(
            max_iter=400,
            tol_x=1e-7,
            tol_j=1e-7,
            tol_cons=1e-6,
            lambda_log=1e-4,
            lambda_cons=10.0,
            use_armijo=True,
        )
        res = maestro_multiescala(
            params=params,
            theta_init=[1.0, 1.0],
            theta_ref=[1.0, 1.0],
            eval_coupled_model=_quadratic_coupled_model(targets),
            config=cfg,
        )
        self.assertTrue(res.converged)
        self.assertGreater(res.iterations, 1)
        self.assertEqual(len(res.history), res.iterations)

        last = res.history[-1]
        self.assertLess(last.step_norm, cfg.tol_x)
        self.assertLess(last.obj_delta, cfg.tol_j)
        self.assertLessEqual(last.cons_residual, cfg.tol_cons)
        self.assertAlmostEqual(res.theta_final[0], targets[0], delta=1e-3)
        self.assertAlmostEqual(res.theta_final[1], targets[1], delta=1e-3)

    def test_out_of_range_and_non_finite_values_are_blocked(self) -> None:
        params = [
            ParameterSpec("below_min", -0.1, "1", "MODELO", min_val=0.0, max_val=10.0),
            ParameterSpec("above_max", 400.0, "K", "MODELO", min_val=200.0, max_val=350.0),
            ParameterSpec("nan_val", math.nan, "s^-1", "MODELO"),
            ParameterSpec("inf_val", math.inf, "mol*m^-3", "MODELO"),
        ]
        issues, _ = validate_parameters(params)
        self.assertEqual(len(issues), 4)
        self.assertTrue(any("[RANGO]" in m and "below_min" in m for m in issues))
        self.assertTrue(any("[RANGO]" in m and "above_max" in m for m in issues))
        self.assertTrue(any("[VALOR]" in m and "nan_val" in m for m in issues))
        self.assertTrue(any("[VALOR]" in m and "inf_val" in m for m in issues))

    def test_to_csv_exports_history_and_unconfirmed_vars(self) -> None:
        params = [
            ParameterSpec("k_r", None, "s^-1", "NO_CONFIRMADO"),
            ParameterSpec("lambda_log", 1e-3, "1", "MODELO", min_val=0.0),
        ]
        res = maestro_multiescala(
            params=params,
            theta_init=[1.0],
            theta_ref=[1.0],
            eval_coupled_model=_quadratic_coupled_model([0.5]),
            config=LoopConfig(max_iter=5),
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_file = res.to_csv(Path(tmpdir) / "historial_maestro.csv")
            self.assertTrue(csv_file.exists())
            with csv_file.open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), res.iterations)
            self.assertEqual(rows[0]["unconfirmed_vars_si"], "k_r [s^-1]")
            self.assertEqual(rows[0]["obj_delta"], "NaN")


if __name__ == "__main__":
    unittest.main()
