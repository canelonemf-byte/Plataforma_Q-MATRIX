"""Prueba de integracion: reaccion-difusion 1D + escala log10 + maestro_multiescala."""

from __future__ import annotations

import math
import unittest

from src.algorithms.maestro_multiescala import (
    LoopConfig,
    ParameterSpec,
    maestro_multiescala,
)
from src.algorithms.run_maestro_cli import simulate_reaction_diffusion_1d


class TestIntegrationMultiescala(unittest.TestCase):
    def test_integration_reaction_diffusion_and_log10_transduction(self) -> None:
        params = [
            ParameterSpec("D_eff", 1e-9, "m^2*s^-1", "MODELO", min_val=0.0),
            ParameterSpec("c_ref", 1e-3, "mol*m^-3", "MODELO", min_val=1e-12),
            ParameterSpec("T_loc", None, "K", "NO_CONFIRMADO"),
        ]
        kappa = 1.0
        eps_noise = 1e-6
        c_ref = 1e-3
        target_s_log = 2.0

        def coupled_eval(theta: list[float]) -> tuple[float, float, list[float]]:
            k_val = max(theta[0], 1e-6)
            conc_profile = simulate_reaction_diffusion_1d(k_rate=k_val)
            c_mean = sum(conc_profile) / len(conc_profile)
            s_log = kappa * math.log10(1.0 + c_mean / (c_ref + eps_noise))
            loss_obs = 0.5 * (s_log - target_s_log) ** 2

            eps_fd = 1e-5
            c_plus = sum(simulate_reaction_diffusion_1d(k_rate=k_val + eps_fd)) / len(conc_profile)
            c_minus = sum(simulate_reaction_diffusion_1d(k_rate=max(k_val - eps_fd, 1e-7))) / len(conc_profile)
            s_plus = kappa * math.log10(1.0 + c_plus / (c_ref + eps_noise))
            s_minus = kappa * math.log10(1.0 + c_minus / (c_ref + eps_noise))
            ds_dk = (s_plus - s_minus) / (2.0 * eps_fd)
            grad_k = (s_log - target_s_log) * ds_dk

            cons_res = max(0.0, max(conc_profile) - 1.0)
            return loss_obs, cons_res, [grad_k]

        res = maestro_multiescala(
            params=params,
            theta_init=[5.0],
            theta_ref=[5.0],
            eval_coupled_model=coupled_eval,
            config=LoopConfig(
                max_iter=150,
                tol_x=1e-6,
                tol_j=1e-7,
                tol_cons=1e-6,
                lambda_log=1e-4,
                lambda_cons=10.0,
                use_armijo=True,
            ),
        )

        self.assertEqual(res.unconfirmed_vars, ["T_loc [K]"])
        self.assertGreater(len(res.history), 0)
        self.assertLessEqual(res.history[-1].cons_residual, 1e-6)
        self.assertTrue(math.isfinite(res.objective_final))


if __name__ == "__main__":
    unittest.main()
