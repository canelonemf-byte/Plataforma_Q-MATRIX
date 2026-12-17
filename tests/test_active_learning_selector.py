"""Pruebas unitarias para el modulo de Active Learning conectado a HPhP y reaccion-difusion 1D."""

import unittest

from src.algorithms.active_learning_selector import (
    CandidatePoint,
    ObservedKPoint,
    ObservedPoint,
    run_active_learning_hphp_pipeline,
    score_candidates_ucb,
    select_reaction_k_ucb,
)
from src.algorithms.run_maestro_cli import run_reaction_diffusion_maestro


class TestActiveLearningSelector(unittest.TestCase):
    def test_uncertainty_avoids_already_observed_point(self) -> None:
        observed = [ObservedPoint(e_hz=45.0e6, d_m=25.0e-9, reward=0.6)]
        candidates = [
            CandidatePoint(e_hz=45.0e6, d_m=25.0e-9),
            CandidatePoint(e_hz=120.0e6, d_m=45.0e-9),
        ]
        ranked = score_candidates_ucb(candidates, observed, beta=2.0)
        self.assertEqual(ranked[0].candidate, CandidatePoint(e_hz=120.0e6, d_m=45.0e-9))
        self.assertAlmostEqual(ranked[1].sigma_hat, 0.0, places=9)

    def test_pipeline_connects_to_hphp_coupled_optimizer(self) -> None:
        observed = [
            ObservedPoint(e_hz=20.0e6, d_m=15.0e-9, reward=0.45),
            ObservedPoint(e_hz=80.0e6, d_m=50.0e-9, reward=0.35),
        ]
        res = run_active_learning_hphp_pipeline(observed=observed, beta=1.5)
        self.assertGreater(res.selected_point.e_hz, 0.0)
        self.assertGreater(res.selected_point.d_m, 0.0)
        self.assertTrue(res.coupled_optimization.strong_coupling_achieved)
        self.assertGreater(res.coupled_optimization.ratio_g_gamma, 1.0)

    def test_reaction_diffusion_cli_connects_to_active_learning(self) -> None:
        ranked_k = select_reaction_k_ucb(
            k_candidates=[5.0, 20.0],
            observed=[ObservedKPoint(k_rate_inv_s=5.0, reward=-0.5)],
            beta=2.0,
        )
        self.assertEqual(ranked_k[0].k_rate_inv_s, 20.0)

        res, k_start = run_reaction_diffusion_maestro(
            k_init=5.0,
            target_s_log=2.0,
            max_iter=40,
            use_active_learning=True,
            al_beta=2.0,
            k_grid=[5.0, 20.0],
        )
        self.assertEqual(k_start, 20.0)
        self.assertEqual(res.validation_issues, [])
        self.assertGreater(res.iterations, 0)
        self.assertIn("T_loc [K]", res.unconfirmed_vars)

    def test_invalid_inputs_raise_value_error(self) -> None:
        with self.assertRaises(ValueError):
            score_candidates_ucb([], [])
        with self.assertRaises(ValueError):
            score_candidates_ucb([CandidatePoint(40.0e6, 20.0e-9)], [], beta=-0.1)
        with self.assertRaises(ValueError):
            select_reaction_k_ucb([-1.0], [])


if __name__ == "__main__":
    unittest.main()
