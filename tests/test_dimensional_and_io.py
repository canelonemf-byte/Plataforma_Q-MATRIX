"""Pruebas unitarias de estructura, coherencia dimensional, etiquetas y auditoria pre-commit."""

import unittest
import numpy as np

from src.algorithms.hybrid_optimizer import (
    normalized_rl_reward,
    optimize_strain_closed_loop,
)
from src.bots.repo_auditor import ROOT, run_audit
from src.chem_bio_meta.coupled_models import logarithmic_coherence_gain
from src.quantum_core.ansatz_hamiltonian import (
    evaluate_hamiltonian_metrics,
    odmr_frequencies_hz,
)


class TestQMatrixRepo(unittest.TestCase):
    def test_required_root_files_exist(self) -> None:
        expected = [
            ROOT / "README.md",
            ROOT / ".gitignore",
            ROOT / ".env.example",
            ROOT / "LICENSE",
            ROOT / "CITATION.cff",
            ROOT / "pyproject.toml",
            ROOT / "proyecto.json",
            ROOT / "proyecto.yaml",
            ROOT / "docs" / "documento_tecnico_base.md",
            ROOT / "docs" / "arquitectura_agentes.md",
            ROOT / "docs" / "auditoria_precommit.md",
            ROOT / "data" / "parametros_simbolicos.csv",
            ROOT / "src" / "quantum_core" / "ansatz_hamiltonian.py",
            ROOT / "src" / "chem_bio_meta" / "coupled_models.py",
            ROOT / "src" / "algorithms" / "hybrid_optimizer.py",
            ROOT / "src" / "algorithms" / "maestro_multiescala.py",
            ROOT / "src" / "algorithms" / "run_maestro_cli.py",
            ROOT / "src" / "bots" / "repo_auditor.py",
            ROOT / "src" / "bots" / "open_science_fetcher.py",
        ]
        missing = [p.relative_to(ROOT).as_posix() for p in expected if not p.exists()]
        self.assertEqual(missing, [], f"Faltan archivos esenciales: {missing}")

    def test_precommit_audit_passes(self) -> None:
        verdict, issues = run_audit()
        self.assertEqual(verdict, "PASS", f"Auditoria bloqueada: {issues}")

    def test_zero_field_splitting_2e(self) -> None:
        f_minus, f_plus = odmr_frequencies_hz(b_tesla=0.0, e_hz=60.0e6)
        self.assertTrue(np.isclose(f_plus - f_minus, 120.0e6, rtol=1e-9))

    def test_hamiltonian_hermiticity_and_odmr_match(self) -> None:
        metrics = evaluate_hamiltonian_metrics(b_tesla=5.0e-3, e_hz=60.0e6)
        f_minus, f_plus = odmr_frequencies_hz(b_tesla=5.0e-3, e_hz=60.0e6)
        self.assertLess(metrics["hermiticity_residual"], 1e-12)
        self.assertTrue(np.isclose(metrics["f_minus_hz"], f_minus, rtol=1e-9))
        self.assertTrue(np.isclose(metrics["f_plus_hz"], f_plus, rtol=1e-9))

    def test_log_coherence_gain_two_decades(self) -> None:
        gain = logarithmic_coherence_gain(t2_cpmg_s=200.0e-6, t2_star_s=2.0e-6)
        self.assertTrue(np.isclose(gain, 2.0, atol=1e-6))

    def test_normalized_rl_reward_and_optimizer(self) -> None:
        r = normalized_rl_reward(
            e_hz=0.0,
            c_odmr=1.0,
            t2_s=200.0e-6,
            valley_coherencia=1.0,
            w1=0.4,
            w2=0.4,
            w3=0.2,
            lam=0.05,
        )
        self.assertTrue(np.isclose(r, 1.0, atol=1e-9))
        res = optimize_strain_closed_loop()
        self.assertGreaterEqual(res["e_opt_hz"], 0.0)
        self.assertLessEqual(res["e_opt_hz"], 200.0e6)


if __name__ == "__main__":
    unittest.main()
