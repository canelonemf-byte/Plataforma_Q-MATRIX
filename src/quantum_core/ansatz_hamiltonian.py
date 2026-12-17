"""[MODELO] Nucleo cuantico Q-MATRIX: Hamiltoniano V_B^- en h-BN y frecuencias ODMR (SI)."""

from typing import Dict, Tuple
import numpy as np


def odmr_frequencies_hz(
    b_tesla: float,
    theta_rad: float = 0.0,
    d_hz: float = 3.47e9,
    e_hz: float = 60.0e6,
    gamma_e_hz_t: float = 28.0e9,
) -> Tuple[float, float]:
    """[MODELO] Calcula f_- y f_+ (Hz) para transiciones m_s = 0 <-> +-1."""
    zeeman_hz = gamma_e_hz_t * b_tesla * np.cos(theta_rad)
    split_hz = float(np.sqrt(e_hz**2 + zeeman_hz**2))
    return d_hz - split_hz, d_hz + split_hz


def spin1_hamiltonian_rad_s(
    b_tesla: float,
    d_hz: float = 3.47e9,
    e_hz: float = 60.0e6,
    gamma_e_hz_t: float = 28.0e9,
    hyperfine_hz: float = 0.0,  # [NO_CONFIRMADO: A_k]
) -> np.ndarray:
    """[MODELO] Construye H en rad/s (factor 2*pi para compatibilidad con hbar=1)."""
    inv_sqrt2 = 1.0 / np.sqrt(2.0)
    sx = inv_sqrt2 * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
    sy = inv_sqrt2 * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
    sz = np.diag([1.0, 0.0, -1.0]).astype(np.complex128)
    eye3 = np.eye(3, dtype=np.complex128)

    h_hz = (
        d_hz * (sz @ sz - (2.0 / 3.0) * eye3)
        + e_hz * (sx @ sx - sy @ sy)
        + (gamma_e_hz_t * b_tesla + hyperfine_hz) * sz
    )
    return 2.0 * np.pi * h_hz


def evaluate_hamiltonian_metrics(b_tesla: float, e_hz: float = 60.0e6) -> Dict[str, float]:
    """[MODELO] Retorna frecuencias ODMR en Hz (para gamma_e*B < D) y residuo de hermiticidad."""
    h_rad = spin1_hamiltonian_rad_s(b_tesla=b_tesla, e_hz=e_hz)
    herm_residual = float(np.linalg.norm(h_rad - h_rad.conj().T))
    evals_hz = np.sort(np.linalg.eigvalsh(h_rad / (2.0 * np.pi)))
    return {
        "f_minus_hz": float(evals_hz[1] - evals_hz[0]),
        "f_plus_hz": float(evals_hz[2] - evals_hz[0]),
        "hermiticity_residual": herm_residual,
    }
