"""[MODELO] Simulacion de ventana magnetica 180-350 mT en h11B15N y nanocavidades hiperbolicas HPhP."""

from __future__ import annotations

import math
from typing import Dict


H11B15N_WINDOW_MIN_T = 0.180  # [MODELO] arXiv:2505.03292 (180 mT)
H11B15N_WINDOW_MAX_T = 0.350  # [MODELO] arXiv:2505.03292 (350 mT)


def h11b15n_magnetic_window_eval(
    b_tesla: float,
    theta_rad: float = 0.0,
    e_hz: float = 60.0e6,
    d_hz: float = 3.47e9,
    gamma_e_hz_t: float = 28.0e9,
) -> Dict[str, float | bool]:
    """[MODELO] Evalua frecuencias ODMR f_pm y pertenencia a la ventana 180-350 mT en h11B15N."""
    if b_tesla < 0.0:
        raise ValueError("b_tesla debe ser >= 0 T.")
    if not (0.0 <= e_hz <= 200.0e6):
        raise ValueError("e_hz debe estar en [0, 200e6] Hz.")
    if d_hz <= 0.0 or gamma_e_hz_t <= 0.0:
        raise ValueError("d_hz y gamma_e_hz_t deben ser > 0.")

    zeeman_eff = gamma_e_hz_t * b_tesla * math.cos(theta_rad)
    half_split = math.sqrt(e_hz**2 + zeeman_eff**2)
    f_minus_hz = d_hz - half_split
    f_plus_hz = d_hz + half_split

    in_window = H11B15N_WINDOW_MIN_T <= b_tesla <= H11B15N_WINDOW_MAX_T
    if b_tesla < H11B15N_WINDOW_MIN_T:
        margin_t = b_tesla - H11B15N_WINDOW_MIN_T
    elif b_tesla > H11B15N_WINDOW_MAX_T:
        margin_t = H11B15N_WINDOW_MAX_T - b_tesla
    else:
        margin_t = min(b_tesla - H11B15N_WINDOW_MIN_T, H11B15N_WINDOW_MAX_T - b_tesla)

    return {
        "b_tesla": float(b_tesla),
        "in_optimal_window": bool(in_window),
        "window_margin_t": float(margin_t),
        "f_minus_hz": float(f_minus_hz),
        "f_plus_hz": float(f_plus_hz),
        "zeeman_splitting_hz": float(2.0 * half_split),
    }


def hyperbolic_nanocavity_coupling_eval(
    q_factor: float = 600.0,           # [MODELO] arXiv:2611.06240 (Q ~ 600)
    v_eff_lambda3: float = 1.0e-7,     # [MODELO] arXiv:2611.06240 (|V_eff| ~ 10^-7 lambda^3)
    dipole_debye: float = 1.0,         # [MODELO] arXiv:2611.06240 (~1 D)
    aspect_ratio: float = 2.0,         # [NO_CONFIRMADO: relacion_aspecto_cavidad]
    g_rate_s: float = 1.5e12,          # [NO_CONFIRMADO: g]
    gamma_dec_s: float = 2.0e11,       # [NO_CONFIRMADO: Gamma_dec]
) -> Dict[str, float | bool]:
    """[MODELO] Evalua realce de Purcell/LDOS y condicion g > Gamma_dec en nanocavidades HPhP."""
    if q_factor <= 0.0 or v_eff_lambda3 <= 0.0 or dipole_debye <= 0.0 or aspect_ratio <= 0.0:
        raise ValueError("q_factor, v_eff_lambda3, dipole_debye y aspect_ratio deben ser > 0.")
    if g_rate_s <= 0.0 or gamma_dec_s <= 0.0:
        raise ValueError("g_rate_s y gamma_dec_s deben ser > 0.")

    purcell_proxy = (3.0 / (4.0 * (math.pi**2))) * (q_factor / v_eff_lambda3)
    # Escalado ilustrativo de la fuerza de acoplamiento con sqrt(Q / V_eff) y momento dipolar
    coupling_figure_of_merit = dipole_debye * math.sqrt(q_factor / v_eff_lambda3)
    strong_coupling = g_rate_s > gamma_dec_s

    return {
        "q_factor": float(q_factor),
        "v_eff_lambda3": float(v_eff_lambda3),
        "aspect_ratio": float(aspect_ratio),
        "purcell_enhancement_proxy": float(purcell_proxy),
        "coupling_figure_of_merit": float(coupling_figure_of_merit),
        "ratio_g_gamma": float(g_rate_s / gamma_dec_s),
        "strong_coupling_achieved": bool(strong_coupling),
    }
