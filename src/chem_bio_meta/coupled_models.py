"""[MODELO]/[HIPOTESIS] Acoplamiento HPhP (variable compleja), escalas logaritmicas, BNCT++ y sensibilidad magnetica."""

from typing import Dict
import numpy as np


def hyperbolic_polariton_wavevector(
    d_m: float,               # [NO_CONFIRMADO: d]
    eps_zz: complex,          # [NO_CONFIRMADO: eps_zz]
    eps_xx: complex,          # [NO_CONFIRMADO: eps_xx]
    eps_eff: complex,         # [NO_CONFIRMADO: eps_eff]
    mode_order: int = 0,
) -> complex:
    """[MODELO] Vector de onda complejo q_HPhP (m^-1) en h-BN."""
    if d_m <= 0.0:
        raise ValueError("El espesor d_m debe ser > 0 m.")
    anisotropy = np.sqrt(eps_zz / eps_xx)
    return (1j / d_m) * anisotropy * (2.0 * np.arctan(1j / eps_eff) + np.pi * mode_order)


def logarithmic_coherence_gain(t2_cpmg_s: float, t2_star_s: float) -> float:
    """[MODELO] Ganancia logaritmica G_coh = log10(T2_CPMG / T2*) en decadas."""
    if t2_cpmg_s <= 0.0 or t2_star_s <= 0.0:
        raise ValueError("Los tiempos de coherencia deben ser > 0 s.")
    return float(np.log10(t2_cpmg_s / t2_star_s))


def bnct_spectral_shift_hz(
    delta_b_10b_tesla: float,  # [NO_CONFIRMADO: Delta_B_10B]
    b_tesla: float = 5.0e-3,
    theta_rad: float = 0.0,
    e_hz: float = 60.0e6,
    gamma_e_hz_t: float = 28.0e9,
) -> float:
    """[HIPOTESIS] Desplazamiento linealizado ODMR (Hz) por acumulacion de 10B en BNCT++."""
    cos_t = float(np.cos(theta_rad))
    denom = float(np.sqrt(e_hz**2 + (gamma_e_hz_t * b_tesla * cos_t) ** 2))
    return ((gamma_e_hz_t**2) * b_tesla * (cos_t**2) / denom) * delta_b_10b_tesla


def coupling_stability_check(
    g_rate_s: float,      # [NO_CONFIRMADO: g]
    gamma_dec_s: float,   # [NO_CONFIRMADO: Gamma_dec]
) -> Dict[str, float]:
    """[MODELO] Verifica condicion de acoplamiento fuerte HPhP: g > Gamma_dec (s^-1)."""
    return {
        "ratio_g_gamma": g_rate_s / gamma_dec_s,
        "strong_coupling_margin_s": g_rate_s - gamma_dec_s,
    }


def odmr_magnetic_sensitivity(
    t2_s: float,
    c_odmr: float = 0.10,             # [NO_CONFIRMADO: C_ODMR]
    n_eff_photons: float = 1.0e4,     # [NO_CONFIRMADO: n_fotones_efectivos]
    gamma_e_hz_t: float = 28.0e9,
) -> Dict[str, float]:
    """[MODELO] Estima ancho de linea Fourier (Hz) y campo minimo detectable (T) para un T2 dado."""
    if t2_s <= 0.0 or c_odmr <= 0.0 or n_eff_photons <= 0.0 or gamma_e_hz_t <= 0.0:
        raise ValueError("t2_s, c_odmr, n_eff_photons y gamma_e_hz_t deben ser > 0.")
    linewidth_hz = 1.0 / (float(np.pi) * t2_s)
    # Limite de proyeccion/shot-noise ilustrativo: delta_B_min ~ 1 / (2*pi*gamma_e*C_ODMR*T2*sqrt(N))
    delta_b_min_tesla = 1.0 / (2.0 * float(np.pi) * gamma_e_hz_t * c_odmr * t2_s * float(np.sqrt(n_eff_photons)))
    # Sensibilidad por raiz de Hz asumiendo tiempo de integracion ~ T2
    eta_b_t_sqrt_hz = delta_b_min_tesla * float(np.sqrt(t2_s))
    return {
        "linewidth_hz": linewidth_hz,
        "delta_b_min_tesla": delta_b_min_tesla,
        "eta_b_t_sqrt_hz": eta_b_t_sqrt_hz,
    }


def biosensor_bnct_detectability(
    delta_b_10b_tesla: float,         # [NO_CONFIRMADO: Delta_B_10B]
    t2_s: float,
    c_odmr: float = 0.10,             # [NO_CONFIRMADO: C_ODMR]
    n_eff_photons: float = 1.0e4,     # [NO_CONFIRMADO: n_fotones_efectivos]
    b_tesla: float = 5.0e-3,
    theta_rad: float = 0.0,
    e_hz: float = 60.0e6,
    gamma_e_hz_t: float = 28.0e9,
) -> Dict[str, float]:
    """[HIPOTESIS] Evalua el efecto combinado de T2 y desplazamiento 10B sobre la detectabilidad BNCT++."""
    if delta_b_10b_tesla < 0.0:
        raise ValueError("delta_b_10b_tesla debe ser >= 0 T.")
    shift_hz = bnct_spectral_shift_hz(
        delta_b_10b_tesla=delta_b_10b_tesla,
        b_tesla=b_tesla,
        theta_rad=theta_rad,
        e_hz=e_hz,
        gamma_e_hz_t=gamma_e_hz_t,
    )
    sens = odmr_magnetic_sensitivity(
        t2_s=t2_s,
        c_odmr=c_odmr,
        n_eff_photons=n_eff_photons,
        gamma_e_hz_t=gamma_e_hz_t,
    )
    shift_to_linewidth = shift_hz / sens["linewidth_hz"]
    snr_proxy = shift_to_linewidth * c_odmr * float(np.sqrt(n_eff_photons))
    return {
        "spectral_shift_hz": shift_hz,
        "linewidth_hz": sens["linewidth_hz"],
        "delta_b_min_tesla": sens["delta_b_min_tesla"],
        "eta_b_t_sqrt_hz": sens["eta_b_t_sqrt_hz"],
        "shift_to_linewidth_ratio": shift_to_linewidth,
        "snr_proxy": snr_proxy,
    }
