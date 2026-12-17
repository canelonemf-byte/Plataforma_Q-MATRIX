"""[MODELO] Simulacion comparativa de decoherencia (FID T2*, Eco de Hahn y CPMG n=1..32) con/sin isotopia enriquecida y barrido de T1."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Sequence

import numpy as np


@dataclass(frozen=True)
class DecoherenceConfig:
    """Parametros SI [HECHO]/[MODELO]/[NO_CONFIRMADO] para envolvente de coherencia en h-BN."""

    t1_s: float = 100.0e-6               # [HECHO] Rango 10..100 us a temperatura ambiente
    t2_star_s: float = 2.5e-6            # [HECHO] Rango 1..10 us sin refocalizacion
    t2_echo_base_s: float = 20.0e-6      # [HECHO] Cota inferior tipica eco de Hahn (20..200 us)
    isotopic_noise_factor: float = 0.25  # [NO_CONFIRMADO: factor_reduccion_isotopica]
    cpmg_scaling_alpha: float = 0.65     # [MODELO] Exponente de escalado CPMG ~ n^alpha


def effective_coherence_time_s(times_s: np.ndarray, coherence: np.ndarray) -> float:
    """Estima T2 efectivo (s) por cruce de umbral 1/e mediante interpolacion lineal."""
    if len(times_s) != len(coherence) or len(times_s) < 2:
        raise ValueError("times_s y coherence deben tener la misma longitud (>= 2).")
    target = math.exp(-1.0)
    for idx in range(1, len(coherence)):
        if coherence[idx] <= target:
            c0, c1 = float(coherence[idx - 1]), float(coherence[idx])
            t0, t1 = float(times_s[idx - 1]), float(times_s[idx])
            if abs(c1 - c0) < 1e-15:
                return t1
            frac = (target - c0) / (c1 - c0)
            return t0 + frac * (t1 - t0)
    return float(times_s[-1])


def simulate_coherence_envelopes(
    times_s: np.ndarray,
    n_pulses_list: Sequence[int] = (1, 4, 8, 16, 32),
    isotopic_enriched: bool = False,
    config: DecoherenceConfig | None = None,
) -> dict[str, np.ndarray]:
    """[MODELO] Calcula envolventes de coherencia normalizada para FID, Hahn (n=1) y CPMG(n)."""
    cfg = config or DecoherenceConfig()
    if cfg.t1_s <= 0.0 or cfg.t2_star_s <= 0.0 or cfg.t2_echo_base_s <= 0.0:
        raise ValueError("Los tiempos T1, T2* y T2_echo_base deben ser > 0 s.")
    if not (0.0 < cfg.isotopic_noise_factor <= 1.0):
        raise ValueError("isotopic_noise_factor debe estar en (0, 1].")
    if np.any(times_s < 0.0):
        raise ValueError("times_s no puede contener valores negativos.")

    noise_scale = cfg.isotopic_noise_factor if isotopic_enriched else 1.0
    t1_decay = np.exp(-times_s / (2.0 * cfg.t1_s))

    t2_star_eff = cfg.t2_star_s / noise_scale
    fid = t1_decay * np.exp(-((times_s / t2_star_eff) ** 2))

    results: dict[str, np.ndarray] = {"FID": fid}
    for n in n_pulses_list:
        if n < 1:
            raise ValueError("El numero de pulsos CPMG debe ser >= 1.")
        t2_deph_n = (cfg.t2_echo_base_s / noise_scale) * (float(n) ** cfg.cpmg_scaling_alpha)
        key = "Hahn_n1" if n == 1 else f"CPMG_n{n}"
        results[key] = t1_decay * np.exp(-((times_s / t2_deph_n) ** 2))

    return results


def summarize_coherence_comparison(
    t_max_s: float = 300.0e-6,
    n_points: int = 600,
    n_pulses_list: Sequence[int] = (1, 4, 8, 16, 32),
    config: DecoherenceConfig | None = None,
) -> dict[str, dict[str, float]]:
    """[MODELO] Resume T2 efectivo (s) para h-BN natural vs. isotopia enriquecida."""
    times_s = np.linspace(0.0, t_max_s, n_points)
    natural = simulate_coherence_envelopes(
        times_s, n_pulses_list=n_pulses_list, isotopic_enriched=False, config=config
    )
    enriched = simulate_coherence_envelopes(
        times_s, n_pulses_list=n_pulses_list, isotopic_enriched=True, config=config
    )

    summary: dict[str, dict[str, float]] = {}
    for key in natural:
        t_nat = effective_coherence_time_s(times_s, natural[key])
        t_iso = effective_coherence_time_s(times_s, enriched[key])
        summary[key] = {
            "t2_natural_s": t_nat,
            "t2_enriched_s": t_iso,
            "gain_factor": t_iso / max(t_nat, 1e-12),
        }
    return summary


def sweep_t1_coherence(
    t1_values_s: Sequence[float] = (10.0e-6, 25.0e-6, 50.0e-6, 100.0e-6),
    n_pulses_list: Sequence[int] = (1, 4, 8, 16, 32),
    base_config: DecoherenceConfig | None = None,
) -> list[dict[str, object]]:
    """[MODELO] Barre T1 dentro del rango fisico de h-BN (10..100 us) y resume T2 efectivo."""
    cfg_base = base_config or DecoherenceConfig()
    rows: list[dict[str, object]] = []
    for t1_val in t1_values_s:
        if t1_val <= 0.0:
            raise ValueError("Todos los valores de t1_values_s deben ser > 0 s.")
        cfg = replace(cfg_base, t1_s=float(t1_val))
        t_max = max(300.0e-6, 3.0 * float(t1_val))
        summary = summarize_coherence_comparison(
            t_max_s=t_max,
            n_points=800,
            n_pulses_list=n_pulses_list,
            config=cfg,
        )
        rows.append(
            {
                "t1_s": float(t1_val),
                "t2_ceiling_s": 2.0 * float(t1_val),
                "summary": summary,
            }
        )
    return rows
