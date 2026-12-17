"""[MODELO] Calibracion parametrica de sensibilidad ODMR y decoherencia CPMG/T1 sobre v9."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.chem_bio_meta.coupled_models import (
    biosensor_bnct_detectability,
    odmr_magnetic_sensitivity,
)
from src.quantum_core.decoherence_cpmg_sim import (
    DecoherenceConfig,
    effective_coherence_time_s,
    simulate_coherence_envelopes,
)


@dataclass(frozen=True)
class CalibrationPoint:
    """Resultado de calibracion parametrica [MODELO] para una combinacion (T1, C_ODMR, N_eff)."""

    t1_s: float
    c_odmr: float             # [NO_CONFIRMADO: C_ODMR]
    n_eff_photons: float      # [NO_CONFIRMADO: n_fotones_efectivos]
    isotopic_enriched: bool
    protocol: str
    t2_eff_s: float
    linewidth_hz: float
    delta_b_min_tesla: float
    eta_b_t_sqrt_hz: float
    bnct_snr_proxy: float


def run_odmr_calibration_grid(
    t1_values_s: Sequence[float] = (10.0e-6, 25.0e-6, 50.0e-6, 100.0e-6),
    c_odmr_values: Sequence[float] = (0.02, 0.05, 0.10, 0.15),
    n_eff_values: Sequence[float] = (1.0e3, 1.0e4, 1.0e5),
    isotopic_options: Sequence[bool] = (False, True),
    protocols: Sequence[str] = ("FID", "Hahn_n1", "CPMG_n32"),
    delta_b_10b_tesla: float = 1.0e-6,
) -> list[CalibrationPoint]:
    """[MODELO] Barre (T1, C_ODMR, N_eff) y evalua sensibilidad ODMR + SNR BNCT++."""
    if not t1_values_s or not c_odmr_values or not n_eff_values:
        raise ValueError("Las listas de barrido t1_values_s, c_odmr_values y n_eff_values no pueden estar vacias.")

    results: list[CalibrationPoint] = []
    for t1_val in t1_values_s:
        if t1_val <= 0.0:
            raise ValueError("Todos los valores de T1 deben ser > 0 s.")
        cfg = DecoherenceConfig(t1_s=float(t1_val))
        t_max = max(300.0e-6, 3.0 * float(t1_val))
        times_s = np.linspace(0.0, t_max, 800)

        for iso in isotopic_options:
            envelopes = simulate_coherence_envelopes(
                times_s=times_s,
                n_pulses_list=(1, 32),
                isotopic_enriched=iso,
                config=cfg,
            )
            for proto in protocols:
                if proto not in envelopes:
                    raise ValueError(f"Protocolo '{proto}' no soportado en envelopes.")
                t2_eff = effective_coherence_time_s(times_s, envelopes[proto])
                for c_val in c_odmr_values:
                    for n_val in n_eff_values:
                        sens = odmr_magnetic_sensitivity(
                            t2_s=t2_eff,
                            c_odmr=float(c_val),
                            n_eff_photons=float(n_val),
                        )
                        bnct = biosensor_bnct_detectability(
                            delta_b_10b_tesla=delta_b_10b_tesla,
                            t2_s=t2_eff,
                            c_odmr=float(c_val),
                            n_eff_photons=float(n_val),
                        )
                        results.append(
                            CalibrationPoint(
                                t1_s=float(t1_val),
                                c_odmr=float(c_val),
                                n_eff_photons=float(n_val),
                                isotopic_enriched=iso,
                                protocol=proto,
                                t2_eff_s=t2_eff,
                                linewidth_hz=sens["linewidth_hz"],
                                delta_b_min_tesla=sens["delta_b_min_tesla"],
                                eta_b_t_sqrt_hz=sens["eta_b_t_sqrt_hz"],
                                bnct_snr_proxy=bnct["snr_proxy"],
                            )
                        )
    return results
