"""[MODELO] Puente acoplado HPhP + recompensa RL + maestro_multiescala con restriccion g > Gamma_dec."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

from src.algorithms.hybrid_optimizer import normalized_rl_reward
from src.algorithms.maestro_multiescala import (
    LoopConfig,
    LoopResult,
    ParameterSpec,
    maestro_multiescala,
)
from src.chem_bio_meta.coupled_models import (
    coupling_stability_check,
    hyperbolic_polariton_wavevector,
)


@dataclass
class HPhPCoupledResult:
    """Resultado del bucle acoplado HPhP + RL + maestro_multiescala."""

    loop_result: LoopResult
    e_opt_hz: float
    d_opt_m: float
    q_hphp_final_inv_m: complex
    g_rate_final_inv_s: float
    gamma_dec_inv_s: float
    ratio_g_gamma: float
    strong_coupling_achieved: bool


def default_hphp_coupled_params() -> list[ParameterSpec]:
    """Parametros SI y trazabilidad [MODELO]/[NO_CONFIRMADO] del bucle acoplado HPhP."""
    return [
        ParameterSpec("D_zfs", 3.47e9, "Hz", "HECHO", min_val=0.0),
        ParameterSpec("E_ref", 1.0e6, "Hz", "MODELO", min_val=1.0),
        ParameterSpec("T2_ref", 200.0e-6, "s", "MODELO", min_val=1e-9),
        ParameterSpec("d_hbn", None, "m", "NO_CONFIRMADO"),
        ParameterSpec("eps_zz", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("eps_xx", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("eps_eff", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("g_hphp", None, "s^-1", "NO_CONFIRMADO"),
        ParameterSpec("gamma_dec", None, "s^-1", "NO_CONFIRMADO"),
        ParameterSpec("w1", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("w2", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("w3", None, "1", "NO_CONFIRMADO"),
        ParameterSpec("lambda_reg", None, "1", "NO_CONFIRMADO"),
    ]


def optimize_hphp_coupled_loop(
    e_init_hz: float = 60.0e6,
    d_init_m: float = 35.0e-9,
    eps_zz: complex = 2.0 + 0.05j,          # [NO_CONFIRMADO: eps_zz]
    eps_xx: complex = -4.0 + 0.1j,          # [NO_CONFIRMADO: eps_xx]
    eps_eff: complex = 1.5 + 0.02j,         # [NO_CONFIRMADO: eps_eff]
    g_ref_inv_s: float = 1.2e12,            # [NO_CONFIRMADO: g] referencia a d_ref = 20 nm
    gamma_dec_inv_s: float = 1.0e12,        # [NO_CONFIRMADO: Gamma_dec]
    d_ref_m: float = 20.0e-9,
    config: LoopConfig | None = None,
) -> HPhPCoupledResult:
    """[MODELO] Optimiza theta=[E/1MHz, d/1nm] sujeto a la condicion fuerte g > Gamma_dec."""
    if e_init_hz <= 0.0 or d_init_m <= 0.0 or d_ref_m <= 0.0:
        raise ValueError("e_init_hz, d_init_m y d_ref_m deben ser estrictamente positivos.")
    if g_ref_inv_s <= 0.0 or gamma_dec_inv_s <= 0.0:
        raise ValueError("g_ref_inv_s y gamma_dec_inv_s deben ser estrictamente positivos.")

    q_ref = abs(
        hyperbolic_polariton_wavevector(
            d_m=d_ref_m,
            eps_zz=eps_zz,
            eps_xx=eps_xx,
            eps_eff=eps_eff,
            mode_order=0,
        )
    )

    def _metrics(theta: list[float]) -> tuple[float, float, complex, float, dict[str, float]]:
        e_mhz = max(theta[0], 1e-3)
        d_nm = max(theta[1], 1.0)
        e_hz = e_mhz * 1.0e6
        d_m = d_nm * 1.0e-9

        q_val = hyperbolic_polariton_wavevector(
            d_m=d_m,
            eps_zz=eps_zz,
            eps_xx=eps_xx,
            eps_eff=eps_eff,
            mode_order=0,
        )
        g_rate = g_ref_inv_s * (abs(q_val) / q_ref)
        stability = coupling_stability_check(g_rate_s=g_rate, gamma_dec_s=gamma_dec_inv_s)

        # [NO_CONFIRMADO: curva_experimental_E] Proxies ilustrativos de respuesta 2D
        t2_proxy = 200.0e-6 * math.exp(-((e_hz - 45.0e6) / 120.0e6) ** 2)
        c_proxy = 0.15 * math.exp(-((e_hz - 40.0e6) / 150.0e6) ** 2)
        v_proxy = 0.85 * math.exp(-((e_hz - 50.0e6) / 180.0e6) ** 2)
        reward = normalized_rl_reward(
            e_hz=e_hz,
            c_odmr=c_proxy,
            t2_s=t2_proxy,
            valley_coherencia=v_proxy,
        )
        loss_obs = -reward
        # Residuo normalizado de restriccion g >= Gamma_dec (0 cuando se cumple acoplamiento fuerte)
        cons_res = max(0.0, (gamma_dec_inv_s - g_rate) / gamma_dec_inv_s)
        return loss_obs, cons_res, q_val, g_rate, stability

    def eval_coupled_model(theta: list[float]) -> tuple[float, float, list[float], list[float]]:
        loss0, cons0, _, _, _ = _metrics(theta)
        eps_fd = 1e-3
        grad_obs: list[float] = []
        grad_cons: list[float] = []
        for idx in range(len(theta)):
            t_plus = list(theta)
            t_minus = list(theta)
            h = eps_fd * max(1.0, abs(theta[idx]))
            t_plus[idx] += h
            t_minus[idx] = max(1e-3, t_minus[idx] - h)
            lp, cp, _, _, _ = _metrics(t_plus)
            lm, cm, _, _, _ = _metrics(t_minus)
            denom = t_plus[idx] - t_minus[idx]
            grad_obs.append((lp - lm) / denom)
            grad_cons.append((cp - cm) / denom)
        return loss0, cons0, grad_obs, grad_cons

    loop_cfg = config or LoopConfig(
        max_iter=80,
        tol_x=1e-5,
        tol_j=1e-6,
        tol_cons=1e-6,
        lambda_log=1e-4,
        lambda_cons=25.0,
        lr_init=1.0,
        lr_decay=0.02,
        use_armijo=True,
    )
    theta0 = [e_init_hz / 1.0e6, d_init_m / 1.0e-9]
    loop_res = maestro_multiescala(
        params=default_hphp_coupled_params(),
        theta_init=theta0,
        theta_ref=list(theta0),
        eval_coupled_model=eval_coupled_model,
        config=loop_cfg,
    )

    _, final_cons, q_final, g_final, stab_final = _metrics(loop_res.theta_final)
    return HPhPCoupledResult(
        loop_result=loop_res,
        e_opt_hz=loop_res.theta_final[0] * 1.0e6,
        d_opt_m=loop_res.theta_final[1] * 1.0e-9,
        q_hphp_final_inv_m=q_final,
        g_rate_final_inv_s=g_final,
        gamma_dec_inv_s=gamma_dec_inv_s,
        ratio_g_gamma=stab_final["ratio_g_gamma"],
        strong_coupling_achieved=(stab_final["strong_coupling_margin_s"] > 0.0 and final_cons == 0.0),
    )
