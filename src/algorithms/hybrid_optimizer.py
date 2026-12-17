"""[MODELO] Optimizador hibrido de bucle cerrado (funcional J(theta) = -R con normalizacion SI)."""

from typing import Dict, Sequence, Tuple
import numpy as np


def normalized_rl_reward(
    e_hz: float,
    c_odmr: float,             # [NO_CONFIRMADO: C_ODMR]
    t2_s: float,
    valley_coherencia: float,  # [NO_CONFIRMADO: valley_coherencia]
    w1: float = 0.4,           # [NO_CONFIRMADO: w1]
    w2: float = 0.4,           # [NO_CONFIRMADO: w2]
    w3: float = 0.2,           # [NO_CONFIRMADO: w3]
    lam: float = 0.05,         # [NO_CONFIRMADO: lambda]
    t2_ref_s: float = 200.0e-6,
    e_ref_hz: float = 1.0e6,
) -> float:
    """[MODELO] Recompensa R normalizada (todos los terminos adimensionales '1').

    R = w1 * C_ODMR + w2 * (T2 / T2_ref) + w3 * valley_coherencia - lam * ln(1 + |E|/E_ref)
    """
    if t2_ref_s <= 0.0 or e_ref_hz <= 0.0:
        raise ValueError("t2_ref_s y e_ref_hz deben ser estrictamente positivos.")
    c_norm = float(np.clip(c_odmr, 0.0, 1.0))
    t2_norm = max(0.0, float(t2_s) / t2_ref_s)
    valley_norm = float(np.clip(valley_coherencia, 0.0, 1.0))
    strain_cost = float(np.log1p(abs(e_hz) / e_ref_hz))
    return w1 * c_norm + w2 * t2_norm + w3 * valley_norm - lam * strain_cost


def objective_functional(
    e_hz: float,
    c_odmr: float,             # [NO_CONFIRMADO: C_ODMR]
    t2_s: float,
    valley_coherence: float,   # [NO_CONFIRMADO: valley_coherencia]
    w1: float = 0.4,           # [NO_CONFIRMADO: w1]
    w2_norm: float = 0.4,      # [NO_CONFIRMADO: w2]
    w3: float = 0.2,           # [NO_CONFIRMADO: w3]
    lam: float = 0.05,         # [NO_CONFIRMADO: lambda]
) -> float:
    """[MODELO] Funcional J(theta) = -R con normalizacion de unidades SI."""
    return -normalized_rl_reward(
        e_hz=e_hz,
        c_odmr=c_odmr,
        t2_s=t2_s,
        valley_coherencia=valley_coherence,
        w1=w1,
        w2=w2_norm,
        w3=w3,
        lam=lam,
    )


def optimize_strain_closed_loop(
    e_init_hz: float = 60.0e6,
    max_epochs: int = 120,
    tol_x_hz: float = 1.0e3,
    tol_j: float = 1.0e-6,
) -> Dict[str, float]:
    """[MODELO] Bucle iterativo ilustrativo sobre E in [0, 200e6] Hz hasta convergencia."""
    e_curr = float(np.clip(e_init_hz, 0.0, 200.0e6))
    lr = 5.0e6
    prev_j = np.inf

    for epoch in range(1, max_epochs + 1):
        # [NO_CONFIRMADO: curva_experimental_E] Proxies ilustrativos de T2(E), C_ODMR(E) y valley_coherencia(E)
        t2_proxy = 200.0e-6 * np.exp(-((e_curr - 45.0e6) / 120.0e6) ** 2)
        c_proxy = 0.15 * np.exp(-((e_curr - 40.0e6) / 150.0e6) ** 2)
        v_proxy = 0.85 * np.exp(-((e_curr - 50.0e6) / 180.0e6) ** 2)
        j_curr = objective_functional(e_curr, c_proxy, t2_proxy, valley_coherence=v_proxy)

        eps = 1.0e4
        t2_p = 200.0e-6 * np.exp(-((e_curr + eps - 45.0e6) / 120.0e6) ** 2)
        c_p = 0.15 * np.exp(-((e_curr + eps - 40.0e6) / 150.0e6) ** 2)
        v_p = 0.85 * np.exp(-((e_curr + eps - 50.0e6) / 180.0e6) ** 2)
        grad = (objective_functional(e_curr + eps, c_p, t2_p, valley_coherence=v_p) - j_curr) / eps

        e_next = float(np.clip(e_curr - lr * grad, 0.0, 200.0e6))
        if abs(e_next - e_curr) < tol_x_hz and abs(j_curr - prev_j) < tol_j:
            return {"e_opt_hz": e_next, "j_min": j_curr, "epochs": float(epoch)}
        e_curr, prev_j = e_next, j_curr

    return {"e_opt_hz": e_curr, "j_min": prev_j, "epochs": float(max_epochs)}


def evaluate_measured_heterostructure_reward(
    e_hz: float,
    p_c: float,                # [NO_CONFIRMADO: P_c] Grado de polarizacion circular en WS2 [-1, 1]
    c_odmr: float,             # [NO_CONFIRMADO: C_ODMR] Contraste ODMR medido [0, 1]
    t2_s: float,               # [NO_CONFIRMADO: T2] Tiempo de coherencia medido (s)
    w1: float = 0.4,
    w2: float = 0.4,
    w3: float = 0.2,
    lam: float = 0.05,
    t2_ref_s: float = 200.0e-6,
    e_ref_hz: float = 1.0e6,
) -> Dict[str, float]:
    """[MODELO] Calcula R y J=-R desde mediciones experimentales (E, P_c, C_ODMR, T2) en h-BN/WS2."""
    if not (-1.0 <= p_c <= 1.0):
        raise ValueError("El grado de polarizacion circular p_c debe estar en [-1.0, 1.0].")
    if not (0.0 <= c_odmr <= 1.0):
        raise ValueError("El contraste ODMR c_odmr debe estar en [0.0, 1.0].")
    if t2_s < 0.0 or e_hz < 0.0:
        raise ValueError("t2_s y e_hz deben ser >= 0.")

    valley_coh = abs(float(p_c))
    reward = normalized_rl_reward(
        e_hz=e_hz,
        c_odmr=c_odmr,
        t2_s=t2_s,
        valley_coherencia=valley_coh,
        w1=w1,
        w2=w2,
        w3=w3,
        lam=lam,
        t2_ref_s=t2_ref_s,
        e_ref_hz=e_ref_hz,
    )
    return {
        "reward": reward,
        "objective_j": -reward,
        "valley_coherence": valley_coh,
    }


def compare_measured_vs_model_convergence(
    measured_points: Sequence[Tuple[float, float, float, float]],
    e_init_hz: float = 60.0e6,
    max_epochs: int = 120,
    bandwidth_hz: float = 25.0e6,
) -> Dict[str, float | bool]:
    """[MODELO] Evalua convergencia sobre mediciones (E_hz, P_c, C_ODMR, T2_s) vs. modelo teorico."""
    if len(measured_points) < 3:
        raise ValueError("Se requieren al menos 3 mediciones (E_hz, P_c, C_ODMR, T2_s) para interpolar.")
    if bandwidth_hz <= 0.0:
        raise ValueError("bandwidth_hz debe ser > 0.")

    evals = []
    for e_hz, p_c, c_odmr, t2_s in measured_points:
        res = evaluate_measured_heterostructure_reward(
            e_hz=e_hz, p_c=p_c, c_odmr=c_odmr, t2_s=t2_s
        )
        evals.append((float(e_hz) / 1.0e6, float(res["reward"])))

    e_samples_mhz = np.array([item[0] for item in evals], dtype=float)
    r_samples = np.array([item[1] for item in evals], dtype=float)
    bw_mhz = bandwidth_hz / 1.0e6

    def surrogate_j_mhz(e_mhz: float) -> float:
        weights = np.exp(-0.5 * ((e_mhz - e_samples_mhz) / bw_mhz) ** 2)
        w_sum = float(np.sum(weights))
        if w_sum <= 1e-15:
            return -float(np.mean(r_samples))
        return -float(np.sum(weights * r_samples) / w_sum)

    e_min_mhz = float(np.min(e_samples_mhz))
    e_max_mhz = float(np.max(e_samples_mhz))
    e_curr_mhz = float(np.clip(e_init_hz / 1.0e6, e_min_mhz, e_max_mhz))
    lr_mhz = 40.0
    eps_mhz = 0.01
    prev_j = np.inf

    for _ in range(max_epochs):
        j_curr = surrogate_j_mhz(e_curr_mhz)
        grad_mhz = (surrogate_j_mhz(e_curr_mhz + eps_mhz) - j_curr) / eps_mhz
        e_next_mhz = float(np.clip(e_curr_mhz - lr_mhz * grad_mhz, e_min_mhz, e_max_mhz))
        if abs(e_next_mhz - e_curr_mhz) < 1e-3 and abs(j_curr - prev_j) < 1e-7:
            e_curr_mhz = e_next_mhz
            break
        e_curr_mhz, prev_j = e_next_mhz, j_curr

    e_opt_measured_hz = e_curr_mhz * 1.0e6
    model_res = optimize_strain_closed_loop(e_init_hz=e_init_hz, max_epochs=max_epochs)
    delta_e = abs(e_opt_measured_hz - model_res["e_opt_hz"])
    return {
        "e_opt_measured_hz": e_opt_measured_hz,
        "e_opt_model_hz": float(model_res["e_opt_hz"]),
        "delta_e_hz": delta_e,
        "r_opt_measured": -surrogate_j_mhz(e_curr_mhz),
        "r_opt_model": -float(model_res["j_min"]),
        "converged_near_model": bool(delta_e <= 40.0e6),
    }
