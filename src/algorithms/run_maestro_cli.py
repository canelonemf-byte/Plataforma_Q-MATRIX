"""[MODELO] CLI para ejecutar reaccion-difusion 1D + transduccion log10 con maestro_multiescala y Active Learning."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from src.algorithms.active_learning_selector import (
    ObservedKPoint,
    select_reaction_k_ucb,
)
from src.algorithms.maestro_multiescala import (
    LoopConfig,
    LoopResult,
    ParameterSpec,
    maestro_multiescala,
)


def simulate_reaction_diffusion_1d(
    k_rate: float,
    diffusivity: float = 1e-9,
    n_cells: int = 12,
    dx: float = 1e-4,
    dt: float = 1e-3,
    n_steps: int = 25,
) -> list[float]:
    """Discretizacion 1D de dc/dt = D * d^2c/dx^2 - k * c (unidades SI: m, s, mol*m^-3)."""
    r_diff = diffusivity * dt / (dx * dx)
    if 2.0 * r_diff + dt * max(0.0, k_rate) > 1.0:
        raise ValueError("Cota de estabilidad explicita superada: 2*D*dt/dx^2 + dt*k > 1.0.")

    c = [1.0 if i < n_cells // 2 else 0.2 for i in range(n_cells)]
    for _ in range(n_steps):
        c_next = list(c)
        for i in range(1, n_cells - 1):
            laplacian = c[i - 1] - 2.0 * c[i] + c[i + 1]
            c_next[i] = max(0.0, c[i] + r_diff * laplacian - dt * k_rate * c[i])
        c_next[0] = c_next[1]
        c_next[-1] = c_next[-2]
        c = c_next
    return c


def run_reaction_diffusion_maestro(
    k_init: float = 5.0,
    target_s_log: float = 2.0,
    max_iter: int = 150,
    use_active_learning: bool = False,
    al_beta: float = 1.5,
    k_grid: list[float] | None = None,
) -> tuple[LoopResult, float]:
    """[MODELO] Ejecuta maestro_multiescala sobre reaccion-difusion 1D, con seleccion UCB opcional."""
    if k_init <= 0.0:
        raise ValueError("k_init debe ser estrictamente positivo (> 0 s^-1).")

    params = [
        ParameterSpec("D_eff", 1e-9, "m^2*s^-1", "MODELO", min_val=0.0),
        ParameterSpec("c_ref", 1e-3, "mol*m^-3", "MODELO", min_val=1e-12),
        ParameterSpec("T_loc", None, "K", "NO_CONFIRMADO"),
        ParameterSpec("backend_cuantico_objetivo", None, "1", "NO_CONFIRMADO"),
    ]
    kappa = 1.0
    eps_noise = 1e-6
    c_ref = 1e-3

    def _eval_s_log_loss(k_val: float) -> float:
        profile = simulate_reaction_diffusion_1d(k_rate=k_val)
        c_mean = sum(profile) / len(profile)
        s_log = kappa * math.log10(1.0 + c_mean / (c_ref + eps_noise))
        return 0.5 * (s_log - target_s_log) ** 2

    k_start = k_init
    if use_active_learning:
        candidates = k_grid or [1.0, 2.5, 5.0, 10.0, 20.0]
        obs_reward = -_eval_s_log_loss(k_init)
        ranked = select_reaction_k_ucb(
            k_candidates=candidates,
            observed=[ObservedKPoint(k_rate_inv_s=k_init, reward=obs_reward)],
            beta=al_beta,
        )
        k_start = ranked[0].k_rate_inv_s

    def coupled_eval(theta: list[float]) -> tuple[float, float, list[float]]:
        k_val = max(theta[0], 1e-6)
        profile = simulate_reaction_diffusion_1d(k_rate=k_val)
        c_mean = sum(profile) / len(profile)
        s_log = kappa * math.log10(1.0 + c_mean / (c_ref + eps_noise))
        loss_obs = 0.5 * (s_log - target_s_log) ** 2

        eps_fd = 1e-5
        c_plus = sum(simulate_reaction_diffusion_1d(k_rate=k_val + eps_fd)) / len(profile)
        c_minus = sum(simulate_reaction_diffusion_1d(k_rate=max(k_val - eps_fd, 1e-7))) / len(profile)
        s_plus = kappa * math.log10(1.0 + c_plus / (c_ref + eps_noise))
        s_minus = kappa * math.log10(1.0 + c_minus / (c_ref + eps_noise))
        ds_dk = (s_plus - s_minus) / (2.0 * eps_fd)
        grad_k = (s_log - target_s_log) * ds_dk

        cons_res = max(0.0, max(profile) - 1.0)
        return loss_obs, cons_res, [grad_k]

    res = maestro_multiescala(
        params=params,
        theta_init=[k_start],
        theta_ref=[k_start],
        eval_coupled_model=coupled_eval,
        config=LoopConfig(
            max_iter=max_iter,
            tol_x=1e-6,
            tol_j=1e-7,
            tol_cons=1e-6,
            lambda_log=1e-4,
            lambda_cons=10.0,
            use_armijo=True,
        ),
    )
    return res, k_start


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ejecuta el bucle maestro_multiescala sobre un modelo acoplado 1D y guarda CSV."
    )
    parser.add_argument("--k-init", type=float, default=5.0, help="Valor inicial de k_r [s^-1]")
    parser.add_argument("--target-s-log", type=float, default=2.0, help="Objetivo de S_log [1]")
    parser.add_argument("--max-iter", type=int, default=150, help="Iteraciones maximas [1]")
    parser.add_argument(
        "--use-active-learning",
        action="store_true",
        help="Usa Active Learning (UCB) para elegir k_r inicial desde una malla de candidatos",
    )
    parser.add_argument("--al-beta", type=float, default=1.5, help="Parametro de exploracion UCB beta [1]")
    parser.add_argument(
        "--k-grid",
        type=str,
        default="1.0,2.5,5.0,10.0,20.0",
        help="Malla de candidatos k_r [s^-1] separados por coma para Active Learning",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("data/sim_maestro_output.csv"),
        help="Ruta de salida del CSV",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.k_init <= 0.0:
        print("[ERROR] --k-init debe ser estrictamente positivo (> 0 s^-1) para la escala logaritmica.")
        return 1

    k_grid = [float(item.strip()) for item in args.k_grid.split(",") if item.strip()]
    res, k_start = run_reaction_diffusion_maestro(
        k_init=args.k_init,
        target_s_log=args.target_s_log,
        max_iter=args.max_iter,
        use_active_learning=args.use_active_learning,
        al_beta=args.al_beta,
        k_grid=k_grid,
    )

    if res.validation_issues:
        for err in res.validation_issues:
            print(err)
        return 1

    csv_path = res.to_csv(args.out_csv)
    al_note = f" al_selected_k={k_start:.4f}" if args.use_active_learning else ""
    print(
        f"converged={res.converged} iter={res.iterations}{al_note} "
        f"J={res.objective_final:.6e} csv={csv_path} "
        f"unconfirmed={res.unconfirmed_vars}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
