"""[MODELO] Modulo de Active Learning por incertidumbre sobre mapa (E, d) y cinetica 1D k_r."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np

from src.algorithms.hphp_coupled_optimizer import (
    HPhPCoupledResult,
    optimize_hphp_coupled_loop,
)


@dataclass(frozen=True)
class CandidatePoint:
    """Punto candidato (E, d) en unidades SI para medicion/simulacion."""

    e_hz: float
    d_m: float


@dataclass(frozen=True)
class ObservedPoint:
    """Medicion u observacion previa en el mapa (E, d) con recompensa R."""

    e_hz: float
    d_m: float
    reward: float


@dataclass
class AcquisitionScore:
    """Evaluacion de adquisicion UCB (media estimada + beta * incertidumbre)."""

    candidate: CandidatePoint
    mu_hat: float
    sigma_hat: float
    ucb_score: float


@dataclass
class ActiveLearningResult:
    """Resultado de seleccion por Active Learning y refinamiento acoplado HPhP."""

    selected_point: CandidatePoint
    acquisition_score: AcquisitionScore
    history_scores: list[AcquisitionScore]
    coupled_optimization: HPhPCoupledResult


@dataclass(frozen=True)
class ObservedKPoint:
    """Observacion previa de tasa cinetica k_r [s^-1] y su recompensa [-loss]."""

    k_rate_inv_s: float
    reward: float


@dataclass
class ReactionKScore:
    """Evaluacion UCB para seleccion de k_r [s^-1] en reaccion-difusion 1D."""

    k_rate_inv_s: float
    mu_hat: float
    sigma_hat: float
    ucb_score: float


def _normalized_distance(
    p1: tuple[float, float],
    p2: tuple[float, float],
    e_scale_hz: float = 50.0e6,
    d_scale_m: float = 15.0e-9,
) -> float:
    de = (p1[0] - p2[0]) / e_scale_hz
    dd = (p1[1] - p2[1]) / d_scale_m
    return math.sqrt(de * de + dd * dd)


def score_candidates_ucb(
    candidates: Iterable[CandidatePoint],
    observed: list[ObservedPoint],
    beta: float = 1.5,
    length_scale: float = 1.0,
) -> list[AcquisitionScore]:
    """[MODELO] Calcula media sustituta, incertidumbre sigma y puntaje UCB = mu + beta * sigma."""
    cand_list = list(candidates)
    if not cand_list:
        raise ValueError("La lista de candidatos no puede estar vacia.")
    if beta < 0.0:
        raise ValueError("El parametro de exploracion beta debe ser >= 0.")
    if length_scale <= 0.0:
        raise ValueError("length_scale debe ser estrictamente positivo.")

    scores: list[AcquisitionScore] = []
    for cand in cand_list:
        if cand.e_hz <= 0.0 or cand.d_m <= 0.0:
            raise ValueError("Todos los candidatos deben tener e_hz > 0 y d_m > 0.")

        if not observed:
            mu_hat = 0.0
            sigma_hat = 1.0
        else:
            dists = [
                _normalized_distance((cand.e_hz, cand.d_m), (obs.e_hz, obs.d_m))
                for obs in observed
            ]
            weights = [math.exp(-0.5 * (dist / length_scale) ** 2) for dist in dists]
            w_sum = sum(weights)
            if w_sum > 1e-12:
                mu_hat = sum(w * obs.reward for w, obs in zip(weights, observed)) / w_sum
            else:
                mu_hat = float(np.mean([obs.reward for obs in observed]))

            # Incertidumbre crece con la distancia minima a puntos ya medidos (0 en puntos exactos)
            min_dist = min(dists)
            sigma_hat = 1.0 - math.exp(-0.5 * (min_dist / length_scale) ** 2)

        ucb = mu_hat + beta * sigma_hat
        scores.append(
            AcquisitionScore(
                candidate=cand,
                mu_hat=mu_hat,
                sigma_hat=sigma_hat,
                ucb_score=ucb,
            )
        )

    scores.sort(key=lambda item: item.ucb_score, reverse=True)
    return scores


def select_reaction_k_ucb(
    k_candidates: Iterable[float],
    observed: list[ObservedKPoint],
    beta: float = 1.5,
    k_scale_inv_s: float = 5.0,
) -> list[ReactionKScore]:
    """[MODELO] Seleccion UCB de tasa cinetica k_r [s^-1] para bucle de reaccion-difusion 1D."""
    k_list = [float(k) for k in k_candidates]
    if not k_list:
        raise ValueError("k_candidates no puede estar vacia.")
    if beta < 0.0:
        raise ValueError("beta debe ser >= 0.")
    if k_scale_inv_s <= 0.0:
        raise ValueError("k_scale_inv_s debe ser estrictamente positivo.")

    scores: list[ReactionKScore] = []
    for k_val in k_list:
        if k_val <= 0.0:
            raise ValueError("Todas las tasas cineticas k_r deben ser > 0 s^-1.")
        if not observed:
            mu_hat = 0.0
            sigma_hat = 1.0
        else:
            dists = [abs(k_val - obs.k_rate_inv_s) / k_scale_inv_s for obs in observed]
            weights = [math.exp(-0.5 * dist * dist) for dist in dists]
            w_sum = sum(weights)
            if w_sum > 1e-12:
                mu_hat = sum(w * obs.reward for w, obs in zip(weights, observed)) / w_sum
            else:
                mu_hat = float(np.mean([obs.reward for obs in observed]))
            min_dist = min(dists)
            sigma_hat = 1.0 - math.exp(-0.5 * min_dist * min_dist)

        scores.append(
            ReactionKScore(
                k_rate_inv_s=k_val,
                mu_hat=mu_hat,
                sigma_hat=sigma_hat,
                ucb_score=mu_hat + beta * sigma_hat,
            )
        )

    scores.sort(key=lambda item: item.ucb_score, reverse=True)
    return scores


def run_active_learning_hphp_pipeline(
    observed: list[ObservedPoint],
    e_grid_hz: list[float] | None = None,
    d_grid_m: list[float] | None = None,
    beta: float = 1.5,
) -> ActiveLearningResult:
    """[MODELO] Selecciona el siguiente punto (E, d) por Active Learning y ejecuta el bucle HPhP."""
    e_vals = e_grid_hz or [20.0e6, 45.0e6, 80.0e6, 120.0e6]
    d_vals = d_grid_m or [15.0e-9, 25.0e-9, 35.0e-9, 50.0e-9]
    candidates = [CandidatePoint(e_hz=e, d_m=d) for e in e_vals for d in d_vals]

    ranked = score_candidates_ucb(candidates=candidates, observed=observed, beta=beta)
    best = ranked[0]
    coupled_res = optimize_hphp_coupled_loop(
        e_init_hz=best.candidate.e_hz,
        d_init_m=best.candidate.d_m,
    )
    return ActiveLearningResult(
        selected_point=best.candidate,
        acquisition_score=best,
        history_scores=ranked,
        coupled_optimization=coupled_res,
    )
