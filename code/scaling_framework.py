"""Utilities for the AM115 AI scaling-law project.

The functions here intentionally separate the mathematical model from any
particular dataset. This lets the report start with literature-calibrated
parameters, then later swap in parameters fitted from a cleaned public dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy.optimize import brentq


FLOP_FACTOR = 6.0


@dataclass(frozen=True)
class ScalingParams:
    """Chinchilla-style loss parameters.

    Loss is modeled as:

        L(N, D) = E + A / N**alpha + B / D**beta

    with N parameters and D effective training tokens.
    """

    E: float = 1.69
    A: float = 406.4
    B: float = 410.7
    alpha: float = 0.34
    beta: float = 0.28


def dense_training_flops(n_params: float, tokens: float) -> float:
    """Approximate dense transformer training FLOPs."""

    return FLOP_FACTOR * n_params * tokens


def loss_chinchilla(n_params: np.ndarray | float, tokens: np.ndarray | float, params: ScalingParams) -> np.ndarray:
    """Chinchilla-style loss for unique/effective tokens."""

    n_params = np.asarray(n_params, dtype=float)
    tokens = np.asarray(tokens, dtype=float)
    return params.E + params.A / np.power(n_params, params.alpha) + params.B / np.power(tokens, params.beta)


def compute_optimal_allocation(flops: np.ndarray | float, params: ScalingParams) -> tuple[np.ndarray, np.ndarray]:
    """Analytic optimum of L(N,D) subject to 6ND=F.

    The first-order condition gives:

        N* = [alpha A / (beta B) * (F/6)**beta] ** (1/(alpha+beta))
        D* = F / (6N*)
    """

    flops = np.asarray(flops, dtype=float)
    ratio = (params.alpha * params.A) / (params.beta * params.B)
    n_star = np.power(ratio * np.power(flops / FLOP_FACTOR, params.beta), 1.0 / (params.alpha + params.beta))
    d_star = flops / (FLOP_FACTOR * n_star)
    return n_star, d_star


def data_threshold_flops(unique_token_cap: float, params: ScalingParams) -> float:
    """Compute F* where the unconstrained optimal token count reaches U_max."""

    def token_gap(log_f: float) -> float:
        _, d_star = compute_optimal_allocation(10.0**log_f, params)
        return float(d_star - unique_token_cap)

    # Broad enough to cover toy and frontier-scale runs.
    return 10.0 ** brentq(token_gap, 12.0, 35.0)


def effective_repeated_tokens(unique_tokens: np.ndarray | float, epochs: np.ndarray | float, repeat_half_life: float) -> np.ndarray:
    """Effective-token approximation from data-constrained scaling.

    epochs=1 means no repetition and returns unique_tokens. Additional epochs
    add value with exponential decay:

        D_eff = U * [1 + R* (1 - exp(-(epochs-1)/R*))]

    repeat_half_life is not exactly a statistical half-life, but follows the
    interpretation in Muennighoff et al.: a larger value means repeated tokens
    keep adding value for longer.
    """

    unique_tokens = np.asarray(unique_tokens, dtype=float)
    epochs = np.asarray(epochs, dtype=float)
    repeats = np.maximum(epochs - 1.0, 0.0)
    return unique_tokens * (1.0 + repeat_half_life * (1.0 - np.exp(-repeats / repeat_half_life)))


def constrained_loss_for_processed_tokens(
    processed_tokens: np.ndarray,
    flops: float,
    unique_token_cap: float,
    params: ScalingParams,
    repeat_half_life: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate data-constrained loss along the 6ND=F budget line.

    For a fixed total number of processed tokens D, the compute constraint sets
    N = F/(6D). The run uses unique data whenever possible; if D exceeds U_max,
    it repeats the full unique data pool for D/U_max epochs.
    """

    processed_tokens = np.asarray(processed_tokens, dtype=float)
    n_params = flops / (FLOP_FACTOR * processed_tokens)
    unique_tokens = np.minimum(processed_tokens, unique_token_cap)
    epochs = processed_tokens / unique_tokens
    d_eff = effective_repeated_tokens(unique_tokens, epochs, repeat_half_life)
    losses = loss_chinchilla(n_params, d_eff, params)
    return losses, n_params, unique_tokens, epochs


def optimize_constrained_allocation(
    flops: float,
    unique_token_cap: float,
    params: ScalingParams,
    repeat_half_life: float = 15.4,
    min_params: float = 1e6,
    max_params: float = 1e13,
    min_tokens: float = 1e7,
    max_tokens: float = 1e16,
    grid_size: int = 5000,
) -> dict[str, float | str]:
    """Grid-search the constrained optimum.

    The search is deliberately transparent rather than clever: it is easier to
    explain in an AM115 report, robust enough for sensitivity analysis, and
    easy to replace with a continuous optimizer later.
    """

    low_d = max(min_tokens, flops / (FLOP_FACTOR * max_params))
    high_d = min(max_tokens, flops / (FLOP_FACTOR * min_params))
    if high_d <= low_d:
        raise ValueError("Token search bounds are inconsistent with parameter bounds.")

    processed_grid = np.logspace(np.log10(low_d), np.log10(high_d), grid_size)
    losses, n_grid, unique_grid, epochs_grid = constrained_loss_for_processed_tokens(
        processed_grid, flops, unique_token_cap, params, repeat_half_life
    )
    idx = int(np.argmin(losses))
    regime = "data-rich" if processed_grid[idx] <= unique_token_cap * (1.0 + 1e-6) else "data-constrained"
    return {
        "loss": float(losses[idx]),
        "n_params": float(n_grid[idx]),
        "processed_tokens": float(processed_grid[idx]),
        "unique_tokens": float(unique_grid[idx]),
        "epochs": float(epochs_grid[idx]),
        "effective_tokens": float(effective_repeated_tokens(unique_grid[idx], epochs_grid[idx], repeat_half_life)),
        "regime": regime,
    }


def sample_scaling_params(
    base: ScalingParams,
    n_samples: int = 1000,
    exponent_sd: float = 0.025,
    coefficient_log_sd: float = 0.08,
    seed: int = 115,
) -> list[ScalingParams]:
    """Generate plausible parameter samples for uncertainty propagation.

    This is a scenario model, not yet a posterior from raw data. It encodes the
    idea that exponents are the most important extrapolation uncertainty while
    keeping all parameters positive.
    """

    rng = np.random.default_rng(seed)
    alpha = np.clip(rng.normal(base.alpha, exponent_sd, n_samples), 0.05, None)
    beta = np.clip(rng.normal(base.beta, exponent_sd, n_samples), 0.05, None)
    a = base.A * rng.lognormal(mean=0.0, sigma=coefficient_log_sd, size=n_samples)
    b = base.B * rng.lognormal(mean=0.0, sigma=coefficient_log_sd, size=n_samples)
    e = np.clip(rng.normal(base.E, 0.02, n_samples), 0.0, None)
    return [ScalingParams(E=float(ei), A=float(ai), B=float(bi), alpha=float(al), beta=float(be)) for ei, ai, bi, al, be in zip(e, a, b, alpha, beta)]


def expected_loss_for_belief(
    flops: float,
    unique_token_cap: float,
    params: ScalingParams,
    repeat_half_lives: Iterable[float],
    probabilities: Iterable[float],
    min_params: float = 1e6,
    max_params: float = 1e13,
    min_tokens: float = 1e7,
    max_tokens: float = 1e16,
    grid_size: int = 3000,
) -> dict[str, float]:
    """Choose one allocation that minimizes expected loss under a belief."""

    repeat_half_lives = np.asarray(list(repeat_half_lives), dtype=float)
    probabilities = np.asarray(list(probabilities), dtype=float)
    probabilities = probabilities / probabilities.sum()

    low_d = max(min_tokens, flops / (FLOP_FACTOR * max_params))
    high_d = min(max_tokens, flops / (FLOP_FACTOR * min_params))
    processed_grid = np.logspace(np.log10(low_d), np.log10(high_d), grid_size)
    expected_losses = np.zeros_like(processed_grid)
    by_regime_losses = []

    for rd, prob in zip(repeat_half_lives, probabilities):
        losses, _, _, _ = constrained_loss_for_processed_tokens(processed_grid, flops, unique_token_cap, params, rd)
        expected_losses += prob * losses
        by_regime_losses.append(losses)

    idx = int(np.argmin(expected_losses))
    chosen_tokens = float(processed_grid[idx])
    chosen_params = float(flops / (FLOP_FACTOR * chosen_tokens))
    actual_losses = np.array([losses[idx] for losses in by_regime_losses])
    return {
        "expected_loss": float(expected_losses[idx]),
        "processed_tokens": chosen_tokens,
        "n_params": chosen_params,
        "loss_if_low": float(actual_losses[0]),
        "loss_if_high": float(actual_losses[-1]),
    }


def probe_then_train_loss(
    total_flops: float,
    probe_flops: float,
    unique_token_cap: float,
    params: ScalingParams,
    low_repeat_half_life: float,
    high_repeat_half_life: float,
    prior_high: float,
    signal_accuracy: float,
) -> dict[str, float]:
    """Expected final loss for a one-step closed-loop policy.

    The latent state is whether repeated data is low-value or high-value. A probe
    costs compute and returns a noisy signal about that state. The final training
    allocation is chosen after updating the belief.
    """

    prior = np.array([1.0 - prior_high, prior_high])
    theta_values = np.array([low_repeat_half_life, high_repeat_half_life])
    signals = [0, 1]
    remaining = total_flops - probe_flops
    if remaining <= 0:
        raise ValueError("Probe cost must be smaller than total budget.")

    expected = 0.0
    for signal in signals:
        likelihood = np.array(
            [
                signal_accuracy if signal == 0 else 1.0 - signal_accuracy,
                signal_accuracy if signal == 1 else 1.0 - signal_accuracy,
            ]
        )
        signal_prob = float(np.dot(prior, likelihood))
        posterior = prior * likelihood / signal_prob
        allocation = expected_loss_for_belief(
            remaining,
            unique_token_cap,
            params,
            theta_values,
            posterior,
        )
        expected += signal_prob * allocation["expected_loss"]

    no_probe = expected_loss_for_belief(
        total_flops,
        unique_token_cap,
        params,
        theta_values,
        prior,
    )
    return {
        "open_loop_loss": no_probe["expected_loss"],
        "closed_loop_loss": expected,
        "value_of_information": no_probe["expected_loss"] - expected,
    }
