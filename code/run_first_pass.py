"""Run first-pass analyses for the AM115 scaling-law project.

Outputs:
  - figures/uncertainty_projection.png
  - figures/regime_diagram.png
  - figures/value_of_information.png
  - results/regime_table.csv
  - results/summary.txt
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scaling_framework import (
    ScalingParams,
    compute_optimal_allocation,
    data_threshold_flops,
    loss_chinchilla,
    optimize_constrained_allocation,
    probe_then_train_loss,
    sample_scaling_params,
)


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"


def setup_plot_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 160,
            "savefig.dpi": 220,
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.2,
        }
    )


def make_uncertainty_projection(params: ScalingParams) -> pd.DataFrame:
    flops_grid = np.logspace(22, 29, 160)
    samples = sample_scaling_params(params, n_samples=800)
    loss_samples = []
    excess_loss_samples = []
    n_samples = []
    d_samples = []

    for p in samples:
        n_star, d_star = compute_optimal_allocation(flops_grid, p)
        losses = loss_chinchilla(n_star, d_star, p)
        loss_samples.append(losses)
        excess_loss_samples.append(losses - p.E)
        n_samples.append(n_star)
        d_samples.append(d_star)

    loss_samples = np.vstack(loss_samples)
    excess_loss_samples = np.vstack(excess_loss_samples)
    d_samples = np.vstack(d_samples)
    q_loss = np.quantile(loss_samples, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    q_excess = np.quantile(excess_loss_samples, [0.05, 0.25, 0.5, 0.75, 0.95], axis=0)
    q_d = np.quantile(d_samples, [0.05, 0.5, 0.95], axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3))
    ax = axes[0]
    ax.fill_between(flops_grid, q_excess[0], q_excess[-1], color="#7a9cc6", alpha=0.25, label="5-95%")
    ax.fill_between(flops_grid, q_excess[1], q_excess[-2], color="#7a9cc6", alpha=0.45, label="25-75%")
    ax.plot(flops_grid, q_excess[2], color="#1f4e79", lw=2.2, label="median")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training compute F (FLOP)")
    ax.set_ylabel("excess loss above fitted floor")
    ax.set_title("Projected returns")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.fill_between(flops_grid, q_d[0], q_d[-1], color="#c97d60", alpha=0.25, label="5-95%")
    ax.plot(flops_grid, q_d[1], color="#8f3d24", lw=2.2, label="median")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training compute F (FLOP)")
    ax.set_ylabel("compute-optimal token demand")
    ax.set_title("Optimal allocation")
    ax.legend(frameon=False, fontsize=8)

    fig.suptitle("Exponent uncertainty changes frontier projections", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(FIGURES / "uncertainty_projection.png")
    plt.close(fig)

    return pd.DataFrame(
        {
            "flops": flops_grid,
            "loss_p05": q_loss[0],
            "loss_p50": q_loss[2],
            "loss_p95": q_loss[-1],
            "tokens_p05": q_d[0],
            "tokens_p50": q_d[1],
            "tokens_p95": q_d[2],
        }
    )


def make_regime_diagram(params: ScalingParams) -> pd.DataFrame:
    flops_grid = np.logspace(22, 29, 80)
    token_caps = [1e13, 3e13, 1e14]
    labels = ["10T unique tokens", "30T unique tokens", "100T unique tokens"]
    colors = ["#b84a62", "#397367", "#4f6d7a"]
    rows = []

    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    n_unconstrained, d_unconstrained = compute_optimal_allocation(flops_grid, params)
    ax.plot(flops_grid, d_unconstrained, color="#222222", lw=2.3, label="unconstrained Chinchilla optimum")

    for cap, label, color in zip(token_caps, labels, colors):
        opt_tokens = []
        epochs = []
        regimes = []
        for flops in flops_grid:
            opt = optimize_constrained_allocation(flops, cap, params, repeat_half_life=15.4)
            opt_tokens.append(opt["processed_tokens"])
            epochs.append(opt["epochs"])
            regimes.append(opt["regime"])
            rows.append({"flops": flops, "unique_token_cap": cap, **opt})

        threshold = data_threshold_flops(cap, params)
        ax.axvline(threshold, color=color, alpha=0.18, lw=1.8)
        ax.plot(flops_grid, opt_tokens, color=color, lw=2.0, label=f"constrained, {label}")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training compute F (FLOP)")
    ax.set_ylabel("optimal processed training tokens")
    ax.set_title("Data bottlenecks change the compute-optimal allocation")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "regime_diagram.png")
    plt.close(fig)

    regime_df = pd.DataFrame(rows)
    regime_df.to_csv(RESULTS / "regime_table.csv", index=False)
    return regime_df


def make_value_of_information(params: ScalingParams) -> pd.DataFrame:
    flops_grid = np.logspace(23, 28.5, 60)
    unique_token_cap = 3e13
    prior_high = 0.5
    signal_accuracy = 0.95
    probe_fraction = 0.003
    low_rd = 1.0
    high_rd = 100.0
    rows = []

    for flops in flops_grid:
        result = probe_then_train_loss(
            total_flops=flops,
            probe_flops=probe_fraction * flops,
            unique_token_cap=unique_token_cap,
            params=params,
            low_repeat_half_life=low_rd,
            high_repeat_half_life=high_rd,
            prior_high=prior_high,
            signal_accuracy=signal_accuracy,
        )
        rows.append({"flops": flops, **result})

    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.plot(df["flops"], df["value_of_information"], color="#7b3f00", lw=2.2)
    ax.axhline(0.0, color="#333333", lw=1)
    ax.set_xscale("log")
    ax.set_xlabel("total lab compute budget (FLOP)")
    ax.set_ylabel("open-loop loss minus adaptive loss")
    ax.set_title("Toy value of information from learning the repetition regime")
    fig.tight_layout()
    fig.savefig(FIGURES / "value_of_information.png")
    plt.close(fig)

    return df


def write_summary(params: ScalingParams, uncertainty: pd.DataFrame, regime_df: pd.DataFrame, voi_df: pd.DataFrame) -> None:
    lines = []
    lines.append("First-pass AM115 scaling-law analysis")
    lines.append("")
    lines.append("Literature-calibrated baseline parameters:")
    lines.append(f"  E={params.E}, A={params.A}, B={params.B}, alpha={params.alpha}, beta={params.beta}")
    lines.append("")
    for cap in [1e13, 3e13, 1e14]:
        lines.append(f"Data threshold F* for U_max={cap:.1e} unique tokens: {data_threshold_flops(cap, params):.2e} FLOP")
    lines.append("")
    row = uncertainty.iloc[-1]
    lines.append("At the largest projection point:")
    lines.append(f"  F={row['flops']:.2e} FLOP")
    lines.append(f"  projected loss 5/50/95% = {row['loss_p05']:.3f}, {row['loss_p50']:.3f}, {row['loss_p95']:.3f}")
    lines.append(f"  optimal tokens 5/50/95% = {row['tokens_p05']:.2e}, {row['tokens_p50']:.2e}, {row['tokens_p95']:.2e}")
    lines.append("")
    best_voi = voi_df.loc[voi_df["value_of_information"].idxmax()]
    lines.append("Toy sequential-decision model:")
    lines.append(f"  maximum VOI in sweep = {best_voi['value_of_information']:.4f} loss units at F={best_voi['flops']:.2e} FLOP")
    lines.append("")
    lines.append("Generated figures:")
    lines.append("  figures/uncertainty_projection.png")
    lines.append("  figures/regime_diagram.png")
    lines.append("  figures/value_of_information.png")
    (RESULTS / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    setup_plot_style()
    FIGURES.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # Hoffmann et al. Appendix D.2 gives E=1.69, A=406.4, B=410.7,
    # alpha=0.34, beta=0.28 for the parametric loss fit.
    params = ScalingParams()
    uncertainty = make_uncertainty_projection(params)
    uncertainty.to_csv(RESULTS / "uncertainty_projection.csv", index=False)
    regime_df = make_regime_diagram(params)
    voi_df = make_value_of_information(params)
    voi_df.to_csv(RESULTS / "value_of_information.csv", index=False)
    write_summary(params, uncertainty, regime_df, voi_df)


if __name__ == "__main__":
    main()
