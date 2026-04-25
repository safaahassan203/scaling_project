"""Build cleaned Epoch AI model-input datasets.

This script downloads the Epoch AI model database, keeps a raw local copy for
inspection, and writes smaller processed CSVs for the scaling-law project.

The processed tables are not intended to fit loss directly. Epoch primarily
contains model inputs such as parameters, compute, and dataset size. Those are
still useful for the data-bottleneck layer: we can compare observed allocations
to Chinchilla-style compute-optimal allocations and ask when implied token demand
crosses plausible high-quality data limits.
"""

from __future__ import annotations

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scaling_framework import ScalingParams, compute_optimal_allocation


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

EPOCH_OFFICIAL_URL = "https://epoch.ai/data/all_ai_models.csv"
EPOCH_DATAHUB_URL = "https://datahub.io/ai/epoch-data-on-ai-models/_r/-/data/all_ai_models.csv"


def download_csv(urls: list[str], output_path: Path) -> str:
    """Download the first reachable CSV URL and return the source URL used."""

    headers = {"User-Agent": "Mozilla/5.0 AM115-scaling-project/0.1"}
    last_error: Exception | None = None
    for url in urls:
        request = Request(url, headers=headers)
        try:
            with urlopen(request, timeout=60) as response:
                output_path.write_bytes(response.read())
            return url
        except (HTTPError, URLError, TimeoutError) as exc:
            last_error = exc
    raise RuntimeError(f"Could not download Epoch data. Last error: {last_error}")


def clean_epoch_models(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Create a modeling-friendly subset of the Epoch database."""

    df = raw_df.copy()

    def optional_column(name: str, default: object = np.nan) -> pd.Series:
        if name in df.columns:
            return df[name]
        return pd.Series(default, index=df.index)

    dataset_size_col = None
    for candidate in ["Training dataset size (total)", "Training dataset size (datapoints)"]:
        if candidate in df.columns:
            dataset_size_col = candidate
            break
    if dataset_size_col is None:
        raise KeyError("Could not find a training dataset size column in Epoch data.")

    df["publication_date"] = pd.to_datetime(df["Publication date"], errors="coerce")
    df["publication_year"] = df["publication_date"].dt.year
    df["domain"] = df["Domain"].fillna("")
    df["is_language_domain"] = df["domain"].str.contains("Language", case=False, regex=False)

    out = pd.DataFrame(
        {
            "model": df["Model"],
            "organization": df["Organization"],
            "domain": df["Domain"],
            "task": df["Task"],
            "publication_date": df["publication_date"].dt.date.astype("string"),
            "publication_year": df["publication_year"],
            "parameters": pd.to_numeric(df["Parameters"], errors="coerce"),
            "training_compute_flop": pd.to_numeric(df["Training compute (FLOP)"], errors="coerce"),
            "reported_dataset_size_total": pd.to_numeric(df[dataset_size_col], errors="coerce"),
            "epochs": pd.to_numeric(df["Epochs"], errors="coerce"),
            "training_dataset": optional_column("Training dataset"),
            "confidence": df["Confidence"],
            "approach": df["Approach"],
            "frontier_model": df["Frontier model"],
            "model_accessibility": df["Model accessibility"],
            "reference": df["Reference"],
            "link": df["Link"],
            "is_language_domain": df["is_language_domain"],
        }
    )

    out = out.dropna(subset=["parameters", "training_compute_flop"]).copy()
    out = out[(out["parameters"] > 0) & (out["training_compute_flop"] > 0)].copy()

    # For dense transformer training, F ~= 6ND. This is an implied token count,
    # not a reported count; for MoE or post-training-heavy models, it should be
    # treated as an approximation.
    out["implied_tokens_from_compute"] = out["training_compute_flop"] / (6.0 * out["parameters"])

    # For language models, Epoch's dataset-size field is often a token count but
    # the exact column name varies because the database spans many domains.
    # Prefer reported size when present, otherwise fall back to the compute-implied
    # count for allocation diagnostics.
    out["tokens_for_allocation_analysis"] = np.where(
        out["reported_dataset_size_total"].notna(),
        out["reported_dataset_size_total"],
        out["implied_tokens_from_compute"],
    )
    out["token_count_source"] = np.where(
        out["reported_dataset_size_total"].notna(),
        f"epoch_reported_{dataset_size_col}",
        "compute_implied_F_over_6N",
    )

    params = ScalingParams()
    n_star, d_star = compute_optimal_allocation(out["training_compute_flop"].to_numpy(), params)
    out["chinchilla_optimal_parameters"] = n_star
    out["chinchilla_optimal_tokens"] = d_star
    out["actual_to_chinchilla_param_ratio"] = out["parameters"] / out["chinchilla_optimal_parameters"]
    out["actual_to_chinchilla_token_ratio"] = out["tokens_for_allocation_analysis"] / out["chinchilla_optimal_tokens"]
    out["compute_over_1e23"] = out["training_compute_flop"] >= 1e23
    out["recent_2018_plus"] = out["publication_year"] >= 2018

    return out.sort_values(["publication_date", "training_compute_flop"], ascending=[False, False])


def make_epoch_allocation_figure(language_df: pd.DataFrame) -> None:
    """Plot observed token allocations against Chinchilla-optimal token demand."""

    plot_df = language_df[
        language_df["recent_2018_plus"]
        & language_df["tokens_for_allocation_analysis"].notna()
        & (language_df["training_compute_flop"] >= 1e18)
    ].copy()

    flops_grid = np.logspace(18, 29, 300)
    _, d_star = compute_optimal_allocation(flops_grid, ScalingParams())

    fig, ax = plt.subplots(figsize=(7.8, 5.0))
    reported = plot_df["token_count_source"].str.startswith("epoch_reported_")
    ax.scatter(
        plot_df.loc[~reported, "training_compute_flop"],
        plot_df.loc[~reported, "tokens_for_allocation_analysis"],
        s=18,
        color="#9aa3aa",
        alpha=0.45,
        label="compute-implied tokens",
    )
    ax.scatter(
        plot_df.loc[reported, "training_compute_flop"],
        plot_df.loc[reported, "tokens_for_allocation_analysis"],
        s=24,
        color="#2f6f73",
        alpha=0.7,
        label="Epoch reported dataset size",
    )
    ax.plot(flops_grid, d_star, color="#202020", lw=2.4, label="Chinchilla-optimal token demand")

    for cap, label, color in [(1e13, "10T", "#b84a62"), (3e13, "30T", "#d19c43"), (1e14, "100T", "#4f6d7a")]:
        ax.axhline(cap, color=color, lw=1.4, alpha=0.45)
        ax.text(1.2e18, cap * 1.08, label, color=color, fontsize=8, va="bottom")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training compute (FLOP)")
    ax.set_ylabel("training tokens / dataset-size proxy")
    ax.set_title("Public language-model allocations vs. Chinchilla token demand")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "epoch_allocation_vs_chinchilla.png", dpi=220)
    plt.close(fig)


def write_summary(source_url: str, raw_df: pd.DataFrame, cleaned: pd.DataFrame, language_df: pd.DataFrame) -> None:
    """Write a compact data-build summary."""

    fit_candidates = language_df[
        language_df["recent_2018_plus"]
        & language_df["tokens_for_allocation_analysis"].notna()
        & (language_df["training_compute_flop"] >= 1e18)
    ].copy()
    frontierish = fit_candidates[fit_candidates["training_compute_flop"] >= 1e23]

    ratio = fit_candidates["actual_to_chinchilla_token_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    reported = fit_candidates["token_count_source"].str.startswith("epoch_reported_")
    reported_ratio = fit_candidates.loc[reported, "actual_to_chinchilla_token_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    lines = [
        "Epoch data build summary",
        "",
        f"Source URL used: {source_url}",
        f"Raw rows: {len(raw_df):,}",
        f"Rows with positive parameters and training compute: {len(cleaned):,}",
        f"Language-domain rows with positive parameters and training compute: {len(language_df):,}",
        f"Recent language allocation rows used in figure: {len(fit_candidates):,}",
        f"  with Epoch reported dataset size: {reported.sum():,}",
        f"  with compute-implied token count: {(~reported).sum():,}",
        f"Recent language rows at >=1e23 FLOP: {len(frontierish):,}",
        "",
        "Actual-to-Chinchilla token ratio among recent language rows:",
        f"  median = {ratio.median():.3g}",
        f"  25th percentile = {ratio.quantile(0.25):.3g}",
        f"  75th percentile = {ratio.quantile(0.75):.3g}",
        "",
        "Same ratio using only Epoch reported dataset-size rows:",
        f"  median = {reported_ratio.median():.3g}",
        f"  25th percentile = {reported_ratio.quantile(0.25):.3g}",
        f"  75th percentile = {reported_ratio.quantile(0.75):.3g}",
        "",
        "Files written:",
        "  data/processed/epoch_models_clean.csv",
        "  data/processed/epoch_language_models.csv",
        "  data/processed/epoch_recent_language_allocation.csv",
        "  figures/epoch_allocation_vs_chinchilla.png",
    ]
    (RESULTS_DIR / "epoch_data_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_path = RAW_DIR / "epoch_all_ai_models.csv"
    source_url = download_csv([EPOCH_OFFICIAL_URL, EPOCH_DATAHUB_URL], raw_path)
    raw_df = pd.read_csv(raw_path)

    cleaned = clean_epoch_models(raw_df)
    language = cleaned[cleaned["is_language_domain"]].copy()
    recent_language_allocation = language[
        language["recent_2018_plus"]
        & language["tokens_for_allocation_analysis"].notna()
        & (language["training_compute_flop"] >= 1e18)
    ].copy()

    cleaned.to_csv(PROCESSED_DIR / "epoch_models_clean.csv", index=False)
    language.to_csv(PROCESSED_DIR / "epoch_language_models.csv", index=False)
    recent_language_allocation.to_csv(PROCESSED_DIR / "epoch_recent_language_allocation.csv", index=False)

    make_epoch_allocation_figure(language)
    write_summary(source_url, raw_df, cleaned, language)


if __name__ == "__main__":
    main()
