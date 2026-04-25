"""Build empirical loss tables from the datablations artifacts.

The goal is deliberately modest and data-first: use the public validation-loss
CSV exports from Muennighoff et al.'s data-constrained scaling experiments to
measure how loss changes when a fixed processed-token budget is made up of fewer
unique tokens and more epochs.

This script avoids downloading model checkpoints. It uses only small CSV files
from the Hugging Face `datablations/scripts` dataset.
"""

from __future__ import annotations

import re
from pathlib import Path
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from huggingface_hub import list_repo_files


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "datablations"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "figures"
RESULTS_DIR = ROOT / "results"

REPO_ID = "datablations/scripts"
BASE_RESOLVE_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main"


MODEL_CONFIGS = {
    "2b8": {"parameters": 2.8e9, "processed_tokens": 55e9},
    "4b2": {"parameters": 4.2e9, "processed_tokens": 84e9},
    "8b7": {"parameters": 8.7e9, "processed_tokens": 178e9},
}


def compact_to_number(code: str) -> float:
    """Convert datablations compact number codes such as 1b25 or 178b."""

    match = re.fullmatch(r"(?P<int>\d+)b(?P<frac>\d*)", code)
    if not match:
        raise ValueError(f"Cannot parse compact number: {code}")
    whole = match.group("int")
    frac = match.group("frac")
    value = float(f"{whole}.{frac}") if frac else float(whole)
    return value * 1e9


def parse_validation_filename(path: str) -> dict[str, object] | None:
    """Parse names like tbvalidation/tensorboard_2b855b11bc4.csv."""

    if not path.startswith("tbvalidation/tensorboard_") or not path.endswith(".csv"):
        return None
    if path.endswith("_test.csv") or path.endswith("_val.csv"):
        return None

    stem = Path(path).stem.replace("tensorboard_", "")
    dataset = None
    if stem.endswith("oscar"):
        dataset = "OSCAR"
        stem = stem[: -len("oscar")]
    elif stem.endswith("c4"):
        dataset = "C4"
        stem = stem[: -len("c4")]
    else:
        # The 8.7B C4 validation files omit the explicit c4 suffix, e.g.
        # tensorboard_8b7178b178b.csv. Treat suffix-less matching files as C4.
        dataset = "C4"

    model_code = None
    for candidate in MODEL_CONFIGS:
        if stem.startswith(candidate):
            model_code = candidate
            break
    if model_code is None:
        return None

    config = MODEL_CONFIGS[model_code]
    processed_code = f"{int(config['processed_tokens'] / 1e9)}b"
    rest = stem[len(model_code) :]
    if not rest.startswith(processed_code):
        return None
    unique_code = rest[len(processed_code) :]

    unique_tokens = compact_to_number(unique_code)
    processed_tokens = float(config["processed_tokens"])
    epochs = processed_tokens / unique_tokens
    return {
        "source_path": path,
        "dataset": dataset,
        "model_code": model_code,
        "parameters": float(config["parameters"]),
        "processed_tokens": processed_tokens,
        "unique_tokens": unique_tokens,
        "epochs": epochs,
    }


def download_file(path: str) -> Path:
    """Download one CSV artifact to the raw datablations folder."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    destination = RAW_DIR / path.replace("/", "__")
    if destination.exists():
        return destination
    url = f"{BASE_RESOLVE_URL}/{path}"
    with urlopen(url, timeout=60) as response:
        destination.write_bytes(response.read())
    return destination


def load_validation_curves() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download and combine validation curves plus final-loss summaries."""

    rows = []
    summaries = []
    files = list_repo_files(REPO_ID, repo_type="dataset")
    validation_files = sorted(f for f in files if f.startswith("tbvalidation/") and f.endswith(".csv"))

    for source_path in validation_files:
        metadata = parse_validation_filename(source_path)
        if metadata is None:
            continue
        local_path = download_file(source_path)
        df = pd.read_csv(local_path)
        if not {"step", "value"}.issubset(df.columns):
            continue

        curve = df[["step", "value"]].copy()
        curve = curve.rename(columns={"step": "tokens_seen", "value": "validation_loss"})
        for key, value in metadata.items():
            curve[key] = value
        rows.append(curve)

        ordered = curve.sort_values("tokens_seen")
        tail = ordered.tail(3)
        summaries.append(
            {
                **metadata,
                "num_eval_points": len(ordered),
                "final_tokens_seen": float(ordered["tokens_seen"].iloc[-1]),
                "final_validation_loss": float(ordered["validation_loss"].iloc[-1]),
                "tail3_median_validation_loss": float(tail["validation_loss"].median()),
                "best_validation_loss": float(ordered["validation_loss"].min()),
            }
        )

    curves = pd.concat(rows, ignore_index=True)
    final_losses = pd.DataFrame(summaries)
    final_losses["run_id"] = (
        final_losses["model_code"]
        + "_"
        + final_losses["dataset"].str.lower()
        + "_"
        + (final_losses["unique_tokens"] / 1e9).map(lambda x: f"{x:g}b")
    )
    final_losses["compute_flop"] = 6.0 * final_losses["parameters"] * final_losses["processed_tokens"]
    final_losses["unique_fraction"] = final_losses["unique_tokens"] / final_losses["processed_tokens"]

    baseline = (
        final_losses.sort_values("epochs")
        .groupby(["dataset", "model_code", "parameters", "processed_tokens"], as_index=False)
        .first()[
            [
                "dataset",
                "model_code",
                "parameters",
                "processed_tokens",
                "tail3_median_validation_loss",
                "final_validation_loss",
                "best_validation_loss",
            ]
        ]
        .rename(
            columns={
                "tail3_median_validation_loss": "baseline_tail3_median_loss",
                "final_validation_loss": "baseline_final_loss",
                "best_validation_loss": "baseline_best_loss",
            }
        )
    )
    final_losses = final_losses.merge(
        baseline,
        on=["dataset", "model_code", "parameters", "processed_tokens"],
        how="left",
    )
    final_losses["tail3_loss_delta_vs_one_epoch"] = (
        final_losses["tail3_median_validation_loss"] - final_losses["baseline_tail3_median_loss"]
    )
    final_losses["tail3_loss_pct_delta_vs_one_epoch"] = (
        final_losses["tail3_loss_delta_vs_one_epoch"] / final_losses["baseline_tail3_median_loss"]
    )

    return curves, final_losses.sort_values(["dataset", "parameters", "epochs"])


def make_repetition_figures(final_losses: pd.DataFrame) -> None:
    """Create empirical repeated-data figures."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    colors = {"C4": "#2f6f73", "OSCAR": "#b84a62"}
    markers = {"2b8": "o", "4b2": "s", "8b7": "^"}
    for (dataset, model_code), group in final_losses.groupby(["dataset", "model_code"]):
        group = group.sort_values("epochs")
        label = f"{dataset}, {model_code.replace('b', '.')}B"
        ax.plot(
            group["epochs"],
            group["tail3_loss_delta_vs_one_epoch"],
            marker=markers.get(model_code, "o"),
            color=colors.get(dataset, "#333333"),
            alpha=0.8,
            lw=1.6,
            label=label,
        )
    ax.axhline(0.0, color="#222222", lw=1)
    ax.axvline(4.0, color="#777777", lw=1.2, ls="--", alpha=0.7)
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 10, 40])
    ax.set_xticklabels(["1", "2", "4", "10", "40"])
    ax.set_xlabel("epochs = processed tokens / unique tokens")
    ax.set_ylabel("validation-loss increase vs. one epoch")
    ax.set_title("Empirical penalty from repeating data")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "datablations_repetition_penalty.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for dataset, group in final_losses.groupby("dataset"):
        ax.scatter(
            group["unique_fraction"],
            group["tail3_median_validation_loss"],
            s=52,
            color=colors.get(dataset, "#333333"),
            alpha=0.75,
            label=dataset,
        )
    ax.set_xscale("log")
    ax.invert_xaxis()
    ax.set_xticks([1, 0.5, 0.25, 0.1, 0.025])
    ax.set_xticklabels(["1", "0.5", "0.25", "0.1", "0.025"])
    ax.set_xlabel("unique-token fraction of processed tokens")
    ax.set_ylabel("tail-median validation loss")
    ax.set_title("Lower unique-data fraction generally worsens held-out loss")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "datablations_loss_vs_unique_fraction.png", dpi=220)
    plt.close(fig)


def write_summary(final_losses: pd.DataFrame) -> None:
    """Write empirical summary statistics for the report."""

    nonbaseline = final_losses[final_losses["epochs"] > 1.01].copy()
    up_to_four = nonbaseline[nonbaseline["epochs"] <= 4.01]
    above_four = nonbaseline[nonbaseline["epochs"] > 4.01]
    high_repeat = nonbaseline[nonbaseline["epochs"] >= 10.0]

    def describe_delta(df: pd.DataFrame) -> str:
        if df.empty:
            return "n/a"
        return (
            f"n={len(df)}, median delta={df['tail3_loss_delta_vs_one_epoch'].median():.4f}, "
            f"median pct={100 * df['tail3_loss_pct_delta_vs_one_epoch'].median():.2f}%"
        )

    best_by_group = final_losses.loc[
        final_losses.groupby(["dataset", "model_code"])["tail3_median_validation_loss"].idxmin()
    ].sort_values(["dataset", "model_code"])

    lines = [
        "Datablations validation-loss build summary",
        "",
        f"Runs parsed: {len(final_losses)}",
        f"Datasets: {', '.join(sorted(final_losses['dataset'].unique()))}",
        f"Model configs: {', '.join(sorted(final_losses['model_code'].unique()))}",
        "",
        "Loss increase relative to the one-epoch run within the same dataset/model/processed-token group:",
        f"  epochs <= 4: {describe_delta(up_to_four)}",
        f"  epochs > 4: {describe_delta(above_four)}",
        f"  epochs >= 10: {describe_delta(high_repeat)}",
        "",
        "Best empirical epoch count by group, using tail-median validation loss:",
    ]
    for _, row in best_by_group.iterrows():
        lines.append(
            f"  {row['dataset']} {row['model_code']}: epochs={row['epochs']:.2f}, "
            f"unique={row['unique_tokens'] / 1e9:.3g}B, loss={row['tail3_median_validation_loss']:.4f}"
        )
    lines += [
        "",
        "Files written:",
        "  data/processed/datablations_validation_curves.csv",
        "  data/processed/datablations_final_losses.csv",
        "  figures/datablations_repetition_penalty.png",
        "  figures/datablations_loss_vs_unique_fraction.png",
    ]
    (RESULTS_DIR / "datablations_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    curves, final_losses = load_validation_curves()
    curves.to_csv(PROCESSED_DIR / "datablations_validation_curves.csv", index=False)
    final_losses.to_csv(PROCESSED_DIR / "datablations_final_losses.csv", index=False)
    make_repetition_figures(final_losses)
    write_summary(final_losses)


if __name__ == "__main__":
    main()
