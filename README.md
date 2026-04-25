# AM115 Final Project

Working title:

**Regime Uncertainty in AI Scaling Laws: Compute Allocation, Data Bottlenecks, and the Value of Information**

This project studies when AI scaling-law projections become fragile because uncertainty in scaling exponents, unique data availability, and repeated-token efficiency can move the optimal training policy into a different regime.

## Current Structure

- `revised_project_proposal.md` - pivoted project proposal.
- `report/report_outline.md` - report skeleton matched to AM115 expectations.
- `code/scaling_framework.py` - reusable scaling-law, bottleneck, and value-of-information utilities.
- `code/run_first_pass.py` - generates first-pass figures and CSV outputs.
- `figures/` - generated plots.
- `results/` - generated tables and summary.
- `papers/` - source papers currently in the folder.
- `class_notes/` - AM115 notes used to align modeling methods.

## Run

```bash
python3 code/run_first_pass.py
```

This regenerates:

- `figures/uncertainty_projection.png`
- `figures/regime_diagram.png`
- `figures/value_of_information.png`
- `results/uncertainty_projection.csv`
- `results/regime_table.csv`
- `results/value_of_information.csv`
- `results/summary.txt`

To fetch and process public Epoch AI model-input data:

```bash
python3 code/build_epoch_dataset.py
```

This regenerates:

- `data/processed/epoch_models_clean.csv`
- `data/processed/epoch_language_models.csv`
- `data/processed/epoch_recent_language_allocation.csv`
- `figures/epoch_allocation_vs_chinchilla.png`
- `results/epoch_data_summary.txt`

To fetch and process the datablations validation-loss CSVs:

```bash
python3 code/build_datablations_dataset.py
```

This regenerates:

- `data/processed/datablations_validation_curves.csv`
- `data/processed/datablations_final_losses.csv`
- `figures/datablations_repetition_penalty.png`
- `figures/datablations_loss_vs_unique_fraction.png`
- `results/datablations_summary.txt`

## Current Modeling Status

The first pass uses literature-calibrated Chinchilla parameters:

\[
E=1.69,\quad A=406.4,\quad B=410.7,\quad \alpha=0.34,\quad \beta=0.28.
\]

The next major step is to build a cleaned public data table so the project can either refit these parameters or explicitly justify using literature calibration plus scenario uncertainty.

The datablations loss data gives an empirical anchor for the repeated-data layer. In the current processed table, validation-loss increases relative to matched one-epoch controls are small up to roughly 4 epochs, but become much larger for high-repetition runs.
