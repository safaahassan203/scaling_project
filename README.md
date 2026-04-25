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

## Current Modeling Status

The first pass uses literature-calibrated Chinchilla parameters:

\[
E=1.69,\quad A=406.4,\quad B=410.7,\quad \alpha=0.34,\quad \beta=0.28.
\]

The next major step is to build a cleaned public data table so the project can either refit these parameters or explicitly justify using literature calibration plus scenario uncertainty.
