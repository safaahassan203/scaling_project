# Data Notes

## Epoch AI Model Database

`code/build_epoch_dataset.py` downloads the Epoch AI model database from:

```text
https://epoch.ai/data/all_ai_models.csv
```

The script stores the raw CSV at `data/raw/epoch_all_ai_models.csv`. Raw CSV files are ignored by git because the source is updated over time and can be regenerated.

Processed outputs:

- `data/processed/epoch_models_clean.csv`
- `data/processed/epoch_language_models.csv`
- `data/processed/epoch_recent_language_allocation.csv`

The processed tables keep models with positive parameter and training-compute estimates. For language-model allocation analysis, the script uses Epoch's reported training dataset size when available. If the reported dataset size is missing, it uses the dense-transformer approximation:

\[
D_{\text{implied}} = \frac{F}{6N}.
\]

Important caveat: Epoch's dataset-size column is a general database field. For language models it is often interpretable as training tokens, but the project should describe it as a token/data-size proxy unless the original linked report confirms token counts directly. The compute-implied fallback is also only a rough diagnostic, especially for mixture-of-experts models, active-parameter reporting, and post-training-heavy systems.

## Datablations Validation-Loss Data

`code/build_datablations_dataset.py` downloads public CSV exports from:

```text
https://huggingface.co/datasets/datablations/scripts
```

The script uses the `tbvalidation/` files corresponding to the repeated-data experiments from *Scaling Data-Constrained Language Models*. It parses filenames such as:

```text
tbvalidation/tensorboard_2b855b11bc4.csv
```

as:

- `2b8`: 2.8B parameters
- `55b`: 55B processed tokens
- `11b`: 11B unique tokens
- `c4`: C4 validation run

Processed outputs:

- `data/processed/datablations_validation_curves.csv`
- `data/processed/datablations_final_losses.csv`

The main empirical comparison is within matched groups: same dataset, same parameter count, and same processed-token budget, but different unique-token counts / epoch counts. This avoids making conclusions depend on a prior scaling-law fit.
