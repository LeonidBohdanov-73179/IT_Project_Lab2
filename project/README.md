# Individual project: apartment fair-price estimation (Poland)

Estimates the fair asking price of an apartment in Poland from its parameters; listings priced far below the
estimate are flagged as good deals. Full proposal: `../lab06/project_proposal.md`.

**Constraints:** latency <= 50 ms per prediction (batch 1), model size <= 5 MB.
**Planned optimization:** knowledge distillation (large teacher -> small student), quantization if time allows.

## Layout
```
project/
  config.yaml            # seed, paths, split, cleaning, model settings
  src/prepare_data.py    # data pipeline (validate, deduplicate, grouped 70/15/15 split, preprocessing, SHA256 manifest)
  src/train_baseline.py  # baseline models + metrics.json (accuracy, size, latency)
  data/raw/              # Kaggle CSV file(s) go here (git-ignored)
  results/               # manifest.yaml, data_stats.json, metrics.json, pipeline.log, models
```

## How to run
1. Download "Apartment Prices in Poland" from Kaggle (login needed) and unzip the CSV file(s) into `project/data/raw/`.
2. From `project/`:
```
python src/prepare_data.py
python src/train_baseline.py
```
Results: `results/metrics.json` (MAE, RMSE, MAPE, R2 in PLN on validation and test; model size; latency).

## Notes
- Splits are grouped by listing id, so the same listing (which can appear in several monthly files) is never in two splits.
- Cleaning statistics and imputation are fitted on the training split only.
- The baseline is a HistGradientBoosting regressor trained on log(price); a Ridge model is the trivial reference.
- `data_card.md` is filled from `results/data_stats.json` (source, license from the Kaggle page, size, biases, privacy).
