# SPML — Inventory Forecasting

Demand forecasting for the [retail-store-inventory-forecasting-dataset](https://www.kaggle.com/datasets/anirudhchauhan/retail-store-inventory-forecasting-dataset)
(Markov dataset: `retail_store_inventory.csv`). Predicts **`Units Ordered`** per product per day.

## Requirements

- Python >= 3.14
- [uv](https://github.com/astral-sh/uv) (recommended) or pip
- Torch (installed separately via `uv pip install torch`)
- Project dependencies (from `pyproject.toml`):
  - `argparse`, `kagglehub`, `matplotlib`, `numpy`, `pandas`, `scikit-learn`

## Install

```bash
uv sync
uv pip install torch
```

## Dataset

All models pull from Kaggle via `kagglehub`:

```
anirudhchauhan/retail-store-inventory-forecasting-dataset
  └── retail_store_inventory.csv
```

Columns: `Date`, `Store ID`, `Product ID`, `Category`, `Region`, `Inventory Level`,
`Units Sold`, `Units Ordered`, `Demand Forecast`, `Price`, `Discount`,
`Weather Condition`, `Holiday/Promotion`, `Competitor Pricing`, `Seasonality`.

**Target:** `Units Ordered` (total units ordered per product per day).

**Excluded from features:** `Demand Forecast` is dropped in `load_and_clean()` so it can
never leak into training as a feature. Identifiers (`Store ID`, `Product ID`) and
categorical strings (`Weather Condition`, `Seasonality`) are also dropped;
`Category` and `Region` are one-hot encoded.

## Run

All entry points go through `main.py`:

```bash
uv run main.py --train            # inspect raw dataset (5 sample rows)
uv run main.py --poly --degree 1 --plot
uv run main.py --baze --plot
uv run main.py --lstm --plot
uv run main.py --markov           # markov placeholder (loads & cleans data only)
```

### `--poly` — Polynomial regression (per-product)
Flags:
- `--degree INT` (default: 1)
- `--target STR` (default: `Units Ordered`)
- `--date STR` (default: `Date`)
- `--test-size FLOAT` (default: 0.2)
- `--plot` (saves `poly_forecast.png`)

### `--baze` — Bayesian Ridge / Ridge regression (per-product)
Flags:
- `--target STR` (default: `Units Ordered`)
- `--date STR` (default: `Date`)
- `--test-size FLOAT` (default: 0.2)
- `--alpha-init FLOAT` (default: 1.0)
- `--lambda-init FLOAT` (default: 15.0)
- `--model {baze,ridge}` (default: `baze`)
- `--plot` (saves `baze_forecast.png`)

### `--lstm` — Small shared LSTM (per-product, one model across all products)
Flags:
- `--lookback INT` (default: 7)
- `--hidden INT` (default: 32)
- `--epochs INT` (default: 50)
- `--lr FLOAT` (default: 1e-3)
- `--batch-size INT` (default: 64)
- `--plot` (saves `lstm_forecast.png`)

Saves artifacts for a future API endpoint: `lstm_model.pt`, `lstm_scalers.pkl`,
`lstm_features.pkl`.

### `--train` / `--predict`
Placeholder pipelines. `--train` downloads the dataset and prints the first 5 rows.
`--predict` is not yet implemented.

## Data processing

`main.py:load_and_clean()`:
1. Downloads `retail_store_inventory.csv` from Kaggle
2. Parses `Date`, drops invalid dates
3. One-hot encodes `Category` and `Region`
4. Splits into per-product train/test subsets (preserving time order within each product)
5. Drops `Store ID`, `Product ID`, `Weather Condition`, `Seasonality`, `Demand Forecast`, `Date`
6. Returns `{ product_id: [("train", df), ("test", df)] }`

`poly.py`, `baze.py`, and `lstm.py` all consume this per-product structure — lags and
rolling features are computed **within each product only**, so there is no cross-product
time leakage.

## Files

- `main.py` — CLI entry point + `load_and_clean()`
- `poly.py` — Polynomial regression forecast
- `baze.py` — Bayesian Ridge / Ridge forecast
- `lstm.py` — Small shared LSTM forecast
- `markov.py` — Markov model placeholder (untouched)
- `plan.md` — Original design notes
- `*.png` — Saved forecast plots
