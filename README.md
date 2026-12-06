# Kaggle Tabular Competition Models

This repository contains shared model scripts for:

- [Porto Seguro’s Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/)
- [Santander Customer Satisfaction](https://www.kaggle.com/c/santander-customer-satisfaction/)

The scripts use XGBoost, LightGBM, Apache Spark MLlib, and a stacked ensemble. Competition data is normalized to the common `id` and `target` columns; generated submissions use the column names expected by the selected competition. Porto-specific feature filtering is applied only to columns that are present.

## Setup and data

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync` to install dependencies, including [KaggleHub](https://github.com/Kaggle/kagglehub). Scripts download data on demand and use KaggleHub’s local cache; data files are not stored in this repository.

KaggleHub requires authentication and access to each competition. Generate an API token in [Kaggle account settings](https://www.kaggle.com/settings/api), then either set `KAGGLE_API_TOKEN` in the environment or authenticate interactively:

```bash
uv run python -c "import kagglehub; kagglehub.login()"
```

You must also accept the rules for the [Porto Seguro data](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/data) or [Santander data](https://www.kaggle.com/c/santander-customer-satisfaction/data). Never commit the token.

To download Santander data explicitly from the terminal:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('santander-customer-satisfaction'))"
```

## Running a script

Porto Seguro is the default. Select Santander with `--competition`; all scripts accept `--output-dir`, `--seed`, and `--competition`. Cross-validation scripts also accept `--folds`.

```bash
uv run python src/lgb-stratified.py --competition santander-customer-satisfaction --folds 4 --seed 123 --output-dir outputs/santander
```

The project requires Python 3.13 or newer. `xgb-importance.py` uses Graphviz to render a decision tree; the Dev Container installs the Graphviz system package. GitHub Actions runs the unit tests, Ruff, and CodeQL analysis.

## License

This repository is licensed under the [Apache License](./LICENSE).
