# Kaggle Tabular Competition Models

This repository contains shared model scripts for:

- **[Porto Seguro’s Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/)** — Predicts the probability of an auto insurance claim. It is the repository’s original benchmark and uses normalized Gini, the metric shared by the original modeling workflow.
- **[Santander Customer Satisfaction](https://www.kaggle.com/c/santander-customer-satisfaction/)** — Predicts whether a customer is satisfied. It was added as a second binary-classification dataset that can use the same normalized-Gini workflow.
- **[Santander Customer Transaction Prediction](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/)** — Predicts whether a customer will make a transaction from 200 anonymized numeric features. It was selected to test the shared AUC/Gini models on a dense feature set without Porto-specific categorical columns.
- **[Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/)** — Predicts whether a loan applicant will have difficulty repaying. It adds a credit-risk dataset with mixed numeric and categorical features; the initial integration uses only the application train/test tables, not the auxiliary tables.
- **[IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/)** — Predicts fraudulent online transactions. It exercises highly imbalanced classification and joins transaction records with optional identity information.
- **[Corporación Favorita Grocery Sales Forecasting](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/)** — Forecasts daily unit sales by store and item. It uses the shared LightGBM regression workflow with a time-based validation split and RMSLE, rather than the binary-classification models.

The workflows use [XGBoost](https://xgboost.readthedocs.io/en/stable/), [LightGBM](https://lightgbm.readthedocs.io/en/stable/), [Apache Spark MLlib](https://spark.apache.org/docs/latest/ml-guide.html), and [scikit-learn](https://scikit-learn.org/stable/). The custom [stacked ensemble](https://scikit-learn.org/stable/modules/ensemble.html#stacked-generalization) combines XGBoost and LightGBM models. Implementations are organized in the [XGBoost modules](src/models/xgb/), [LightGBM modules](src/models/lightgbm/), and [Spark modules](src/models/spark/), with the stacker in [stacked.py](src/models/stacked.py). Competition data is normalized to the common `id` and `target` columns; generated submissions use the column names expected by the selected competition. Porto-specific feature filtering is applied only to columns that are present.

Implementation modules are grouped under `src/models/xgb/`, `src/models/lightgbm/`, and `src/models/spark/`.

## Setup and data

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync` to install dependencies, including [KaggleHub](https://github.com/Kaggle/kagglehub). Scripts download data on demand and use KaggleHub’s local cache; data files are not stored in this repository.

KaggleHub requires authentication and access to each competition. Generate an API token in [Kaggle account settings](https://www.kaggle.com/settings/api), then either set `KAGGLE_API_TOKEN` in the environment or authenticate interactively:

```bash
uv run python -c "import kagglehub; kagglehub.login()"
```

You must also accept the rules for the [Porto Seguro data](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/data), [Santander Customer Satisfaction data](https://www.kaggle.com/c/santander-customer-satisfaction/data), [Santander Customer Transaction Prediction data](https://www.kaggle.com/competitions/santander-customer-transaction-prediction/data), [Home Credit Default Risk data](https://www.kaggle.com/competitions/home-credit-default-risk/data), [IEEE-CIS Fraud Detection data](https://www.kaggle.com/competitions/ieee-fraud-detection/data), or [Favorita Grocery Sales data](https://www.kaggle.com/competitions/favorita-grocery-sales-forecasting/data). Never commit the token.

To download Santander data explicitly from the terminal:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('santander-customer-satisfaction'))"
```

For Santander Customer Transaction Prediction:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('santander-customer-transaction-prediction'))"
```

For Home Credit Default Risk:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('home-credit-default-risk'))"
```

Home Credit currently loads only `application_train.csv` and `application_test.csv`; its auxiliary tables are not aggregated.

For IEEE-CIS Fraud Detection:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('ieee-fraud-detection'))"
```

The IEEE-CIS workflow left-joins the identity files to the transaction files; transactions without identity records are retained.

For a regression competition such as Corporación Favorita Grocery Sales Forecasting:

```bash
uv run python -c "import kagglehub; print(kagglehub.competition_download('favorita-grocery-sales-forecasting'))"
```

The Favorita workflow uses `train.csv` and `test.csv`; Kaggle provides these as `.7z` archives, which are extracted on first use (allow roughly 5 GB of extra disk space for the training CSV). It builds calendar features and uses store/item identifiers as categorical features. Its validation set is the last 16 training days, matching the competition's forecast horizon.

## Running a script

Porto Seguro is the default. Select another competition with `--competition`; all scripts accept `--output-dir`, `--seed`, and `--competition`. Cross-validation scripts also accept `--folds`.

```bash
uv run --project . --directory src python -m models.lightgbm.stratified --competition santander-customer-satisfaction --folds 4 --seed 123 --output-dir ../outputs/santander
```

For Santander Customer Transaction Prediction, pass `--competition santander-customer-transaction-prediction` and use an output directory such as `../outputs/santander-transaction`.

For Home Credit Default Risk:

```bash
uv run --project . --directory src python -m models.lightgbm.stratified --competition home-credit-default-risk --folds 4 --seed 123 --output-dir ../outputs/home-credit
```

For IEEE-CIS Fraud Detection:

```bash
uv run --project . --directory src python -m models.lightgbm.stratified --competition ieee-fraud-detection --folds 4 --seed 123 --output-dir ../outputs/ieee-fraud
```

For Corporación Favorita Grocery Sales Forecasting:

```bash
uv run --project . --directory src python -m models.lightgbm.regression --competition favorita-grocery-sales-forecasting --seed 123 --output-dir ../outputs/favorita
```

Other model entry points are `models.xgb.stratified`, `models.xgb.cv`, `models.xgb.gridsearch`, `models.xgb.importance`, `models.xgb.reg_alpha_gridsearch`, `models.spark.gbt`, `models.spark.gbt_cv`, and `models.stacked`; replace the module name after `-m` in the command above. `models.xgb.importance` uses Graphviz to render a decision tree; the Dev Container installs the Graphviz system package.

The project requires Python 3.13 or newer. GitHub Actions runs the unit tests, Ruff, and CodeQL analysis.

## License

This repository is licensed under the [Apache License](./LICENSE).
