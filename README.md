# Porto Seguro’s Safe Driver Prediction

This folder contains Python scripts for [Porto Seguro’s Safe Driver Prediction](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/) competition.

- In these scripts [DMLC XGBoost](https://github.com/dmlc/xgboost), [Microsoft LightGBM](https://github.com/Microsoft/LightGBM), and [Apache Spark MLlib](https://spark.apache.org/mllib/) algorithms are used.
- Single, cross-validated or stacked ensemble solutions are tested for this competition.
- Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and run `uv sync` to install the project dependencies, including [KaggleHub](https://github.com/Kaggle/kagglehub). Use `uv run python src/<script>.py` to run a script. Runnable scripts accept `--output-dir` and `--seed`; cross-validation scripts also accept `--folds` (for example, `uv run python src/xgb-stratified.py --folds 5 --seed 123 --output-dir outputs`).
- Scripts download the competition files on demand with KaggleHub and read them from its local cache; data files are not stored in this repository. KaggleHub needs Kaggle authentication for this competition. Generate an API token in [Kaggle account settings](https://www.kaggle.com/settings/api), then either set `KAGGLE_API_TOKEN` in the environment or authenticate interactively with `uv run python -c "import kagglehub; kagglehub.login()"`. You must also have access to and accept the rules for the [competition data](https://www.kaggle.com/c/porto-seguro-safe-driver-prediction/data). Never commit the token.
- The project requires Python 3.13 or newer.
- `xgb-importance.py` uses Graphviz to render a decision tree. The Dev Container installs the Graphviz system package.
- The Dev Container uses Python 3.13 and runs `uv sync` after creation. GitHub Actions runs the unit tests, Ruff, and CodeQL analysis.

## LICENSE

This repository is licensed under [Apache License](./LICENSE).
