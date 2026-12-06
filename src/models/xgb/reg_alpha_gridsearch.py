#!/usr/bin/env python3

import pandas as pd
from sklearn.model_selection import GridSearchCV
from xgboost.sklearn import XGBClassifier

from cli import parse_script_args
from data import read_data
from preprocessing import encode_string_categoricals


def grid_search(model, df_train, predictors, cv_folds=4):
    print("running grid search for parameters")
    parameters_grid = {
        "reg_alpha": [0, 0.001, 0.005, 0.01, 0.05],
    }

    search = GridSearchCV(
        estimator=model, param_grid=parameters_grid, cv=cv_folds, verbose=2)
    search.fit(df_train[predictors], df_train["target"])
    print(f"{search.cv_results_}")
    print(f"{search.best_params_}, {search.best_score_}")
    return search


def main(argv=None):
    args = parse_script_args(
        "Run the XGBoost grid search.",
        default_folds=4,
        argv=argv,
    )
    train_df, test_df = read_data(args.competition)
    train_df, test_df = encode_string_categoricals(train_df, test_df)

    train_df.corr(numeric_only=True).to_csv(
        args.output_dir / "train_corr.csv")
    test_df.corr(numeric_only=True).to_csv(
        args.output_dir / "test_corr.csv")

    col_to_drop = train_df.columns[
        train_df.columns.str.startswith("ps_calc_")]
    train_df = train_df.drop(col_to_drop, axis=1)
    dropped_features = ["ps_ind_11_bin", "ps_ind_12_bin", "ps_ind_13_bin"]
    train_df = train_df.drop(
        columns=[
            column for column in dropped_features
            if column in train_df.columns
        ])

    print("loaded data")

    parameters = {
        "learning_rate": 0.02,
        "max_depth": 4,
        "min_child_weight": 1,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "objective": "binary:logistic",
        "scale_pos_weight": 1,
        "random_state": args.seed,
        "verbosity": 0,
    }

    model = XGBClassifier()
    model.set_params(**parameters)

    predictors = [
        column for column in train_df.columns
        if column not in ("target", "id")
    ]

    search = grid_search(
        model, train_df, predictors, cv_folds=args.folds)
    pd.DataFrame(search.cv_results_).to_csv(
        args.output_dir / "grid-search.csv", index=False)

if __name__ == "__main__":
    main()
