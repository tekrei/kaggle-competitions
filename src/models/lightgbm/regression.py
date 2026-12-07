import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from cli import parse_script_args
from data import (
    REGRESSION_COMPETITIONS,
    competition_column_names,
    read_data,
)
from submission import validate_submission


def validation_split(df, validation_days=16, seed=4242, date_column=None):
    indices = np.arange(len(df))
    if date_column is None:
        date_column = (
            "date" if "date" in df.columns else next(
                (
                    column for column in df.columns
                    if pd.api.types.is_datetime64_any_dtype(df[column])
                ),
                None,
            )
        )
    if date_column is None:
        train_indices, validation_indices = train_test_split(
            indices, test_size=0.2, random_state=seed)
        train_mask = np.zeros(len(df), dtype=bool)
        validation_mask = np.zeros(len(df), dtype=bool)
        train_mask[train_indices] = True
        validation_mask[validation_indices] = True
        return train_mask, validation_mask
    if validation_days < 1:
        raise ValueError("validation_days must be at least 1")
    dates = pd.to_datetime(df[date_column])
    validation_start = dates.max() - pd.Timedelta(days=validation_days - 1)
    validation_mask = dates >= validation_start
    if not validation_mask.any() or validation_mask.all():
        raise ValueError(
            "Training data must span both the training and validation periods")
    return ~validation_mask, validation_mask


def build_features(train_df, test_df):
    train_features = pd.DataFrame(index=train_df.index)
    test_features = pd.DataFrame(index=test_df.index)
    ignored_columns = {"id", "target"}
    date_columns = set()
    for column in train_df.columns:
        if column in ignored_columns or column not in test_df.columns:
            continue
        if (
            pd.api.types.is_datetime64_any_dtype(train_df[column])
            or column.lower() == "date"
        ):
            date_columns.add(column)
            for frame, features in (
                (train_df, train_features),
                (test_df, test_features),
            ):
                dates = pd.to_datetime(frame[column])
                features[f"{column}_year"] = dates.dt.year.astype("int16")
                features[f"{column}_month"] = dates.dt.month.astype("int8")
                features[f"{column}_day"] = dates.dt.day.astype("int8")
                features[f"{column}_dayofweek"] = (
                    dates.dt.day_of_week.astype("int8"))
            continue

        if (
            pd.api.types.is_object_dtype(train_df[column])
            or pd.api.types.is_string_dtype(train_df[column])
            or isinstance(train_df[column].dtype, pd.CategoricalDtype)
        ):
            categories = pd.Index(train_df[column].dropna().unique()).union(
                pd.Index(test_df[column].dropna().unique())
            )
            category_dtype = pd.CategoricalDtype(categories=categories)
            train_features[column] = train_df[column].astype(category_dtype)
            test_features[column] = test_df[column].astype(category_dtype)
        elif pd.api.types.is_bool_dtype(train_df[column].dtype):
            for frame, features in (
                (train_df, train_features),
                (test_df, test_features),
            ):
                features[column] = frame[column].to_numpy(
                    dtype=np.float32,
                    na_value=np.nan,
                )
        else:
            train_features[column] = train_df[column]
            test_features[column] = test_df[column]

    return (
        train_features,
        test_features.reindex(columns=train_features.columns),
        [
            column for column in train_features
            if isinstance(train_features[column].dtype, pd.CategoricalDtype)
        ],
        date_columns,
    )


def rmsle(actual, predicted):
    actual_log = np.log1p(np.clip(actual, 0, None))
    predicted_log = np.log1p(np.clip(predicted, 0, None))
    return float(np.sqrt(np.mean(np.square(actual_log - predicted_log))))


def main(argv=None):
    args = parse_script_args(
        "Train a LightGBM model for a regression competition.",
        argv=argv,
        default_competition=REGRESSION_COMPETITIONS[0],
    )
    if args.competition not in REGRESSION_COMPETITIONS:
        raise ValueError(
            f"{args.competition} is not a configured regression competition")

    print(f"Loading {args.competition} data...", flush=True)
    train_df, test_df = read_data(args.competition)
    print(
        f"Loaded training {train_df.shape} and testing {test_df.shape}.",
        flush=True,
    )
    (
        train_features,
        test_features,
        categorical_features,
        date_columns,
    ) = build_features(train_df, test_df)
    train_mask, validation_mask = validation_split(
        train_df,
        seed=args.seed,
        date_column=(
            "date" if "date" in date_columns
            else min(date_columns) if date_columns else None
        ),
    )
    target = np.log1p(np.clip(train_df["target"].to_numpy(), 0, None))

    params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 64,
        "verbosity": -1,
        "seed": args.seed,
    }
    training_data = lgb.Dataset(
        train_features.loc[train_mask],
        label=target[train_mask],
        categorical_feature=categorical_features,
    )
    validation_data = lgb.Dataset(
        train_features.loc[validation_mask],
        label=target[validation_mask],
        categorical_feature=categorical_features,
        reference=training_data,
    )
    validation_model = lgb.train(
        params,
        training_data,
        num_boost_round=5000,
        valid_sets=[validation_data],
        callbacks=[
            lgb.early_stopping(100),
            lgb.log_evaluation(50),
        ],
    )
    validation_predictions = np.expm1(
        validation_model.predict(
            train_features.loc[validation_mask],
            num_iteration=validation_model.best_iteration,
        )
    )
    validation_sales = train_df.loc[validation_mask, "target"].to_numpy()
    print(
        f"Validation RMSLE: {rmsle(validation_sales, validation_predictions):.5f}",
        flush=True,
    )

    full_training_data = lgb.Dataset(
        train_features,
        label=target,
        categorical_feature=categorical_features,
    )
    model = lgb.train(
        params,
        full_training_data,
        num_boost_round=validation_model.best_iteration,
    )
    predictions = np.maximum(np.expm1(model.predict(test_features)), 0)
    id_column, target_column = competition_column_names(args.competition)
    submission = pd.DataFrame({
        id_column: test_df["id"],
        target_column: predictions,
    })
    validate_submission(
        submission,
        test_df["id"],
        id_column=id_column,
        score_column=target_column,
        score_bounds=(0, None),
    )
    output_path = args.output_dir / f"{args.competition}-lightgbm.csv"
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}", flush=True)


if __name__ == "__main__":
    main()
