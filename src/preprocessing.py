import numpy as np
import pandas as pd

MAX_STRING_CATEGORIES_FOR_ONE_HOT = 32


def drop_shared_columns(df_train, df_test, columns):
    shared_columns = [
        column for column in columns
        if column in df_train.columns and column in df_test.columns
    ]
    return (
        df_train.drop(columns=shared_columns),
        df_test.drop(columns=shared_columns),
    )


def get_aligned_dummies(df_train, df_test, columns, target_column="target"):
    columns = [
        column for column in columns
        if column in df_train.columns and column in df_test.columns
    ]
    if not columns:
        test_columns = [column for column in df_train.columns
                        if column != target_column]
        return df_train, df_test.reindex(columns=test_columns, fill_value=0)

    train_float16_columns = {
        column: np.float32 for column in columns
        if df_train[column].dtype == np.float16
    }
    test_float16_columns = {
        column: np.float32 for column in columns
        if df_test[column].dtype == np.float16
    }
    df_train = df_train.astype(train_float16_columns)
    df_test = df_test.astype(test_float16_columns)
    df_train = pd.get_dummies(df_train, columns=columns, dtype=np.uint8)
    df_test = pd.get_dummies(df_test, columns=columns, dtype=np.uint8)
    test_columns = [column for column in df_train.columns
                    if column != target_column]
    return df_train, df_test.reindex(columns=test_columns, fill_value=0)


def _string_categorical_columns(df):
    return [
        column for column in df.columns
        if column not in ("id", "target")
        and (
            pd.api.types.is_object_dtype(df[column].dtype)
            or pd.api.types.is_string_dtype(df[column].dtype)
            or isinstance(df[column].dtype, pd.CategoricalDtype)
        )
    ]


def encode_string_categoricals(df_train, df_test):
    low_cardinality_columns = []
    high_cardinality_columns = []
    for column in _string_categorical_columns(df_train):
        values = pd.concat(
            [df_train[column], df_test[column]],
            ignore_index=True,
        )
        if values.nunique(dropna=True) <= MAX_STRING_CATEGORIES_FOR_ONE_HOT:
            low_cardinality_columns.append(column)
        else:
            high_cardinality_columns.append(column)

    if high_cardinality_columns:
        df_train = df_train.copy(deep=False)
        df_test = df_test.copy(deep=False)
    for column in high_cardinality_columns:
        values = pd.concat(
            [df_train[column], df_test[column]],
            ignore_index=True,
        )
        categories = pd.Index(values.dropna().unique())
        for frame in (df_train, df_test):
            codes = pd.Categorical(
                frame[column], categories=categories).codes
            encoded = codes.astype(np.float32)
            encoded[codes < 0] = np.nan
            frame[column] = encoded

    return get_aligned_dummies(
        df_train,
        df_test,
        columns=low_cardinality_columns,
    )


def preprocess(df_train, df_test):
    print(
        f"Before preprocessing {df_train.shape} {df_test.shape} ")

    col_to_drop = [
        column for column in df_train.columns
        if column.startswith("ps_calc_") and column in df_test.columns
    ]
    df_train, df_test = drop_shared_columns(
        df_train, df_test, col_to_drop)

    string_features = set(_string_categorical_columns(df_train))
    cat_features = [
        column for column in df_train.columns
        if column not in ("id", "target")
        and column.endswith("cat")
        and column not in string_features
    ]

    df_train, df_test = encode_string_categoricals(df_train, df_test)
    df_train, df_test = get_aligned_dummies(
        df_train, df_test, columns=cat_features)

    print(
        f"After preprocessing {df_train.shape} {df_test.shape} ")
    return df_train, df_test
