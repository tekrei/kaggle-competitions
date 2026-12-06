import argparse
from pathlib import Path

import matplotlib.pylab as plt
import numpy as np
import pandas as pd
from seaborn import heatmap
from sklearn.metrics import make_scorer, roc_auc_score

from data import get_data_dir


def parse_script_args(description, default_folds=None, argv=None):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=4242)
    if default_folds is not None:
        parser.add_argument("--folds", type=int, default=default_folds)

    args = parser.parse_args(argv)
    if default_folds is not None and args.folds < 2:
        parser.error("--folds must be at least 2")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args


def change_datatype(df):
    for column in df.columns:
        mx = df[column].max()
        mn = df[column].min()
        # reduce memory size of float columns
        if pd.api.types.is_float_dtype(df[column].dtype):
            if mn > np.finfo(np.float16).min and mx < np.finfo(np.float16).max:
                df[column] = df[column].astype(np.float16)
            elif mn > np.finfo(np.float32).min and mx < np.finfo(np.float32).max:
                df[column] = df[column].astype(np.float32)
            else:
                df[column] = df[column].astype(np.float64)
        # reduce memory size of int columns
        if pd.api.types.is_integer_dtype(df[column].dtype):
            if mn > np.iinfo(np.int8).min and mx < np.iinfo(np.int8).max:
                df[column] = df[column].astype(np.int8)
            elif mn > np.iinfo(np.int16).min and mx < np.iinfo(np.int16).max:
                df[column] = df[column].astype(np.int16)
            elif mn > np.iinfo(np.int32).min and mx < np.iinfo(np.int32).max:
                df[column] = df[column].astype(np.int32)
            else:
                df[column] = df[column].astype(np.int64)
    # print("Size: %d" % df.memory_usage(deep=True).sum())

def gini_normalized(actual, pred):
    actual = np.asarray(actual)
    pred = np.asarray(pred)
    if pred.ndim == 2:
        if pred.shape[1] != 2:
            raise ValueError("Expected binary class probabilities with two columns")
        pred = pred[:, 1]
    if actual.ndim != 1 or pred.ndim != 1:
        raise ValueError("Expected one-dimensional labels and predictions")
    if len(actual) != len(pred):
        raise ValueError("Labels and predictions must have the same length")
    return 2 * roc_auc_score(actual, pred) - 1


def gini_xgb(preds, dtrain):
    return 'gini', gini_normalized(dtrain.get_label(), preds)

def gini_lgb(preds, dtrain):
    return [('gini', gini_normalized(dtrain.get_label(), preds), True)]


gini_scorer = make_scorer(
    gini_normalized, greater_is_better=True, response_method='predict_proba')


def plot_heatmap(corr):
    heatmap(corr, xticklabels=corr.columns.values,
            yticklabels=corr.columns.values)


def plot_corr(corr, size=10):
    fig, ax = plt.subplots(figsize=(size, size))
    ax = fig.add_subplot(111)
    cax = ax.matshow(corr, vmin=-1, vmax=1, cmap='bwr')
    fig.colorbar(cax)
    plt.xticks(range(len(corr.columns)), corr.columns)
    plt.yticks(range(len(corr.columns)), corr.columns)


def get_aligned_dummies(df_train, df_test, columns, target_column='target'):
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


def preprocess(df_train, df_test):
    print("Before preprocessing %s %s "%(df_train.values.shape, df_test.values.shape))

    # drop ps_calc_ columns
    col_to_drop = df_train.columns[df_train.columns.str.startswith('ps_calc_')]
    df_train = df_train.drop(col_to_drop, axis=1)
    df_test = df_test.drop(col_to_drop, axis=1)

    # one hot encodable columns: 'ps_ind_01', 'ps_ind_03', 'ps_ind_15', 'ps_reg_02', 'ps_car_04_cat', 'ps_car_06_cat', 'ps_car_15'
    # ohe_columns = ['ps_ind_01', 'ps_ind_03', 'ps_ind_15', 'ps_reg_02', 'ps_car_04_cat', 'ps_car_06_cat', 'ps_car_15']

    cat_features = [a for a in df_train.columns if a.endswith('cat')]

    df_train, df_test = get_aligned_dummies(
        df_train, df_test, columns=cat_features)

    # columns with very skewed data ['ps_ind_10_bin','ps_ind_11_bin','ps_ind_12_bin','ps_ind_13_bin'].
    # columns with outliers ['ps_ind_14', 'ps_car_10_cat']
    # drop low covariance columns
    # drop_set = ['ps_ind_10_bin', 'ps_ind_11_bin', 'ps_ind_12_bin', 'ps_ind_13_bin', 'ps_ind_14', 'ps_ind_18_bin', 'ps_car_10_cat', 'ps_car_11_cat']
    # df_train = df_train.drop(drop_set, axis=1)
    # df_test = df_test.drop(drop_set, axis=1)

    print("After preprocessing %s %s "%(df_train.values.shape, df_test.values.shape))
    return df_train, df_test

def read_data():
    # Read in our input data - reading missing values as -1
    data_dir = get_data_dir()
    train_df = pd.read_csv(data_dir / 'train.csv', na_values="-1")
    change_datatype(train_df)
    test_df = pd.read_csv(data_dir / 'test.csv', na_values="-1")
    change_datatype(test_df)
    # fill NA values with mean
    # train_df = train_df.fillna(train_df.mean())
    # test_df = test_df.fillna(test_df.mean())
    return train_df, test_df
