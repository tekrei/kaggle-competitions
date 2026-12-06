# The source code is based on https://www.kaggle.com/yekenot/simple-stacker-lb-0-284

import gc
import time

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import SGDClassifier
from xgboost import XGBClassifier

from cli import parse_script_args
from data import competition_column_names, read_data
from ensemble import Ensemble
from preprocessing import preprocess
from submission import validate_submission


def main(argv=None):
    args = parse_script_args(
        "Train stacked LightGBM and XGBoost models.",
        default_folds=4,
        argv=argv,
    )
    start = time.time()

    # Read in our input data
    df_train, df_test = read_data(args.competition)

    df_train, df_test = preprocess(df_train, df_test)

    id_test = df_test['id'].values

    X = df_train.drop(['id', 'target'], axis=1)
    X_test = df_test[X.columns].values
    X = X.values
    y = df_train['target'].values

    df_train = None
    df_test = None

    print(f"Loaded and prepared data in {time.time() - start:.2f} seconds")

    gc.collect()

    start = time.time()

    # LightGBM params
    lgb_params = {
        'max_depth': 6,
        'num_leaves': 2 ** 6,
        'learning_rate': 0.1,
        'n_estimators': 450,
        'max_bin': 10,
        'subsample':0.8,
        'subsample_freq':10,
        'colsample_bytree':0.8,
        'min_child_samples':500,
        'random_state': args.seed,
    }

    lgb_params2 = {
        'max_depth': 6,
        'num_leaves': 2 ** 6,
        'learning_rate': 0.05,
        'n_estimators': 550,
        'max_bin': 10,
        'subsample':0.8,
        'subsample_freq':10,
        'colsample_bytree':0.8,
        'min_child_samples':500,
        'random_state': args.seed,
    }
    # XGBoost params
    xgb_params = {
        'objective':'binary:logistic',
        'learning_rate': 0.04,
        'n_estimators': 200,
        'num_boost_round': 1000,
        'max_depth': 5,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'min_child_weight':10,
        'random_state': args.seed,
        'tree_method':'hist' # must be faster
    }

    xgb_params2 = {
        'objective':'binary:logistic',
        'learning_rate': 0.08,
        'n_estimators': 200,
        'num_boost_round': 1000,
        'max_depth': 5,
        'subsample': 0.9,
        'colsample_bytree': 0.9,
        'min_child_weight':10,
        'random_state': args.seed,
        'tree_method':'hist' # must be faster
    }
    models = {
        "LGB-1": LGBMClassifier(**lgb_params),
        "XGB-1": XGBClassifier(**xgb_params),
        "LGB-2": LGBMClassifier(**lgb_params2),
        "XGB-2": XGBClassifier(**xgb_params2),
    }

    start = time.time()
    stack = Ensemble(
        args.folds,
        models.values(),
        stacker=SGDClassifier(loss="log_loss", max_iter=1000,
                              random_state=args.seed),
        random_state=args.seed,
    )
    y_pred = stack.fit_predict(X, y, X_test)
    print(f"Finished ensembling in {time.time() - start:.2f} seconds")

    sub = pd.DataFrame()
    sub['id'] = id_test
    sub['target'] = y_pred
    id_column, target_column = competition_column_names(args.competition)
    sub = sub.rename(columns={"id": id_column, "target": target_column})
    validate_submission(
        sub,
        id_test,
        id_column=id_column,
        score_column=target_column,
    )
    sub.to_csv(args.output_dir / f'{"-".join(models.keys())}.csv', index=False)

if __name__ == "__main__":
    main()
