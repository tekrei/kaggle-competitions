import gc

import xgboost as xgb

from cli import parse_script_args
from data import competition_column_names, read_data
from metrics import gini_xgb
from preprocessing import drop_shared_columns, encode_string_categoricals
from submission import validate_submission

# Read in our input data

def main(argv=None):
    args = parse_script_args(
        "Run XGBoost cross-validation.",
        default_folds=8,
        argv=argv,
    )
    df_train, df_test = read_data(args.competition)

    # drop ps_calc_ columns
    col_to_drop = [
        column for column in df_train.columns
        if column.startswith("ps_calc_")
    ]
    df_train, df_test = drop_shared_columns(
        df_train, df_test, col_to_drop)
    # columns with very skewed data ['ps_ind_10_bin','ps_ind_11_bin','ps_ind_12_bin','ps_ind_13_bin'].
    # columns with outliers ['ps_ind_14', 'ps_car_10_cat']
    # drop low covariance columns
    drop_set = ['ps_ind_10_bin', 'ps_ind_11_bin', 'ps_ind_12_bin', 'ps_ind_13_bin', 'ps_ind_14',
                'ps_ind_18_bin', 'ps_car_10_cat', 'ps_car_11_cat']

    # one hot encodable columns: 'ps_ind_01', 'ps_ind_03', 'ps_ind_15', 'ps_reg_02', 'ps_car_04_cat', 'ps_car_06_cat', 'ps_car_15'
    # ohe_columns = ['ps_ind_01', 'ps_ind_03', 'ps_ind_15',
    #               'ps_reg_02', 'ps_car_04_cat', 'ps_car_06_cat', 'ps_car_15']
    # df_train = get_dummies(df_train, columns=ohe_columns)
    # df_test = get_dummies(df_test, columns=ohe_columns)

    df_train, df_test = drop_shared_columns(
        df_train, df_test, drop_set)
    df_train, df_test = encode_string_categoricals(df_train, df_test)

    # Set xgboost parameters
    params = {
        'eta': 0.1,
        'max_depth': 4,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'auc',
        'gamma': 1,
        'reg_alpha': 0,
        'reg_lambda': 1,
        'objective': 'binary:logistic',
        'verbosity': 0,
        'seed': args.seed,
    }

    X = df_train.drop(['id', 'target'], axis=1)
    features = X.columns
    X = X.values
    y = df_train['target'].values
    submission = df_test['id'].to_frame()
    submission['target'] = 0
    expected_ids = df_test['id'].copy()
    df_train = None

    X_test = df_test[features].values
    df_test = None

    gc.collect()

    # watchlist = [(d_train, 'train'), (xgb.DMatrix(X_valid, y_valid), 'valid')]
    result = xgb.cv(
        params,
        xgb.DMatrix(X, y),
        num_boost_round=100,
        nfold=args.folds,
        early_stopping_rounds=10,
        custom_metric=gini_xgb,
        maximize=True,
        verbose_eval=10,
    )
    print(result)
    model = xgb.train(
        params,
        xgb.DMatrix(X, y),
        num_boost_round=len(result),
        verbose_eval=False,
    )
    submission['target'] = model.predict(xgb.DMatrix(X_test))
    gc.collect()


    # Create a submission file
    id_column, target_column = competition_column_names(args.competition)
    submission = submission.rename(
        columns={"id": id_column, "target": target_column})
    validate_submission(
        submission,
        expected_ids,
        id_column=id_column,
        score_column=target_column,
    )
    submission.to_csv(args.output_dir / 'submission.csv', index=False)

if __name__ == "__main__":
    main()
