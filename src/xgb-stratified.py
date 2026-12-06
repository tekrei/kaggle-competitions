import gc

import xgboost as xgb
from sklearn.model_selection import StratifiedKFold

from cli import parse_script_args
from data import competition_column_names, read_data
from metrics import gini_xgb
from preprocessing import preprocess
from submission import validate_submission

# Read in our input data

def main(argv=None):
    args = parse_script_args(
        "Train XGBoost with stratified cross-validation.",
        default_folds=4,
        argv=argv,
    )
    df_train, df_test = read_data(args.competition)

    df_train, df_test = preprocess(df_train, df_test)

    # prepare xgboost parameters
    params = {
        'min_child_weight': 10.0,
        'objective': 'binary:logistic',
        'max_depth': 7,
        'max_delta_step': 1.8,
        'colsample_bytree': 0.4,
        'subsample': 0.8,
        'eta': 0.025,
        'gamma': 0.65,
        'seed': args.seed,
        'verbosity': 0,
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

    kfold = args.folds
    skf = StratifiedKFold(
        n_splits=kfold, shuffle=True, random_state=args.seed)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print('fold %d of %d' % (i + 1, kfold))
        # prepare training data
        X_train, X_valid = X[train_index], X[test_index]
        y_train, y_valid = y[train_index], y[test_index]
        d_train = xgb.DMatrix(X_train, y_train)
        watchlist = [(d_train, 'train'), (xgb.DMatrix(X_valid, y_valid), 'valid')]
        # train the model
        model = xgb.train(
            params,
            d_train,
            num_boost_round=2000,
            evals=watchlist,
            early_stopping_rounds=100,
            custom_metric=gini_xgb,
            maximize=True,
            verbose_eval=50,
        )
        # predict using best iteration and save the result
        submission['target'] += model.predict(
            xgb.DMatrix(X_test),
            iteration_range=(0, model.best_iteration + 1),
        ) / kfold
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
    submission.to_csv(
        args.output_dir / f'stratified-{kfold}fold.csv', index=False)

if __name__ == "__main__":
    main()
