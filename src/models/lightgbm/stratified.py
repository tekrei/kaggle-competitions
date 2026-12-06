import gc

import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold

from cli import parse_script_args
from data import competition_column_names, read_data
from metrics import gini_lgb
from preprocessing import preprocess
from submission import validate_submission

# LightGBM params

def main(argv=None):
    args = parse_script_args(
        "Train LightGBM with stratified cross-validation.",
        default_folds=4,
        argv=argv,
    )
    params = {
    #    'max_depth': 5,
        'objective': 'binary',
        'metric': 'None',
        'learning_rate': 0.02,
        'max_bin': 10,
        'subsample':0.8,
        'subsample_freq':10,
        'colsample_bytree':0.8,
        'min_child_samples':500,
        'random_state': args.seed,
    }


    # Read in our input data
    df_train, df_test = read_data(args.competition)

    df_train, df_test = preprocess(df_train, df_test)

    id_test = df_test['id'].values

    X = df_train.drop(['id', 'target'], axis=1)
    X_test = df_test[X.columns].values
    X = X.values
    y = df_train['target'].values

    submission = df_test['id'].to_frame()
    submission['target'] = 0

    gc.collect()

    kfold = args.folds
    skf = StratifiedKFold(
        n_splits=kfold, shuffle=True, random_state=args.seed)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print('fold %d of %d' % (i + 1, kfold))
        # prepare training data
        X_train, X_valid = X[train_index], X[test_index]
        y_train, y_valid = y[train_index], y[test_index]
        # create dataset for lightgbm
        d_train = lgb.Dataset(X_train, y_train)
        d_eval = lgb.Dataset(X_valid, y_valid, reference=d_train)
        # train the model
        model = lgb.train(
            params,
            d_train,
            num_boost_round=2000,
            valid_sets=[d_eval],
            feval=gini_lgb,
            callbacks=[
                lgb.early_stopping(100),
                lgb.log_evaluation(50),
            ],
        )
        # predict using best iteration and save the result
        submission['target'] += model.predict(X_test, num_iteration=model.best_iteration) / kfold
        gc.collect()


    # Create a submission file
    id_column, target_column = competition_column_names(args.competition)
    submission = submission.rename(
        columns={"id": id_column, "target": target_column})
    validate_submission(
        submission,
        df_test["id"],
        id_column=id_column,
        score_column=target_column,
    )
    submission.to_csv(
        args.output_dir / f'stratified-{kfold}fold-lgb.csv', index=False)

if __name__ == "__main__":
    main()
