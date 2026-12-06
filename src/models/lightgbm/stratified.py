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


    print(f"Loading {args.competition} data...", flush=True)
    df_train, df_test = read_data(args.competition)
    print(
        f"Loaded training {df_train.shape} and testing {df_test.shape}.",
        flush=True,
    )

    df_train, df_test = preprocess(df_train, df_test)

    feature_columns = [
        column for column in df_train.columns
        if column not in ("id", "target")
    ]
    y = df_train["target"].to_numpy()
    X = df_train[feature_columns].to_numpy(
        dtype="float32", copy=False)
    del df_train
    gc.collect()

    submission = df_test["id"].to_frame()
    submission['target'] = 0
    expected_ids = submission["id"].copy()
    X_test = df_test[feature_columns].to_numpy(
        dtype="float32", copy=False)
    del df_test
    gc.collect()

    kfold = args.folds
    skf = StratifiedKFold(
        n_splits=kfold, shuffle=True, random_state=args.seed)
    for i, (train_index, test_index) in enumerate(skf.split(X, y)):
        print(f"fold {i + 1} of {kfold}", flush=True)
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
        del X_train, X_valid, y_train, y_valid, d_train, d_eval, model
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
    output_path = args.output_dir / f'stratified-{kfold}fold-lgb.csv'
    submission.to_csv(output_path, index=False)
    print(f"Saved submission to {output_path}", flush=True)

if __name__ == "__main__":
    main()
