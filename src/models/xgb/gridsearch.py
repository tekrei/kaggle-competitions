import pandas as pd
from sklearn.model_selection import GridSearchCV
from xgboost.sklearn import XGBClassifier

from cli import parse_script_args
from data import read_data
from metrics import gini_scorer
from preprocessing import drop_shared_columns, encode_string_categoricals

# grid search example using XGBoost

def grid_search(model, x_train, y_train, cv_folds=4):
    print("running grid search for parameters")
    parameters_grid = {
        'max_depth': [4, 5, 6],
        'gamma': [0, 0.25, 0.5, 0.75, 1],
        'subsample': [0.7, 0.8, 0.9, 1],
        'colsample_bytree': [0.7, 0.8, 0.9, 1],
        #'reg_alpha': [0, 0.001, 0.005, 0.01, 0.05]
    }

    grid_search = GridSearchCV(estimator=model, param_grid=parameters_grid,
                               cv=cv_folds, verbose=3, n_jobs=4,
                               scoring=gini_scorer)
    grid_search.fit(x_train, y_train)
    print(grid_search.cv_results_)
    print(f"{grid_search.best_params_}, {grid_search.best_score_}")
    return grid_search


# Read in our input data

def main(argv=None):
    args = parse_script_args(
        "Search XGBoost hyperparameters.",
        default_folds=4,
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

    df_train, df_test = drop_shared_columns(
        df_train, df_test, drop_set)
    df_train, df_test = encode_string_categoricals(df_train, df_test)


    model = XGBClassifier(learning_rate=0.1, max_depth=4, n_estimators=100,
                          subsample=0.8, colsample_bytree=0.8,
                          objective='binary:logistic',
                          random_state=args.seed)
    print("created model")

    predictors = [column for column in df_train.columns
                  if column not in ('id', 'target')]
    search = grid_search(
        model,
        df_train[predictors],
        df_train['target'].values,
        cv_folds=args.folds,
    )
    pd.DataFrame(search.cv_results_).to_csv(
        args.output_dir / "grid-search.csv", index=False)

if __name__ == "__main__":
    main()
