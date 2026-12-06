from collections import OrderedDict
from operator import itemgetter

import matplotlib.pylab as plt
from pandas import DataFrame
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier, plot_importance, plot_tree

# importance analysis with XGBoost
from cli import parse_script_args
from data import read_data
from plotting import plot_corr
from preprocessing import (
    drop_shared_columns,
    encode_string_categoricals,
    get_aligned_dummies,
)


def main(argv=None):
    args = parse_script_args(
        "Analyze XGBoost feature importance.",
        argv=argv,
    )
    df_train, df_test = read_data(args.competition)
    df_train, df_test = encode_string_categoricals(df_train, df_test)

    # statistical information of each column on data frames
    with open(args.output_dir / 'description.txt', 'w') as file:
        for predictor in [
            x for x in df_train.columns if x not in ['target', 'id']
        ]:
            file.write(f"{predictor}\n-------------------------\n")
            file.write(
                f"Training Data ({df_train[predictor].nunique()}):\n"
                f"{df_train[predictor].describe()}\n"
            )
            file.write(
                f"Testing Data ({df_test[predictor].nunique()}):\n"
                f"{df_test[predictor].describe()}\n"
            )
            if set(df_train[predictor].unique()) == set(
                    df_test[predictor].unique()):
                file.write(
                    "Could be categorical because training and testing "
                    "unique values are equal\n")
            if df_train[predictor].nunique() < 10:
                file.write(
                    f"Training Values: {df_train[predictor].unique()}\n")
            if df_test[predictor].nunique() < 10:
                file.write(
                    f"Testing Values: {df_test[predictor].unique()}\n")
            file.write("-------------------------\n")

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
    ohe_columns = ['ps_ind_01', 'ps_ind_03', 'ps_ind_15', 'ps_reg_02', 'ps_car_04_cat', 'ps_car_06_cat', 'ps_car_15']
    df_train, df_test = get_aligned_dummies(
        df_train, df_test, columns=ohe_columns)


    df_train, df_test = drop_shared_columns(
        df_train, df_test, drop_set)


    predictors = [x for x in df_train.columns if x not in ['target', 'id']]

    # save correlation between features and target
    df_train[predictors].corrwith(df_train['target']).to_csv(
        args.output_dir / "correlation.csv")

    plot_corr(df_train.corr(numeric_only=True))
    plt.savefig(args.output_dir / "train_corr.pdf")
    plot_corr(df_test.corr(numeric_only=True))
    plt.savefig(args.output_dir / "test_corr.pdf")

    X_train, X_test, y_train, y_test = train_test_split(
        df_train[predictors], df_train['target'], test_size=0.25,
        random_state=args.seed)


    params = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'random_state': args.seed,
    }

    model = XGBClassifier(**params)


    model.fit(X_train, y_train)

    # make predictions for test data and evaluate
    y_pred = model.predict_proba(X_test)[:, 1]
    print(f"AUC: {roc_auc_score(y_test, y_pred):.5f}")


    # plot feature importances
    _fig, ax = plt.subplots(figsize=(20, 20))
    plot_importance(model, ax=ax)
    plt.savefig(args.output_dir / "importance.pdf")

    # plot tree
    _fig, ax = plt.subplots(figsize=(40, 40))
    plot_tree(model, ax=ax)
    plt.savefig(args.output_dir / "tree.pdf")

    thresholds = OrderedDict(
        sorted(dict(zip(predictors, model.feature_importances_)).items(), key=itemgetter(1), reverse=True))

    DataFrame.from_dict(thresholds, orient="index").to_csv(
        args.output_dir / "features.csv")

if __name__ == "__main__":
    main()
