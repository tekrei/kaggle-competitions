import numpy as np
from sklearn.metrics import make_scorer, roc_auc_score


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
    return "gini", gini_normalized(dtrain.get_label(), preds)


def gini_lgb(preds, dtrain):
    return [("gini", gini_normalized(dtrain.get_label(), preds), True)]


gini_scorer = make_scorer(
    gini_normalized, greater_is_better=True, response_method="predict_proba")
