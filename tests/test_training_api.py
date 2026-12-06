import importlib
import sys
import unittest
from pathlib import Path

import lightgbm as lgb
import numpy as np
import xgboost as xgb

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

metrics = importlib.import_module("metrics")


class TrainingApiSmokeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.features = rng.normal(size=(64, 4))
        self.labels = np.array([0, 1] * 32)

    def test_lightgbm_custom_metric_and_callbacks(self):
        train = lgb.Dataset(self.features[:48], self.labels[:48])
        valid = lgb.Dataset(
            self.features[48:], self.labels[48:], reference=train)

        model = lgb.train(
            {
                "objective": "binary",
                "metric": "None",
                "verbosity": -1,
                "num_threads": 1,
                "min_data_in_leaf": 2,
            },
            train,
            num_boost_round=2,
            valid_sets=[valid],
            feval=metrics.gini_lgb,
            callbacks=[
                lgb.early_stopping(2, verbose=False),
                lgb.log_evaluation(0),
            ],
        )

        self.assertEqual(len(model.predict(self.features[48:])), 16)

    def test_xgboost_cv_and_training_custom_metric(self):
        matrix = xgb.DMatrix(self.features, label=self.labels)
        params = {
            "objective": "binary:logistic",
            "eval_metric": "auc",
            "nthread": 1,
            "verbosity": 0,
            "seed": 42,
        }

        cv_result = xgb.cv(
            params,
            matrix,
            num_boost_round=2,
            nfold=2,
            custom_metric=metrics.gini_xgb,
            maximize=True,
            verbose_eval=False,
        )
        model = xgb.train(
            params,
            matrix,
            num_boost_round=2,
            evals=[(matrix, "train")],
            custom_metric=metrics.gini_xgb,
            maximize=True,
            verbose_eval=False,
        )

        self.assertIn("test-gini-mean", cv_result.columns)
        self.assertEqual(len(model.predict(matrix)), len(self.labels))


if __name__ == "__main__":
    unittest.main()
