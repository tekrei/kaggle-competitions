import importlib
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

regression = importlib.import_module("models.lightgbm.regression")


class RegressionWorkflowTests(unittest.TestCase):
    def test_date_split_keeps_latest_days_for_validation(self):
        frame = pd.DataFrame({
            "date": pd.date_range("2017-01-01", periods=5).repeat(2),
        })

        train_mask, validation_mask = regression.validation_split(
            frame, validation_days=2)

        self.assertEqual(frame.loc[train_mask, "date"].max().day, 3)
        self.assertListEqual(
            frame.loc[validation_mask, "date"].dt.day.unique().tolist(),
            [4, 5],
        )

    def test_feature_builder_aligns_categories_and_encodes_calendar(self):
        train = pd.DataFrame({
            "store_nbr": pd.Categorical([1, 2]),
            "item_nbr": pd.Categorical([100, 101]),
            "onpromotion": pd.Series([True, None], dtype="boolean"),
            "date": pd.to_datetime(["2017-08-15", "2017-08-16"]),
        })
        test = pd.DataFrame({
            "store_nbr": pd.Categorical([3]),
            "item_nbr": pd.Categorical([100]),
            "onpromotion": pd.Series([False], dtype="boolean"),
            "date": pd.to_datetime(["2017-08-17"]),
        })

        train_features, test_features, _, _ = regression.build_features(
            train, test)

        self.assertListEqual(
            train_features["store_nbr"].cat.categories.tolist(),
            test_features["store_nbr"].cat.categories.tolist(),
        )
        self.assertEqual(train_features.loc[0, "date_dayofweek"], 1)
        self.assertTrue(np.isnan(train_features.loc[1, "onpromotion"]))

    def test_rmsle_clips_negative_sales_before_logarithm(self):
        self.assertAlmostEqual(
            regression.rmsle([-1, 3], [0, 3]),
            0.0,
        )

    def test_date_split_rejects_missing_training_period(self):
        with self.assertRaisesRegex(ValueError, "both the training"):
            regression.validation_split(
                pd.DataFrame({"date": pd.to_datetime(["2017-01-01"])}),
                validation_days=1,
            )

    def test_non_temporal_data_uses_reproducible_random_split(self):
        frame = pd.DataFrame({"feature": range(20)})

        train_mask, validation_mask = regression.validation_split(
            frame, seed=123)
        train_mask_again, validation_mask_again = regression.validation_split(
            frame, seed=123)

        self.assertEqual(validation_mask.sum(), 4)
        np.testing.assert_array_equal(train_mask, train_mask_again)
        np.testing.assert_array_equal(validation_mask, validation_mask_again)

    def test_main_writes_a_competition_format_regression_submission(self):
        train = pd.DataFrame({
            "date": pd.date_range("2017-01-01", periods=18),
            "store_nbr": pd.Categorical([1] * 18),
            "item_nbr": pd.Categorical([100] * 18),
            "onpromotion": pd.Series([False] * 18, dtype="boolean"),
            "target": np.arange(18, dtype=np.float32),
        })
        test = pd.DataFrame({
            "id": [101, 102],
            "date": pd.to_datetime(["2017-01-19", "2017-01-20"]),
            "store_nbr": pd.Categorical([1, 1]),
            "item_nbr": pd.Categorical([100, 100]),
            "onpromotion": pd.Series([False, True], dtype="boolean"),
        })

        class Model:
            best_iteration = 2

            def predict(self, features, **kwargs):
                return np.zeros(len(features))

        with tempfile.TemporaryDirectory() as output_dir:
            with (
                patch.object(regression, "read_data", return_value=(train, test)),
                patch.object(
                    regression.lgb,
                    "train",
                    side_effect=[Model(), Model()],
                ) as train_model,
            ):
                regression.main(["--output-dir", output_dir])

            submission = pd.read_csv(
                Path(output_dir)
                / "favorita-grocery-sales-forecasting-lightgbm.csv"
            )

        self.assertEqual(train_model.call_count, 2)
        self.assertListEqual(
            submission.columns.tolist(),
            ["id", "unit_sales"],
        )
        self.assertListEqual(submission["id"].tolist(), [101, 102])
        self.assertListEqual(submission["unit_sales"].tolist(), [0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
