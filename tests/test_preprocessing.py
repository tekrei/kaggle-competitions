import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

preprocessing = importlib.import_module("preprocessing")
preprocess = preprocessing.preprocess


class PreprocessTests(unittest.TestCase):
    def test_aligns_train_and_test_columns_for_unseen_categories(self):
        train = pd.DataFrame({
            "id": [1, 2],
            "target": [0, 1],
            "ps_car_04_cat": [0, 1],
            "ps_car_06_cat": pd.Series([0, 1], dtype="float16"),
            "ps_calc_01": [0.1, 0.2],
        })
        test = pd.DataFrame({
            "id": [3, 4],
            "ps_car_04_cat": [1, 2],
            "ps_car_06_cat": pd.Series([1, 2], dtype="float16"),
            "ps_calc_01": [0.3, 0.4],
        })

        processed_train, processed_test = preprocess(train, test)

        train_features = processed_train.drop(columns="target")
        self.assertListEqual(
            train_features.columns.tolist(), processed_test.columns.tolist())
        self.assertNotIn("ps_calc_01", train_features.columns)
        self.assertEqual(processed_test.loc[1, "ps_car_04_cat_0"], 0)
        self.assertEqual(processed_test.loc[1, "ps_car_04_cat_1"], 0)
        self.assertIn("ps_car_06_cat_0.0", train_features.columns)

    def test_preprocesses_numeric_features_without_porto_columns(self):
        train = pd.DataFrame({
            "id": [1, 2],
            "target": [0, 1],
            "var3": [10, 20],
        })
        test = pd.DataFrame({"id": [3], "var3": [30]})

        processed_train, processed_test = preprocess(train, test)

        self.assertListEqual(
            processed_train.drop(columns="target").columns.tolist(),
            processed_test.columns.tolist(),
        )
        self.assertListEqual(processed_test["var3"].tolist(), [30])

    def test_encodes_string_features_without_encoding_string_ids(self):
        train = pd.DataFrame({
            "id": ["train_0", "train_1"],
            "target": [0, 1],
            "CODE_GENDER": ["F", "M"],
        })
        test = pd.DataFrame({
            "id": ["test_0"],
            "CODE_GENDER": ["XNA"],
        })

        processed_train, processed_test = preprocess(train, test)

        self.assertListEqual(
            processed_train["id"].tolist(), ["train_0", "train_1"])
        self.assertListEqual(processed_test["id"].tolist(), ["test_0"])
        self.assertNotIn("id_train_0", processed_train.columns)
        self.assertListEqual(
            processed_train.drop(columns="target").columns.tolist(),
            processed_test.columns.tolist(),
        )
        self.assertEqual(processed_test.loc[0, "CODE_GENDER_F"], 0)
        self.assertEqual(processed_test.loc[0, "CODE_GENDER_M"], 0)

    def test_encodes_high_cardinality_strings_without_wide_one_hot(self):
        categories = [f"device_{index}" for index in range(33)]
        train = pd.DataFrame({
            "id": range(len(categories)),
            "target": [index % 2 for index in range(len(categories))],
            "DeviceInfo": categories,
        })
        test = pd.DataFrame({
            "id": [33],
            "DeviceInfo": ["device_33"],
        })

        processed_train, processed_test = preprocessing.encode_string_categoricals(
            train, test)

        self.assertIn("DeviceInfo", processed_train.columns)
        self.assertTrue(pd.api.types.is_numeric_dtype(
            processed_train["DeviceInfo"]))
        self.assertEqual(len(processed_train.columns), 3)
        self.assertEqual(len(processed_test.columns), 2)
        self.assertListEqual(train["DeviceInfo"].tolist(), categories)
        self.assertGreater(
            processed_test.loc[0, "DeviceInfo"],
            processed_train["DeviceInfo"].max(),
        )


if __name__ == "__main__":
    unittest.main()
