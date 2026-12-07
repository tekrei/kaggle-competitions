import importlib
import sys
import unittest
from pathlib import Path

import pandas as pd
from pyspark.sql import SparkSession

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

submission_validator = importlib.import_module("submission")


class PandasSubmissionTests(unittest.TestCase):
    def test_accepts_valid_submission(self):
        submission_validator.validate_submission(
            pd.DataFrame({"id": [1, 2], "target": [0.2, 0.8]}),
            [1, 2],
        )

    def test_accepts_santander_submission_headers(self):
        submission_validator.validate_submission(
            pd.DataFrame({"ID": [1, 2], "TARGET": [0.2, 0.8]}),
            [1, 2],
            id_column="ID",
            score_column="TARGET",
        )

    def test_accepts_santander_transaction_submission_headers(self):
        submission_validator.validate_submission(
            pd.DataFrame({
                "ID_code": ["test_0", "test_1"],
                "target": [0.2, 0.8],
            }),
            ["test_0", "test_1"],
            id_column="ID_code",
        )

    def test_accepts_home_credit_submission_headers(self):
        submission_validator.validate_submission(
            pd.DataFrame({"SK_ID_CURR": [100003, 100004], "TARGET": [0.2, 0.8]}),
            [100003, 100004],
            id_column="SK_ID_CURR",
            score_column="TARGET",
        )

    def test_accepts_ieee_fraud_submission_headers(self):
        submission_validator.validate_submission(
            pd.DataFrame({
                "TransactionID": [3663549, 3663550],
                "isFraud": [0.2, 0.8],
            }),
            [3663549, 3663550],
            id_column="TransactionID",
            score_column="isFraud",
        )

    def test_accepts_nonnegative_unbounded_regression_predictions(self):
        submission_validator.validate_submission(
            pd.DataFrame({"id": [1, 2], "unit_sales": [0.0, 3.5]}),
            [1, 2],
            score_column="unit_sales",
            score_bounds=(0, None),
        )

    def test_rejects_invalid_schema_ids_and_scores(self):
        expected_ids = [1, 2]
        invalid_submissions = [
            (
                pd.DataFrame({"id": [1, 2], "probability": [0.2, 0.8]}),
                expected_ids,
                "columns",
            ),
            (
                pd.DataFrame({"id": [1, 3], "target": [0.2, 0.8]}),
                expected_ids,
                "match expected IDs",
            ),
            (
                pd.DataFrame({"id": [1, 2], "target": [0.2, 1.1]}),
                expected_ids,
                "between 0 and 1",
            ),
        ]
        for submission, ids, message in invalid_submissions:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                submission_validator.validate_submission(submission, ids)


class SparkSubmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("submission-validator-tests")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_accepts_valid_submission(self):
        expected_ids = self.spark.createDataFrame([(1,), (2,)], ["id"])
        submission = self.spark.createDataFrame(
            [(1, 0.2), (2, 0.8)], ["id", "target"])

        submission_validator.validate_spark_submission(
            submission, expected_ids)

    def test_accepts_santander_submission_headers(self):
        expected_ids = self.spark.createDataFrame([(1,), (2,)], ["ID"])
        submission = self.spark.createDataFrame(
            [(1, 0.2), (2, 0.8)], ["ID", "TARGET"])

        submission_validator.validate_spark_submission(
            submission,
            expected_ids,
            id_column="ID",
            score_column="TARGET",
        )

    def test_accepts_santander_transaction_submission_headers(self):
        expected_ids = self.spark.createDataFrame(
            [("test_0",), ("test_1",)], ["ID_code"])
        submission = self.spark.createDataFrame(
            [("test_0", 0.2), ("test_1", 0.8)], ["ID_code", "target"])

        submission_validator.validate_spark_submission(
            submission,
            expected_ids,
            id_column="ID_code",
        )

    def test_rejects_invalid_schema_ids_and_scores(self):
        expected_ids = self.spark.createDataFrame([(1,), (2,)], ["id"])
        invalid_submissions = [
            (
                self.spark.createDataFrame(
                    [(1, 0.2), (2, 0.8)], ["id", "probability"]),
                "columns",
            ),
            (
                self.spark.createDataFrame(
                    [(1, 0.2), (3, 0.8)], ["id", "target"]),
                "match expected IDs",
            ),
            (
                self.spark.createDataFrame(
                    [(1, 0.2), (2, 1.1)], ["id", "target"]),
                "between 0 and 1",
            ),
        ]
        for submission, message in invalid_submissions:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                submission_validator.validate_spark_submission(
                    submission, expected_ids)


if __name__ == "__main__":
    unittest.main()
