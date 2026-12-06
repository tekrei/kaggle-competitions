import sys
import tempfile
import unittest
from pathlib import Path

from pyspark.ml.linalg import VectorUDT
from pyspark.sql import SparkSession

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spark_data import read_spark_data
from spark_preprocessing import (
    encode_string_categoricals,
    index_string_categoricals,
)


class SparkCategoricalPreprocessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spark = (
            SparkSession.builder.master("local[1]")
            .appName("spark-categorical-preprocessing-tests")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.host", "127.0.0.1")
            .getOrCreate()
        )
        cls.spark.sparkContext.setLogLevel("ERROR")

    @classmethod
    def tearDownClass(cls):
        cls.spark.stop()

    def test_encodes_unseen_string_categories_with_aligned_features(self):
        train = self.spark.createDataFrame(
            [
                (100001, 0, "worker"),
                (100002, 1, "office"),
            ],
            ["id", "target", "OCCUPATION_TYPE"],
        )
        test = self.spark.createDataFrame(
            [
                (100003, "worker"),
                (100004, "unseen"),
            ],
            ["id", "OCCUPATION_TYPE"],
        )

        processed_train, processed_test = encode_string_categoricals(
            train, test)

        train_features = [
            column for column in processed_train.columns
            if column not in ("id", "target")
        ]
        test_features = [
            column for column in processed_test.columns
            if column != "id"
        ]
        self.assertListEqual(train_features, test_features)
        self.assertIsInstance(
            processed_train.schema["OCCUPATION_TYPE__onehot"].dataType,
            VectorUDT,
        )
        train_vector = processed_train.select(
            "OCCUPATION_TYPE__onehot").first()[0]
        test_vector = processed_test.orderBy("id").select(
            "OCCUPATION_TYPE__onehot").collect()
        self.assertEqual(
            len(train_vector),
            len(test_vector[0]["OCCUPATION_TYPE__onehot"]),
        )
        self.assertEqual(
            len(train_vector),
            len(test_vector[1]["OCCUPATION_TYPE__onehot"]),
        )

    def test_indexes_unseen_categories_without_one_hot_expansion(self):
        train = self.spark.createDataFrame(
            [(1, 0, "device-a"), (2, 1, "device-b")],
            ["id", "target", "DeviceInfo"],
        )
        test = self.spark.createDataFrame(
            [(3, "unseen-device")],
            ["id", "DeviceInfo"],
        )

        processed_train, processed_test = index_string_categoricals(
            train, test)

        self.assertEqual(
            processed_train.schema["DeviceInfo"].dataType.simpleString(),
            "double",
        )
        self.assertGreater(
            processed_test.select("DeviceInfo").first()[0],
            processed_train.agg({"DeviceInfo": "max"}).first()[0],
        )

    def test_reads_ieee_identity_with_left_join_and_normalized_names(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "train_transaction.csv").write_text(
                "TransactionID,isFraud,TransactionAmt\n"
                "101,0,10.5\n"
                "102,1,20.5\n"
            )
            (data_dir / "test_transaction.csv").write_text(
                "TransactionID,TransactionAmt\n"
                "201,30.5\n"
                "202,40.5\n"
            )
            (data_dir / "train_identity.csv").write_text(
                "TransactionID,id_01\n"
                "102,1.5\n"
            )
            (data_dir / "test_identity.csv").write_text(
                "TransactionID,id-01\n"
                "201,2.5\n"
            )

            train, test = read_spark_data(
                self.spark, data_dir, "ieee-fraud-detection")
            train_rows = train.orderBy("id").select(
                "id", "target", "id_01").collect()
            test_rows = test.orderBy("id").select("id", "id_01").collect()

        self.assertEqual(len(train_rows), 2)
        self.assertEqual(len(test_rows), 2)
        self.assertEqual(
            [row["id"] for row in train_rows],
            [101, 102],
        )
        self.assertEqual(
            [row["id_01"] for row in test_rows],
            [2.5, None],
        )
        self.assertIn("target", train_rows[0].asDict())


if __name__ == "__main__":
    unittest.main()
