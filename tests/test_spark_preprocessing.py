import sys
import unittest
from pathlib import Path

from pyspark.ml.linalg import VectorUDT
from pyspark.sql import SparkSession

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spark_preprocessing import encode_string_categoricals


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


if __name__ == "__main__":
    unittest.main()
