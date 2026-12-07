import importlib
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

data = importlib.import_module("data")


class GetDataDirTests(unittest.TestCase):
    def test_uses_local_data_when_both_files_exist(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            for filename in ("train.csv", "test.csv"):
                (data_dir / filename).touch()

            with patch.object(data, "INPUT_DIR", data_dir):
                self.assertEqual(data.get_data_dir(), data_dir)

    def test_downloads_data_when_local_files_are_missing(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            for filename in ("train.csv", "test.csv"):
                (data_dir / filename).touch()
            local_dir = data_dir / "input"
            local_dir.mkdir()
            (local_dir / "train.csv").touch()
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)

            with (
                patch.object(data, "INPUT_DIR", local_dir),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                self.assertEqual(data.get_data_dir(), data_dir)

            download.assert_called_once_with(data.PSSDP_COMPETITION)

    def test_selects_santander_download_and_normalizes_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)
            train = pd.DataFrame({
                "ID": [1, 2],
                "var3": [10, 20],
                "TARGET": [0, 1],
            })
            test = pd.DataFrame({"ID": [3], "var3": [30]})
            train.to_csv(data_dir / "train.csv", index=False)
            test.to_csv(data_dir / "test.csv", index=False)

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                train_df, test_df = data.read_data(
                    data.SANTANDER_COMPETITION)

            download.assert_called_once_with(data.SANTANDER_COMPETITION)
            self.assertIn("id", train_df.columns)
            self.assertIn("target", train_df.columns)
            self.assertListEqual(test_df.columns.tolist(), ["id", "var3"])
            self.assertListEqual(train_df["target"].tolist(), [0, 1])

    def test_reads_santander_transaction_data_and_preserves_negative_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)
            train = pd.DataFrame({
                "ID_code": ["train_0", "train_1"],
                "var_0": [-1.0, 0.123456789],
                "target": [0, 1],
            })
            test = pd.DataFrame({
                "ID_code": ["test_0"],
                "var_0": [-1.0],
            })
            train.to_csv(data_dir / "train.csv", index=False)
            test.to_csv(data_dir / "test.csv", index=False)

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                train_df, test_df = data.read_data(
                    data.SANTANDER_TRANSACTION_COMPETITION)

            download.assert_called_once_with(
                data.SANTANDER_TRANSACTION_COMPETITION)
            self.assertListEqual(
                train_df["id"].tolist(), ["train_0", "train_1"])
            self.assertListEqual(test_df["id"].tolist(), ["test_0"])
            self.assertEqual(train_df.loc[0, "var_0"], -1)
            self.assertEqual(test_df.loc[0, "var_0"], -1)
            self.assertAlmostEqual(
                train_df.loc[1, "var_0"], 0.123456789, places=7)
            self.assertListEqual(train_df["target"].tolist(), [0, 1])

    def test_reads_home_credit_application_files_and_normalizes_columns(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)
            train = pd.DataFrame({
                "SK_ID_CURR": [100001, 100002],
                "TARGET": [0, 1],
                "DAYS_BIRTH": [-1, -2],
                "AMT_CREDIT": [12345.6789, 23456.789],
                "CODE_GENDER": ["F", "M"],
            })
            test = pd.DataFrame({
                "SK_ID_CURR": [100003],
                "DAYS_BIRTH": [-3],
                "AMT_CREDIT": [34567.89],
                "CODE_GENDER": ["XNA"],
            })
            train.to_csv(data_dir / "application_train.csv", index=False)
            test.to_csv(data_dir / "application_test.csv", index=False)

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                train_df, test_df = data.read_data(
                    data.HOME_CREDIT_COMPETITION)

            download.assert_called_once_with(data.HOME_CREDIT_COMPETITION)
            self.assertListEqual(
                train_df["id"].tolist(), [100001, 100002])
            self.assertListEqual(test_df["id"].tolist(), [100003])
            self.assertListEqual(train_df["target"].tolist(), [0, 1])
            self.assertEqual(train_df.loc[0, "DAYS_BIRTH"], -1)
            self.assertEqual(train_df["AMT_CREDIT"].dtype, "float32")

    def test_reads_ieee_transaction_and_identity_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)
            pd.DataFrame({
                "TransactionID": [101, 102, 103],
                "isFraud": [0, 1, 0],
                "TransactionAmt": [10.5, 20.5, 30.5],
                "ProductCD": ["W", "C", "R"],
            }).to_csv(data_dir / "train_transaction.csv", index=False)
            pd.DataFrame({
                "TransactionID": [201, 202],
                "TransactionAmt": [40.5, 50.5],
                "ProductCD": ["W", "S"],
            }).to_csv(data_dir / "test_transaction.csv", index=False)
            pd.DataFrame({
                "TransactionID": [102],
                "id_01": [-1.0],
                "DeviceInfo": ["device-a"],
            }).to_csv(data_dir / "train_identity.csv", index=False)
            pd.DataFrame({
                "TransactionID": [201],
                "id-01": [2.5],
                "DeviceInfo": ["device-b"],
            }).to_csv(data_dir / "test_identity.csv", index=False)

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                train_df, test_df = data.read_data(
                    data.IEEE_FRAUD_COMPETITION)

            download.assert_called_once_with(data.IEEE_FRAUD_COMPETITION)
            self.assertListEqual(train_df["id"].tolist(), [101, 102, 103])
            self.assertListEqual(test_df["id"].tolist(), [201, 202])
            self.assertListEqual(train_df["target"].tolist(), [0, 1, 0])
            self.assertTrue(math.isnan(train_df.loc[0, "id_01"]))
            self.assertEqual(train_df.loc[1, "id_01"], -1)
            self.assertEqual(test_df.loc[0, "id_01"], 2.5)
            self.assertTrue(math.isnan(test_df.loc[1, "id_01"]))
            self.assertEqual(train_df["TransactionAmt"].dtype, "float32")
            self.assertEqual(train_df.loc[1, "DeviceInfo"], "device-a")
            self.assertEqual(test_df.loc[0, "DeviceInfo"], "device-b")
            self.assertTrue(
                isinstance(train_df["ProductCD"].dtype, pd.CategoricalDtype))

    def test_reads_favorita_files_and_normalizes_target(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            download = Mock(return_value=str(data_dir))
            kagglehub = Mock(competition_download=download)
            pd.DataFrame({
                "date": ["2017-08-15"],
                "store_nbr": [1],
                "item_nbr": [103501],
                "unit_sales": [2.5],
                "onpromotion": [True],
            }).to_csv(data_dir / "train.csv", index=False)
            pd.DataFrame({
                "id": [125497040],
                "date": ["2017-08-16"],
                "store_nbr": [1],
                "item_nbr": [103501],
                "onpromotion": [False],
            }).to_csv(data_dir / "test.csv", index=False)

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                train_df, test_df = data.read_data(
                    data.FAVORITA_COMPETITION)

            download.assert_called_once_with(data.FAVORITA_COMPETITION)
            self.assertListEqual(train_df["target"].tolist(), [2.5])
            self.assertTrue(
                pd.api.types.is_datetime64_any_dtype(train_df["date"]))
            self.assertIsInstance(
                train_df["store_nbr"].dtype, pd.CategoricalDtype)
            self.assertIsInstance(
                train_df["item_nbr"].dtype, pd.CategoricalDtype)
            self.assertListEqual(test_df["id"].tolist(), [125497040])
            self.assertNotIn("target", test_df.columns)

    def test_extracts_compressed_favorita_files_from_kaggle_cache(self):
        import py7zr

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data_dir = root / "cache"
            source_dir = root / "source"
            data_dir.mkdir()
            source_dir.mkdir()
            for filename in ("train.csv", "test.csv"):
                source_file = source_dir / filename
                source_file.write_text("id,date\n1,2017-01-01\n")
                with py7zr.SevenZipFile(
                    data_dir / f"{filename}.7z", mode="w"
                ) as archive:
                    archive.write(source_file, arcname=filename)
            kagglehub = Mock(
                competition_download=Mock(return_value=str(data_dir)))

            with (
                patch.object(data, "INPUT_DIR", root / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
            ):
                extracted_dir = data.get_data_dir(data.FAVORITA_COMPETITION)

            self.assertEqual(extracted_dir, data_dir)
            self.assertTrue((data_dir / "train.csv").is_file())
            self.assertTrue((data_dir / "test.csv").is_file())

    def test_requires_both_ieee_identity_files(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            for filename in (
                "train_transaction.csv",
                "test_transaction.csv",
                "train_identity.csv",
            ):
                (data_dir / filename).touch()
            kagglehub = Mock(
                competition_download=Mock(return_value=str(data_dir)))

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
                self.assertRaisesRegex(FileNotFoundError, "test_identity.csv"),
            ):
                data.get_data_dir(data.IEEE_FRAUD_COMPETITION)

    def test_reports_missing_files_from_download(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            (data_dir / "train.csv").touch()
            kagglehub = Mock(
                competition_download=Mock(return_value=str(data_dir)))

            with (
                patch.object(data, "INPUT_DIR", data_dir / "input"),
                patch.dict(sys.modules, {"kagglehub": kagglehub}),
                self.assertRaisesRegex(FileNotFoundError, "test.csv"),
            ):
                data.get_data_dir()

    def test_reads_synthetic_csv_fixtures(self):
        with patch.object(data, "get_data_dir", return_value=FIXTURES_DIR):
            train, test = data.read_data()

        self.assertEqual(len(train), 3)
        self.assertEqual(len(test), 2)
        self.assertEqual(train["target"].tolist(), [0, 1, 0])
        self.assertTrue(math.isnan(test.loc[1, "ps_ind_01"]))


if __name__ == "__main__":
    unittest.main()
