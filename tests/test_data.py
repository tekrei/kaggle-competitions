import importlib
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

data = importlib.import_module("data")
utility = importlib.import_module("utility")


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

            download.assert_called_once_with(data.COMPETITION)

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
        with patch.object(utility, "get_data_dir", return_value=FIXTURES_DIR):
            train, test = utility.read_data()

        self.assertEqual(len(train), 3)
        self.assertEqual(len(test), 2)
        self.assertEqual(train["target"].tolist(), [0, 1, 0])
        self.assertTrue(math.isnan(test.loc[1, "ps_ind_01"]))


if __name__ == "__main__":
    unittest.main()
