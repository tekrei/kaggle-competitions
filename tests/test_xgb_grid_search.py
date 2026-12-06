import importlib
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
data = importlib.import_module("data")

SCRIPT_PATH = SRC_DIR / "models" / "xgb" / "reg_alpha_gridsearch.py"
SPEC = importlib.util.spec_from_file_location("xgb_script", SCRIPT_PATH)
xgb_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(xgb_script)


class XGBoostGridSearchTests(unittest.TestCase):
    def test_main_saves_grid_search_results_in_output_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir) / "data"
            output_dir = Path(temp_dir) / "results"
            data_dir.mkdir()
            pd.DataFrame(
                {
                    "id": [1, 2, 3, 4],
                    "target": [0, 1, 0, 1],
                    "feature": [0.1, 0.8, 0.3, 0.9],
                    "ps_calc_01": [1, 2, 3, 4],
                    "ps_ind_11_bin": [0, 1, 0, 1],
                    "ps_ind_12_bin": [0, 1, 0, 1],
                    "ps_ind_13_bin": [0, 1, 0, 1],
                }
            ).to_csv(data_dir / "train.csv", index=False)
            pd.DataFrame(
                {
                    "id": [5, 6],
                    "feature": [0.2, 0.7],
                    "ps_calc_01": [5, 6],
                    "ps_ind_11_bin": [0, 1],
                    "ps_ind_12_bin": [0, 1],
                    "ps_ind_13_bin": [0, 1],
                }
            ).to_csv(data_dir / "test.csv", index=False)

            search = SimpleNamespace(
                cv_results_={
                    "params": [{"reg_alpha": 0}],
                    "mean_test_score": [0.25],
                }
            )
            with (
                patch.object(data, "get_data_dir", return_value=data_dir),
                patch.object(
                    xgb_script, "grid_search", return_value=search
                ) as run_search,
            ):
                xgb_script.main(
                    ["--output-dir", str(output_dir), "--folds", "2"])

            results_path = output_dir / "grid-search.csv"
            self.assertTrue(results_path.is_file())
            results = pd.read_csv(results_path)
            self.assertEqual(list(results.columns), [
                "params", "mean_test_score"])
            self.assertEqual(len(results), 1)

            predictors = run_search.call_args.args[2]
            self.assertEqual(predictors, ["feature"])


if __name__ == "__main__":
    unittest.main()
