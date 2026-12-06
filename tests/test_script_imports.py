import importlib.util
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import cli
import data

SCRIPT_NAMES = (
    "lgb-stratified.py",
    "spark-gbt-cv.py",
    "spark-gbt.py",
    "stacked.py",
    "xgb-cv.py",
    "xgb-gridsearch.py",
    "xgb-importance.py",
    "xgb-stratified.py",
    "xgb.py",
)


class ScriptImportTests(unittest.TestCase):
    def test_importing_scripts_does_not_load_data_or_train(self):
        for script_name in SCRIPT_NAMES:
            with self.subTest(script=script_name):
                script_path = SRC_DIR / script_name
                module_name = script_path.stem.replace("-", "_")
                spec = importlib.util.spec_from_file_location(
                    module_name, script_path)
                module = importlib.util.module_from_spec(spec)

                with patch.object(
                    data,
                    "get_data_dir",
                    side_effect=AssertionError("data loading on import"),
                ):
                    spec.loader.exec_module(module)

                self.assertTrue(callable(module.main))

    def test_all_script_help_options_exit_without_loading_data(self):
        for script_name in SCRIPT_NAMES:
            with self.subTest(script=script_name):
                script_path = SRC_DIR / script_name
                module_name = script_path.stem.replace("-", "_")
                spec = importlib.util.spec_from_file_location(
                    module_name, script_path)
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)

                with (
                    redirect_stdout(StringIO()),
                    redirect_stderr(StringIO()),
                    patch.object(
                        data,
                        "get_data_dir",
                        side_effect=AssertionError("data loading on --help"),
                    ),
                    self.assertRaises(SystemExit) as exit_info,
                ):
                    module.main(["--help"])

                self.assertEqual(exit_info.exception.code, 0)

    def test_common_cli_options_are_parsed(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            args = cli.parse_script_args(
                "test",
                default_folds=3,
                argv=[
                    "--folds", "5",
                    "--seed", "12",
                    "--competition", data.SANTANDER_COMPETITION,
                    "--output-dir", temp_dir,
                ],
            )

        self.assertEqual(args.folds, 5)
        self.assertEqual(args.seed, 12)
        self.assertEqual(args.competition, data.SANTANDER_COMPETITION)
        self.assertEqual(args.output_dir, Path(temp_dir))


if __name__ == "__main__":
    unittest.main()
