import importlib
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

SCRIPT_MODULES = (
    "models.lightgbm.stratified",
    "models.lightgbm.regression",
    "models.spark.gbt_cv",
    "models.spark.gbt",
    "models.stacked",
    "models.xgb.cv",
    "models.xgb.gridsearch",
    "models.xgb.importance",
    "models.xgb.stratified",
    "models.xgb.reg_alpha_gridsearch",
)


class ScriptImportTests(unittest.TestCase):
    def test_importing_scripts_does_not_load_data_or_train(self):
        for module_name in SCRIPT_MODULES:
            with self.subTest(module=module_name):
                sys.modules.pop(module_name, None)
                with patch.object(
                    data,
                    "get_data_dir",
                    side_effect=AssertionError("data loading on import"),
                ):
                    module = importlib.import_module(module_name)

                self.assertTrue(callable(module.main))

    def test_all_script_help_options_exit_without_loading_data(self):
        for module_name in SCRIPT_MODULES:
            with self.subTest(module=module_name):
                module = importlib.import_module(module_name)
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
                    "--competition", data.IEEE_FRAUD_COMPETITION,
                    "--output-dir", temp_dir,
                ],
            )

        self.assertEqual(args.folds, 5)
        self.assertEqual(args.seed, 12)
        self.assertEqual(args.competition, data.IEEE_FRAUD_COMPETITION)

    def test_favorita_model_defaults_to_its_competition(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            args = cli.parse_script_args(
        "test",
        argv=["--output-dir", temp_dir],
        default_competition=data.FAVORITA_COMPETITION,
            )

        self.assertEqual(args.competition, data.FAVORITA_COMPETITION)
        self.assertEqual(args.output_dir, Path(temp_dir))


if __name__ == "__main__":
    unittest.main()
