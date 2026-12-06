import importlib
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

metrics = importlib.import_module("utility")
gini_lgb = metrics.gini_lgb
gini_normalized = metrics.gini_normalized
gini_xgb = metrics.gini_xgb


class GiniTests(unittest.TestCase):
    def test_perfect_and_reversed_rankings(self):
        labels = [0, 0, 1, 1]

        self.assertEqual(gini_normalized(labels, [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertEqual(gini_normalized(labels, [0.9, 0.8, 0.2, 0.1]), -1.0)

    def test_tied_predictions_have_zero_score(self):
        self.assertEqual(gini_normalized([0, 0, 1, 1], [0.5] * 4), 0.0)

    def test_uses_positive_class_probability_for_two_column_input(self):
        probabilities = [[0.9, 0.1], [0.8, 0.2], [0.2, 0.8], [0.1, 0.9]]

        self.assertEqual(
            gini_normalized([0, 0, 1, 1], probabilities), 1.0)

    def test_model_callbacks_use_shared_metric(self):
        dtrain = Mock()
        dtrain.get_label.return_value = [0, 0, 1, 1]
        predictions = [0.1, 0.2, 0.8, 0.9]

        self.assertEqual(gini_xgb(predictions, dtrain), [('gini', 1.0)])
        self.assertEqual(gini_lgb(predictions, dtrain), [('gini', 1.0, True)])


if __name__ == "__main__":
    unittest.main()
