import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ensemble import Ensemble


class EnsembleTests(unittest.TestCase):
    def test_default_stacker_is_not_shared_between_instances(self):
        first = Ensemble(2, [])
        second = Ensemble(2, [])

        self.assertIsNot(first.stacker, second.stacker)


if __name__ == "__main__":
    unittest.main()
