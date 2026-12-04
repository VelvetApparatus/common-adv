import os
from pathlib import Path
import tempfile
import unittest

from scripts.run_uap_ablation import summary_files


class UAPSummaryTests(unittest.TestCase):
    def test_relative_current_run_is_not_added_twice(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            expected = []
            for name in ("sga_5k", "spgd_50k"):
                path = root / name / "run" / "summary.csv"
                path.parent.mkdir(parents=True)
                path.touch()
                expected.append(path)
            relative_run = Path(os.path.relpath(expected[0].parent))
            self.assertEqual(summary_files(root, relative_run), sorted(expected))
            self.assertEqual(summary_files(root, expected[0].parent), sorted(expected))


if __name__ == "__main__":
    unittest.main()
