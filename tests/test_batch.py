import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.batch import score
from src.data import load_sales


class WeeklyBatch(unittest.TestCase):
    def test_saved_model_matches_final_week(self):
        history = load_sales("item_115892_train.csv")
        expected = pd.read_csv("reports/next_week.csv")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            score(history, "reports/weekly.joblib", out)
            actual = pd.read_csv(out / "batch.csv")
            pd.testing.assert_frame_equal(actual, expected[actual.columns[:-1].tolist() + ["hist"]]
                                          .rename(columns={"hist": "prediction"}))
            self.assertIn("mean7", pd.read_csv(out / "drift.csv").feature.values)
            with self.assertRaises(ValueError):
                score(history.iloc[:-7], "reports/weekly.joblib", out)
