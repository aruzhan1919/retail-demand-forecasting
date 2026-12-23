import unittest
from io import StringIO

import numpy as np
import pandas as pd

from src.data import load_sales
from src.evaluate import scores
from src.features import weekly_panel
from src.predict import forecast, FEATURES


class WeeklyTests(unittest.TestCase):
    def setUp(self):
        self.sales = pd.DataFrame({1: np.arange(98, dtype=float)},
                                  index=pd.date_range("2020-01-01", periods=98))
        self.cutoff = self.sales.index[-8]

    def test_unknown_future_cannot_change_predictions(self):
        altered = self.sales.copy()
        altered.iloc[-7:] = 100000
        original, changed = weekly_panel(self.sales), weekly_panel(altered)
        params = {"iterations": 4, "seed": 42, "model": "hist"}
        for panel in (original, changed):
            self.assertTrue((panel.date > panel.origin).all())
        pd.testing.assert_frame_equal(
            original.loc[original.origin == self.cutoff, FEATURES],
            changed.loc[changed.origin == self.cutoff, FEATURES])
        a, b = [forecast(p, self.cutoff, params).drop(columns="actual")
                for p in (original, changed)]
        pd.testing.assert_frame_equal(a, b)

    def test_week_order_and_lags(self):
        panel = weekly_panel(self.sales)
        week = panel[panel.origin == self.cutoff]
        self.assertEqual(week.lag7.tolist(), list(range(84, 91)))
        self.assertTrue(week.mean7.eq(87).all())
        self.assertFalse(panel.duplicated(["date", "store"]).any())
        self.assertTrue(panel.tail(7).actual.isna().all())

    def test_calendar_gap(self):
        self.sales.iloc[-14] = np.nan
        week = weekly_panel(self.sales).query("origin == @self.cutoff")
        self.assertTrue(pd.isna(week.lag7.iloc[0]))
        self.assertEqual(week.lag7.iloc[1], 85)

    def test_metrics_and_zero_denominator(self):
        data = pd.DataFrame({"actual": [-1, 3], "model": [0, 2]})
        row = scores(data, ["model"]).iloc[0]
        self.assertEqual((row.mae, row.rmse, row.wape_pct), (1, 1, 50))
        data["actual"] = 0
        self.assertTrue(pd.isna(scores(data, ["model"]).wape_pct.iloc[0]))

    def test_duplicate_store_days(self):
        csv = "date,store_nbr,item_nbr,unit_sales\n" + "2024-01-01,1,115892,2\n" * 2
        with self.assertRaises(ValueError):
            load_sales(StringIO(csv))
