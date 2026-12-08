"""Unit tests for causal time-series lag engineering and error metrics."""

import unittest
import numpy as np
import pandas as pd

from src.forecasting import build_causal_lag_frame, compute_metrics, expanding_backtest


class TestForecastingPipeline(unittest.TestCase):
    def test_expanding_backtest_returns_exact_horizon_without_nans(self) -> None:
        idx = pd.date_range("2020-01-06", periods=70, freq="W-MON")
        s = pd.Series(1000.0 + np.arange(70) * 10.0, index=idx)
        bt = expanding_backtest(s, backtest_weeks=5)
        self.assertEqual(len(bt), 5)
        self.assertFalse(bt.isna().any().any())
        self.assertTrue((bt["week_start"] == idx[-5:]).all())

    def test_lag_features_have_zero_future_leakage(self) -> None:
        idx = pd.date_range("2020-01-06", periods=60, freq="W-MON")
        s1 = pd.Series(np.arange(1, 61, dtype=float) * 100.0, index=idx)
        s2 = s1.copy()
        s2.iloc[-1] = 999999.0  # Mutate final week only

        f1 = build_causal_lag_frame(s1).drop(columns=["y"])
        f2 = build_causal_lag_frame(s2).drop(columns=["y"])

        # All feature rows strictly before the final week must remain identical
        pd.testing.assert_frame_equal(f1.iloc[:-1], f2.iloc[:-1])
        # Even the final row's lag features must not reflect s2.iloc[-1]
        pd.testing.assert_series_equal(f1.iloc[-1], f2.iloc[-1])

    def test_compute_metrics_handles_zero_day_without_inf_wape(self) -> None:
        y_true = np.array([100.0, 0.0, 200.0])
        y_pred = np.array([110.0, 20.0, 190.0])
        m = compute_metrics(y_true, y_pred)
        self.assertTrue(np.isfinite(m["WAPE_%"]))
        # Total abs error = 10 + 20 + 10 = 40; total actual = 300 -> 13.333%
        self.assertAlmostEqual(m["WAPE_%"], 40.0 / 300.0 * 100.0, places=4)
        self.assertAlmostEqual(m["MAE"], 40.0 / 3.0, places=4)


if __name__ == "__main__":
    unittest.main()
