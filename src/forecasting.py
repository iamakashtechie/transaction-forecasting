"""Step 3: Out-of-time expanding-window forecasting & segment error deep-dive."""

from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "transactions.parquet"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

BACKTEST_WEEKS = 20
NON_PRODUCT_SQL = "('POST','DOT','M','BANK CHARGES','B','AMAZONFEE','ADJUST','ADJUST2','CRUK','D','S')"


def load_weekly_segments() -> pd.DataFrame:
    """Aggregate clean full calendar weeks (through 2011-11-28) by total & segments."""
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{PARQUET_PATH}')")

    df = con.execute(
        f"""
        SELECT
            DATE_TRUNC('week', InvoiceDate)::DATE AS week_start,
            SUM(CASE WHEN StockCode NOT IN {NON_PRODUCT_SQL}
                      AND NOT is_cancellation AND Quantity > 0 AND Price > 0
                     THEN revenue ELSE 0 END) AS total_sales,
            SUM(CASE WHEN Country = 'United Kingdom'
                      AND StockCode NOT IN {NON_PRODUCT_SQL}
                      AND NOT is_cancellation AND Quantity > 0 AND Price > 0
                     THEN revenue ELSE 0 END) AS uk_sales,
            SUM(CASE WHEN Country != 'United Kingdom'
                      AND StockCode NOT IN {NON_PRODUCT_SQL}
                      AND NOT is_cancellation AND Quantity > 0 AND Price > 0
                     THEN revenue ELSE 0 END) AS intl_sales,
            COUNT(DISTINCT CASE WHEN NOT is_cancellation THEN Invoice END) AS n_orders,
            ABS(SUM(CASE WHEN is_cancellation THEN revenue ELSE 0 END)) AS cancelled_abs
        FROM transactions
        WHERE InvoiceDate < DATE '2011-12-05'
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    df["week_start"] = pd.to_datetime(df["week_start"])
    full_idx = pd.date_range(df["week_start"].min(), df["week_start"].max(), freq="W-MON")
    df = df.set_index("week_start").reindex(full_idx).fillna(0.0)
    df.index.name = "week_start"
    return df


def build_causal_lag_frame(series: pd.Series) -> pd.DataFrame:
    """Build strictly causal lag and Fourier seasonal features for 1-step-ahead prediction."""
    df = pd.DataFrame({"y": series})
    df["lag_1"] = df["y"].shift(1)
    df["lag_2"] = df["y"].shift(2)
    df["lag_4"] = df["y"].shift(4)
    df["roll4_mean"] = df["y"].shift(1).rolling(4).mean()
    df["lag_52"] = df["y"].shift(52)

    woy = df.index.isocalendar().week.astype(int).to_numpy()
    angle = 2.0 * np.pi * woy / 52.0
    df["sin_52"] = np.sin(angle)
    df["cos_52"] = np.cos(angle)
    df["sin_26"] = np.sin(2.0 * angle)
    df["cos_26"] = np.cos(2.0 * angle)
    return df


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_true - y_pred
    abs_err = np.abs(err)
    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    wape = float(np.sum(abs_err) / np.sum(np.abs(y_true)) * 100.0)
    nonzero = y_true > 0
    mape = float(np.mean(abs_err[nonzero] / y_true[nonzero]) * 100.0)
    bias = float(np.mean(y_pred - y_true))
    return {"MAE": mae, "RMSE": rmse, "WAPE_%": wape, "MAPE_%": mape, "Bias": bias}


def expanding_backtest(series: pd.Series, backtest_weeks: int = BACKTEST_WEEKS) -> pd.DataFrame:
    """Run expanding-window 1-week-ahead backtest across the final `backtest_weeks`."""
    lag_df = build_causal_lag_frame(series)
    feature_cols = [c for c in lag_df.columns if c != "y"]
    n_total = len(series)
    start_idx = n_total - backtest_weeks

    rows = []
    for t in range(start_idx, n_total):
        dt = series.index[t]
        y_actual = float(series.iloc[t])
        hist = series.iloc[:t]

        # 1. Naive (last week)
        pred_naive = float(hist.iloc[-1])

        # 2. 4-week Moving Average
        pred_ma4 = float(hist.iloc[-4:].mean())

        # 3. Seasonal Naive (same week 52 weeks earlier)
        pred_snaive = float(series.iloc[t - 52])

        # 4. Damped Holt Exponential Smoothing (trend, no annual cycle due to <2 full 52w cycles)
        try:
            ets = ExponentialSmoothing(
                hist, trend="add", damped_trend=True, seasonal=None, initialization_method="estimated"
            ).fit(optimized=True)
            pred_ets = float(max(0.0, ets.forecast(1).iloc[0]))
        except Exception:
            pred_ets = pred_ma4

        # 5. Seasonal Ridge (lags + 52w Fourier terms, fit strictly on rows < t)
        train_sub = lag_df.iloc[:t].dropna()
        ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
        ridge_pipe.fit(train_sub[feature_cols], train_sub["y"])
        x_now = lag_df.iloc[[t]][feature_cols]
        pred_ridge = float(max(0.0, ridge_pipe.predict(x_now)[0]))

        # 6. Seasonal Gradient Boosting
        gbr = GradientBoostingRegressor(
            n_estimators=100, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=42
        )
        gbr.fit(train_sub[feature_cols], train_sub["y"])
        pred_gbr = float(max(0.0, gbr.predict(x_now)[0]))

        rows.append(
            {
                "week_start": dt,
                "actual": y_actual,
                "Naive": pred_naive,
                "MA4": pred_ma4,
                "SeasonalNaive": pred_snaive,
                "DampedETS": pred_ets,
                "SeasonalRidge": pred_ridge,
                "SeasonalGBR": pred_gbr,
            }
        )

    return pd.DataFrame(rows)


def forecast_next_4_weeks(series: pd.Series, resid_std: float) -> pd.DataFrame:
    """Fit SeasonalRidge on all 105 complete weeks and produce a 4-week forward forecast."""
    lag_df = build_causal_lag_frame(series)
    feature_cols = [c for c in lag_df.columns if c != "y"]
    train_sub = lag_df.dropna()
    ridge_pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
    ridge_pipe.fit(train_sub[feature_cols], train_sub["y"])

    extended = series.copy()
    future_rows = []
    for step in range(1, 5):
        next_dt = extended.index[-1] + pd.Timedelta(days=7)
        extended.loc[next_dt] = np.nan
        ext_lags = build_causal_lag_frame(extended)
        x_next = ext_lags.iloc[[-1]][feature_cols]
        pred = float(max(0.0, ridge_pipe.predict(x_next)[0]))
        extended.iloc[-1] = pred
        # Scale 80% (~1.28 sigma) interval roughly by sqrt(horizon)
        margin_80 = 1.28 * resid_std * np.sqrt(step)
        future_rows.append(
            {
                "week_start": next_dt,
                "horizon_week": step,
                "forecast": pred,
                "lower_80": max(0.0, pred - margin_80),
                "upper_80": pred + margin_80,
            }
        )
    return pd.DataFrame(future_rows)


def save_forecast_plots(
    weekly_df: pd.DataFrame,
    bt_total: pd.DataFrame,
    future_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Backtest Actual vs SeasonalNaive vs SeasonalRidge + 4-week forecast
    fig, ax = plt.subplots(figsize=(12, 5))
    hist_tail = weekly_df.iloc[-45:]
    ax.plot(hist_tail.index, hist_tail["total_sales"] / 1e3, color="#1E293B", lw=2, label="Actual Weekly Sales")
    ax.plot(bt_total["week_start"], bt_total["SeasonalNaive"] / 1e3, color="#94A3B8", linestyle="--", lw=1.6, label="Seasonal Naive (t-52)")
    ax.plot(bt_total["week_start"], bt_total["SeasonalRidge"] / 1e3, color="#2563EB", lw=2.2, label="Seasonal Ridge (Backtest)")
    ax.plot(future_df["week_start"], future_df["forecast"] / 1e3, color="#10B981", marker="o", lw=2.2, label="4-Week Forward Forecast")
    ax.fill_between(
        future_df["week_start"],
        future_df["lower_80"] / 1e3,
        future_df["upper_80"] / 1e3,
        color="#10B981",
        alpha=0.20,
        label="80% Interval",
    )
    ax.axvline(bt_total["week_start"].min(), color="gray", linestyle=":", label="Backtest Start (Last 20 Weeks)")
    ax.set_title("Weekly Product Sales: 20-Week Expanding Backtest & 4-Week Forecast")
    ax.set_ylabel("GBP (Thousands)")
    ax.legend(loc="upper left", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_backtest_comparison.png", dpi=150)
    plt.close()

    # 2. Model WAPE & MAE comparison bar chart
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    m_sorted = metrics_df.sort_values("WAPE_%")
    axes[0].barh(m_sorted["Model"], m_sorted["WAPE_%"], color="#3B82F6")
    axes[0].set_title("20-Week Out-of-Time WAPE (%) — Lower is Better")
    axes[0].set_xlabel("WAPE (%)")
    for idx, val in enumerate(m_sorted["WAPE_%"]):
        axes[0].text(val + 0.3, idx, f"{val:.1f}%", va="center", fontsize=9)

    axes[1].barh(m_sorted["Model"], m_sorted["MAE"] / 1e3, color="#F59E0B")
    axes[1].set_title("20-Week Out-of-Time MAE (£ Thousands)")
    axes[1].set_xlabel("MAE (£k)")
    for idx, val in enumerate(m_sorted["MAE"] / 1e3):
        axes[1].text(val + 0.5, idx, f"£{val:.1f}k", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "forecast_model_errors.png", dpi=150)
    plt.close()


def main() -> None:
    weekly_df = load_weekly_segments()
    bt_total = expanding_backtest(weekly_df["total_sales"], BACKTEST_WEEKS)

    model_names = ["Naive", "MA4", "SeasonalNaive", "DampedETS", "SeasonalRidge", "SeasonalGBR"]
    metric_rows = []
    for m in model_names:
        res = compute_metrics(bt_total["actual"].values, bt_total[m].values)
        metric_rows.append({"Model": m, **res})
    metrics_df = pd.DataFrame(metric_rows).sort_values("WAPE_%")

    print(f"=== TOTAL WEEKLY SALES: {BACKTEST_WEEKS}-WEEK EXPANDING BACKTEST (Jul-Nov 2011) ===")
    print(metrics_df.round(2).to_string(index=False))

    # Error deep dive on best model (SeasonalRidge)
    bt_total["abs_err"] = np.abs(bt_total["actual"] - bt_total["SeasonalRidge"])
    bt_total["pct_err"] = 100.0 * (bt_total["SeasonalRidge"] - bt_total["actual"]) / bt_total["actual"]
    merged_err = bt_total.merge(weekly_df[["n_orders", "cancelled_abs"]], on="week_start")
    print("\n=== TOP 5 LARGEST FORECAST MISSES (SeasonalRidge) ===")
    print(
        merged_err.sort_values("abs_err", ascending=False)
        .head(5)[["week_start", "actual", "SeasonalRidge", "pct_err", "n_orders", "cancelled_abs"]]
        .round(1)
        .to_string(index=False)
    )

    # Segment backtest: UK vs International (SeasonalNaive vs SeasonalRidge)
    print("\n=== SEGMENT BACKTEST (UK vs International, Last 20 Weeks) ===")
    seg_rows = []
    seg_bts = {}
    for seg_col, seg_label in [("uk_sales", "United Kingdom"), ("intl_sales", "International")]:
        bt_seg = expanding_backtest(weekly_df[seg_col], BACKTEST_WEEKS)
        seg_bts[seg_col] = bt_seg
        for m in ["Naive", "SeasonalNaive", "SeasonalRidge"]:
            res = compute_metrics(bt_seg["actual"].values, bt_seg[m].values)
            seg_rows.append({"Segment": seg_label, "Model": m, **res})
        bt_seg.to_parquet(OUT_DIR / f"backtest_{seg_col}.parquet", index=False)
    print(pd.DataFrame(seg_rows).round(2).to_string(index=False))

    # Reconciled segmented forecast: UK SeasonalNaive (t-52) + International SeasonalRidge
    seg_combo = seg_bts["uk_sales"]["SeasonalNaive"].values + seg_bts["intl_sales"]["SeasonalRidge"].values
    combo_metrics = compute_metrics(bt_total["actual"].values, seg_combo)
    print("\n=== SEGMENTED BLEND (UK SeasonalNaive + Intl SeasonalRidge vs Total) ===")
    print(pd.DataFrame([{"Model": "Segmented (UK SeasonalNaive + Intl SeasonalRidge)", **combo_metrics}]).round(2).to_string(index=False))

    # Residual std for 4-week forecast intervals
    resid_std = float(np.std(bt_total["actual"] - bt_total["SeasonalRidge"], ddof=1))
    future_df = forecast_next_4_weeks(weekly_df["total_sales"], resid_std)
    print("\n=== 4-WEEK FORWARD FORECAST (Beyond 2011-11-28) ===")
    print(future_df.round(1).to_string(index=False))

    # Save artifacts for Streamlit dashboard
    weekly_df.reset_index().to_parquet(OUT_DIR / "weekly_series.parquet", index=False)
    bt_total.to_parquet(OUT_DIR / "backtest_total.parquet", index=False)
    metrics_df.to_parquet(OUT_DIR / "model_metrics.parquet", index=False)
    future_df.to_parquet(OUT_DIR / "future_forecast.parquet", index=False)

    save_forecast_plots(weekly_df, bt_total, future_df, metrics_df)
    print(f"\nSaved forecast artifacts to {OUT_DIR} and figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
