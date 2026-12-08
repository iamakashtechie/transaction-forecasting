"""Interactive Streamlit Dashboard: Transaction Forecasting & Segment Anomaly Drill-Down."""

from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.forecasting import compute_metrics

PROJECT_ROOT = Path(__file__).resolve().parent
PROC_DIR = PROJECT_ROOT / "data" / "processed"

st.set_page_config(
    page_title="Transaction Forecasting & Anomaly Monitor",
    layout="wide",
)


@st.cache_data
def load_dashboard_data() -> dict[str, pd.DataFrame]:
    return {
        "weekly": pd.read_parquet(PROC_DIR / "weekly_series.parquet"),
        "bt_total": pd.read_parquet(PROC_DIR / "backtest_total.parquet"),
        "bt_uk": pd.read_parquet(PROC_DIR / "backtest_uk_sales.parquet"),
        "bt_intl": pd.read_parquet(PROC_DIR / "backtest_intl_sales.parquet"),
        "metrics": pd.read_parquet(PROC_DIR / "model_metrics.parquet"),
        "future": pd.read_parquet(PROC_DIR / "future_forecast.parquet"),
    }


@st.cache_data
def load_top_anomalies() -> pd.DataFrame:
    con = duckdb.connect(":memory:")
    parquet_path = PROC_DIR / "transactions.parquet"
    return con.execute(
        f"""
        SELECT
            CAST(InvoiceDate AS DATE) AS tx_date,
            Invoice,
            StockCode,
            LEFT(Description, 34) AS item_desc,
            Country,
            Quantity,
            Price,
            ROUND(revenue, 2) AS revenue_gbp
        FROM read_parquet('{parquet_path}')
        WHERE revenue < -5000
        ORDER BY revenue ASC
        LIMIT 15
        """
    ).df()


def main() -> None:
    st.title("Transaction Revenue Forecasting & Segment Anomaly Monitor")
    st.caption(
        "UCI Online Retail II (1,033,036 net rows, 105 complete calendar weeks) | "
        "20-Week Expanding Out-of-Time Backtest"
    )

    data = load_dashboard_data()
    weekly = data["weekly"]
    future = data["future"]
    metrics_df = data["metrics"]

    # Sidebar controls
    segment = st.sidebar.selectbox(
        "Portfolio Segment",
        ["Total Portfolio", "United Kingdom", "International"],
    )
    show_snaive = st.sidebar.checkbox("Show Seasonal Naive (t-52)", value=True)
    show_ridge = st.sidebar.checkbox("Show Seasonal Ridge", value=True)

    seg_map = {
        "Total Portfolio": ("total_sales", data["bt_total"]),
        "United Kingdom": ("uk_sales", data["bt_uk"]),
        "International": ("intl_sales", data["bt_intl"]),
    }
    series_col, bt_df = seg_map[segment]

    # Top KPI strip
    ridge_m = compute_metrics(bt_df["actual"].values, bt_df["SeasonalRidge"].values)
    snaive_m = compute_metrics(bt_df["actual"].values, bt_df["SeasonalNaive"].values)
    naive_m = compute_metrics(bt_df["actual"].values, bt_df["Naive"].values)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Last Full Week Sales", f"£{weekly[series_col].iloc[-1]:,.0f}")
    c2.metric(
        "Seasonal Ridge WAPE (20w)",
        f"{ridge_m['WAPE_%']:.2f}%",
        delta=f"{ridge_m['WAPE_%'] - naive_m['WAPE_%']:.2f} pp vs Naive",
        delta_color="inverse",
    )
    c3.metric("Seasonal Naive WAPE (20w)", f"{snaive_m['WAPE_%']:.2f}%")
    if segment == "Total Portfolio":
        c4.metric("Next 4-Week Forecast", f"£{future['forecast'].sum():,.0f}")
    else:
        c4.metric("Seasonal Ridge MAE", f"£{ridge_m['MAE']:,.0f}")

    # Main forecast chart + metrics table
    col_chart, col_tbl = st.columns([1.65, 1.0])
    with col_chart:
        st.subheader(f"Actual vs. Out-of-Time Backtest — {segment}")
        fig, ax = plt.subplots(figsize=(9.5, 4.3))
        tail = weekly.tail(45)
        ax.plot(tail["week_start"], tail[series_col] / 1e3, color="#0F172A", lw=2, label="Actual")
        if show_snaive:
            ax.plot(
                bt_df["week_start"],
                bt_df["SeasonalNaive"] / 1e3,
                color="#94A3B8",
                linestyle="--",
                lw=1.6,
                label="Seasonal Naive (t-52)",
            )
        if show_ridge:
            ax.plot(
                bt_df["week_start"],
                bt_df["SeasonalRidge"] / 1e3,
                color="#2563EB",
                lw=2.1,
                label="Seasonal Ridge",
            )
        if segment == "Total Portfolio":
            ax.plot(
                future["week_start"],
                future["forecast"] / 1e3,
                color="#10B981",
                marker="o",
                lw=2,
                label="4-Week Forecast",
            )
            ax.fill_between(
                future["week_start"],
                future["lower_80"] / 1e3,
                future["upper_80"] / 1e3,
                color="#10B981",
                alpha=0.2,
                label="80% Interval",
            )
        ax.axvline(bt_df["week_start"].min(), color="gray", linestyle=":", label="20w Backtest Start")
        ax.set_ylabel("Weekly Gross Sales (£k)")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    with col_tbl:
        st.subheader("Backtest Error Metrics (20 Weeks)")
        if segment == "Total Portfolio":
            disp = metrics_df.copy()
        else:
            rows = []
            for m in ["Naive", "SeasonalNaive", "SeasonalRidge"]:
                rows.append({"Model": m, **compute_metrics(bt_df["actual"].values, bt_df[m].values)})
            disp = pd.DataFrame(rows).sort_values("WAPE_%")
        st.dataframe(
            disp.style.format(
                {"MAE": "£{:,.0f}", "RMSE": "£{:,.0f}", "WAPE_%": "{:.2f}%", "MAPE_%": "{:.2f}%", "Bias": "£{:,.0f}"}
            ),
            width="stretch",
            hide_index=True,
        )
        if segment == "Total Portfolio":
            st.caption("Next 4 Weeks (Seasonal Ridge + 80% Range):")
            f_disp = future.copy()
            f_disp["week_start"] = pd.to_datetime(f_disp["week_start"]).dt.strftime("%Y-%m-%d")
            st.dataframe(
                f_disp[["week_start", "forecast", "lower_80", "upper_80"]].style.format(
                    {"forecast": "£{:,.0f}", "lower_80": "£{:,.0f}", "upper_80": "£{:,.0f}"}
                ),
                width="stretch",
                hide_index=True,
            )

    # Bottom row: Cancellation Anomalies & Key Takeaways
    st.subheader("Flagged Cancellation & Accounting Adjustment Anomalies (Revenue < -£5,000)")
    st.dataframe(load_top_anomalies(), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
