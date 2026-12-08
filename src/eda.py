"""Step 2: DuckDB SQL analysis, anomaly audit, stationarity/decomposition, and EDA charts."""

from pathlib import Path
import duckdb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PARQUET_PATH = PROJECT_ROOT / "data" / "processed" / "transactions.parquet"
SQL_PATH = PROJECT_ROOT / "sql" / "eda_queries.sql"
FIG_DIR = PROJECT_ROOT / "reports" / "figures"

NON_PRODUCT_CODES = ("POST", "DOT", "M", "BANK CHARGES", "B", "AMAZONFEE", "ADJUST", "ADJUST2", "CRUK", "D", "S")


def run_sql_checks(con: duckdb.DuckDBPyConnection) -> None:
    raw_sql = SQL_PATH.read_text()
    blocks = [b.strip() for b in raw_sql.split(";") if b.strip()]
    for i, query in enumerate(blocks, start=1):
        first_line = query.splitlines()[0]
        print(f"\n--- SQL Check {i}: {first_line} ---")
        print(con.execute(query).df().to_string(index=False))


def analyze_weekly_series(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build weekly product-revenue series (excluding accounting codes and partial edge weeks)."""
    weekly = con.execute(
        """
        SELECT
            DATE_TRUNC('week', InvoiceDate)::DATE AS week_start,
            COUNT(DISTINCT CAST(InvoiceDate AS DATE)) AS active_days,
            COUNT(DISTINCT Invoice) AS n_invoices,
            SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END) AS gross_sales,
            ABS(SUM(CASE WHEN is_cancellation THEN revenue ELSE 0 END)) AS cancelled_abs,
            SUM(revenue) AS net_revenue,
            SUM(CASE WHEN StockCode NOT IN ('POST','DOT','M','BANK CHARGES','B','AMAZONFEE','ADJUST','ADJUST2','CRUK','D','S')
                      AND NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END) AS product_gross_sales
        FROM transactions
        GROUP BY 1
        ORDER BY 1
        """
    ).df()
    weekly["week_start"] = pd.to_datetime(weekly["week_start"])

    print("\n=== WEEKLY BOUNDARY CHECK (PARTIAL WEEKS) ===")
    print("First 2 weeks:\n", weekly[["week_start", "active_days", "n_invoices", "product_gross_sales"]].head(2).to_string(index=False))
    print("Last 2 weeks:\n", weekly[["week_start", "active_days", "n_invoices", "product_gross_sales"]].tail(2).to_string(index=False))

    # Keep complete weeks (exclude final partial week ending 2011-12-09; keep full 7-day calendar weeks)
    full_weeks = weekly[weekly["week_start"] < pd.Timestamp("2011-12-05")].copy()
    # Reindex to complete Monday-based weekly calendar (check if Christmas closure week is 0!)
    full_idx = pd.date_range(full_weeks["week_start"].min(), full_weeks["week_start"].max(), freq="W-MON")
    full_weeks = full_weeks.set_index("week_start").reindex(full_idx).fillna(0.0)
    full_weeks.index.name = "week_start"

    zero_weeks = full_weeks[full_weeks["product_gross_sales"] == 0]
    print(f"\nComplete calendar weeks: {len(full_weeks)} ({full_weeks.index.min().date()} -> {full_weeks.index.max().date()})")
    print(f"Zero-activity weeks (holiday closures): {len(zero_weeks)}")
    if len(zero_weeks) > 0:
        print(zero_weeks[["active_days", "n_invoices", "product_gross_sales"]])

    # ADF stationarity test on weekly product_gross_sales
    adf_stat, adf_p, _, _, crit, _ = adfuller(full_weeks["product_gross_sales"])
    print("\n=== TIME-SERIES DIAGNOSTICS ===")
    print(f"ADF Test (weekly product gross sales): stat={adf_stat:.3f}, p={adf_p:.4f}, 5% crit={crit['5%']:.3f}")

    # Flag anomalous cancellation spikes (z-score > 2.5 on cancelled_abs)
    c_mean = full_weeks["cancelled_abs"].mean()
    c_std = full_weeks["cancelled_abs"].std()
    full_weeks["cancel_z"] = (full_weeks["cancelled_abs"] - c_mean) / max(c_std, 1e-6)
    anomalies = full_weeks[full_weeks["cancel_z"] > 2.5][["n_invoices", "product_gross_sales", "cancelled_abs", "cancel_z"]]
    print(f"Anomalous cancellation weeks (z > 2.5): {len(anomalies)}")
    if len(anomalies) > 0:
        print(anomalies.round(2).to_string())

    # Day-of-week pattern
    dow = con.execute(
        """
        SELECT
            DAYOFWEEK(InvoiceDate) AS dow_num,
            DAYNAME(InvoiceDate) AS day_name,
            COUNT(DISTINCT CAST(InvoiceDate AS DATE)) AS n_days,
            ROUND(SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END)
                  / COUNT(DISTINCT CAST(InvoiceDate AS DATE)), 2) AS avg_daily_gross_gbp
        FROM transactions
        GROUP BY 1, 2
        ORDER BY 1
        """
    ).df()
    print("\n=== DAY-OF-WEEK PATTERN ===")
    print(dow.to_string(index=False))

    return full_weeks, dow


def make_eda_plots(full_weeks: pd.DataFrame, dow: pd.DataFrame, con: duckdb.DuckDBPyConnection) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Weekly Gross Product Sales vs Cancellations
    fig, axes = plt.subplots(2, 1, figsize=(12, 6.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]})
    axes[0].plot(full_weeks.index, full_weeks["product_gross_sales"] / 1e3, color="#2563EB", lw=2, label="Product Gross Sales")
    axes[0].plot(full_weeks.index, full_weeks["net_revenue"] / 1e3, color="#10B981", lw=1.4, alpha=0.8, label="Net Revenue (incl. fees/returns)")
    axes[0].set_title(f"Weekly Transaction Revenue ({len(full_weeks)} Full Weeks: Dec 2009 - Nov 2011)")
    axes[0].set_ylabel("GBP (Thousands)")
    axes[0].legend()

    axes[1].bar(full_weeks.index, full_weeks["cancelled_abs"] / 1e3, width=5, color="#EF4444", alpha=0.85, label="Cancelled/Returned Value")
    anom = full_weeks[full_weeks["cancel_z"] > 2.5]
    if len(anom) > 0:
        axes[1].scatter(anom.index, anom["cancelled_abs"] / 1e3 + 8, color="black", marker="v", zorder=5, label="Anomaly (z > 2.5)")
    axes[1].set_ylabel("Cancellations (£k)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_weekly_revenue_and_cancellations.png", dpi=150)
    plt.close()

    # 2. Additive Seasonal Decomposition (period=52 weeks)
    decomp = seasonal_decompose(full_weeks["product_gross_sales"] / 1e3, model="additive", period=52)
    fig = decomp.plot()
    fig.set_size_inches(11, 7)
    fig.suptitle("Weekly Product Sales Decomposition (Period = 52 Weeks)", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_seasonal_decomposition.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 3. Day-of-Week & Customer Tier Concentration
    tiers = con.execute(
        """
        WITH cust_orders AS (
            SELECT
                CustomerID,
                COUNT(DISTINCT CASE WHEN NOT is_cancellation THEN Invoice END) AS valid_orders,
                SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END) AS gross_spend
            FROM transactions
            WHERE CustomerID IS NOT NULL
            GROUP BY CustomerID
        )
        SELECT
            CASE
                WHEN valid_orders = 1 THEN '1 Order'
                WHEN valid_orders BETWEEN 2 AND 4 THEN '2-4 Orders'
                WHEN valid_orders BETWEEN 5 AND 11 THEN '5-11 Orders'
                ELSE '12+ (VIP/Wholesale)'
            END AS tier,
            ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS cust_pct,
            ROUND(100.0 * SUM(gross_spend) / SUM(SUM(gross_spend)) OVER (), 1) AS rev_pct
        FROM cust_orders
        GROUP BY 1
        ORDER BY MIN(valid_orders)
        """
    ).df()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].bar(dow["day_name"].str[:3], dow["avg_daily_gross_gbp"] / 1e3, color="#0EA5E9")
    axes[0].set_title("Average Daily Gross Revenue by Day of Week (No Saturday Orders)")
    axes[0].set_ylabel("Avg Daily Sales (£k)")

    x = np.arange(len(tiers))
    w = 0.36
    axes[1].bar(x - w / 2, tiers["cust_pct"], width=w, label="% of Customers", color="#94A3B8")
    axes[1].bar(x + w / 2, tiers["rev_pct"], width=w, label="% of Revenue", color="#F59E0B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(tiers["tier"], fontsize=9)
    axes[1].set_title("Customer Frequency Concentration (Pareto Effect)")
    axes[1].set_ylabel("Share (%)")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "eda_segments_and_dayofweek.png", dpi=150)
    plt.close()
    print(f"\nSaved 3 EDA figures to {FIG_DIR}")


def main() -> None:
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE VIEW transactions AS SELECT * FROM read_parquet('{PARQUET_PATH}')")
    run_sql_checks(con)
    full_weeks, dow = analyze_weekly_series(con)
    make_eda_plots(full_weeks, dow, con)


if __name__ == "__main__":
    main()
