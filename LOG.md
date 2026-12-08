# Project Log — Transaction & Revenue Forecasting + Segment Insights

> **Format:** Latest entries at the top, oldest at the bottom.

---

## [2026-12-08 17:55 IST] Step 4 Final Verification — Audit Fixes, Segmented Blend & Clean Streamlit Run
- Resolved all methodology & leakage review items across `src/forecasting.py`, `app.py`, `INSIGHTS.md`, `README.md`, `tests/test_forecasting.py`, and `LOG.md`:
  - Computed exact segmented blend (`UK SeasonalNaive (t-52) + International SeasonalRidge`) in `src/forecasting.py`: **`WAPE = 12.61%`**, **`MAE = £30,315.85`**, **`RMSE = £42,516.58`**, **`MAPE = 12.56%`**—outperforming every unsegmented global model (`14.30%` global Ridge, `14.69%` SeasonalNaive, `18.27%` Naive).
  - Updated `INSIGHTS.md` and `README.md` with exact segmented numbers and `33–52`-row post-lag sample caveats.
  - Replaced all remaining `use_container_width=True` calls in `app.py` with `width="stretch"` and standardized segment names (`United Kingdom`, `International`).
  - Added `test_expanding_backtest_returns_exact_horizon_without_nans` to `tests/test_forecasting.py` (`3/3` tests passed in `0.910s`).
  - Re-ran `Streamlit AppTest`: `4` metrics, `3` dataframes, `0` exceptions, `0` deprecation warnings.

---

## [2026-12-08 17:53 IST] Step 3 — Out-of-Time Forecasting & Segment Error Deep-Dive Completed
- Built `src/forecasting.py`: ran a 20-week expanding-window 1-step-ahead backtest (`Jul–Nov 2011`) across 6 models using strictly causal lag/Fourier features (`< t`), plus segment backtests and a 4-week forward forecast (`data/processed/*.parquet` + 2 plots saved).
- **Total Weekly Sales Backtest (`20` weeks):**
  - `SeasonalRidge`: `MAE = £34,374.37`, `RMSE = £49,850.24`, `WAPE = 14.30%`, `MAPE = 14.77%`, `Bias = -£5,147.05` (**-21.7% relative WAPE vs Naive `18.27%`**).
  - `SeasonalGBR`: `MAE = £35,017.90`, `RMSE = £48,186.81`, `WAPE = 14.56%`, `MAPE = 13.61%`.
  - `SeasonalNaive (t-52)`: `MAE = £35,331.75`, `RMSE = £46,059.06`, `WAPE = 14.69%`, `MAPE = 15.59%`.
  - `MA4`: `WAPE = 15.38%` | `DampedETS`: `WAPE = 17.01%` | `Naive`: `WAPE = 18.27%` (`MAE = £43,927.90`).
- **Segment Finding:** In `United Kingdom` (`84.78%` revenue), `SeasonalNaive` (`14.43%` WAPE) beat `SeasonalRidge` (`15.29%`) and `Naive` (`17.84%`). In `International` (`15.22%` revenue), `SeasonalRidge` (`30.03%` WAPE, `MAE = £11,184`) beat `SeasonalNaive` (`38.39%`) and `Naive` (`42.00%`) by **-28.5% MAE**.
- **Error Root Cause:** Biggest errors (`2011-09-26` `+71.1%`, `2011-10-10` `+43.2%`) happen right after sharp `±40–54%` wholesale order spikes (`2011-09-19` `£328.9k` → `2011-09-26` `£206.9k`), where `lag_1` echoes the prior week's bulk order.
- **Next:** Step 4 — Streamlit dashboard (`app.py`), unit tests, 1-page `INSIGHTS.md`, `README.md`, and final methodology review.

---

## [2026-12-08 17:44 IST] Step 2 — Ingestion, DuckDB SQL Audit & Time-Series EDA Completed
- `src/prepare_data.py` parsed both Excel sheets (`525,461` + `541,910` = `1,067,371` rows), caught the Dec 1–9, 2010 sheet overlap, dropped `34,335` exact duplicates, and saved `1,033,036` net rows to `data/processed/transactions.parquet` (`8.3 MB`).
- Executed 6 DuckDB SQL queries (`sql/eda_queries.sql`) + `src/eda.py`:
  - **Portfolio:** `53,628` invoices, `5,942` identified customers (`235,151` guest rows with NULL `CustomerID`), `19,104` cancellation lines (`-£1,462,050.61`), `£20,476,260.45` gross sales, `£18,855,533.70` net revenue.
  - **Segments:** UK = `84.78%` net revenue (`1.72%` cancel rate); International = `15.22%` (`3.32%` cancel rate, nearly 2× UK). VIP/Wholesale (`12+` orders, `13.56%` of customers) generate **`62.07%`** of customer-tracked revenue.
  - **Root-cause anomalies:** Non-product fee/bad-debt codes (`AMAZONFEE -£221.5k`, `B -£147.6k`, `M -£83.3k`, `BANK CHARGES -£35.5k`) and massive bulk cancellations (`2011-01-18` `C541433` `-£77.2k`, driving `z=5.52` anomaly week; `2011-12-09` `C581484` `-£168.5k` in partial final week).
  - **Time-series structure:** `105` complete calendar weeks (`2009-11-30` → `2011-11-28`, excluding partial `2011-12-05` week), including **2 zero-revenue Christmas closure weeks** (`2009-12-28`, `2010-12-27`), essentially zero Saturday orders (`1` Saturday in 2 years), and ADF stationarity `stat = -4.049, p = 0.0012`.
- Saved 3 EDA figures to `reports/figures/`.
- **Next:** Step 3 — Out-of-time validation & forecasting benchmark (Naive, Seasonal Naive, Rolling Average, Holt-Winters ETS, and Lagged Ridge/GBR) on total weekly demand + UK vs International segments.

---

## [2026-12-08 17:38 IST] Step 2 Started — Environment Setup & Raw Dataset Download
- Explained why random `train_test_split` / `StratifiedKFold` breaks time series (future leakage + temporal autocorrelation across adjacent days).
- Creating Project 2 Python 3.12 `.venv` (`statsmodels`, `streamlit`, `duckdb`, `pandas`, `scikit-learn`, `openpyxl`) and downloading UCI *Online Retail II*.

---

## [2026-12-08 17:17 IST] Step 1 — Project Initialization & Problem/Metric Framing
- Created `transaction-forecasting/` directory layout (`data/`, `sql/`, `src/`, `notebooks/`, `reports/figures/`, `tests/`).
- Proposed dataset: free public **UCI Online Retail II** (`~1.06M` transaction rows across Dec 2009–Dec 2011, 2 full years enabling seasonal baselines and out-of-time backtesting).
- Proposed metrics: **MAE** (Mean Absolute Error), **RMSE** (Root Mean Squared Error), **MAPE / WAPE** (Weighted Absolute Percentage Error), evaluated strictly via **time-based out-of-time validation** (never random splits).
- Stack constraint: 100% free local tools (`uv`, Python 3.12, `duckdb`, `pandas`, `statsmodels`, `scikit-learn`, `streamlit`, `matplotlib`).
- **Next:** User confirmation of Step 1 framing, then install `statsmodels` + `streamlit` and download/explore the dataset in Step 2 (SQL + Time-Series EDA).
