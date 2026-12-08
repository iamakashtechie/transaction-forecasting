# Transaction Revenue Forecasting, Segment Analytics & Anomaly Monitor

End-to-end time-series forecasting and operational analytics pipeline on **1,033,036 net transactions** (`Dec 2009 – Dec 2011`), featuring DuckDB SQL cohort & cancellation auditing, 20-week expanding-window out-of-time backtesting, UK vs. International segment modelling, a live Streamlit dashboard, and a one-page stakeholder insights memo ([INSIGHTS.md](INSIGHTS.md)).

---

## 1. Business Problem & Validation Principles
- **Goal:** Forecast weekly transaction revenue 1–4 weeks ahead for cash-flow, inventory, and operations planning, while identifying which customer segments and cancellation anomalies drive forecast errors.
- **Why random splits are invalid here:** Randomly shuffling dates leaks future patterns and neighboring autocorrelated weeks into training. All models are evaluated strictly via **20-week expanding-window out-of-time backtesting** (`Jul–Nov 2011`), where week `t` is predicted using only observations `< t`.
- **Why WAPE alongside MAPE:** Because two Christmas closure weeks (`2009-12-28`, `2010-12-27`) have `£0.0` actual sales, `MAPE` explodes toward infinity when dividing by zero. **WAPE** (`sum(|Error|) / sum(|Actual|)`) stays well-defined across zero/low-volume segments.

---

## 2. Data Cleaning, DuckDB SQL Audit & Anomaly Findings
Ingested both sheets of UCI *Online Retail II* ([`src/prepare_data.py`](src/prepare_data.py)) and analyzed via [`sql/eda_queries.sql`](sql/eda_queries.sql) and [`src/eda.py`](src/eda.py):
- **Sheet overlap & partial week caught:** The two raw Excel sheets overlapped on Dec 1–9, 2010; dropping **`34,335` exact duplicates** left **`1,033,036` net rows** (`53,628` invoices, `5,942` identified customers, `235,151` guest rows with `CustomerID IS NULL`). Trimming the mid-week ending (`2011-12-09`) yielded **`105` complete calendar weeks** (`2009-11-30` → `2011-11-28`).
- **Accounting codes separated:** Non-product ledger entries (`AMAZONFEE -£221.5k`, `Adjust bad debt -£147.6k`, `Manual -£83.3k`, `BANK CHARGES -£35.5k`) were excluded from gross product sales so accounting write-offs do not look like demand drops.
- **Pareto concentration & channel split:**
  - **VIP/Wholesale (`12+` orders):** **`13.56%`** of identified customers generate **`62.07%`** (`£10.78M`) of customer-tracked revenue.
  - **United Kingdom (`84.78%` net revenue):** `1.72%` cancellation line rate vs. **International (`15.22%` net revenue)** at **`3.32%`** (`~2×` higher).
- **Cancellation spikes (`z > 2.5`):** `2010-12-06` (`£59.6k`) and `2011-01-17` (`£81.8k`, `z = 5.52`, driven by single bulk cancellation `C541433` for `-£77,183.60`), plus `C581484` (`-£168,469.60`) in the partial Dec 2011 week.
- **Diagnostics:** ADF stationarity test on weekly product gross sales gave `stat = -4.049, p = 0.0012` (`5% crit = -2.890`). Almost zero Saturday trading (`1` Saturday across 2 years).

![Weekly Revenue and Cancellations](reports/figures/eda_weekly_revenue_and_cancellations.png)
![Seasonal Decomposition](reports/figures/eda_seasonal_decomposition.png)
![Segments and Day of Week](reports/figures/eda_segments_and_dayofweek.png)

---

## 3. Out-of-Time Forecasting Results (`20`-Week Expanding Backtest)
Implemented in [`src/forecasting.py`](src/forecasting.py) using strictly causal features (`lag_1`, `lag_2`, `lag_4`, `roll4_mean`, `lag_52`, and `52`-week `sin/cos` Fourier seasonality):

### Total Portfolio Weekly Product Sales (`Jul–Nov 2011`)
| Model | MAE (£) | RMSE (£) | WAPE (%) | MAPE (%) | Bias (£) |
|---|---|---|---|---|---|
| **SeasonalRidge** *(causal lags + Fourier)* | **`£34,374`** | `£49,850` | **`14.30%`** | `14.77%` | **`-£5,147`** |
| **SeasonalGBR** *(Gradient Boosting)* | `£35,018` | `£48,187` | `14.56%` | **`13.61%`** | `-£14,032` |
| **SeasonalNaive** *(t - 52 weeks)* | `£35,332` | **`£46,059`** | `14.69%` | `15.59%` | `-£14,382` |
| **MA4** *(4-week moving avg)* | `£36,984` | `£53,214` | `15.38%` | `13.82%` | `-£22,662` |
| **DampedETS** *(Exponential Smoothing)* | `£40,913` | `£53,095` | `17.01%` | `16.15%` | `-£11,107` |
| **Naive** *(t - 1 week)* | `£43,928` | `£57,345` | `18.27%` | `17.74%` | `-£8,850` |

### Segment Backtest & Root-Cause Error Deep-Dive
| Segment | Model | MAE (£) | RMSE (£) | WAPE (%) | Bias (£) |
|---|---|---|---|---|---|
| **United Kingdom** | Naive | `£36,247` | `£46,800` | `17.84%` | `-£8,330` |
| **United Kingdom** | **SeasonalNaive** | **`£29,319`** | **`£38,581`** | **`14.43%`** | `-£7,779` |
| **United Kingdom** | SeasonalRidge | `£31,076` | `£40,102` | `15.29%` | **`-£5,641`** |
| **International** | Naive | `£15,639` | `£18,955` | `42.00%` | **`-£520`** |
| **International** | SeasonalNaive | `£14,297` | `£17,034` | `38.39%` | `-£6,603` |
| **International** | **SeasonalRidge** | **`£11,184`** | **`£14,203`** | **`30.03%`** | `-£3,743` |

- **Why a segmented strategy beats one global model:** Mature UK demand follows a tight annual calendar (`SeasonalNaive` wins at `14.43%` WAPE), whereas growing International demand makes `t-52` under-predict (`Bias = -£6,603`), so `SeasonalRidge` cuts International MAE by **`21.8%`** vs. `SeasonalNaive` (`-28.5%` vs. `Naive`). Summing `UK SeasonalNaive + International SeasonalRidge` drops total portfolio error to **`12.61%` WAPE (`MAE = £30,316`, `RMSE = £42,517`, `MAPE = 12.56%`)**—beating every unsegmented global model (global `SeasonalRidge` only beat `SeasonalNaive` by `0.39 pp` WAPE while losing on RMSE `£49.9k` vs. `£46.1k`).
- **Root cause of biggest misses:** Bulk wholesale spikes (e.g., `2011-09-19` `£328.9k` followed by `2011-09-26` `£206.9k`) cause `lag_1` in `SeasonalRidge` to echo the spike and overshoot by `+71.1%` the next week.

![Forecast Backtest Comparison](reports/figures/forecast_backtest_comparison.png)
![Model Errors Comparison](reports/figures/forecast_model_errors.png)

---

## 4. Streamlit Dashboard & Stakeholder Insights
- Run [`app.py`](app.py) locally to filter between **Total Portfolio**, **United Kingdom**, and **International**, inspect backtest metrics, view the 4-week forecast (`£285.8k → £226.2k → £141.5k → £75.5k` with 80% prediction bands), and drill into flagged cancellations (`revenue < -£5,000`).
- Business recommendations and action items are summarized in [`INSIGHTS.md`](INSIGHTS.md).

---

## 5. Assumptions, Limitations & Next Steps
- **No explicit holiday closure indicator:** Because there are only `105` weeks (`< 2` full 52-week cycles), `ExponentialSmoothing` cannot fit `seasonal_periods=52` heuristically, and Fourier `SeasonalRidge` tapers smoothly in December (`£75.5k` for `2011-12-26`) rather than predicting exact `£0` for warehouse shutdown week.
- **1-step expanding vs. direct multi-step backtest:** The 20-week backtest evaluates 1-week-ahead accuracy; the 4-week forward forecast uses recursive predictions with intervals scaled by `sqrt(horizon) * residual_std`, assuming homoscedastic errors.
- **Small post-lag sample & window caveats:** Dropping the initial `52` weeks needed for `lag_52` leaves `33` to `52` training rows per expanding step (`9` features—tight for `GradientBoostingRegressor`), and the `Jul–Nov 2011` backtest contains no `£0` Christmas closure weeks. In addition, `2009-11-30` is a 6-day opening week (data starts Tue `2009-12-01`).
- **Next steps:** Add a UK bank-holiday/closure indicator, forecast VIP vs. Retail orders in separate models, and switch from recursive 1-step lags to direct `h`-step models for 4-week-ahead horizons.

---

## 6. How to Reproduce (100% Free Local Stack)
```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# Download public UCI Online Retail II dataset into data/raw/
curl -L "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip" -o data/raw/online_retail_ii.zip
unzip -o data/raw/online_retail_ii.zip -d data/raw/

.venv/bin/python src/prepare_data.py
.venv/bin/python src/eda.py
.venv/bin/python -m src.forecasting
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/streamlit run app.py
```
