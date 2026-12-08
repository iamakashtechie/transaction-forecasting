# Learning Log — Transaction & Revenue Forecasting (Project 2)

Tracks forecasting concepts, SQL/segmentation patterns, and interview takeaways.

---

## Step 1: Time-Series Problem Framing & Forecasting Metrics (Dec 8, 2026)

### Plain-English Concepts
- **Why Random Split Causes Leakage in Time Series:** Shuffling dates puts Tuesday's and Thursday's transactions in training while testing on Wednesday—letting the model peek at the future. Time series must always train on the **past** and validate on the **future** (out-of-time split or expanding-window backtest).
- **Naive & Seasonal Naive Baselines:**
  - *Naive:* Next week's forecast = this week's actual (`ŷ_t = y_{t-1}`).
  - *Seasonal Naive:* Next week's forecast = the same week one seasonal cycle ago (e.g., `y_{t-52}` for weekly yearly seasonality, or `y_{t-7}` for daily day-of-week). If a fancy ML/statistical model can't beat Seasonal Naive, don't deploy it.
- **MAE (Mean Absolute Error):** Average `|Actual - Forecast|` in real currency/units—easy for business stakeholders to read because every unit error is weighted equally.
- **RMSE (Root Mean Squared Error):** Squares errors before averaging and taking square root—penalizes **large error spikes** much more heavily than MAE.
- **MAPE vs. WAPE:**
  - *MAPE (Mean Absolute Percentage Error):* Average `|Actual - Forecast| / |Actual|`. Explodes toward infinity if a day/segment has tiny or zero sales (`Actual ~ 0`).
  - *WAPE (Weighted Absolute Percentage Error):* `sum(|Actual - Forecast|) / sum(|Actual|)` — weights errors by revenue volume and stays stable when small segments drop near zero.
- **Trend vs. Seasonality:** *Trend* is long-term direction (growing/shrinking); *Seasonality* is predictable repeating cycles (weekend dips, Q4 festive surges).
- **Autocorrelation Leakage (Time Series):** Adjacent dates are strongly correlated (today looks like yesterday). Random splitting leaks neighboring dates into training instead of testing genuine future horizon accuracy.

---

## Step 2: SQL Audit, Anomalies & Time-Series Diagnostics

### Concepts Covered
- **Duplicate Overlap & Partial-Period Traps:** Combining multi-sheet exports often duplicates boundary days (`34,335` rows overlapped Dec 1–9, 2010), and ending mid-week (`2011-12-09` Friday 12:50 PM) creates fake spikes/drops if not trimmed to full calendar weeks.
- **Separating Accounting Adjustments from Product Demand:** Non-product ledger rows (`AMAZONFEE`, `Adjust bad debt`, `Manual`, `BANK CHARGES`) distort demand forecasts unless filtered out of product gross sales.
- **Seasonal Decomposition (`Trend + Seasonal + Residual`):** Splits a time series into slow long-term direction (*Trend*), repeating calendar cycle (*Seasonal*, period=52 weeks), and leftover unexplained noise/shocks (*Residual*).
- **ADF (Augmented Dickey-Fuller) Stationarity Test:** Statistical test whose null hypothesis is "the series has a unit root (non-stationary / drifting mean)." `stat = -4.049, p = 0.0012` rejects the null, meaning weekly sales oscillate around a stable/mean-reverting level rather than a random walk.
- **Z-Score Anomaly Detection (`z = (x - mean) / std`):** Flags extreme weeks >2.5 standard deviations above normal (`2010-12-06` `z=3.77`, `2011-01-17` `z=5.52` caused by a single `£77.2k` bulk jar cancellation).
- **Why `WAPE` Beats `MAPE` Here:** Two holiday closure weeks (`2009-12-28`, `2010-12-27`) have `£0.0` actual sales—`MAPE` divides by `0` and explodes, whereas `WAPE` (`sum(|err|) / sum(actual)`) stays finite.

---

## Step 3: Expanding Backtests, Causal Lags & Segment Forecasting

### Concepts Covered
- **Expanding-Window Backtest:** At each test week `t`, train strictly on weeks `0..t-1`, predict `t`, then roll forward—simulates real weekly forecasting across multiple seasons instead of trusting one cutoff.
- **Causal Lag & Fourier Features:** Only information known *before* week `t` (`lag_1`, `lag_4`, `roll4_mean`, `lag_52`, and `sin/cos(2*pi*week/52)` calendar cycles) enters Ridge/GBR—never future values.
- **Why Simple Baselines Can Beat Complex ML in Mature Segments:** In UK (`14.43%` WAPE for `SeasonalNaive` vs `15.29%` for `SeasonalRidge`), `lag_1` overreacts to one-off wholesale order spikes (`+54%` week followed by `-37%` week), causing a `71%` overshoot next week. In growing International demand, `SeasonalNaive` lags growth (`-28.5%` higher MAE), so `SeasonalRidge` wins clearly (`30.03%` vs `38.39%` WAPE).
- **Forecast Uncertainty Intervals:** Expanding backtest residual standard deviation (`sigma`) grows roughly with `sqrt(horizon)` over multi-week predictions, giving stakeholders an 80% planning range rather than a false single point.



