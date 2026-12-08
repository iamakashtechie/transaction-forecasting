# Stakeholder Insights Summary — Transaction Forecasting & Segment Risk

**Audience:** Operations, Treasury & Merchant Risk Leadership  
**Portfolio Reviewed:** 1,033,036 net transactions across 105 complete calendar weeks (`Dec 2009 – Nov 2011`), `£20.48M` gross sales (`£18.86M` net after `£1.46M` cancellations and accounting adjustments).

---

## 1. Key Findings
1. **Do not use one forecasting model across all regions:**
   - **United Kingdom (`84.78%` of net revenue):** Mature seasonal demand is best tracked by **Seasonal Naive (`14.43%` WAPE)**, beating both `Naive` (`17.84%`) and `SeasonalRidge` (`15.29%`).
   - **International (`15.22%` of net revenue):** Rapid year-over-year growth makes 52-week lags stale (`SeasonalNaive` `38.39%` WAPE, `-£6,603`/week bias). **Seasonal Ridge** cuts International error to **`30.03%` WAPE** (`-21.8%` MAE vs. Seasonal Naive; `-28.5%` vs. Naive).
2. **Revenue concentration drives weekly forecast volatility:**
   - Just **`13.56%`** of identified buyers (`806` VIP/Wholesale accounts with `12+` orders) generate **`62.07%`** of customer-tracked revenue (`£10.78M`).
   - Single-week bulk wholesale spikes (e.g., `2011-09-19` `+54.2%` WoW to `£328.9k`, followed by `-36.6%` to `£206.9k`) caused our largest lag-echo miss (`+71.1%`).
3. **Cancellations & ledger codes create false demand shocks:**
   - International orders cancel at **nearly double** the UK line rate (**`3.32%`** vs. **`1.72%`**).
   - Two anomalous weeks (`z > 2.5`)—`2010-12-06` (`£59.6k`) and `2011-01-17` (`£81.8k`, `z = 5.52`)—plus the partial final week `2011-12-09` were driven by single massive wholesale reversals (`-£77.2k` `C541433`, `-£168.5k` `C581484`) and non-product accounting entries (`AMAZONFEE -£221.5k`, `Adjust bad debt -£147.6k`).

---

## 2. Recommended Actions
1. **Deploy segmented forecasting:** Route **UK** weekly planning to **Seasonal Naive (`t - 52` lag, `14.43%` WAPE)** and **International** liquidity/inventory planning to **Seasonal Ridge (`30.03%` WAPE)**. Summing these two segment-specific forecasts improves total portfolio accuracy to **`12.61%` WAPE (`MAE = £30,316`, `RMSE = £42,517`)**, outperforming every global model (`14.30%` global Seasonal Ridge, `14.69%` Seasonal Naive, `18.27%` Naive).
2. **Separate VIP wholesale & operational closures from baseline forecasts:** Add an explicit **Christmas closure calendar flag** (zero-activity weeks `2009-12-28` and `2010-12-27`) and strip non-product accounting codes (`B`, `AMAZONFEE`, `BANK CHARGES`, `M`) before feeding demand models.
3. **Institute pre-dispatch hold/verification on high-value International & wholesale orders:** Targeting orders `> £5,000` (especially International where cancellation rates are `2×` UK) directly protects working capital against bulk reversals.
