-- Analytical SQL checks on UCI Online Retail II (~1M transactions via DuckDB)

-- 1. Portfolio overview & data quality flags
SELECT
    COUNT(*) AS total_rows,
    MIN(InvoiceDate) AS min_date,
    MAX(InvoiceDate) AS max_date,
    COUNT(DISTINCT Invoice) AS distinct_invoices,
    COUNT(DISTINCT CustomerID) AS distinct_customers,
    SUM(CASE WHEN CustomerID IS NULL THEN 1 ELSE 0 END) AS missing_customer_rows,
    SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) AS cancellation_rows,
    SUM(CASE WHEN Price <= 0 THEN 1 ELSE 0 END) AS non_positive_price_rows,
    ROUND(SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END), 2) AS gross_sales_gbp,
    ROUND(SUM(CASE WHEN is_cancellation THEN revenue ELSE 0 END), 2) AS cancelled_gbp,
    ROUND(SUM(revenue), 2) AS net_revenue_gbp
FROM transactions;

-- 2. Segment breakdown: UK vs International
SELECT
    CASE WHEN Country = 'United Kingdom' THEN 'United Kingdom' ELSE 'International' END AS region_segment,
    COUNT(*) AS line_items,
    COUNT(DISTINCT Invoice) AS invoices,
    ROUND(100.0 * SUM(CASE WHEN is_cancellation THEN 1 ELSE 0 END) / COUNT(*), 2) AS cancel_line_pct,
    ROUND(SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END), 2) AS gross_sales_gbp,
    ROUND(SUM(revenue), 2) AS net_revenue_gbp,
    ROUND(100.0 * SUM(revenue) / SUM(SUM(revenue)) OVER (), 2) AS net_rev_share_pct
FROM transactions
GROUP BY 1
ORDER BY net_revenue_gbp DESC;

-- 3. Top non-product / manual adjustment StockCodes (anomalies & fee rows)
SELECT
    StockCode,
    ANY_VALUE(Description) AS sample_desc,
    COUNT(*) AS n_rows,
    ROUND(SUM(revenue), 2) AS net_revenue_gbp
FROM transactions
WHERE StockCode IN ('POST', 'DOT', 'M', 'BANK CHARGES', 'B', 'AMAZONFEE', 'ADJUST', 'ADJUST2', 'CRUK', 'D', 'S')
GROUP BY StockCode
ORDER BY ABS(SUM(revenue)) DESC;

-- 4. Top 10 largest single cancelled / negative-revenue invoice lines (root cause of spikes)
SELECT
    CAST(InvoiceDate AS DATE) AS tx_date,
    Invoice,
    StockCode,
    LEFT(Description, 32) AS item_desc,
    Country,
    Quantity,
    Price,
    ROUND(revenue, 2) AS revenue_gbp
FROM transactions
WHERE revenue < -1000
ORDER BY revenue ASC
LIMIT 10;

-- 5. Weekly net & gross revenue series with Week-over-Week % change (LAG window function)
WITH weekly AS (
    SELECT
        DATE_TRUNC('week', InvoiceDate)::DATE AS week_start,
        COUNT(DISTINCT Invoice) AS n_invoices,
        COUNT(DISTINCT CustomerID) AS active_customers,
        ROUND(SUM(CASE WHEN NOT is_cancellation AND Quantity > 0 AND Price > 0 THEN revenue ELSE 0 END), 2) AS gross_sales_gbp,
        ROUND(ABS(SUM(CASE WHEN is_cancellation THEN revenue ELSE 0 END)), 2) AS cancelled_abs_gbp,
        ROUND(SUM(revenue), 2) AS net_revenue_gbp
    FROM transactions
    GROUP BY 1
)
SELECT
    week_start,
    n_invoices,
    active_customers,
    gross_sales_gbp,
    cancelled_abs_gbp,
    net_revenue_gbp,
    ROUND(100.0 * (net_revenue_gbp - LAG(net_revenue_gbp) OVER (ORDER BY week_start))
          / NULLIF(LAG(net_revenue_gbp) OVER (ORDER BY week_start), 0), 1) AS wow_pct
FROM weekly
ORDER BY week_start DESC
LIMIT 12;

-- 6. Customer segment concentration (Identified Customers by order frequency tier)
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
        WHEN valid_orders = 1 THEN '1_One-Time (1 order)'
        WHEN valid_orders BETWEEN 2 AND 4 THEN '2_Occasional (2-4 orders)'
        WHEN valid_orders BETWEEN 5 AND 11 THEN '3_Repeat (5-11 orders)'
        ELSE '4_Wholesale/VIP (12+ orders)'
    END AS customer_tier,
    COUNT(*) AS n_customers,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 2) AS cust_share_pct,
    ROUND(SUM(gross_spend), 2) AS total_gross_gbp,
    ROUND(100.0 * SUM(gross_spend) / SUM(SUM(gross_spend)) OVER (), 2) AS rev_share_pct
FROM cust_orders
GROUP BY 1
ORDER BY customer_tier;
