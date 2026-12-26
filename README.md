# Margin Leak Scan

A small demo of finding margin leakage in B2B sales data from a single CSV export. All data is synthetic and the company ("Rheinwerk Armaturen GmbH") is fictional. The leaks are planted on purpose, so the scan can be scored against known answers.

What it does
- Data-quality checks before any number is shown (duplicates, missing costs, negative quantities, 10x prices)
- Price corridor: learns the normal discount per customer segment and order size (median of the baseline year), flags discounts more than 1.5 points above it
- Quote-to-invoice gap: customers invoiced below their quote, with robust baseline noise (median and MAD), grouped by sales rep
- Discount creep: customers whose discount drifts up quarter after quarter
- Price check: the same corridor used forward. A sales rep checks a quote before it leaves: `python margin_leak_demo.py --check CUSTOMER PRODUCT QTY [QUOTED_PRICE]`. Backtest on the last quarter: all lines of the 10 planted creep customers are flagged, about 3% of normal customers' lines.
- Cost pass-through lag, euro sizing, and an evidence packet (the receipt) for every finding
- Self-check against the planted leaks: 13 of 14 gap customers found, 10 of 10 creep customers, no false alarms

Plain statistics, no machine-learning model, so every flag can be explained. On real data there is no answer key: each flag is a question for the sales team, not a verdict. A prediction model (expected price from customer, product, volume and cost) is a natural next step.

Run
```
pip install pandas numpy matplotlib
python margin_leak_demo.py
```
Outputs: `margin_scan_report.html` (self-contained report), `findings_*.csv/json`, `summary.json`, `synthetic_invoices.csv`.
