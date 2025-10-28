# Trader Behavior Insights — Fear & Greed vs Performance (Hyperliquid)

This repository contains a **complete, reproducible analysis pipeline** to explore the relationship between **Bitcoin market sentiment** (Fear/Greed) and **trader performance** (from Hyperliquid historical executions).

> **Deliverables included**: Jupyter Notebook, Python script, HTML report template, email draft, and packaging ready for GitHub/portfolio submission.

---

## 📦 Folder Structure

```
trader-behavior-insights/
├─ data/                  # Put your CSVs here
│  ├─ hyperliquid_trades.csv
│  └─ fear_greed.csv
├─ notebooks/
│  └─ trader_behavior_insights.ipynb
├─ scripts/
│  └─ analysis.py
├─ docs/
│  ├─ report.html
│  └─ email_draft.txt
├─ requirements.txt
└─ README.md
```

## 📥 Getting the Data

Download both files from the provided links and **export as CSV** if needed:

- **Hyperliquid Trades**: `hyperliquid_trades.csv`  
  Required columns (case-insensitive): `account, symbol, execution_price, size, side, time, start_position, event, closedPnL, leverage`
- **Fear & Greed Index**: `fear_greed.csv`  
  Required columns: `Date, Classification` (values like `Fear`, `Greed`, `Neutral` are fine; will be normalized)

**Place both CSVs into the `data/` folder using these exact filenames.**

> If your files use different column names, open `scripts/analysis.py` and update the `COLUMN_ALIASES` mapping.

## ▶️ How to Run

1. **Install dependencies** (ideally in a fresh virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the notebook**:
   ```bash
   jupyter lab
   ```
   Open `notebooks/trader_behavior_insights.ipynb` and run all cells.

   **or** run the Python script headlessly:
   ```bash
   python scripts/analysis.py
   ```

   This will produce:
   - Cleaned datasets
   - Aggregations & statistical tests
   - Plots saved under `docs/figures/`
   - A lightweight HTML report at `docs/report.html`

## 📊 What the Analysis Does

- **Data cleaning**: schema checks, timestamps to UTC date, side normalization (buy/sell/long/short), numeric casting
- **Feature engineering**: trade PnL normalization, notional, leverage buckets, holding time (if inferrable), trade direction vs market move alignment (optional if price history is added later)
- **Sentiment join**: map each trade's execution date to the corresponding **Fear/Greed** classification
- **Exploratory analysis**:
  - Which **sentiment regimes** see **higher average PnL**?
  - Distribution of **win-rate**, **avg PnL**, **Sharpe-like ratios** per sentiment
  - Are **shorts** more profitable during **Fear**, and **longs** during **Greed**?
  - Does **leverage** help/hurt by regime?
- **Significance testing**: t-tests / MWU tests for differences between regimes; simple effect sizes
- **Modeling (lightweight)**: baseline logistic regression to predict **positive PnL** using features (side, leverage, size, symbol, regime)
- **Actionable insights**: turn EDA into rules of thumb and guardrails for strategy design

## 🧪 Reproducibility & Assumptions

- Timezone assumptions: Hyperliquid `time` is parsed as UTC by default (configure in `analysis.py`).
- The Fear/Greed index is mapped by **calendar date**; if multiple per day, the latest is used.
- Closed PnL sign conventions are preserved; casting errors are coerced and logged.

## 📬 Apply

Use the **email template** at `docs/email_draft.txt` and attach either the GitHub repo link or a zipped export of this folder.

**Subject**: `Junior Data Scientist – Trader Behavior Insights`

Recipients: `saami@bajarangs.com, nagasai@bajarangs.com, chetan@bajarangs.com`  
CC: `sonika@primetrade.ai`

---

## 🧷 Notes

- Add more price context and market structure data later for richer features (e.g., BTC daily returns).
- Extend to per-account cohorts and persistence of behavior across regimes.
- Consider cross-validation and calibration plots for classification stability.

---

© 2025 — MIT License
