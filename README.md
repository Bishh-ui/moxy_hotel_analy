# 🏨 Moxy Hotel Kathmandu — Profit & Growth Intelligence System

> Data-driven revenue optimisation, guest analytics, predictive demand, and
> hidden business opportunity discovery for **Moxy Hotel Kathmandu**.

---

## Project Overview

This system analyses every critical dimension of hotel performance and surfaces
actionable recommendations to grow profit and improve guest experience:

| Module | What it answers |
|--------|----------------|
| **Revenue Intelligence** | Where is revenue leaking? Which room types and channels drive the most net revenue? |
| **Guest Intelligence** | Who are our most valuable guests? What drives repeat visits and high spend? |
| **Demand Forecasting** | What will occupancy look like in the next 90 days? When should we raise rates? |
| **Marketing Intelligence** | Which channels give the best ROAS? How much commission are we over-paying? |
| **F&B Intelligence** | Which menu items are Stars vs Dogs? What is our gross margin by category? |
| **Operations Intelligence** | Where are costs rising fastest? What is our CPOR vs industry benchmarks? |
| **NLP Sentiment Analysis** | What do guests actually say about us? Which topics drive negative reviews? |

---

## Technology Stack

| Technology | Purpose |
|-----------|---------|
| Python | Data cleaning, analytics, machine learning |
| SQL (pandas) | Extract and query business records |
| Pandas | Data transformation and feature engineering |
| Scikit-learn | Clustering (KMeans), LDA topic modelling, baseline models |
| XGBoost / LightGBM | Demand forecasting (occupancy prediction) |
| Matplotlib | All charts and visualisations |
| NLP / Rule-based | Review sentiment scoring and topic tagging |
| GitHub | Version control and documentation |

---

## Project Structure

```
moxy/
├── app.py                        ← Main orchestrator (run this)
├── requirements.txt
├── README.md
│
├── modules/
│   ├── __init__.py
│   ├── data_generator.py         ← Synthetic hotel data generation
│   ├── data_cleaner.py           ← Cleaning, validation, feature engineering
│   ├── revenue_intelligence.py   ← RevPAR, ADR, channel & room-type analysis
│   ├── guest_intelligence.py     ← RFM segmentation, loyalty, nationality
│   ├── demand_forecasting.py     ← XGBoost/LightGBM 90-day occupancy forecast
│   ├── marketing_intelligence.py ← ROAS, booking window, OTA vs Direct split
│   ├── fb_intelligence.py        ← Menu engineering, margin analysis, peak periods
│   ├── operations_intelligence.py← CPOR, cost trends, YoY department comparison
│   └── nlp_sentiment.py          ← Sentiment scoring, topic tagging, LDA
│
├── data/
│   ├── raw/                      ← Generated CSVs (bookings, guests, F&B, etc.)
│   ├── processed/                ← Cleaned & feature-engineered CSVs
│   └── output/                   ← Analysis output tables
│
├── reports/
│   ├── executive_report.md       ← Auto-generated markdown report
│   ├── revenue/                  ← Revenue charts (PNG)
│   ├── guest/                    ← Guest intelligence charts
│   ├── forecasting/              ← Demand forecast charts
│   ├── marketing/                ← Marketing channel charts
│   ├── fb/                       ← F&B charts and menu matrix
│   ├── operations/               ← Cost and CPOR charts
│   └── sentiment/                ← Sentiment and keyword charts
│
├── dashboards/                   ← (Reserved for Power BI .pbix files)
└── notebooks/                    ← (Reserved for exploratory Jupyter notebooks)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
python app.py
```

This will:
1. Generate two years of realistic synthetic hotel data (2023–2024)
2. Clean and engineer features across all 7 datasets
3. Run all 7 intelligence modules in sequence
4. Write `reports/executive_report.md` with KPIs, tables, and recommendations
5. Save ~30+ charts across the `reports/` subfolders

### 3. Run with existing data (skip generation)

```bash
python app.py --skip-gen
```

### 4. Run a single module

```bash
python app.py --skip-gen --module rev       # Revenue only
python app.py --skip-gen --module guest     # Guest intelligence
python app.py --skip-gen --module forecast  # Demand forecasting
python app.py --skip-gen --module mkt       # Marketing
python app.py --skip-gen --module fb        # F&B
python app.py --skip-gen --module ops       # Operations
python app.py --skip-gen --module nlp       # NLP sentiment
```

---

## Synthetic Data

Because real hotel PMS data is confidential, the system generates realistic
synthetic data tuned to Moxy Kathmandu's market context:

| Dataset | Records | Key characteristics |
|---------|---------|---------------------|
| `bookings.csv` | 8,000 | Room types, ADR, channel, nationality, cancellations |
| `daily_occupancy.csv` | 730 | Daily RevPAR, TRevPAR, occupancy % |
| `guests.csv` | ~6,500 | Loyalty tier, ancillary spend, LTV proxy, satisfaction |
| `fb_transactions.csv` | 15,000 | 15 menu items, POS-level revenue and COGS |
| `reviews.csv` | 2,500 | Star ratings, text, sentiment, platform |
| `operational_costs.csv` | 216 | 9 departments × 24 months |
| `marketing_spend.csv` | 168 | 7 channels × 24 months, ROAS |

**Seasonality built in:**
- Peak: October–November (Dashain, Tihar, autumn trekking)
- Secondary peak: March–April (spring trekking, Holi, Nepali New Year)
- Low season: June–August (monsoon)
- Festival spikes: Dashain (+25%), Tihar (+20%), Holi (+15%)

---

## Key Output Files

| File | Description |
|------|-------------|
| `reports/executive_report.md` | Full markdown report — KPIs, tables, all recommendations |
| `data/output/forecast_90d.csv` | Day-by-day 90-day occupancy forecast |
| `data/output/revenue_opportunities.csv` | Ranked revenue opportunities with NPR estimates |
| `data/output/rfm_segments.csv` | Guest RFM scores and segment labels |
| `data/output/menu_engineering.csv` | Star/Plowhorse/Puzzle/Dog classification per item |
| `data/output/channel_roas.csv` | ROAS and cost-per-booking by marketing channel |
| `data/output/cpor_by_category.csv` | Cost per occupied room by department |
| `data/output/sentiment_insights.csv` | Priority actions from NLP analysis |

---

## Replacing Synthetic Data with Real Data

To use actual hotel data instead of generated data:

1. Export your PMS data to CSV using the same column names as the generated files
   (refer to `modules/data_generator.py` for exact schema).
2. Place the CSVs in `data/raw/`.
3. Run with `--skip-gen`:
   ```bash
   python app.py --skip-gen
   ```

The cleaning and analysis pipeline will work unchanged on real data.

---

## Top 10 Business Opportunities Surfaced

| Priority | Area | Opportunity |
|----------|------|-------------|
| 🔴 High | Revenue | Shift 10% OTA bookings to Direct — saves ~15% commission annually |
| 🔴 High | Revenue | Monsoon bundle packages to raise ADR 8% in low season |
| 🔴 High | Marketing | Double investment in highest-ROAS channel |
| 🔴 High | F&B | Launch premium Himalayan tasting menu at NPR 3,500 |
| 🔴 High | Operations | IoT smart energy meters → 12–18% utility cost saving |
| 🔴 High | Demand | Dashain/Tihar early-bird packages launched 60 days ahead |
| 🔴 High | Sentiment | Fix top-negative-sentiment topic (address within 30 days) |
| 🟡 Medium | Guest | Loyalty referral programme → repeat guest rate +10% |
| 🟡 Medium | F&B | Happy Hour bar promotion (5–7 PM) → bar revenue +15% |
| 🟡 Medium | Operations | Preventive maintenance schedule → 30% emergency cost reduction |

---

## Contributing / Extending

- **Add real SQL queries:** replace CSV loads in `data_cleaner.py` with
  `pandas.read_sql()` connected to your hotel's database.
- **Power BI:** connect Power BI Desktop to the CSVs in `data/output/` for
  live management dashboards.
- **Jupyter notebooks:** use `notebooks/` for ad-hoc EDA on top of processed data.
- **Transformer NLP:** uncomment `transformers` in `requirements.txt` for
  deeper sentiment scoring (requires GPU recommended).

---

*Built for Moxy Hotel Kathmandu · Analysis period: Jan 2023 – Dec 2024*
