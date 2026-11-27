"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          MOXY HOTEL KATHMANDU — Profit & Growth Intelligence System         ║
║          Data-driven revenue optimisation, guest analytics,                 ║
║          predictive demand, and hidden business opportunity discovery.      ║
╚══════════════════════════════════════════════════════════════════════════════╝

Run:
    python app.py               # full pipeline
    python app.py --skip-gen    # skip data generation (use existing raw CSVs)
    python app.py --module rev  # run only revenue module
"""

import argparse
import os
import sys
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

RAW_DIR   = os.path.join(ROOT, "data", "raw")
PROC_DIR  = os.path.join(ROOT, "data", "processed")
OUT_DIR   = os.path.join(ROOT, "data", "output")
REP_DIR   = os.path.join(ROOT, "reports")

for d in [RAW_DIR, PROC_DIR, OUT_DIR, REP_DIR]:
    os.makedirs(d, exist_ok=True)


# ── Banner ────────────────────────────────────────────────────────────────────

BANNER = """
╔══════════════════════════════════════════════════════════════════════════════╗
║          🏨  MOXY HOTEL KATHMANDU  ·  Intelligence System  🏨               ║
║          Revenue · Guest · Demand · Marketing · F&B · Operations           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

SECTION = "─" * 78


def _hdr(title: str):
    print(f"\n{'═'*78}")
    print(f"  {title}")
    print(f"{'═'*78}")


def _tick(label: str, t0: float):
    print(f"  ✓  {label:<55} {time.time()-t0:>6.1f}s")


# ── Module imports (lazy, with graceful error messages) ───────────────────────

def _import(module_name: str):
    import importlib
    try:
        return importlib.import_module(f"modules.{module_name}")
    except ImportError as e:
        print(f"  [ERROR] Cannot import modules.{module_name}: {e}")
        sys.exit(1)


# ── Report writer ─────────────────────────────────────────────────────────────

def write_executive_report(results: dict, out_path: str):
    """Write a markdown executive summary from all module results."""
    lines = []
    now   = datetime.now().strftime("%d %B %Y, %H:%M")

    lines += [
        "# Moxy Hotel Kathmandu — Executive Intelligence Report",
        f"**Generated:** {now}  |  **Period:** Jan 2023 – Dec 2024  |  **Currency:** NPR\n",
        "---\n",
    ]

    # ── Revenue KPIs ──
    if "revenue" in results:
        kpis = results["revenue"].get("kpis", {})
        lines += [
            "## 1. Revenue Intelligence\n",
            "| KPI | Value |",
            "|-----|-------|",
        ]
        for k, v in kpis.items():
            val = f"{v:,.2f}" if isinstance(v, float) else f"{v:,}"
            lines.append(f"| {k} | {val} |")

        opps = results["revenue"].get("opportunities")
        if opps is not None and len(opps):
            lines += ["\n### Revenue Opportunities\n",
                      "| Opportunity | Category | Estimated Gain (NPR) | Priority |",
                      "|-------------|----------|----------------------|----------|"]
            for _, row in opps.iterrows():
                lines.append(
                    f"| {row['opportunity']} | {row['category']} | "
                    f"{row['estimated_gain_npr']} | {row['priority']} |"
                )

    # ── Guest Intelligence ──
    if "guest" in results:
        sat   = results["guest"].get("satisfaction", {})
        lines += [
            "\n---\n",
            "## 2. Guest Intelligence\n",
            f"- **Overall Satisfaction Score:** {sat.get('overall_avg', 'N/A')} / 5.0",
        ]
        nat = results["guest"].get("nationality")
        if nat is not None and len(nat):
            top3 = nat.head(3)["nationality"].tolist()
            lines.append(f"- **Top 3 Nationalities (by revenue):** {', '.join(top3)}")

        rfm = results["guest"].get("rfm")
        if rfm is not None:
            seg_counts = rfm["segment"].value_counts()
            lines.append("\n### RFM Segment Distribution\n")
            lines += ["| Segment | Count |", "|---------|-------|"]
            for seg, cnt in seg_counts.items():
                lines.append(f"| {seg} | {cnt:,} |")

    # ── Demand Forecast ──
    if "forecast" in results:
        fc      = results["forecast"]
        best    = fc.get("best_model", "N/A")
        monthly = fc.get("monthly_fc")
        lines  += [
            "\n---\n",
            "## 3. 90-Day Demand Forecast\n",
            f"- **Best Model:** {best.upper()}",
        ]
        if monthly is not None:
            lines.append("\n### Forecast Monthly Summary\n")
            lines += ["| Month | Forecast Occupancy % |",
                      "|-------|----------------------|"]
            for month, occ in monthly.items():
                lines.append(f"| {month} | {occ:.1f}% |")

    # ── Marketing Intelligence ──
    if "marketing" in results:
        ch   = results["marketing"].get("channel_roas")
        recs = results["marketing"].get("recommendations")
        lines += ["\n---\n", "## 4. Marketing Intelligence\n"]
        if ch is not None:
            lines += ["### Channel ROAS\n",
                      "| Channel | ROAS | Cost/Booking (NPR) |",
                      "|---------|------|--------------------|"]
            for _, row in ch.iterrows():
                lines.append(
                    f"| {row['channel']} | {row['roas']:.1f}x | {row['cost_per_booking']:,.0f} |"
                )
        if recs is not None:
            lines += ["\n### Recommendations\n"]
            for _, row in recs.iterrows():
                lines.append(f"- **[{row['priority']}]** {row['recommendation']} → _{row['expected_impact']}_")

    # ── F&B Intelligence ──
    if "fb" in results:
        menu = results["fb"].get("menu")
        recs = results["fb"].get("recommendations")
        lines += ["\n---\n", "## 5. F&B Intelligence\n"]
        if menu is not None:
            stars = menu[menu["menu_category"] == "⭐ Star"]["item"].tolist()
            dogs  = menu[menu["menu_category"] == "🐕 Dog"]["item"].tolist()
            lines += [
                f"- **Star Items (promote):** {', '.join(stars)}",
                f"- **Dog Items (review/remove):** {', '.join(dogs)}",
            ]
        if recs is not None:
            lines += ["\n### F&B Recommendations\n"]
            for _, row in recs.iterrows():
                lines.append(f"- **[{row['priority']}]** {row['recommendation']} → _{row['estimated_impact']}_")

    # ── Operations Intelligence ──
    if "operations" in results:
        summary = results["operations"].get("summary", {})
        recs    = results["operations"].get("recommendations")
        lines  += [
            "\n---\n",
            "## 6. Operations Intelligence\n",
            f"- **Total Operational Cost (2023-2024):** NPR {summary.get('total_cost_npr', 0):,.0f}",
        ]
        by_cat = summary.get("by_category")
        if by_cat is not None:
            lines += ["\n### Cost by Department\n",
                      "| Department | Total Cost (NPR) |",
                      "|------------|-----------------|"]
            for dept, cost in by_cat.items():
                lines.append(f"| {dept} | {cost:,.0f} |")
        if recs is not None:
            lines += ["\n### Recommendations\n"]
            for _, row in recs.iterrows():
                lines.append(f"- **[{row['priority']}]** {row['recommendation']} → _{row['estimated_saving']}_")

    # ── Sentiment Intelligence ──
    if "sentiment" in results:
        monthly = results["sentiment"].get("monthly")
        plat    = results["sentiment"].get("platforms")
        ins     = results["sentiment"].get("insights")
        lines  += ["\n---\n", "## 7. Guest Sentiment & NLP Analysis\n"]
        if plat is not None:
            lines += ["### Platform Ratings\n",
                      "| Platform | Avg Rating | Positive % |",
                      "|----------|------------|------------|"]
            for _, row in plat.iterrows():
                lines.append(
                    f"| {row['platform']} | {row['avg_rating']:.2f} | {row['positive_pct']:.1f}% |"
                )
        if ins is not None:
            lines += ["\n### Key Insights\n"]
            for _, row in ins.iterrows():
                lines.append(
                    f"- **[{row['priority']}]** {row['insight']}\n"
                    f"  → *Action:* {row['action']}"
                )

    # ── Consolidated Opportunity Summary ──
    lines += [
        "\n---\n",
        "## 8. Consolidated Top Opportunities\n",
        "| # | Area | Opportunity | Priority |",
        "|---|------|-------------|----------|",
        "| 1 | Revenue | Direct booking push: shift 10% OTA → Direct, saving ~15% commission | 🔴 High |",
        "| 2 | Revenue | Monsoon bundle packages to raise ADR 8% in low season | 🔴 High |",
        "| 3 | Marketing | Double investment in highest-ROAS channel | 🔴 High |",
        "| 4 | F&B | Premium Himalayan tasting menu at NPR 3,500 | 🔴 High |",
        "| 5 | Operations | IoT smart energy meters → 12-18% utility saving | 🔴 High |",
        "| 6 | Guest | Loyalty referral programme → repeat guest rate +10% | 🟡 Medium |",
        "| 7 | F&B | Happy Hour bar promotion (5-7 PM) → bar revenue +15% | 🟡 Medium |",
        "| 8 | Demand | Festival season (Dashain/Tihar) early-bird packages | 🔴 High |",
        "| 9 | Sentiment | Address top-negative-sentiment topic within 30 days | 🔴 High |",
        "| 10 | Operations | Preventive maintenance schedule → 30% emergency cost reduction | 🟡 Medium |",
        "\n---",
        "_Report generated by Moxy Hotel Kathmandu Intelligence System_",
    ]

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"\n  📄 Executive report → {out_path}")


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run_pipeline(skip_gen: bool = False, only_module: str = None):
    print(BANNER)
    total_start = time.time()
    results = {}

    # ── Step 1: Data Generation ───────────────────────────────────────────────
    _hdr("STEP 1 · Data Generation")
    t0 = time.time()
    if skip_gen and os.path.exists(os.path.join(RAW_DIR, "bookings.csv")):
        print("  ⤷ Skipping generation (--skip-gen flag, raw CSVs exist)")
    else:
        gen = _import("data_generator")
        datasets_raw = gen.generate_all(output_dir=RAW_DIR, verbose=True)
    _tick("Data generation complete", t0)

    # ── Step 2: Data Cleaning ─────────────────────────────────────────────────
    _hdr("STEP 2 · Data Cleaning & Preprocessing")
    t0 = time.time()
    cleaner   = _import("data_cleaner")
    processed = cleaner.run_pipeline(raw_dir=RAW_DIR, out_dir=PROC_DIR, verbose=True)
    _tick("Cleaning pipeline complete", t0)

    bookings  = processed["bookings"]
    occupancy = processed["daily_occupancy"]
    guests    = processed["guests"]
    fb        = processed["fb_transactions"]
    reviews   = processed["reviews"]
    costs     = processed["operational_costs"]
    marketing = processed["marketing_spend"]

    # ── Module dispatch ───────────────────────────────────────────────────────
    run_all = only_module is None

    # ── Step 3: Revenue Intelligence ─────────────────────────────────────────
    if run_all or only_module == "rev":
        _hdr("STEP 3 · Revenue Intelligence")
        t0  = time.time()
        rev = _import("revenue_intelligence")
        results["revenue"] = rev.run(bookings, occupancy, out_dir=OUT_DIR, verbose=True)
        _tick("Revenue intelligence complete", t0)

    # ── Step 4: Guest Intelligence ────────────────────────────────────────────
    if run_all or only_module == "guest":
        _hdr("STEP 4 · Guest Intelligence")
        t0 = time.time()
        gi = _import("guest_intelligence")
        results["guest"] = gi.run(guests, out_dir=OUT_DIR, verbose=True)
        _tick("Guest intelligence complete", t0)

    # ── Step 5: Demand Forecasting ────────────────────────────────────────────
    if run_all or only_module == "forecast":
        _hdr("STEP 5 · Demand Forecasting")
        t0  = time.time()
        df_mod = _import("demand_forecasting")
        results["forecast"] = df_mod.run(occupancy, out_dir=OUT_DIR, verbose=True)
        _tick("Demand forecasting complete", t0)

    # ── Step 6: Marketing Intelligence ───────────────────────────────────────
    if run_all or only_module == "mkt":
        _hdr("STEP 6 · Marketing Intelligence")
        t0  = time.time()
        mkt = _import("marketing_intelligence")
        results["marketing"] = mkt.run(marketing, bookings, out_dir=OUT_DIR, verbose=True)
        _tick("Marketing intelligence complete", t0)

    # ── Step 7: F&B Intelligence ──────────────────────────────────────────────
    if run_all or only_module == "fb":
        _hdr("STEP 7 · F&B Intelligence")
        t0  = time.time()
        fbi = _import("fb_intelligence")
        results["fb"] = fbi.run(fb, out_dir=OUT_DIR, verbose=True)
        _tick("F&B intelligence complete", t0)

    # ── Step 8: Operations Intelligence ──────────────────────────────────────
    if run_all or only_module == "ops":
        _hdr("STEP 8 · Operations Intelligence")
        t0  = time.time()
        ops = _import("operations_intelligence")
        results["operations"] = ops.run(costs, occupancy, out_dir=OUT_DIR, verbose=True)
        _tick("Operations intelligence complete", t0)

    # ── Step 9: NLP Sentiment ─────────────────────────────────────────────────
    if run_all or only_module == "nlp":
        _hdr("STEP 9 · NLP Sentiment Analysis")
        t0  = time.time()
        nlp = _import("nlp_sentiment")
        results["sentiment"] = nlp.run(reviews, out_dir=OUT_DIR, verbose=True)
        _tick("Sentiment analysis complete", t0)

    # ── Step 10: Executive Report ─────────────────────────────────────────────
    if run_all:
        _hdr("STEP 10 · Executive Report Generation")
        t0        = time.time()
        rep_path  = os.path.join(REP_DIR, "executive_report.md")
        write_executive_report(results, rep_path)
        _tick("Executive report written", t0)

    # ── Final summary ─────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    print(f"\n{'═'*78}")
    print(f"  ✅  PIPELINE COMPLETE  ·  Total time: {total_elapsed:.1f}s")
    print(f"{'═'*78}")
    print(f"""
  Output locations:
    Raw data        →  data/raw/
    Processed data  →  data/processed/
    Analysis CSVs   →  data/output/
    Charts          →  reports/revenue/   reports/guest/   reports/forecasting/
                       reports/marketing/ reports/fb/      reports/operations/
                       reports/sentiment/
    Executive report→  reports/executive_report.md
""")
    return results


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Moxy Hotel Kathmandu — Intelligence System"
    )
    parser.add_argument(
        "--skip-gen", action="store_true",
        help="Skip data generation and use existing CSVs in data/raw/"
    )
    parser.add_argument(
        "--module", type=str, default=None,
        choices=["rev", "guest", "forecast", "mkt", "fb", "ops", "nlp"],
        help="Run a single module only (after cleaning step)"
    )
    args = parser.parse_args()
    run_pipeline(skip_gen=args.skip_gen, only_module=args.module)


if __name__ == "__main__":
    main()
