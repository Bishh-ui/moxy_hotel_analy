"""
Moxy Hotel Kathmandu — Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import os, sys, warnings, io
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import streamlit as st

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Moxy Kathmandu Intelligence",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stMetricValue"]          { font-size: 1.6rem; font-weight: 700; }
[data-testid="stMetricLabel"]          { font-size: 0.78rem; color: #666; }
.section-header                        { font-size: 1.1rem; font-weight: 600;
                                         color: #1a6fbf; border-bottom: 2px solid #1a6fbf;
                                         padding-bottom: 4px; margin-bottom: 12px; }
div[data-testid="stSidebarContent"]    { background: #0d2137; }
</style>
""", unsafe_allow_html=True)

RAW_DIR  = os.path.join(os.path.dirname(__file__), "data", "raw")
PROC_DIR = os.path.join(os.path.dirname(__file__), "data", "processed")
OUT_DIR  = os.path.join(os.path.dirname(__file__), "data", "output")

# ── Data loading with generation on first run ────────────────────────────────

@st.cache_data(show_spinner=False)
def load_or_generate():
    bookings_path = os.path.join(RAW_DIR, "bookings.csv")
    if not os.path.exists(bookings_path):
        from modules.data_generator import generate_all
        generate_all(output_dir=RAW_DIR, verbose=False)

    from modules.data_cleaner import run_pipeline
    return run_pipeline(raw_dir=RAW_DIR, out_dir=PROC_DIR, verbose=False)


@st.cache_data(show_spinner=False)
def run_revenue(_bookings, _occupancy):
    from modules.revenue_intelligence import (
        kpi_summary, monthly_revenue_trend, room_type_analysis,
        channel_analysis, cancellation_analysis, revenue_opportunities,
    )
    return {
        "kpis":          kpi_summary(_bookings, _occupancy),
        "monthly":       monthly_revenue_trend(_bookings),
        "room_types":    room_type_analysis(_bookings),
        "channels":      channel_analysis(_bookings),
        "cancellations": cancellation_analysis(_bookings),
        "opportunities": revenue_opportunities(_bookings, _occupancy),
    }


@st.cache_data(show_spinner=False)
def run_guest(_guests):
    from modules.guest_intelligence import (
        nationality_analysis, purpose_analysis, loyalty_analysis,
        satisfaction_analysis, rfm_segmentation,
    )
    return {
        "nationality":  nationality_analysis(_guests),
        "purpose":      purpose_analysis(_guests),
        "loyalty":      loyalty_analysis(_guests),
        "satisfaction": satisfaction_analysis(_guests),
        "rfm":          rfm_segmentation(_guests),
    }


@st.cache_data(show_spinner=False)
def run_forecast(_occupancy):
    from modules.demand_forecasting import build_features, train_models, best_model, forecast_90_days
    df_feat = build_features(_occupancy)
    results = train_models(df_feat, target="occupancy_pct")
    bname, binfo = best_model(results)
    forecast = forecast_90_days(df_feat, binfo)
    return df_feat, results, bname, binfo, forecast


@st.cache_data(show_spinner=False)
def run_marketing(_marketing, _bookings):
    from modules.marketing_intelligence import (
        channel_roas, monthly_spend_revenue, booking_window_analysis,
        marketing_recommendations,
    )
    ch  = channel_roas(_marketing)
    bw  = booking_window_analysis(_bookings)
    return {
        "channel_roas": ch,
        "monthly":      monthly_spend_revenue(_marketing),
        "bw":           bw,
        "recs":         marketing_recommendations(ch, bw),
    }


@st.cache_data(show_spinner=False)
def run_fb(_fb):
    from modules.fb_intelligence import (
        category_performance, menu_engineering, meal_period_analysis, monthly_fb_trend,
    )
    return {
        "category": category_performance(_fb),
        "menu":     menu_engineering(_fb),
        "period":   meal_period_analysis(_fb),
        "monthly":  monthly_fb_trend(_fb),
    }


@st.cache_data(show_spinner=False)
def run_ops(_costs, _occupancy):
    from modules.operations_intelligence import (
        cost_summary, monthly_cost_trend, cpor_analysis, yoy_cost_comparison,
    )
    return {
        "summary": cost_summary(_costs),
        "monthly": monthly_cost_trend(_costs, _occupancy),
        "cpor":    cpor_analysis(_costs, _occupancy),
        "yoy":     yoy_cost_comparison(_costs),
    }


@st.cache_data(show_spinner=False)
def run_nlp(_reviews):
    from modules.nlp_sentiment import (
        add_sentiment_scores, add_topics, keyword_frequency,
        rating_trend, platform_analysis, topic_sentiment_matrix,
    )
    scored = add_sentiment_scores(_reviews)
    tagged, exploded = add_topics(scored)
    return {
        "scored":   scored,
        "freq":     keyword_frequency(tagged),
        "monthly":  rating_trend(scored),
        "platform": platform_analysis(scored),
        "matrix":   topic_sentiment_matrix(exploded),
    }


@st.cache_data(show_spinner=False)
def run_competitor():
    from modules.competitor_intelligence import (
        generate_competitor_rates, pricing_gap_analysis,
        monthly_benchmark, market_position, rate_parity_summary,
        pricing_opportunity_calendar, dynamic_pricing_recommendations,
    )
    rates   = generate_competitor_rates()
    gap_df  = pricing_gap_analysis(rates)
    monthly = monthly_benchmark(rates)
    pos     = market_position(rates)
    parity  = rate_parity_summary(gap_df)
    opps    = pricing_opportunity_calendar(gap_df)
    recs    = dynamic_pricing_recommendations(gap_df, parity)
    return {"rates": rates, "gap": gap_df, "monthly": monthly,
            "position": pos, "parity": parity, "opportunities": opps,
            "recommendations": recs}


@st.cache_data(show_spinner=False)
def run_leakage(_bookings, _occupancy, _guests):
    from modules.revenue_leakage import (
        empty_room_leakage, rate_leakage, channel_commission_drag,
        cancellation_leakage, ancillary_leakage, los_leakage,
        upsell_leakage, leakage_summary,
    )
    empty_leak              = empty_room_leakage(_occupancy, _bookings)
    rate_leak               = rate_leakage(_bookings)
    channel_drag            = channel_commission_drag(_bookings)
    cancel_df, cancel_sum   = cancellation_leakage(_bookings)
    guests_anc, anc_sum     = ancillary_leakage(_guests)
    los_data                = los_leakage(_bookings)
    upsell_data             = upsell_leakage(_bookings)
    summary = leakage_summary(empty_leak, rate_leak, channel_drag,
                               cancel_sum, anc_sum, los_data, upsell_data)
    total = summary["total_npr"].sum()
    return {"empty_leak": empty_leak, "rate_leak": rate_leak,
            "channel_drag": channel_drag, "cancel_sum": cancel_sum,
            "anc_sum": anc_sum, "los_data": los_data,
            "upsell_data": upsell_data, "summary": summary,
            "total_leakage_npr": total}


# ── Chart helpers ─────────────────────────────────────────────────────────────

def fig_to_st(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=130, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf


def _fmt_npr(val):
    if val >= 1e7:  return f"NPR {val/1e7:.2f} Cr"
    if val >= 1e5:  return f"NPR {val/1e5:.2f} L"
    return f"NPR {val:,.0f}"


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://cache.marriott.com/is/image/marriotts7prod/moxy-mox-exterior-0001:Feature-Hor?wid=1336&fit=constrain", use_container_width=True)
    st.markdown("## 🏨 Moxy Kathmandu")
    st.markdown("**Profit & Growth Intelligence**")
    st.markdown("---")
    page = st.radio(
        "Navigate",
        ["🏠 Overview",
         "💰 Revenue Intelligence",
         "👥 Guest Intelligence",
         "📈 Demand Forecasting",
         "📣 Marketing Intelligence",
         "🍽️ F&B Intelligence",
         "⚙️ Operations Intelligence",
         "💬 Sentiment & NLP",
         "🏆 Competitor Intelligence",
         "🔍 Revenue Leakage",
         "🎯 Opportunity Summary"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("Period: Jan 2023 – Dec 2024 | Currency: NPR")

# ── Load all data ─────────────────────────────────────────────────────────────

with st.spinner("Loading data pipeline…"):
    processed  = load_or_generate()

bookings  = processed["bookings"]
occupancy = processed["daily_occupancy"]
guests    = processed["guests"]
fb        = processed["fb_transactions"]
reviews   = processed["reviews"]
costs     = processed["operational_costs"]
marketing = processed["marketing_spend"]


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════

if page == "🏠 Overview":
    st.title("🏨 Moxy Kathmandu — Intelligence Dashboard")
    st.caption("Data-driven revenue optimisation · Guest analytics · Predictive demand")
    st.markdown("---")

    rev = run_revenue(bookings, occupancy)
    kpis = rev["kpis"]

    # KPI row 1
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Gross Revenue",    _fmt_npr(kpis["Total Gross Revenue (NPR)"]))
    c2.metric("Average Occupancy",      f"{kpis['Average Occupancy %']:.1f}%")
    c3.metric("Average ADR",            f"NPR {kpis['Average ADR (NPR)']:,.0f}")
    c4.metric("Average RevPAR",         f"NPR {kpis['Average RevPAR (NPR)']:,.0f}")

    # KPI row 2
    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Net Revenue",            _fmt_npr(kpis["Total Net Revenue (NPR)"]))
    c6.metric("Commission Leakage",     f"{kpis['Commission Leakage %']:.1f}%")
    c7.metric("Cancellation Rate",      f"{kpis['Cancellation Rate %']:.1f}%")
    c8.metric("Avg Length of Stay",     f"{kpis['Average Length of Stay (nights)']:.1f} nights")

    st.markdown("---")
    st.markdown("### Monthly Revenue at a Glance")

    monthly = rev["monthly"]
    fig, ax = plt.subplots(figsize=(13, 4))
    colors = ["#1a6fbf" if y == 2023 else "#e05c2a" for y in monthly["year"]]
    labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
    ax.bar(range(len(monthly)), monthly["gross_revenue"] / 1e6, color=colors, alpha=0.85)
    ax.plot(range(len(monthly)), monthly["net_revenue"] / 1e6, "k--o", ms=4, lw=1.5)
    ax.set_xticks(range(len(monthly)))
    ax.set_xticklabels(labels, fontsize=7)
    ax.set_ylabel("NPR Millions")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color="#1a6fbf", label="2023 Gross"), Patch(color="#e05c2a", label="2024 Gross"),
        plt.Line2D([0],[0], color="k", ls="--", label="Net Revenue")
    ])
    ax.set_title("Gross vs Net Revenue by Month", fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    col_l, col_r = st.columns(2)
    with col_l:
        st.markdown("### Top Revenue Opportunities")
        opps = rev["opportunities"]
        for _, row in opps.iterrows():
            color = "🔴" if row["priority"] == "High" else "🟡"
            st.markdown(f"{color} **{row['category']}** — {row['opportunity']}")
            st.caption(f"Estimated gain: **{row['estimated_gain_npr']}** NPR")

    with col_r:
        st.markdown("### Dataset Summary")
        summary_data = {
            "Dataset": ["Bookings", "Guests", "F&B Transactions", "Reviews",
                        "Daily Occupancy", "Operational Costs", "Marketing Spend"],
            "Records": [f"{len(bookings):,}", f"{len(guests):,}", f"{len(fb):,}",
                        f"{len(reviews):,}", f"{len(occupancy):,}",
                        f"{len(costs):,}", f"{len(marketing):,}"],
        }
        st.dataframe(pd.DataFrame(summary_data), hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REVENUE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "💰 Revenue Intelligence":
    st.title("💰 Revenue Intelligence")
    rev = run_revenue(bookings, occupancy)

    # Tabs
    t1, t2, t3, t4 = st.tabs(["RevPAR & Occupancy", "Room Types", "Channels", "Cancellations"])

    with t1:
        monthly_occ = (
            occupancy.groupby(["year", "month", "month_name"])
            .agg(avg_occ=("occupancy_pct","mean"), avg_revpar=("revpar","mean"),
                 avg_trevpar=("trevpar","mean"))
            .reset_index().sort_values(["year","month"])
        )
        labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly_occ.iterrows()]
        fig, ax1 = plt.subplots(figsize=(13, 5))
        ax1.bar(range(len(monthly_occ)), monthly_occ["avg_occ"],
                color="#c0ddf5", alpha=0.9, label="Occupancy %")
        ax1.set_ylabel("Occupancy %"); ax1.set_ylim(0, 115)
        ax1.set_xticks(range(len(monthly_occ)))
        ax1.set_xticklabels(labels, fontsize=7)
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly_occ)), monthly_occ["avg_revpar"], "o-",
                 color="#e05c2a", lw=2, ms=5, label="RevPAR")
        ax2.plot(range(len(monthly_occ)), monthly_occ["avg_trevpar"], "s--",
                 color="#8e44ad", lw=1.5, ms=4, label="TRevPAR")
        ax2.set_ylabel("NPR")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
        h1,l1 = ax1.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1+h2, l1+l2, loc="upper left"); ax1.grid(axis="y", alpha=0.3)
        ax1.set_title("Monthly RevPAR & Occupancy", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)

    with t2:
        rt = rev["room_types"]
        col1, col2 = st.columns([2, 1])
        with col1:
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ["#1a6fbf","#2ecc71","#e05c2a","#f39c12","#8e44ad"]
            ax.barh(rt["room_type"], rt["total_revenue"]/1e6, color=colors, alpha=0.85)
            ax.set_xlabel("Revenue (NPR Millions)")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:.1f}M"))
            ax.set_title("Revenue by Room Type", fontweight="bold")
            for i, (_, row) in enumerate(rt.iterrows()):
                ax.text(row["total_revenue"]/1e6+0.02, i, f"{row['revenue_share_pct']:.1f}%", va="center", fontsize=9)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(rt[["room_type","bookings","avg_adr","revenue_share_pct"]]
                         .rename(columns={"room_type":"Room","bookings":"Bookings",
                                          "avg_adr":"Avg ADR","revenue_share_pct":"Share %"}),
                         hide_index=True, use_container_width=True)

    with t3:
        ch = rev["channels"]
        col1, col2 = st.columns([3, 2])
        with col1:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            colors = plt.cm.tab10.colors[:len(ch)]
            axes[0].barh(ch["channel"], ch["gross_revenue"]/1e6, color=colors, alpha=0.85)
            axes[0].barh(ch["channel"], ch["net_revenue"]/1e6,   color=colors, alpha=0.4)
            axes[0].set_xlabel("NPR Millions"); axes[0].set_title("Gross vs Net Revenue")
            axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:.1f}M"))
            bars = axes[1].barh(ch["channel"], ch["commission_rate_pct"], color=colors, alpha=0.85)
            axes[1].set_xlabel("Commission %"); axes[1].set_title("Commission Rate")
            for bar, v in zip(bars, ch["commission_rate_pct"]):
                axes[1].text(v+0.1, bar.get_y()+bar.get_height()/2, f"{v:.1f}%", va="center", fontsize=8)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(ch[["channel","bookings","avg_adr","commission_rate_pct","revenue_share_pct"]]
                         .rename(columns={"channel":"Channel","bookings":"Bookings","avg_adr":"Avg ADR",
                                          "commission_rate_pct":"Comm %","revenue_share_pct":"Share %"}),
                         hide_index=True, use_container_width=True)

    with t4:
        cancel = rev["cancellations"]
        fig, ax1 = plt.subplots(figsize=(13, 4))
        labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in cancel.iterrows()]
        ax1.bar(range(len(cancel)), cancel["cancel_rate_pct"],
                color="#e74c3c", alpha=0.7, label="Cancel Rate %")
        ax1.set_xticks(range(len(cancel))); ax1.set_xticklabels(labels, fontsize=7)
        ax1.set_ylabel("Cancellation Rate %")
        ax2 = ax1.twinx()
        ax2.plot(range(len(cancel)), cancel["revenue_lost"]/1e5, "o--",
                 color="#f39c12", lw=2, ms=4, label="Revenue Lost (L NPR)")
        ax2.set_ylabel("Revenue Lost (NPR Lakhs)")
        h1,l1 = ax1.get_legend_handles_labels(); h2,l2 = ax2.get_legend_handles_labels()
        ax1.legend(h1+h2, l1+l2); ax1.grid(axis="y", alpha=0.3)
        ax1.set_title("Monthly Cancellation Rate & Revenue Lost", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: GUEST
# ══════════════════════════════════════════════════════════════════════════════

elif page == "👥 Guest Intelligence":
    st.title("👥 Guest Intelligence")
    gi = run_guest(guests)

    t1, t2, t3, t4 = st.tabs(["Nationality", "Purpose & Loyalty", "Satisfaction", "RFM Segments"])

    with t1:
        nat = gi["nationality"]
        col1, col2 = st.columns(2)
        with col1:
            top10 = nat.head(10)
            fig, ax = plt.subplots(figsize=(7, 5))
            colors = plt.cm.tab10.colors[:len(top10)]
            ax.barh(top10["nationality"], top10["avg_total_spend"], color=colors, alpha=0.85)
            ax.invert_yaxis(); ax.set_xlabel("Avg Total Spend (NPR)")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:,.0f}"))
            ax.set_title("Avg Spend per Guest — Top 10 Nationalities", fontweight="bold")
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(nat[["nationality","guests","avg_total_spend","avg_los","avg_satisfaction","revenue_share_pct"]]
                         .rename(columns={"nationality":"Nationality","guests":"Guests",
                                          "avg_total_spend":"Avg Spend","avg_los":"Avg LOS",
                                          "avg_satisfaction":"Avg Sat","revenue_share_pct":"Rev %"})
                         .head(10), hide_index=True, use_container_width=True)

    with t2:
        col1, col2 = st.columns(2)
        with col1:
            purp = gi["purpose"]
            fig, axes = plt.subplots(1, 2, figsize=(9, 4))
            colors = plt.cm.Set2.colors[:len(purp)]
            axes[0].bar(purp["purpose"], purp["avg_spend"], color=colors, alpha=0.85)
            axes[0].set_title("Avg Spend by Purpose"); axes[0].set_ylabel("NPR")
            axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:,.0f}"))
            axes[0].tick_params(axis="x", rotation=30)
            axes[1].bar(purp["purpose"], purp["repeat_rate"], color=colors, alpha=0.85)
            axes[1].set_title("Repeat Guest Rate %"); axes[1].set_ylabel("%")
            axes[1].tick_params(axis="x", rotation=30)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            loy = gi["loyalty"]
            tiers  = loy["loyalty_tier"].tolist()
            colors = ["#95a5a6","#bdc3c7","#f1c40f","#e67e22"]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(tiers, loy["avg_total_spend"], color=colors, alpha=0.85)
            ax.set_title("Avg Total Spend by Loyalty Tier", fontweight="bold")
            ax.set_ylabel("NPR"); ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
            plt.tight_layout(); st.pyplot(fig)

    with t3:
        sat = gi["satisfaction"]
        c1, c2, c3 = st.columns(3)
        c1.metric("Overall Score", f"{sat['overall_avg']} / 5.0")
        c2.metric("Best Purpose", sat["by_purpose"].idxmax())
        c3.metric("Best Channel",  sat["by_channel"].idxmax())

        col1, col2 = st.columns(2)
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            sat["distribution"].plot.bar(ax=ax, color="#3498db", alpha=0.85)
            ax.set_title("Rating Distribution", fontweight="bold")
            ax.set_xlabel("Rating"); ax.set_ylabel("Count"); ax.tick_params(axis="x", rotation=0)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            sat["by_purpose"].plot.barh(ax=ax, color="#2ecc71", alpha=0.85)
            ax.axvline(x=sat["overall_avg"], color="red", ls="--", lw=1)
            ax.set_title("Satisfaction by Purpose", fontweight="bold")
            ax.set_xlabel("Avg Rating"); plt.tight_layout(); st.pyplot(fig)

    with t4:
        rfm = gi["rfm"]
        seg_counts = rfm["segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Guests"]
        seg_money  = rfm.groupby("segment")["monetary"].mean().round(0).reset_index()
        seg_money.columns = ["Segment", "Avg Spend (NPR)"]

        col1, col2 = st.columns(2)
        with col1:
            colors = ["#2ecc71","#3498db","#f39c12","#e74c3c","#95a5a6"]
            fig, ax = plt.subplots(figsize=(6, 5))
            ax.pie(seg_counts["Guests"], labels=seg_counts["Segment"],
                   colors=colors, autopct="%1.1f%%", startangle=140, pctdistance=0.82)
            ax.set_title("Guest Count by RFM Segment", fontweight="bold")
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.markdown("**Segment Breakdown**")
            merged = seg_counts.merge(seg_money, on="Segment")
            merged["Avg Spend (NPR)"] = merged["Avg Spend (NPR)"].apply(lambda x: f"{x:,.0f}")
            st.dataframe(merged, hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: DEMAND FORECASTING
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📈 Demand Forecasting":
    st.title("📈 Demand Forecasting")
    with st.spinner("Training forecasting models…"):
        df_feat, results, bname, binfo, forecast = run_forecast(occupancy)

    c1, c2, c3 = st.columns(3)
    c1.metric("Best Model", bname.upper())
    c2.metric("CV MAE", f"{binfo['cv_mae']:.2f}%")
    c3.metric("CV RMSE", f"{binfo['cv_rmse']:.2f}%")

    # Model comparison
    if len(results) > 1:
        st.markdown("### Model Comparison")
        metrics = pd.DataFrame([
            {"Model": k.upper(), "CV MAE (%)": v["cv_mae"], "CV RMSE (%)": v["cv_rmse"]}
            for k, v in results.items()
        ])
        st.dataframe(metrics, hide_index=True, use_container_width=True)

    st.markdown("### 90-Day Occupancy Forecast")
    hist = df_feat.tail(120)
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.plot(pd.to_datetime(hist["date"]), hist["occupancy_pct"],
            color="#1a6fbf", lw=1.5, label="Historical")
    ax.plot(pd.to_datetime(forecast["date"]), forecast["forecast_occ"],
            color="#e74c3c", lw=2, ls="--", label="Forecast")
    ax.fill_between(
        pd.to_datetime(forecast["date"]),
        (forecast["forecast_occ"] - binfo["cv_mae"]*1.5).clip(0,100),
        (forecast["forecast_occ"] + binfo["cv_mae"]*1.5).clip(0,100),
        alpha=0.15, color="#e74c3c", label="Confidence Band"
    )
    ax.axvline(x=pd.to_datetime(df_feat["date"].max()), color="gray", ls=":", lw=1.2)
    ax.set_ylabel("Occupancy %"); ax.set_ylim(0, 110)
    ax.legend(); ax.grid(alpha=0.3)
    ax.set_title(f"Occupancy Forecast — {bname.upper()}  (CV MAE: {binfo['cv_mae']:.2f}%)",
                 fontweight="bold")
    plt.tight_layout(); st.pyplot(fig)

    # Monthly summary
    st.markdown("### Monthly Forecast Summary")
    forecast_copy = forecast.copy()
    forecast_copy["month"] = pd.to_datetime(forecast_copy["date"]).dt.strftime("%B %Y")
    monthly_fc = (
        forecast_copy.groupby("month")
        .agg(avg_occ=("forecast_occ","mean"), total_rooms=("forecast_rooms","sum"))
        .reset_index()
    )
    monthly_fc["avg_occ"] = monthly_fc["avg_occ"].round(1)
    monthly_fc.columns = ["Month", "Avg Forecast Occ %", "Total Room-Nights"]
    st.dataframe(monthly_fc, hide_index=True, use_container_width=True)

    # Feature importance
    if hasattr(binfo["model"], "feature_importances_"):
        st.markdown("### Top Feature Importances")
        fi = pd.Series(binfo["model"].feature_importances_,
                       index=binfo["features"]).sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(9, 5))
        fi.plot.barh(ax=ax, color="#3498db", alpha=0.85)
        ax.invert_yaxis(); ax.set_title("Top 15 Features", fontweight="bold")
        ax.set_xlabel("Importance"); ax.grid(axis="x", alpha=0.3)
        plt.tight_layout(); st.pyplot(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: MARKETING
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📣 Marketing Intelligence":
    st.title("📣 Marketing Intelligence")
    mkt = run_marketing(marketing, bookings)

    t1, t2, t3 = st.tabs(["Channel ROAS", "Booking Window", "Recommendations"])

    with t1:
        ch = mkt["channel_roas"]
        col1, col2 = st.columns(2)
        with col1:
            colors = plt.cm.tab10.colors[:len(ch)]
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.barh(ch["channel"], ch["roas"], color=colors, alpha=0.85)
            ax.axvline(x=1, color="red", ls="--", lw=1.2, label="Break-even")
            ax.set_xlabel("ROAS"); ax.set_title("Return on Ad Spend by Channel", fontweight="bold")
            ax.legend()
            for bar, v in zip(bars, ch["roas"]):
                ax.text(v+0.05, bar.get_y()+bar.get_height()/2, f"{v:.1f}x", va="center", fontsize=9)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(
                ch[["channel","roas","cost_per_booking","total_bookings","total_spend"]]
                .rename(columns={"channel":"Channel","roas":"ROAS","cost_per_booking":"Cost/Booking",
                                  "total_bookings":"Bookings","total_spend":"Spend (NPR)"}),
                hide_index=True, use_container_width=True
            )

        # Monthly ROAS trend
        monthly = mkt["monthly"]
        labels  = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
        fig, ax1 = plt.subplots(figsize=(13, 4))
        ax1.bar(range(len(monthly)), monthly["spend"]/1e3, color="#3498db", alpha=0.6)
        ax1.set_ylabel("Spend (NPR Thousands)")
        ax1.set_xticks(range(len(monthly))); ax1.set_xticklabels(labels, fontsize=7)
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly)), monthly["roas"], "o-", color="#e74c3c", lw=2, ms=5)
        ax2.axhline(y=1, color="gray", ls="--", lw=1); ax2.set_ylabel("ROAS")
        ax1.set_title("Monthly Marketing Spend vs ROAS", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

    with t2:
        bw = mkt["bw"]
        col1, col2 = st.columns(2)
        with col1:
            colors = ["#3498db","#2ecc71","#f39c12","#e74c3c","#8e44ad"][:len(bw)]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(bw["booking_window"].astype(str), bw["bookings"], color=colors, alpha=0.85)
            ax.set_title("Bookings by Lead-Time Window", fontweight="bold")
            ax.set_ylabel("Bookings"); ax.tick_params(axis="x", rotation=20)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(bw["booking_window"].astype(str), bw["avg_adr"], color=colors, alpha=0.85)
            ax.set_title("ADR by Lead-Time Window", fontweight="bold")
            ax.set_ylabel("NPR"); ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
            ax.tick_params(axis="x", rotation=20)
            plt.tight_layout(); st.pyplot(fig)

    with t3:
        recs = mkt["recs"]
        for _, row in recs.iterrows():
            icon = "🔴" if row["priority"] == "High" else "🟡"
            st.markdown(f"{icon} **{row['recommendation']}**")
            st.caption(f"Expected impact: {row['expected_impact']}")
            st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: F&B
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🍽️ F&B Intelligence":
    st.title("🍽️ F&B Intelligence")
    fb_res = run_fb(fb)

    t1, t2, t3 = st.tabs(["Category Performance", "Menu Engineering Matrix", "Trends"])

    with t1:
        cat = fb_res["category"]
        col1, col2 = st.columns(2)
        with col1:
            colors = plt.cm.tab10.colors[:len(cat)]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].barh(cat["category"], cat["total_revenue"]/1e6, color=colors, alpha=0.85)
            axes[0].set_xlabel("Revenue (NPR M)"); axes[0].set_title("Revenue by Category")
            axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:.1f}M"))
            axes[0].invert_yaxis()
            axes[1].barh(cat["category"], cat["avg_gp_margin"], color=colors, alpha=0.85)
            axes[1].set_xlabel("GP Margin %"); axes[1].set_title("Avg GP Margin %")
            axes[1].axvline(x=60, color="red", ls="--", lw=1)
            axes[1].invert_yaxis()
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(
                cat[["category","txn_count","total_revenue","avg_gp_margin","revenue_share_pct"]]
                .rename(columns={"category":"Category","txn_count":"Transactions",
                                  "total_revenue":"Revenue (NPR)","avg_gp_margin":"GP Margin %",
                                  "revenue_share_pct":"Share %"}),
                hide_index=True, use_container_width=True
            )

    with t2:
        menu = fb_res["menu"]
        c1, c2, c3, c4 = st.columns(4)
        for col_ui, cat_label, color in zip(
            [c1, c2, c3, c4],
            ["⭐ Star", "🐎 Plowhorse", "❓ Puzzle", "🐕 Dog"],
            ["#2ecc71","#3498db","#f39c12","#e74c3c"]
        ):
            items = menu[menu["menu_category"] == cat_label]["item"].tolist()
            col_ui.markdown(f"**{cat_label}**")
            for item in items:
                col_ui.markdown(f"- {item}")

        # Scatter matrix
        fig, ax = plt.subplots(figsize=(11, 7))
        color_map = {"⭐ Star":"#2ecc71","🐎 Plowhorse":"#3498db","❓ Puzzle":"#f39c12","🐕 Dog":"#e74c3c"}
        for cat_label, grp in menu.groupby("menu_category"):
            ax.scatter(grp["qty_sold"], grp["avg_gp_margin"],
                       c=color_map.get(cat_label,"gray"),
                       s=grp["total_revenue"]/10000, label=cat_label,
                       alpha=0.75, edgecolors="white", linewidths=0.5)
            for _, row in grp.iterrows():
                ax.annotate(row["item"], (row["qty_sold"], row["avg_gp_margin"]),
                            fontsize=7, alpha=0.8, xytext=(3,3), textcoords="offset points")
        pm = menu["qty_sold"].median(); mm = menu["avg_gp_margin"].median()
        ax.axvline(x=pm, color="gray", ls="--", lw=1, alpha=0.6)
        ax.axhline(y=mm, color="gray", ls="--", lw=1, alpha=0.6)
        ax.set_xlabel("Quantity Sold"); ax.set_ylabel("GP Margin %")
        ax.legend(); ax.grid(alpha=0.2)
        ax.set_title("Menu Engineering Matrix", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)

    with t3:
        monthly = fb_res["monthly"]
        labels  = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
        fig, ax1 = plt.subplots(figsize=(13, 4))
        ax1.bar(range(len(monthly)), monthly["revenue"]/1e6, color="#f39c12", alpha=0.7)
        ax1.bar(range(len(monthly)), monthly["cogs"]/1e6, color="#e74c3c", alpha=0.5)
        ax1.set_xticks(range(len(monthly))); ax1.set_xticklabels(labels, fontsize=7)
        ax1.set_ylabel("NPR Millions")
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.1f}M"))
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly)), monthly["gp_margin_pct"], "o-",
                 color="#2ecc71", lw=2, ms=5)
        ax2.axhline(y=60, color="red", ls="--", lw=1, alpha=0.5)
        ax2.set_ylabel("GP Margin %"); ax2.set_ylim(0, 100)
        ax1.set_title("Monthly F&B Revenue & GP Margin", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════

elif page == "⚙️ Operations Intelligence":
    st.title("⚙️ Operations Intelligence")
    ops = run_ops(costs, occupancy)

    total = ops["summary"]["total_cost_npr"]
    by_cat = ops["summary"]["by_category"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Cost (2 yrs)", _fmt_npr(total))
    c2.metric("Highest Cost Dept", by_cat.index[0])
    c3.metric("Lowest Cost Dept", by_cat.index[-1])

    t1, t2, t3 = st.tabs(["Cost Breakdown", "CPOR Analysis", "YoY Comparison"])

    with t1:
        col1, col2 = st.columns(2)
        with col1:
            colors = plt.cm.tab10.colors[:len(by_cat)]
            fig, ax = plt.subplots(figsize=(7, 5))
            ax.barh(by_cat.index, by_cat.values/1e6, color=colors, alpha=0.85)
            ax.set_xlabel("NPR Millions"); ax.set_title("Total Cost by Department", fontweight="bold")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x,_: f"{x:.1f}M"))
            ax.invert_yaxis(); plt.tight_layout(); st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.pie(by_cat.values, labels=by_cat.index, colors=colors,
                   autopct="%1.1f%%", startangle=140, pctdistance=0.82)
            ax.set_title("Cost Share", fontweight="bold")
            plt.tight_layout(); st.pyplot(fig)

        # Monthly trend
        monthly = ops["monthly"]
        labels  = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
        fig, ax1 = plt.subplots(figsize=(13, 4))
        colors2 = ["#3498db" if y == 2023 else "#e05c2a" for y in monthly["year"]]
        ax1.bar(range(len(monthly)), monthly["cost_npr"]/1e6, color=colors2, alpha=0.75)
        ax1.set_xticks(range(len(monthly))); ax1.set_xticklabels(labels, fontsize=7)
        ax1.set_ylabel("Cost (NPR Millions)")
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:.1f}M"))
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly)), monthly["cpor"], "o--", color="#2ecc71", lw=2, ms=5)
        ax2.set_ylabel("CPOR (NPR)")
        ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
        ax1.set_title("Monthly Cost vs CPOR", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

    with t2:
        cpor_df = ops["cpor"]
        fig, ax = plt.subplots(figsize=(10, 4))
        bar_colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(cpor_df)))
        bars = ax.bar(cpor_df["category"], cpor_df["avg_cpor_npr"],
                      color=bar_colors, alpha=0.85)
        ax.set_ylabel("CPOR (NPR)"); ax.set_title("Avg CPOR by Department", fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v,_: f"{v:,.0f}"))
        ax.tick_params(axis="x", rotation=30)
        for bar, v in zip(bars, cpor_df["avg_cpor_npr"]):
            ax.text(bar.get_x()+bar.get_width()/2, v+5, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=8)
        plt.tight_layout(); st.pyplot(fig)
        st.dataframe(cpor_df.rename(columns={"category":"Department","avg_cpor_npr":"Avg CPOR (NPR)"}),
                     hide_index=True, use_container_width=True)

    with t3:
        yoy = ops["yoy"]
        if "yoy_change_pct" in yoy.columns:
            yoy_sorted = yoy.sort_values("yoy_change_pct", ascending=False)
            fig, ax = plt.subplots(figsize=(10, 4))
            bar_colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in yoy_sorted["yoy_change_pct"]]
            bars = ax.barh(yoy_sorted["category"], yoy_sorted["yoy_change_pct"],
                           color=bar_colors, alpha=0.85)
            ax.set_xlabel("YoY Change %"); ax.axvline(x=0, color="black", lw=0.8)
            ax.set_title("Cost YoY Change by Department (2023 → 2024)", fontweight="bold")
            ax.grid(axis="x", alpha=0.3); plt.tight_layout(); st.pyplot(fig)
            display_cols = ["category"] + [c for c in [2023, 2024, "yoy_change_pct", "yoy_change_npr"] if c in yoy.columns]
            st.dataframe(yoy[display_cols], hide_index=True, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: SENTIMENT
# ══════════════════════════════════════════════════════════════════════════════

elif page == "💬 Sentiment & NLP":
    st.title("💬 Guest Sentiment & NLP Analysis")
    nlp = run_nlp(reviews)

    scored = nlp["scored"]
    overall_avg   = scored["rating"].mean()
    positive_rate = (scored["sentiment_label"] == "Positive").mean() * 100
    negative_rate = (scored["sentiment_label"] == "Negative").mean() * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Avg Rating", f"{overall_avg:.2f} / 5.0")
    c2.metric("Positive Reviews",   f"{positive_rate:.1f}%")
    c3.metric("Negative Reviews",   f"{negative_rate:.1f}%")
    c4.metric("Total Reviews",      f"{len(scored):,}")

    t1, t2, t3, t4 = st.tabs(["Rating Trend", "Platform Analysis", "Topic Sentiment", "Top Keywords"])

    with t1:
        monthly = nlp["monthly"]
        labels  = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
        fig, ax1 = plt.subplots(figsize=(13, 4))
        ax1.bar(range(len(monthly)), monthly["review_count"], color="#c0ddf5", alpha=0.7)
        ax1.set_xticks(range(len(monthly))); ax1.set_xticklabels(labels, fontsize=7)
        ax1.set_ylabel("Review Count")
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly)), monthly["avg_rating"], "o-", color="#e74c3c", lw=2.5, ms=5)
        ax2.plot(range(len(monthly)), monthly["positive_pct"]/20, "s--", color="#2ecc71", lw=1.5, ms=4)
        ax2.set_ylabel("Rating / Scaled %"); ax2.set_ylim(0, 7)
        ax1.set_title("Monthly Review Volume & Rating Trend", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

    with t2:
        plat = nlp["platform"]
        col1, col2 = st.columns(2)
        with col1:
            colors = plt.cm.tab10.colors[:len(plat)]
            fig, ax = plt.subplots(figsize=(6, 4))
            bars = ax.bar(plat["platform"], plat["avg_rating"], color=colors, alpha=0.85)
            ax.axhline(y=4.0, color="red", ls="--", lw=1, alpha=0.7)
            ax.set_title("Avg Rating by Platform", fontweight="bold")
            ax.set_ylabel("Rating"); ax.set_ylim(0, 5.5)
            for bar, v in zip(bars, plat["avg_rating"]):
                ax.text(bar.get_x()+bar.get_width()/2, v+0.05, f"{v:.2f}",
                        ha="center", fontsize=10, fontweight="bold")
            ax.tick_params(axis="x", rotation=20); plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(
                plat[["platform","review_count","avg_rating","positive_pct","negative_pct"]]
                .rename(columns={"platform":"Platform","review_count":"Reviews",
                                  "avg_rating":"Avg Rating","positive_pct":"Positive %",
                                  "negative_pct":"Negative %"}),
                hide_index=True, use_container_width=True
            )

    with t3:
        matrix = nlp["matrix"]
        fig, ax = plt.subplots(figsize=(11, 5))
        x = range(len(matrix)); w = 0.28
        ax.bar([i-w for i in x], matrix["Positive"], width=w, color="#2ecc71", alpha=0.85, label="Positive")
        ax.bar([i   for i in x], matrix["Neutral"],  width=w, color="#f39c12", alpha=0.85, label="Neutral")
        ax.bar([i+w for i in x], matrix["Negative"], width=w, color="#e74c3c", alpha=0.85, label="Negative")
        ax.set_xticks(x); ax.set_xticklabels(matrix["topics"], rotation=20, ha="right")
        ax.set_ylabel("Review Count"); ax.legend(); ax.grid(axis="y", alpha=0.3)
        ax.set_title("Sentiment by Topic", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)
        st.dataframe(
            matrix[["topics","Positive","Neutral","Negative","pos_pct","neg_pct"]]
            .rename(columns={"topics":"Topic","pos_pct":"Positive %","neg_pct":"Negative %"}),
            hide_index=True, use_container_width=True
        )

    with t4:
        freq = nlp["freq"].head(20)
        fig, ax = plt.subplots(figsize=(10, 6))
        c = plt.cm.Blues(np.linspace(0.4, 0.9, len(freq)))[::-1]
        ax.barh(freq["word"], freq["count"], color=c, alpha=0.9)
        ax.invert_yaxis(); ax.set_xlabel("Frequency")
        ax.set_title("Top 20 Keywords in Guest Reviews", fontweight="bold")
        ax.grid(axis="x", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

        st.markdown("#### Sample Positive Reviews")
        pos_samples = scored[scored["sentiment_label"]=="Positive"]["review_text"].head(5).tolist()
        for r in pos_samples:
            st.success(r)

        st.markdown("#### Sample Negative Reviews")
        neg_samples = scored[scored["sentiment_label"]=="Negative"]["review_text"].head(5).tolist()
        for r in neg_samples:
            st.error(r)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: COMPETITOR INTELLIGENCE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🏆 Competitor Intelligence":
    st.title("🏆 Competitor Rate Intelligence")
    st.caption("Moxy Kathmandu benchmarked against 6 Kathmandu competitors · Jan 2023 – Dec 2024")

    from modules.competitor_intelligence import COMPETITORS

    with st.spinner("Loading competitor data…"):
        comp = run_competitor()

    pos    = comp["position"]
    parity = comp["parity"]
    gap_df = comp["gap"]

    # KPI row
    moxy_row  = pos[pos["hotel"] == "Moxy Kathmandu"].iloc[0]
    best_comp = pos[pos["hotel"] != "Moxy Kathmandu"].iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Moxy Market Rank",     f"#{moxy_row['market_rank']} of {len(COMPETITORS)}")
    c2.metric("Moxy Avg ADR",         f"NPR {moxy_row['avg_adr']:,.0f}")
    c3.metric("Under-priced Days",    f"{parity['underpriced_days']} ({parity['underpriced_pct']:.1f}%)")
    c4.metric("Revenue Left on Table",_fmt_npr(parity["est_revenue_left_npr"]))

    st.markdown("---")
    t1, t2, t3, t4 = st.tabs(["Market Position", "Monthly Rate Trend",
                                "Pricing Gap Heatmap", "Recommendations"])

    with t1:
        col1, col2 = st.columns([3, 2])
        with col1:
            colors = [COMPETITORS[h]["color"] for h in pos["hotel"]]
            fig, ax = plt.subplots(figsize=(8, 5))
            bars = ax.barh(pos["hotel"], pos["avg_adr"], color=colors, alpha=0.85)
            for i, (bar, row) in enumerate(zip(bars, pos.itertuples())):
                if row.hotel == "Moxy Kathmandu":
                    bar.set_edgecolor("black"); bar.set_linewidth(2.5)
                ax.text(bar.get_width() + 100, bar.get_y() + bar.get_height() / 2,
                        f"NPR {row.avg_adr:,.0f}", va="center", fontsize=8)
            ax.set_xlabel("Average ADR (NPR)")
            ax.set_title("Competitive Set — Average ADR", fontweight="bold")
            ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
            ax.invert_yaxis(); ax.grid(axis="x", alpha=0.3)
            plt.tight_layout(); st.pyplot(fig)

        with col2:
            display = pos[["hotel", "star_rating", "avg_adr", "peak_adr",
                            "low_adr", "market_rank", "index_vs_moxy"]].copy()
            display.columns = ["Hotel", "⭐", "Avg ADR", "Peak ADR",
                                "Low ADR", "Rank", "Index vs Moxy"]
            st.dataframe(display, hide_index=True, use_container_width=True)

        # Rate distribution box plot
        hotels    = list(COMPETITORS.keys())
        rates_df  = comp["rates"]
        data      = [rates_df[h].values for h in hotels]
        clrs      = [COMPETITORS[h]["color"] for h in hotels]
        fig, ax   = plt.subplots(figsize=(12, 4))
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops={"color": "black", "lw": 2})
        for patch, c in zip(bp["boxes"], clrs):
            patch.set_facecolor(c); patch.set_alpha(0.75)
        ax.set_xticks(range(1, len(hotels) + 1))
        ax.set_xticklabels(hotels, rotation=25, ha="right", fontsize=9)
        ax.set_ylabel("ADR (NPR)")
        ax.set_title("ADR Distribution — Full Competitive Set (2023-2024)", fontweight="bold")
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        ax.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

    with t2:
        monthly = comp["monthly"]
        labels  = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
        x       = range(len(monthly))

        # All competitors
        fig, axes = plt.subplots(2, 1, figsize=(14, 10))
        for hotel in hotels:
            lw    = 3.0 if hotel == "Moxy Kathmandu" else 1.2
            ls    = "-"  if hotel == "Moxy Kathmandu" else "--"
            alpha = 1.0  if hotel == "Moxy Kathmandu" else 0.65
            marker = "o" if hotel == "Moxy Kathmandu" else None
            axes[0].plot(x, monthly[hotel], color=COMPETITORS[hotel]["color"],
                         lw=lw, ls=ls, alpha=alpha, label=hotel, marker=marker, ms=4)
        axes[0].set_xticks(x); axes[0].set_xticklabels(labels, fontsize=7)
        axes[0].set_ylabel("ADR (NPR)")
        axes[0].set_title("All Competitors — Monthly ADR", fontweight="bold")
        axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axes[0].legend(fontsize=8, loc="upper left"); axes[0].grid(alpha=0.3)

        # Focus: direct comps
        focus = ["Moxy Kathmandu", "Aloft Thamel", "Hotel Shanker"]
        for hotel in focus:
            lw = 2.5 if hotel == "Moxy Kathmandu" else 1.5
            axes[1].plot(x, monthly[hotel], color=COMPETITORS[hotel]["color"],
                         lw=lw, label=hotel, marker="o", ms=4)
        axes[1].fill_between(x, monthly["Aloft Thamel"], monthly["Hotel Shanker"],
                             alpha=0.08, color="gray", label="Comp range")
        axes[1].set_xticks(x); axes[1].set_xticklabels(labels, fontsize=7)
        axes[1].set_ylabel("ADR (NPR)")
        axes[1].set_title("Moxy vs Direct Comps (Aloft & Shanker)", fontweight="bold")
        axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
        axes[1].legend(fontsize=9); axes[1].grid(alpha=0.3)
        plt.tight_layout(); st.pyplot(fig)

    with t3:
        # Heatmap
        pivot = gap_df.groupby(["year", "month_name"])["gap_vs_direct"].mean().unstack(0).round(0)
        month_order = ["January","February","March","April","May","June",
                       "July","August","September","October","November","December"]
        pivot = pivot.reindex([m for m in month_order if m in pivot.index])

        fig, ax = plt.subplots(figsize=(9, 7))
        vmax = max(abs(pivot.values[~np.isnan(pivot.values)]).max(), 1)
        im   = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn",
                         vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        plt.colorbar(im, ax=ax, label="Gap NPR (Green = Under-priced vs direct comps)")
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:+.0f}", ha="center", va="center", fontsize=8)
        ax.set_title("Moxy ADR Gap vs Direct Comps\n"
                     "(Green = Under-priced, Red = Over-priced)", fontweight="bold")
        plt.tight_layout(); st.pyplot(fig)

        # Under-priced days table
        st.markdown("#### High-Priority Pricing Opportunities (Under-priced days)")
        opps = comp["opportunities"]
        if len(opps):
            under = opps[opps["action"] == "RAISE RATE"].head(20).copy()
            under["date"] = pd.to_datetime(under["date"]).dt.strftime("%d %b %Y")
            under["Moxy Kathmandu"] = under["Moxy Kathmandu"].apply(lambda x: f"NPR {x:,.0f}")
            under["direct_comp_avg"] = under["direct_comp_avg"].apply(lambda x: f"NPR {x:,.0f}")
            under["gap_vs_direct"] = under["gap_vs_direct"].apply(lambda x: f"NPR {x:,.0f}")
            st.dataframe(
                under[["date", "day_of_week", "Moxy Kathmandu",
                        "direct_comp_avg", "gap_vs_direct", "action"]]
                .rename(columns={"date": "Date", "day_of_week": "Day",
                                  "Moxy Kathmandu": "Moxy ADR",
                                  "direct_comp_avg": "Comp Avg ADR",
                                  "gap_vs_direct": "Gap", "action": "Action"}),
                hide_index=True, use_container_width=True
            )

    with t4:
        recs = comp["recommendations"]
        for _, row in recs.iterrows():
            icon = "🔴" if row["priority"] == "High" else "🟡"
            st.markdown(f"{icon} **{row['category']}** — {row['recommendation']}")
            st.caption(f"Estimated gain: **{row['estimated_gain']}**")
            st.markdown("---")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: REVENUE LEAKAGE
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🔍 Revenue Leakage":
    st.title("🔍 Revenue Leakage Detector")
    st.caption("Every NPR being lost — quantified by category with actionable fixes")

    with st.spinner("Calculating leakage across all categories…"):
        leak = run_leakage(bookings, occupancy, guests)

    summary = leak["summary"]
    total   = leak["total_leakage_npr"]

    # KPI row
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Identified Leakage", _fmt_npr(total), delta="Revenue recoverable", delta_color="inverse")
    c2.metric("Largest Source",           summary.iloc[0]["leakage_type"].split(" ", 1)[1])
    c3.metric("Under-priced Room-Nights", f"{leak['empty_leak']['is_high_leak'].sum():,} high-leak nights")
    c4.metric("OTA Commission Drain",     _fmt_npr(leak["channel_drag"][leak["channel_drag"]["is_ota"]]["commission_paid"].sum()))

    st.markdown("---")

    # Waterfall chart
    fig, ax = plt.subplots(figsize=(12, 5))
    colors  = ["#e74c3c" if v > summary["total_npr"].median() else "#f39c12"
               for v in summary["total_npr"]]
    bars = ax.barh(summary["leakage_type"], summary["total_npr"] / 1e6,
                   color=colors, alpha=0.85)
    ax.set_xlabel("Leakage (NPR Millions)")
    ax.set_title(f"Revenue Leakage Waterfall — Total: {_fmt_npr(total)}", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    ax.invert_yaxis()
    for bar, v in zip(bars, summary["total_npr"]):
        ax.text(v / 1e6 + 0.01, bar.get_y() + bar.get_height() / 2,
                f"NPR {v/1e5:.1f}L", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

    # Summary table
    st.markdown("### Leakage by Category")
    disp = summary[["leakage_type", "description", "total_npr_fmt", "priority", "action"]].copy()
    disp.columns = ["Category", "Description", "Leakage (NPR)", "Priority", "Recommended Action"]
    st.dataframe(disp, hide_index=True, use_container_width=True)

    st.markdown("---")
    t1, t2, t3, t4 = st.tabs(["Empty Rooms", "Rate Under-Pricing",
                                "Channel Drag", "Ancillary & Upsell"])

    with t1:
        empty = leak["empty_leak"]
        monthly_e = (
            empty.groupby(["year", "month", "month_name"])
            .agg(total_leakage=("leakage_npr", "sum"),
                 avg_occ=("occupancy_pct", "mean"),
                 total_empty=("empty_rooms", "sum"))
            .reset_index().sort_values(["year", "month"])
        )
        labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly_e.iterrows()]
        clrs   = ["#e74c3c" if o < 60 else "#f39c12" if o < 75 else "#2ecc71"
                  for o in monthly_e["avg_occ"]]

        fig, ax1 = plt.subplots(figsize=(14, 5))
        ax1.bar(range(len(monthly_e)), monthly_e["total_leakage"] / 1e5,
                color=clrs, alpha=0.8)
        ax1.set_xticks(range(len(monthly_e)))
        ax1.set_xticklabels(labels, fontsize=7)
        ax1.set_ylabel("Leakage (NPR Lakhs)")
        ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))
        ax2 = ax1.twinx()
        ax2.plot(range(len(monthly_e)), monthly_e["avg_occ"],
                 "o-", color="#1a6fbf", lw=2.5, ms=5, label="Avg Occ %")
        ax2.axhline(y=65, color="gray", ls="--", lw=1, alpha=0.6)
        ax2.set_ylabel("Occupancy %"); ax2.set_ylim(0, 110)
        ax2.legend(loc="upper right")
        ax1.set_title("Monthly Empty Room Leakage vs Occupancy", fontweight="bold")
        ax1.grid(axis="y", alpha=0.3); plt.tight_layout(); st.pyplot(fig)

        col1, col2 = st.columns(2)
        col1.metric("Total Empty Room Leakage", _fmt_npr(empty["leakage_npr"].sum()))
        col2.metric("High-Leak Nights (Occ <55%)", f"{empty['is_high_leak'].sum():,} nights")

        st.markdown("**Worst 15 days by leakage**")
        worst = empty.nlargest(15, "leakage_npr")[
            ["date", "month_name", "day_of_week", "occupancy_pct",
             "empty_rooms", "recoverable", "actual_adr", "leakage_npr"]
        ].copy()
        worst["date"] = pd.to_datetime(worst["date"]).dt.strftime("%d %b %Y")
        worst["actual_adr"]  = worst["actual_adr"].apply(lambda x: f"NPR {x:,.0f}")
        worst["leakage_npr"] = worst["leakage_npr"].apply(lambda x: f"NPR {x:,.0f}")
        st.dataframe(worst.rename(columns={
            "date": "Date", "month_name": "Month", "day_of_week": "Day",
            "occupancy_pct": "Occ %", "empty_rooms": "Empty Rooms",
            "recoverable": "Recoverable", "actual_adr": "ADR", "leakage_npr": "Leakage"
        }), hide_index=True, use_container_width=True)

    with t2:
        rate_l = leak["rate_leak"]
        by_room = (
            rate_l.groupby("room_type")
            .agg(total_leakage=("leakage_npr", "sum"),
                 avg_gap=("rate_gap", "mean"),
                 bookings=("booking_id", "count"))
            .reset_index().sort_values("total_leakage", ascending=False)
        )
        col1, col2 = st.columns(2)
        with col1:
            clrs = plt.cm.Reds(np.linspace(0.4, 0.9, len(by_room)))[::-1]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(by_room["room_type"], by_room["total_leakage"] / 1e5,
                   color=clrs, alpha=0.85)
            ax.set_title("Rate Leakage by Room Type", fontweight="bold")
            ax.set_ylabel("NPR Lakhs")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))
            ax.tick_params(axis="x", rotation=20); plt.tight_layout(); st.pyplot(fig)
        with col2:
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(by_room["room_type"], by_room["avg_gap"], color=clrs, alpha=0.85)
            ax.set_title("Avg Rate Gap per Booking (NPR)", fontweight="bold")
            ax.set_ylabel("NPR")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.tick_params(axis="x", rotation=20)
            for i, v in enumerate(by_room["avg_gap"]):
                ax.text(i, v + 20, f"{v:,.0f}", ha="center", fontsize=9)
            plt.tight_layout(); st.pyplot(fig)

        st.metric("Total Rate Leakage", _fmt_npr(rate_l["leakage_npr"].sum()))
        st.markdown("**Most under-priced bookings (top 15)**")
        worst_rate = rate_l.nlargest(15, "leakage_npr")[
            ["booking_id", "checkin_date", "room_type", "channel",
             "adr", "benchmark_adr", "rate_gap", "nights", "leakage_npr"]
        ].copy()
        worst_rate["checkin_date"] = pd.to_datetime(worst_rate["checkin_date"]).dt.strftime("%d %b %Y")
        for col in ["adr", "benchmark_adr", "rate_gap"]:
            worst_rate[col] = worst_rate[col].apply(lambda x: f"NPR {x:,.0f}")
        worst_rate["leakage_npr"] = worst_rate["leakage_npr"].apply(lambda x: f"NPR {x:,.0f}")
        st.dataframe(worst_rate, hide_index=True, use_container_width=True)

    with t3:
        drag = leak["channel_drag"]
        col1, col2 = st.columns(2)
        with col1:
            clrs = plt.cm.tab10.colors[:len(drag)]
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].barh(drag["channel"], drag["gross_revenue"] / 1e6,
                         color=clrs, alpha=0.85, label="Gross")
            axes[0].barh(drag["channel"], drag["net_revenue"] / 1e6,
                         color=clrs, alpha=0.4, label="Net")
            axes[0].set_xlabel("NPR Millions"); axes[0].set_title("Gross vs Net Revenue")
            axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
            axes[0].legend()

            ota_drag = drag[drag["is_ota"]]
            axes[1].bar(ota_drag["channel"], ota_drag["commission_paid"] / 1e5,
                        color="#e74c3c", alpha=0.85)
            axes[1].set_title("OTA Commission Drag (NPR Lakhs)")
            axes[1].set_ylabel("NPR Lakhs")
            axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))
            axes[1].tick_params(axis="x", rotation=20)
            plt.tight_layout(); st.pyplot(fig)
        with col2:
            st.dataframe(
                drag[["channel", "bookings", "gross_revenue", "commission_paid",
                       "avg_commission_rate", "is_ota"]]
                .rename(columns={"channel": "Channel", "bookings": "Bookings",
                                  "gross_revenue": "Gross Rev (NPR)",
                                  "commission_paid": "Commission (NPR)",
                                  "avg_commission_rate": "Comm Rate %",
                                  "is_ota": "OTA?"}),
                hide_index=True, use_container_width=True
            )

        total_ota_comm = drag[drag["is_ota"]]["commission_paid"].sum()
        c1, c2 = st.columns(2)
        c1.metric("Total OTA Commission Paid",   _fmt_npr(total_ota_comm))
        c2.metric("If 15% shifted to Direct",    _fmt_npr(total_ota_comm * 0.15), delta="saved annually")

        # Cancellation leakage
        st.markdown("### Cancellation Leakage")
        cancel_sum = leak["cancel_sum"]
        st.dataframe(
            cancel_sum.rename(columns={
                "leakage_category": "Lead Category", "channel": "Channel",
                "cancellations": "Cancellations",
                "potential_revenue": "Potential Revenue (NPR)",
                "recoverable_npr": "Recoverable (NPR)"
            }),
            hide_index=True, use_container_width=True
        )
        st.metric("Total Recoverable from Cancellations",
                  _fmt_npr(cancel_sum["recoverable_npr"].sum()))

    with t4:
        col1, col2 = st.columns(2)

        # Ancillary
        with col1:
            st.markdown("#### Ancillary Spend Leakage")
            anc_sum = leak["anc_sum"]
            clrs = ["#e74c3c", "#f39c12", "#f1c40f", "#2ecc71"][:len(anc_sum)]
            fig, ax = plt.subplots(figsize=(6, 4))
            ax.bar(anc_sum["leakage_category"].astype(str), anc_sum["total_gap"] / 1e5,
                   color=clrs, alpha=0.85)
            ax.set_title("Ancillary Spend Gap by Category", fontweight="bold")
            ax.set_ylabel("Gap (NPR Lakhs)")
            ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))
            ax.tick_params(axis="x", rotation=20); plt.tight_layout(); st.pyplot(fig)
            st.metric("Total Ancillary Leakage",  _fmt_npr(anc_sum["total_gap"].sum()))

        # LOS + Upsell
        with col2:
            los   = leak["los_data"]
            ups   = leak["upsell_data"]
            st.markdown("#### Length-of-Stay Leakage")
            st.metric("1-Night Bookings",       f"{los['total_one_night']:,}")
            st.metric("Convertible to 2 nights", f"{los['convertible']:,} guests")
            st.metric("Potential Revenue",        _fmt_npr(los["potential_npr"]))

            st.markdown("#### Upsell Leakage (Standard → Superior)")
            st.metric("Standard Bookings",       f"{ups['standard_bookings']:,}")
            st.metric("Convertible at Check-in", f"{ups['convertible']:,} guests")
            st.metric("ADR Uplift per Guest",     f"NPR {ups['adr_uplift']:,.0f}")
            st.metric("Potential Revenue",        _fmt_npr(ups["potential_npr"]))


# ══════════════════════════════════════════════════════════════════════════════
# PAGE: OPPORTUNITY SUMMARY
# ══════════════════════════════════════════════════════════════════════════════

elif page == "🎯 Opportunity Summary":
    st.title("🎯 Consolidated Opportunity Summary")
    st.markdown("Every ranked opportunity surfaced across all intelligence modules.")
    st.markdown("---")

    rev = run_revenue(bookings, occupancy)
    mkt = run_marketing(marketing, bookings)
    fb_res = run_fb(fb)
    nlp = run_nlp(reviews)

    opportunities = [
        {"#": 1,  "Area": "💰 Revenue",    "Priority": "🔴 High",   "Opportunity": "Shift 10% OTA bookings to Direct — saves ~15% commission",          "Est. Impact": f"NPR {rev['kpis']['Commission Paid (NPR)']*0.1:,.0f}"},
        {"#": 2,  "Area": "💰 Revenue",    "Priority": "🔴 High",   "Opportunity": "Monsoon bundle packages to raise ADR 8% (Jun-Aug)",                   "Est. Impact": "NPR 300-500K revenue uplift"},
        {"#": 3,  "Area": "💰 Revenue",    "Priority": "🔴 High",   "Opportunity": "10pp occupancy uplift via targeted promotions in sub-55% nights",     "Est. Impact": "NPR 1-2M additional room revenue"},
        {"#": 4,  "Area": "📣 Marketing",  "Priority": "🔴 High",   "Opportunity": f"Double investment in highest-ROAS channel: {mkt['channel_roas'].iloc[0]['channel']}", "Est. Impact": "15-20% revenue uplift"},
        {"#": 5,  "Area": "📣 Marketing",  "Priority": "🔴 High",   "Opportunity": "Activate Dashain/Tihar early-bird packages 60 days ahead",            "Est. Impact": "Festival season +15%"},
        {"#": 6,  "Area": "🍽️ F&B",       "Priority": "🔴 High",   "Opportunity": "Launch premium Himalayan tasting menu at NPR 3,500",                  "Est. Impact": "NPR 500K+ incremental monthly"},
        {"#": 7,  "Area": "🍽️ F&B",       "Priority": "🔴 High",   "Opportunity": "Feature Star items prominently; remove Dog items from menu",          "Est. Impact": "+8-12% F&B revenue"},
        {"#": 8,  "Area": "⚙️ Operations", "Priority": "🔴 High",   "Opportunity": "IoT smart energy meters → 12-18% utility cost saving",               "Est. Impact": "NPR 250-400K/year"},
        {"#": 9,  "Area": "💬 Sentiment",  "Priority": "🔴 High",   "Opportunity": f"Fix top-negative topic: {nlp['matrix'].sort_values('neg_pct',ascending=False).iloc[0]['topics']}", "Est. Impact": "Rating uplift → +5% bookings"},
        {"#": 10, "Area": "👥 Guest",      "Priority": "🟡 Medium", "Opportunity": "Loyalty referral programme → repeat guest rate +10%",                 "Est. Impact": "LTV increase across Gold/Platinum"},
        {"#": 11, "Area": "🍽️ F&B",       "Priority": "🟡 Medium", "Opportunity": "Happy Hour bar promotion (5-7 PM)",                                   "Est. Impact": "Bar revenue +15% off-peak"},
        {"#": 12, "Area": "⚙️ Operations", "Priority": "🟡 Medium", "Opportunity": "Preventive maintenance schedule",                                     "Est. Impact": "30% reduction in emergency repairs"},
        {"#": 13, "Area": "💰 Revenue",    "Priority": "🟡 Medium", "Opportunity": "Upsell 15% Standard guests to Superior at check-in",                  "Est. Impact": "NPR 200-400K additional revenue"},
        {"#": 14, "Area": "⚙️ Operations", "Priority": "🟡 Medium", "Opportunity": "Cross-train staff for monsoon low season",                            "Est. Impact": "NPR 150-200K payroll saving"},
        {"#": 15, "Area": "📣 Marketing",  "Priority": "🟡 Medium", "Opportunity": "SEO & Google Hotel Ads for direct website channel",                   "Est. Impact": "Direct bookings +20% over 6 months"},
    ]

    df_opps = pd.DataFrame(opportunities)

    # Filter
    col1, col2 = st.columns(2)
    with col1:
        area_filter = st.multiselect(
            "Filter by area",
            options=df_opps["Area"].unique().tolist(),
            default=df_opps["Area"].unique().tolist(),
        )
    with col2:
        priority_filter = st.multiselect(
            "Filter by priority",
            options=["🔴 High", "🟡 Medium"],
            default=["🔴 High", "🟡 Medium"],
        )

    filtered = df_opps[df_opps["Area"].isin(area_filter) & df_opps["Priority"].isin(priority_filter)]
    st.dataframe(filtered, hide_index=True, use_container_width=True, height=500)

    st.markdown("---")
    # Area bar chart
    area_counts = df_opps.groupby("Area").size().reset_index(name="Opportunities")
    colors = plt.cm.Set2.colors[:len(area_counts)]
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.barh(area_counts["Area"], area_counts["Opportunities"], color=colors, alpha=0.85)
    ax.set_xlabel("Number of Opportunities")
    ax.set_title("Opportunities by Business Area", fontweight="bold")
    ax.grid(axis="x", alpha=0.3); plt.tight_layout()
    st.pyplot(fig)
