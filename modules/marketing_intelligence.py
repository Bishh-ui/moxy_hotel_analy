"""
Moxy Hotel Kathmandu - Marketing Intelligence Module
Analyses channel ROAS, cost-per-booking, booking window patterns,
and surfaces the most profitable acquisition strategy.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

FIG_DIR = "reports/marketing"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Channel ROAS ───────────────────────────────────────────────────────────

def channel_roas(marketing: pd.DataFrame) -> pd.DataFrame:
    ch = (
        marketing.groupby("channel")
        .agg(
            total_spend=("spend_npr",              "sum"),
            total_revenue=("attributed_revenue",   "sum"),
            total_bookings=("attributed_bookings", "sum"),
        )
        .reset_index()
    )
    ch["roas"]              = (ch["total_revenue"] / ch["total_spend"]).round(2)
    ch["cost_per_booking"]  = (ch["total_spend"]   / ch["total_bookings"]).round(2)
    ch["revenue_per_booking"] = (ch["total_revenue"] / ch["total_bookings"]).round(2)
    ch.sort_values("roas", ascending=False, inplace=True)
    return ch


def plot_channel_roas(ch: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Marketing Channel Performance", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(ch)]

    ax = axes[0]
    bars = ax.barh(ch["channel"], ch["roas"], color=colors, alpha=0.85)
    ax.set_xlabel("Return on Ad Spend (ROAS)")
    ax.set_title("ROAS by Channel")
    ax.axvline(x=1, color="red", ls="--", lw=1.2, label="Break-even (1x)")
    ax.legend()
    for bar, v in zip(bars, ch["roas"]):
        ax.text(v + 0.05, bar.get_y() + bar.get_height() / 2,
                f"{v:.1f}x", va="center", fontsize=9)

    ax2 = axes[1]
    ax2.barh(ch["channel"], ch["cost_per_booking"], color=colors, alpha=0.85)
    ax2.set_xlabel("Cost Per Booking (NPR)")
    ax2.set_title("Cost per Booking by Channel")
    ax2.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    for bar, v in zip(ax2.patches, ch["cost_per_booking"]):
        ax2.text(v + 50, bar.get_y() + bar.get_height() / 2,
                 f"{v:,.0f}", va="center", fontsize=8)

    plt.tight_layout()
    return _save(fig, "channel_roas.png")


# ── 2. Monthly Spend vs Revenue ───────────────────────────────────────────────

def monthly_spend_revenue(marketing: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        marketing.groupby(["year", "month", "month_name"])
        .agg(
            spend=("spend_npr",              "sum"),
            revenue=("attributed_revenue",   "sum"),
            bookings=("attributed_bookings", "sum"),
        )
        .reset_index()
        .sort_values(["year", "month"])
    )
    monthly["roas"]             = (monthly["revenue"] / monthly["spend"]).round(2)
    monthly["cost_per_booking"] = (monthly["spend"] / monthly["bookings"]).round(2)
    return monthly


def plot_monthly_spend(monthly: pd.DataFrame) -> str:
    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Monthly Marketing Spend vs Revenue", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]
    x      = range(len(monthly))

    ax1.bar(x, monthly["spend"] / 1e3, color="#3498db", alpha=0.6, label="Spend (k NPR)")
    ax1.set_ylabel("Spend (NPR Thousands)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["roas"], "o-", color="#e74c3c", lw=2, ms=5, label="ROAS")
    ax2.set_ylabel("ROAS")
    ax2.axhline(y=1, color="gray", ls="--", lw=1)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "monthly_spend_roas.png")


# ── 3. Booking Window Distribution ───────────────────────────────────────────

def booking_window_analysis(bookings: pd.DataFrame) -> pd.DataFrame:
    completed = bookings[bookings["status"] == "Completed"]
    bw = (
        completed.groupby("booking_window", observed=True)
        .agg(
            bookings=("booking_id",    "count"),
            avg_adr=("adr",            "mean"),
            total_revenue=("total_revenue", "sum"),
        )
        .reset_index()
    )
    bw["revenue_share_pct"] = (bw["total_revenue"] / bw["total_revenue"].sum() * 100).round(2)
    bw["avg_adr"]           = bw["avg_adr"].round(2)
    return bw


def plot_booking_window(bw: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Moxy Kathmandu — Booking Window Analysis", fontsize=14, fontweight="bold")

    colors = ["#3498db", "#2ecc71", "#f39c12", "#e74c3c", "#8e44ad"][:len(bw)]

    axes[0].bar(bw["booking_window"].astype(str), bw["bookings"], color=colors, alpha=0.85)
    axes[0].set_title("Booking Volume by Lead-Time Window")
    axes[0].set_ylabel("Bookings")
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(bw["booking_window"].astype(str), bw["avg_adr"], color=colors, alpha=0.85)
    axes[1].set_title("Average ADR by Lead-Time Window")
    axes[1].set_ylabel("NPR")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    return _save(fig, "booking_window.png")


# ── 4. Direct vs OTA Split Trend ──────────────────────────────────────────────

def direct_vs_ota(bookings: pd.DataFrame) -> pd.DataFrame:
    completed = bookings[bookings["status"] == "Completed"].copy()
    completed["channel_group"] = completed["channel"].apply(
        lambda c: "OTA" if c.startswith("OTA") else
                  ("Direct/Corporate" if c in ["Direct Website", "Corporate"] else "Other")
    )
    split = (
        completed.groupby(["year", "month", "month_name", "channel_group"])
        .agg(revenue=("total_revenue", "sum"), bookings=("booking_id", "count"))
        .reset_index()
        .sort_values(["year", "month"])
    )
    pivot_rev = split.pivot_table(index=["year", "month", "month_name"],
                                  columns="channel_group", values="revenue", aggfunc="sum").fillna(0)
    pivot_rev = pivot_rev.reset_index()
    pivot_rev["direct_pct"] = (
        pivot_rev.get("Direct/Corporate", 0) /
        pivot_rev[["OTA", "Direct/Corporate", "Other"]].sum(axis=1) * 100
    ).round(2)
    return pivot_rev


def plot_direct_ota(pivot: pd.DataFrame) -> str:
    labels  = [f"{r['month_name'][:3]} {r['year']}" for _, r in pivot.iterrows()]
    x       = range(len(pivot))

    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — OTA vs Direct Channel Mix", fontsize=14, fontweight="bold")

    ota    = pivot.get("OTA", pd.Series(0, index=pivot.index))
    direct = pivot.get("Direct/Corporate", pd.Series(0, index=pivot.index))
    other  = pivot.get("Other", pd.Series(0, index=pivot.index))

    ax1.stackplot(x,
                  ota / 1e6, direct / 1e6, other / 1e6,
                  labels=["OTA", "Direct/Corporate", "Other"],
                  colors=["#e74c3c", "#2ecc71", "#95a5a6"], alpha=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Revenue (NPR Millions)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}M"))

    ax2 = ax1.twinx()
    ax2.plot(x, pivot["direct_pct"], "o--", color="#1a6fbf", lw=2, ms=5, label="Direct %")
    ax2.set_ylabel("Direct Channel %")
    ax2.set_ylim(0, 60)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "direct_vs_ota.png")


# ── 5. Marketing Recommendations ─────────────────────────────────────────────

def marketing_recommendations(ch: pd.DataFrame, bw: pd.DataFrame) -> pd.DataFrame:
    best_channel  = ch.iloc[0]["channel"]
    worst_channel = ch.iloc[-1]["channel"]
    best_window   = bw.sort_values("avg_adr", ascending=False).iloc[0]["booking_window"]

    recs = [
        {
            "recommendation": f"Double investment in '{best_channel}' — highest ROAS channel",
            "expected_impact": "15-20% revenue uplift",
            "priority": "High",
        },
        {
            "recommendation": f"Renegotiate or reduce spend on '{worst_channel}' — lowest ROAS",
            "expected_impact": "5-8% cost saving",
            "priority": "High",
        },
        {
            "recommendation": f"Run early-bird campaigns targeting '{best_window}' window (highest ADR)",
            "expected_impact": "8-12% ADR improvement",
            "priority": "Medium",
        },
        {
            "recommendation": "Launch loyalty referral program to shift 10% OTA guests to direct",
            "expected_impact": "NPR 1.5M+ commission saving annually",
            "priority": "High",
        },
        {
            "recommendation": "Invest in SEO and Google Hotel Ads for direct website channel",
            "expected_impact": "Direct bookings +20% over 6 months",
            "priority": "Medium",
        },
        {
            "recommendation": "Activate Dashain/Tihar package promotions 60 days in advance",
            "expected_impact": "Festival season revenue +15%",
            "priority": "High",
        },
    ]
    return pd.DataFrame(recs)


# ── Master run ────────────────────────────────────────────────────────────────

def run(marketing: pd.DataFrame, bookings: pd.DataFrame,
        out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/marketing"
    _ensure_dir()

    if verbose:
        print("\n── Marketing Intelligence ────────────────────────────")

    ch = channel_roas(marketing)
    ch.to_csv(os.path.join(out_dir, "channel_roas.csv"), index=False)
    plot_channel_roas(ch)

    monthly = monthly_spend_revenue(marketing)
    monthly.to_csv(os.path.join(out_dir, "monthly_marketing.csv"), index=False)
    plot_monthly_spend(monthly)

    bw = booking_window_analysis(bookings)
    bw.to_csv(os.path.join(out_dir, "booking_window.csv"), index=False)
    plot_booking_window(bw)

    pivot = direct_vs_ota(bookings)
    pivot.to_csv(os.path.join(out_dir, "direct_ota_split.csv"), index=False)
    plot_direct_ota(pivot)

    recs = marketing_recommendations(ch, bw)
    recs.to_csv(os.path.join(out_dir, "marketing_recommendations.csv"), index=False)

    if verbose:
        print(f"   Best ROAS channel:  {ch.iloc[0]['channel']}  ({ch.iloc[0]['roas']:.1f}x)")
        print(f"   Worst ROAS channel: {ch.iloc[-1]['channel']} ({ch.iloc[-1]['roas']:.1f}x)")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "channel_roas": ch, "monthly": monthly, "booking_window": bw,
        "direct_ota": pivot, "recommendations": recs,
    }
