"""
Moxy Hotel Kathmandu - Revenue Intelligence Module
Analyses RevPAR, ADR, occupancy trends, channel revenue leakage,
room-type contribution, and surfaces actionable revenue opportunities.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

CURRENCY = "NPR"
FIG_DIR  = "reports/revenue"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str):
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. KPI Summary ────────────────────────────────────────────────────────────

def kpi_summary(bookings: pd.DataFrame, occupancy: pd.DataFrame) -> dict:
    completed = bookings[bookings["status"] == "Completed"]

    total_revenue     = completed["total_revenue"].sum()
    total_net_revenue = completed["net_revenue"].sum()
    total_commission  = completed["commission_paid"].sum()
    avg_adr           = completed["adr"].mean()
    avg_occupancy     = occupancy["occupancy_pct"].mean()
    avg_revpar        = occupancy["revpar"].mean()
    avg_trevpar       = occupancy["trevpar"].mean()
    cancellation_rate = (bookings["status"] == "Cancelled").mean() * 100
    total_bookings    = len(bookings)
    completed_bookings= len(completed)
    avg_los           = completed["nights"].mean()

    kpis = {
        "Total Gross Revenue (NPR)":    round(total_revenue, 2),
        "Total Net Revenue (NPR)":      round(total_net_revenue, 2),
        "Commission Paid (NPR)":        round(total_commission, 2),
        "Commission Leakage %":         round(total_commission / total_revenue * 100, 2),
        "Average ADR (NPR)":            round(avg_adr, 2),
        "Average Occupancy %":          round(avg_occupancy, 2),
        "Average RevPAR (NPR)":         round(avg_revpar, 2),
        "Average TRevPAR (NPR)":        round(avg_trevpar, 2),
        "Total Bookings":               total_bookings,
        "Completed Bookings":           completed_bookings,
        "Cancellation Rate %":          round(cancellation_rate, 2),
        "Average Length of Stay (nights)": round(avg_los, 2),
    }
    return kpis


# ── 2. Monthly Revenue Trend ──────────────────────────────────────────────────

def monthly_revenue_trend(bookings: pd.DataFrame) -> pd.DataFrame:
    completed = bookings[bookings["status"] == "Completed"].copy()
    monthly = (
        completed.groupby(["year", "month", "month_name"])
        .agg(
            gross_revenue=("total_revenue",  "sum"),
            net_revenue=("net_revenue",       "sum"),
            commission=("commission_paid",    "sum"),
            bookings=("booking_id",           "count"),
            avg_adr=("adr",                   "mean"),
            avg_los=("nights",                "mean"),
        )
        .reset_index()
        .sort_values(["year", "month"])
    )
    monthly["mom_growth_pct"] = monthly["gross_revenue"].pct_change().mul(100).round(2)
    monthly["avg_adr"]        = monthly["avg_adr"].round(2)
    monthly["avg_los"]        = monthly["avg_los"].round(2)
    return monthly


def plot_monthly_revenue(monthly: pd.DataFrame) -> str:
    fig, axes = plt.subplots(2, 1, figsize=(14, 9))
    fig.suptitle("Moxy Kathmandu — Monthly Revenue & ADR Trend", fontsize=14, fontweight="bold")

    colors = ["#1a6fbf" if y == 2023 else "#e05c2a" for y in monthly["year"]]
    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]

    ax1 = axes[0]
    bars = ax1.bar(range(len(monthly)), monthly["gross_revenue"] / 1e6, color=colors, alpha=0.85)
    ax1.plot(range(len(monthly)), monthly["net_revenue"] / 1e6, "k--o", ms=4, lw=1.5, label="Net Revenue")
    ax1.set_xticks(range(len(monthly)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Revenue (NPR Millions)")
    ax1.set_title("Gross vs Net Revenue by Month")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    ax1.legend()
    ax1.grid(axis="y", alpha=0.3)

    from matplotlib.patches import Patch
    ax1.legend(handles=[
        Patch(color="#1a6fbf", label="2023"),
        Patch(color="#e05c2a", label="2024"),
        plt.Line2D([0], [0], color="k", ls="--", label="Net Revenue"),
    ])

    ax2 = axes[1]
    ax2.plot(range(len(monthly)), monthly["avg_adr"], "o-", color="#2ecc71", lw=2, ms=5)
    ax2.set_xticks(range(len(monthly)))
    ax2.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax2.set_ylabel("Average Daily Rate (NPR)")
    ax2.set_title("Average Daily Rate (ADR) Trend")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    return _save(fig, "monthly_revenue_trend.png")


# ── 3. RevPAR & Occupancy ─────────────────────────────────────────────────────

def plot_revpar_occupancy(occupancy: pd.DataFrame) -> str:
    monthly = (
        occupancy.groupby(["year", "month", "month_name"])
        .agg(avg_occ=("occupancy_pct", "mean"),
             avg_revpar=("revpar", "mean"),
             avg_trevpar=("trevpar", "mean"))
        .reset_index()
        .sort_values(["year", "month"])
    )

    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — RevPAR vs Occupancy", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]
    x = range(len(monthly))

    ax1.bar(x, monthly["avg_occ"], color="#c0ddf5", alpha=0.9, label="Occupancy %")
    ax1.set_ylabel("Occupancy %", color="#1a6fbf")
    ax1.set_ylim(0, 115)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["avg_revpar"],  "o-", color="#e05c2a", lw=2, ms=5, label="RevPAR")
    ax2.plot(x, monthly["avg_trevpar"], "s--", color="#8e44ad", lw=1.5, ms=4, label="TRevPAR")
    ax2.set_ylabel("NPR")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "revpar_occupancy.png")


# ── 4. Room-Type Revenue Contribution ────────────────────────────────────────

def room_type_analysis(bookings: pd.DataFrame) -> pd.DataFrame:
    completed = bookings[bookings["status"] == "Completed"]
    rt = (
        completed.groupby("room_type")
        .agg(
            bookings=("booking_id",    "count"),
            total_revenue=("total_revenue", "sum"),
            net_revenue=("net_revenue",   "sum"),
            avg_adr=("adr",              "mean"),
            avg_los=("nights",           "mean"),
        )
        .reset_index()
    )
    rt["revenue_share_pct"] = (rt["total_revenue"] / rt["total_revenue"].sum() * 100).round(2)
    rt["avg_adr"]           = rt["avg_adr"].round(2)
    rt["avg_los"]           = rt["avg_los"].round(2)
    rt.sort_values("total_revenue", ascending=False, inplace=True)
    return rt


def plot_room_type_revenue(rt: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("Moxy Kathmandu — Room-Type Revenue Analysis", fontsize=14, fontweight="bold")

    colors = ["#1a6fbf", "#2ecc71", "#e05c2a", "#f39c12", "#8e44ad"]

    axes[0].barh(rt["room_type"], rt["total_revenue"] / 1e6,
                 color=colors[:len(rt)], alpha=0.85)
    axes[0].set_xlabel("Gross Revenue (NPR Millions)")
    axes[0].set_title("Revenue by Room Type")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    for i, (_, row) in enumerate(rt.iterrows()):
        axes[0].text(row["total_revenue"] / 1e6 + 0.05, i,
                     f"{row['revenue_share_pct']:.1f}%", va="center", fontsize=9)

    axes[1].pie(rt["total_revenue"], labels=rt["room_type"],
                colors=colors[:len(rt)], autopct="%1.1f%%",
                startangle=140, pctdistance=0.82)
    axes[1].set_title("Revenue Share (%)")

    plt.tight_layout()
    return _save(fig, "room_type_revenue.png")


# ── 5. Channel Revenue & Commission Leakage ───────────────────────────────────

def channel_analysis(bookings: pd.DataFrame) -> pd.DataFrame:
    completed = bookings[bookings["status"] == "Completed"]
    ch = (
        completed.groupby("channel")
        .agg(
            bookings=("booking_id",        "count"),
            gross_revenue=("total_revenue", "sum"),
            net_revenue=("net_revenue",     "sum"),
            commission=("commission_paid",  "sum"),
            avg_adr=("adr",                 "mean"),
            avg_los=("nights",              "mean"),
        )
        .reset_index()
    )
    ch["commission_rate_pct"]  = (ch["commission"] / ch["gross_revenue"] * 100).round(2)
    ch["revenue_share_pct"]    = (ch["gross_revenue"] / ch["gross_revenue"].sum() * 100).round(2)
    ch["avg_adr"]              = ch["avg_adr"].round(2)
    ch.sort_values("gross_revenue", ascending=False, inplace=True)
    return ch


def plot_channel_commission(ch: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Channel Revenue & Commission Leakage", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(ch)]

    ax = axes[0]
    x  = range(len(ch))
    bars_gross = ax.bar(x, ch["gross_revenue"] / 1e6, color=colors, alpha=0.85, label="Gross Revenue")
    bars_net   = ax.bar(x, ch["net_revenue"]   / 1e6, color=colors, alpha=0.4,  label="Net Revenue")
    ax.set_xticks(x)
    ax.set_xticklabels(ch["channel"], rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("NPR Millions")
    ax.set_title("Gross vs Net Revenue by Channel")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}M"))
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

    ax2 = axes[1]
    ax2.barh(ch["channel"], ch["commission_rate_pct"], color=colors, alpha=0.85)
    ax2.set_xlabel("Commission Rate %")
    ax2.set_title("Commission Rate by Channel")
    ax2.axvline(x=0, color="black", lw=0.8)
    for i, v in enumerate(ch["commission_rate_pct"]):
        ax2.text(v + 0.1, i, f"{v:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    return _save(fig, "channel_commission.png")


# ── 6. Cancellation Analysis ──────────────────────────────────────────────────

def cancellation_analysis(bookings: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        bookings.groupby(["year", "month", "month_name"])
        .apply(lambda g: pd.Series({
            "total_bookings":  len(g),
            "cancellations":   (g["status"] == "Cancelled").sum(),
            "cancel_rate_pct": round((g["status"] == "Cancelled").mean() * 100, 2),
            "revenue_lost":    g.loc[g["status"] == "Cancelled", "total_revenue"].sum(),
        }))
        .reset_index()
        .sort_values(["year", "month"])
    )
    return monthly


def plot_cancellation_heatmap(bookings: pd.DataFrame) -> str:
    pivot = (
        bookings.groupby(["year", "month_name"])
        .apply(lambda g: round((g["status"] == "Cancelled").mean() * 100, 2))
        .unstack(level=0)
    )
    month_order = ["January", "February", "March", "April", "May", "June",
                   "July", "August", "September", "October", "November", "December"]
    pivot = pivot.reindex([m for m in month_order if m in pivot.index])

    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(pivot.values, aspect="auto", cmap="RdYlGn_r", vmin=5, vmax=30)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    plt.colorbar(im, ax=ax, label="Cancellation Rate %")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=9)
    ax.set_title("Cancellation Rate Heatmap by Month & Year", fontweight="bold")
    plt.tight_layout()
    return _save(fig, "cancellation_heatmap.png")


# ── 7. Revenue Opportunities ──────────────────────────────────────────────────

def revenue_opportunities(bookings: pd.DataFrame, occupancy: pd.DataFrame) -> pd.DataFrame:
    opps = []

    # Opportunity 1: Reduce OTA commission via direct booking push
    ch = channel_analysis(bookings)
    ota_commission = ch[ch["channel"].str.startswith("OTA")]["commission"].sum()
    opps.append({
        "opportunity":   "Shift 10% OTA bookings to Direct channel",
        "category":      "Commission Saving",
        "estimated_gain_npr": round(ota_commission * 0.10, 2),
        "effort":        "Medium",
        "priority":      "High",
    })

    # Opportunity 2: Raise ADR in low-season months
    low_season = bookings[bookings["month"].isin([6, 7, 8]) & (bookings["status"] == "Completed")]
    if len(low_season):
        potential = low_season["total_revenue"].sum() * 0.08
        opps.append({
            "opportunity":   "Raise ADR by 8% in monsoon months via bundled packages",
            "category":      "Rate Optimization",
            "estimated_gain_npr": round(potential, 2),
            "effort":        "Low",
            "priority":      "High",
        })

    # Opportunity 3: Improve occupancy in low-occ months
    low_occ = occupancy[occupancy["occupancy_pct"] < 55]
    if len(low_occ):
        nights_gap = len(low_occ) * 150 * 0.10   # 10pp uplift on 150 rooms
        avg_adr    = bookings[bookings["status"] == "Completed"]["adr"].mean()
        opps.append({
            "opportunity":   "10pp occupancy uplift in sub-55% nights via promotions",
            "category":      "Occupancy Uplift",
            "estimated_gain_npr": round(nights_gap * avg_adr, 2),
            "effort":        "Medium",
            "priority":      "High",
        })

    # Opportunity 4: Upsell standard to superior
    standard = bookings[(bookings["room_type"] == "Standard") & (bookings["status"] == "Completed")]
    upsell_rev = standard["total_revenue"].sum() * 0.15
    opps.append({
        "opportunity":   "Upsell 15% Standard guests to Superior at checkin",
        "category":      "Upsell",
        "estimated_gain_npr": round(upsell_rev, 2),
        "effort":        "Low",
        "priority":      "Medium",
    })

    # Opportunity 5: Reduce cancellations by 5pp in high-lead bookings
    high_lead_cancel = bookings[(bookings["lead_days"] > 90) & (bookings["status"] == "Cancelled")]
    cancel_recover   = high_lead_cancel["adr"].mean() * high_lead_cancel["nights"].mean() * \
                       len(high_lead_cancel) * 0.30
    opps.append({
        "opportunity":   "Flexible deposit policy to recover 30% long-lead cancellations",
        "category":      "Cancellation Recovery",
        "estimated_gain_npr": round(cancel_recover, 2),
        "effort":        "Low",
        "priority":      "High",
    })

    df = pd.DataFrame(opps).sort_values("estimated_gain_npr", ascending=False)
    df["estimated_gain_npr"] = df["estimated_gain_npr"].apply(lambda x: f"{x:,.0f}")
    return df


# ── Master run ────────────────────────────────────────────────────────────────

def run(bookings: pd.DataFrame, occupancy: pd.DataFrame,
        out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/revenue"
    _ensure_dir()

    if verbose:
        print("\n── Revenue Intelligence ──────────────────────────────")

    kpis   = kpi_summary(bookings, occupancy)
    if verbose:
        for k, v in kpis.items():
            print(f"   {k:<40} {v:>15,.2f}" if isinstance(v, float) else
                  f"   {k:<40} {v:>15,}")

    monthly = monthly_revenue_trend(bookings)
    monthly.to_csv(os.path.join(out_dir, "monthly_revenue.csv"), index=False)
    plot_monthly_revenue(monthly)

    rt = room_type_analysis(bookings)
    rt.to_csv(os.path.join(out_dir, "room_type_revenue.csv"), index=False)
    plot_room_type_revenue(rt)

    ch = channel_analysis(bookings)
    ch.to_csv(os.path.join(out_dir, "channel_revenue.csv"), index=False)
    plot_channel_commission(ch)

    cancel = cancellation_analysis(bookings)
    cancel.to_csv(os.path.join(out_dir, "cancellation_analysis.csv"), index=False)
    plot_cancellation_heatmap(bookings)

    plot_revpar_occupancy(occupancy)

    opps = revenue_opportunities(bookings, occupancy)
    opps.to_csv(os.path.join(out_dir, "revenue_opportunities.csv"), index=False)

    if verbose:
        print("\n  Top Revenue Opportunities:")
        print(opps.to_string(index=False))
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "kpis": kpis, "monthly": monthly, "room_types": rt,
        "channels": ch, "cancellations": cancel, "opportunities": opps,
    }
