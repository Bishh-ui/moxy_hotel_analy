"""
Moxy Hotel Kathmandu - Revenue Leakage Detector
Identifies and quantifies every category of revenue that the hotel is losing:
  1. Empty room leakage      — rooms that sat vacant on sellable nights
  2. Rate leakage            — rooms sold below ADR potential
  3. Channel commission drag — OTA over-dependency cost
  4. Cancellation leakage    — bookings lost that could have been saved
  5. Ancillary leakage       — guests who spent nothing on F&B / spa / bar
  6. Length-of-stay leakage  — 1-night stays that could have been extended
  7. Upsell leakage          — Standard guests who were never offered Superior
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

TOTAL_ROOMS = 150
FIG_DIR     = "reports/leakage"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _fmt(val):
    if val >= 1e7: return f"NPR {val/1e7:.2f} Cr"
    if val >= 1e5: return f"NPR {val/1e5:.2f} L"
    return f"NPR {val:,.0f}"


# ── 1. Empty Room Leakage ─────────────────────────────────────────────────────

def empty_room_leakage(occupancy: pd.DataFrame,
                        bookings:  pd.DataFrame) -> pd.DataFrame:
    """
    For each day: rooms_available - rooms_sold = empty rooms.
    Revenue lost = empty_rooms × avg_adr_that_day × recoverable_fraction.
    We assume 30% of empty rooms on low-occ nights were genuinely recoverable
    (not held for maintenance, groups, etc.).
    """
    df = occupancy.copy()
    df["empty_rooms"]  = TOTAL_ROOMS - df["rooms_sold"]
    df["recoverable"]  = (df["empty_rooms"] * 0.30).round(0).astype(int)

    # Estimate daily ADR from bookings
    daily_adr = (
        bookings[bookings["status"] == "Completed"]
        .assign(date=lambda x: pd.to_datetime(x["checkin_date"]).dt.date)
        .groupby("date")["adr"].mean()
        .reset_index()
        .rename(columns={"date": "date_key", "adr": "actual_adr"})
    )
    df["date_key"] = pd.to_datetime(df["date"]).dt.date
    df = df.merge(daily_adr, on="date_key", how="left")
    df["actual_adr"].fillna(df["avg_adr"], inplace=True)

    df["leakage_npr"]  = (df["recoverable"] * df["actual_adr"]).round(2)
    df["is_high_leak"] = (df["occupancy_pct"] < 55) & (df["leakage_npr"] > 50000)

    return df[["date", "year", "month", "month_name", "occupancy_pct",
               "rooms_sold", "empty_rooms", "recoverable",
               "actual_adr", "leakage_npr", "is_high_leak"]].copy()


# ── 2. Rate Leakage ───────────────────────────────────────────────────────────

def rate_leakage(bookings: pd.DataFrame) -> pd.DataFrame:
    """
    Compare each completed booking's ADR against the 90th percentile ADR
    for that room type × month combination. The gap = rate leakage.
    """
    completed = bookings[bookings["status"] == "Completed"].copy()

    # 90th pct ADR benchmark per room_type × month
    benchmarks = (
        completed.groupby(["room_type", "month"])["adr"]
        .quantile(0.90)
        .reset_index()
        .rename(columns={"adr": "benchmark_adr"})
    )
    merged = completed.merge(benchmarks, on=["room_type", "month"], how="left")
    merged["rate_gap"]     = (merged["benchmark_adr"] - merged["adr"]).clip(lower=0).round(2)
    merged["leakage_npr"]  = (merged["rate_gap"] * merged["nights"]).round(2)
    merged["pct_below"]    = (merged["rate_gap"] / merged["benchmark_adr"] * 100).round(2)

    return merged[["booking_id", "checkin_date", "room_type", "channel",
                   "adr", "benchmark_adr", "rate_gap", "nights",
                   "leakage_npr", "pct_below", "month_name"]].copy()


# ── 3. Channel Commission Drag ────────────────────────────────────────────────

def channel_commission_drag(bookings: pd.DataFrame) -> pd.DataFrame:
    """
    Total commission paid to OTAs.  Also calculates what that same revenue
    would look like at the Direct channel (0% commission) = opportunity cost.
    """
    completed = bookings[bookings["status"] == "Completed"].copy()

    ch = (
        completed.groupby("channel")
        .agg(
            bookings=("booking_id",        "count"),
            gross_revenue=("total_revenue", "sum"),
            commission_paid=("commission_paid", "sum"),
            avg_commission_rate=("commission_rate", "mean"),
        )
        .reset_index()
    )
    ch["avg_commission_rate"]   = (ch["avg_commission_rate"] * 100).round(2)
    ch["net_revenue"]           = (ch["gross_revenue"] - ch["commission_paid"]).round(2)
    ch["is_ota"]                = ch["channel"].str.startswith("OTA")
    ch["direct_equivalent"]     = ch["gross_revenue"]   # if 0% commission
    ch["commission_drag_npr"]   = ch["commission_paid"].where(ch["is_ota"], 0).round(2)

    total_ota_commission        = ch.loc[ch["is_ota"], "commission_paid"].sum()
    ch["drag_share_pct"]        = (ch["commission_drag_npr"] / total_ota_commission * 100).round(2)

    return ch.sort_values("commission_paid", ascending=False).reset_index(drop=True)


# ── 4. Cancellation Leakage ───────────────────────────────────────────────────

def cancellation_leakage(bookings: pd.DataFrame) -> pd.DataFrame:
    """
    Recoverable cancellations: long-lead bookings (>30 days) that cancelled.
    With a flexible deposit or early-bird lock-in, 30% could be recovered.
    """
    cancelled = bookings[bookings["status"] == "Cancelled"].copy()
    cancelled["potential_revenue"] = cancelled["adr"] * cancelled["nights"]
    cancelled["recoverable_pct"]   = np.where(cancelled["lead_days"] > 90, 0.35,
                                      np.where(cancelled["lead_days"] > 30, 0.20, 0.08))
    cancelled["recoverable_npr"]   = (cancelled["potential_revenue"] *
                                       cancelled["recoverable_pct"]).round(2)
    cancelled["leakage_category"]  = np.where(
        cancelled["lead_days"] > 90, "Long-lead (>90d)",
        np.where(cancelled["lead_days"] > 30, "Mid-lead (30-90d)", "Short-lead (<30d)")
    )

    summary = (
        cancelled.groupby(["leakage_category", "channel"])
        .agg(
            cancellations=("booking_id",          "count"),
            potential_revenue=("potential_revenue", "sum"),
            recoverable_npr=("recoverable_npr",    "sum"),
        )
        .reset_index()
        .sort_values("recoverable_npr", ascending=False)
    )
    return cancelled, summary


# ── 5. Ancillary Leakage ──────────────────────────────────────────────────────

def ancillary_leakage(guests: pd.DataFrame) -> pd.DataFrame:
    """
    Guests with zero or very low ancillary spend represent untapped F&B/spa/bar revenue.
    Benchmark: a guest at this hotel tier should spend ≥NPR 800/night on ancillaries.
    """
    df = guests.copy()
    BENCHMARK_PER_NIGHT = 800

    df["ancillary_benchmark"]    = df["nights"] * BENCHMARK_PER_NIGHT
    df["ancillary_gap"]          = (df["ancillary_benchmark"] - df["ancillary_spend"]).clip(lower=0).round(2)
    df["is_zero_ancillary"]      = df["ancillary_spend"] < 100
    df["leakage_category"]       = pd.cut(
        df["ancillary_spend"],
        bins=[-1, 100, 500, 1500, 1e9],
        labels=["Zero (<100)", "Low (100-500)", "Medium (500-1500)", "High (1500+)"]
    )

    summary = (
        df.groupby("leakage_category", observed=True)
        .agg(
            guests=("guest_id",        "count"),
            avg_room_revenue=("room_revenue", "mean"),
            avg_ancillary=("ancillary_spend", "mean"),
            total_gap=("ancillary_gap", "sum"),
        )
        .reset_index()
    )
    summary["avg_room_revenue"] = summary["avg_room_revenue"].round(2)
    summary["avg_ancillary"]    = summary["avg_ancillary"].round(2)
    summary["total_gap"]        = summary["total_gap"].round(2)

    return df, summary


# ── 6. Length-of-Stay Leakage ─────────────────────────────────────────────────

def los_leakage(bookings: pd.DataFrame) -> dict:
    """
    1-night stays: if converted to 2+ nights, what's the revenue uplift?
    Assumption: 20% of 1-night guests could stay an extra night with the
    right offer (extended stay discount, next-day activity package, etc.).
    """
    completed = bookings[bookings["status"] == "Completed"]
    one_night = completed[completed["nights"] == 1]

    convertible    = int(len(one_night) * 0.20)
    avg_adr        = one_night["adr"].mean()
    los_uplift_npr = round(convertible * avg_adr, 2)

    by_channel = (
        one_night.groupby("channel")
        .agg(one_night_bookings=("booking_id", "count"),
             avg_adr=("adr", "mean"))
        .reset_index()
        .sort_values("one_night_bookings", ascending=False)
    )
    by_channel["avg_adr"] = by_channel["avg_adr"].round(2)

    return {
        "total_one_night":   len(one_night),
        "convertible":       convertible,
        "avg_adr":           round(avg_adr, 2),
        "potential_npr":     los_uplift_npr,
        "by_channel":        by_channel,
    }


# ── 7. Upsell Leakage ─────────────────────────────────────────────────────────

def upsell_leakage(bookings: pd.DataFrame) -> dict:
    """
    Standard room guests who were never upsold to Superior.
    Industry conversion: 15% of Standard guests accept an upsell offer at check-in.
    Revenue gain = upsell_rate × standard_bookings × (superior_adr - standard_adr).
    """
    completed = bookings[bookings["status"] == "Completed"]
    standard  = completed[completed["room_type"] == "Standard"]
    superior  = completed[completed["room_type"] == "Superior"]

    avg_std_adr = standard["adr"].mean()
    avg_sup_adr = superior["adr"].mean() if len(superior) else avg_std_adr * 1.35
    adr_diff    = avg_sup_adr - avg_std_adr

    convertible   = int(len(standard) * 0.15)
    avg_los       = standard["nights"].mean()
    upsell_npr    = round(convertible * adr_diff * avg_los, 2)

    return {
        "standard_bookings":  len(standard),
        "convertible":        convertible,
        "avg_std_adr":        round(avg_std_adr, 2),
        "avg_sup_adr":        round(avg_sup_adr, 2),
        "adr_uplift":         round(adr_diff, 2),
        "potential_npr":      upsell_npr,
    }


# ── 8. Leakage Summary ────────────────────────────────────────────────────────

def leakage_summary(empty_leak,  rate_leak, channel_drag,
                    cancel_summary, ancillary_summary,
                    los_data, upsell_data) -> pd.DataFrame:

    rows = [
        {
            "leakage_type":   "🏨 Empty Room Nights",
            "description":    "Recoverable revenue from unsold rooms",
            "total_npr":      round(empty_leak["leakage_npr"].sum(), 2),
            "priority":       "High",
            "action":         "Dynamic pricing & monsoon promotions",
        },
        {
            "leakage_type":   "💸 Rate Under-Pricing",
            "description":    "Revenue lost by pricing below 90th pct benchmark",
            "total_npr":      round(rate_leak["leakage_npr"].sum(), 2),
            "priority":       "High",
            "action":         "Implement rate floor & yield management rules",
        },
        {
            "leakage_type":   "🔗 OTA Commission Drag",
            "description":    "Commission paid on OTA bookings",
            "total_npr":      round(channel_drag[channel_drag["is_ota"]]["commission_paid"].sum(), 2),
            "priority":       "High",
            "action":         "Shift 15% OTA volume to Direct channel",
        },
        {
            "leakage_type":   "❌ Recoverable Cancellations",
            "description":    "Long/mid-lead cancellations recoverable with deposit policy",
            "total_npr":      round(cancel_summary["recoverable_npr"].sum(), 2),
            "priority":       "High",
            "action":         "Flexible non-refundable early-bird rates",
        },
        {
            "leakage_type":   "🍽️ Ancillary Under-Spend",
            "description":    "F&B/spa/bar gap vs NPR 800/night benchmark",
            "total_npr":      round(ancillary_summary["total_gap"].sum(), 2),
            "priority":       "Medium",
            "action":         "In-room upsell collateral & F&B package bundles",
        },
        {
            "leakage_type":   "🌙 Length-of-Stay Gap",
            "description":    "1-night guests convertible to 2+ nights",
            "total_npr":      los_data["potential_npr"],
            "priority":       "Medium",
            "action":         "Extended stay offers at check-in",
        },
        {
            "leakage_type":   "⬆️ Upsell Gap (Std→Sup)",
            "description":    "Standard guests who could be upsold to Superior",
            "total_npr":      upsell_data["potential_npr"],
            "priority":       "Medium",
            "action":         "Checkin upsell script & PMS prompt",
        },
    ]

    df = pd.DataFrame(rows).sort_values("total_npr", ascending=False).reset_index(drop=True)
    df["total_npr_fmt"] = df["total_npr"].apply(lambda x: f"NPR {x:,.0f}")
    return df


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_leakage_waterfall(summary: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.suptitle("Moxy Kathmandu — Revenue Leakage Waterfall",
                 fontsize=14, fontweight="bold")

    types  = summary["leakage_type"].tolist()
    values = summary["total_npr"].tolist()
    total  = sum(values)
    colors = ["#e74c3c" if v > np.median(values) else "#f39c12" for v in values]

    bars = ax.barh(types, [v / 1e6 for v in values], color=colors, alpha=0.85)
    ax.set_xlabel("Leakage (NPR Millions)")
    ax.set_title(f"Total Identified Leakage: NPR {total/1e6:.2f}M", fontweight="bold")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    ax.invert_yaxis()

    for bar, v in zip(bars, values):
        ax.text(v / 1e6 + 0.01, bar.get_y() + bar.get_height() / 2,
                f"NPR {v/1e5:.1f}L", va="center", fontsize=9)

    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return _save(fig, "leakage_waterfall.png")


def plot_empty_room_trend(empty_leak: pd.DataFrame) -> str:
    monthly = (
        empty_leak.groupby(["year", "month", "month_name"])
        .agg(total_leakage=("leakage_npr", "sum"),
             avg_occ=("occupancy_pct", "mean"),
             total_empty=("empty_rooms", "sum"))
        .reset_index()
        .sort_values(["year", "month"])
    )
    labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]

    fig, ax1 = plt.subplots(figsize=(14, 5))
    fig.suptitle("Moxy Kathmandu — Empty Room Leakage by Month",
                 fontsize=13, fontweight="bold")

    colors = ["#e74c3c" if o < 60 else "#f39c12" if o < 75 else "#2ecc71"
              for o in monthly["avg_occ"]]
    ax1.bar(range(len(monthly)), monthly["total_leakage"] / 1e5, color=colors, alpha=0.8)
    ax1.set_xticks(range(len(monthly)))
    ax1.set_xticklabels(labels, fontsize=7)
    ax1.set_ylabel("Leakage (NPR Lakhs)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))

    ax2 = ax1.twinx()
    ax2.plot(range(len(monthly)), monthly["avg_occ"], "o-",
             color="#1a6fbf", lw=2.5, ms=5, label="Avg Occupancy %")
    ax2.axhline(y=65, color="gray", ls="--", lw=1, alpha=0.6, label="65% target")
    ax2.set_ylabel("Occupancy %"); ax2.set_ylim(0, 110)
    ax2.legend(loc="upper right")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return _save(fig, "empty_room_trend.png")


def plot_rate_leakage_by_room(rate_leak: pd.DataFrame) -> str:
    by_room = (
        rate_leak.groupby("room_type")
        .agg(total_leakage=("leakage_npr", "sum"),
             avg_gap=("rate_gap", "mean"),
             bookings=("booking_id", "count"))
        .reset_index()
        .sort_values("total_leakage", ascending=False)
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Moxy Kathmandu — Rate Leakage by Room Type",
                 fontsize=13, fontweight="bold")

    colors = plt.cm.Reds(np.linspace(0.4, 0.9, len(by_room)))[::-1]
    axes[0].bar(by_room["room_type"], by_room["total_leakage"] / 1e5,
                color=colors, alpha=0.85)
    axes[0].set_title("Total Rate Leakage by Room Type")
    axes[0].set_ylabel("NPR Lakhs")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}L"))
    axes[0].tick_params(axis="x", rotation=20)

    axes[1].bar(by_room["room_type"], by_room["avg_gap"],
                color=colors, alpha=0.85)
    axes[1].set_title("Avg Rate Gap per Booking (NPR)")
    axes[1].set_ylabel("NPR")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].tick_params(axis="x", rotation=20)
    for i, v in enumerate(by_room["avg_gap"]):
        axes[1].text(i, v + 20, f"{v:,.0f}", ha="center", fontsize=9)

    plt.tight_layout()
    return _save(fig, "rate_leakage_by_room.png")


def plot_ancillary_distribution(guests_df: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Moxy Kathmandu — Ancillary Spend Distribution",
                 fontsize=13, fontweight="bold")

    # Histogram
    axes[0].hist(guests_df["ancillary_spend"].clip(0, 10000),
                 bins=40, color="#3498db", alpha=0.75, edgecolor="white")
    axes[0].axvline(x=800, color="red", ls="--", lw=1.5, label="NPR 800/night benchmark")
    axes[0].set_xlabel("Ancillary Spend (NPR)")
    axes[0].set_ylabel("Number of Guests")
    axes[0].set_title("Ancillary Spend Histogram")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # By nationality
    nat_anc = (
        guests_df.groupby("nationality")["ancillary_spend"]
        .mean().sort_values(ascending=False).head(10).round(2)
    )
    axes[1].barh(nat_anc.index, nat_anc.values, color="#2ecc71", alpha=0.85)
    axes[1].set_xlabel("Avg Ancillary Spend (NPR)")
    axes[1].set_title("Avg Ancillary Spend by Nationality (Top 10)")
    axes[1].xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].invert_yaxis(); axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "ancillary_distribution.png")


# ── Master run ────────────────────────────────────────────────────────────────

def run(bookings: pd.DataFrame, occupancy: pd.DataFrame, guests: pd.DataFrame,
        out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/leakage"
    _ensure_dir()

    if verbose:
        print("\n── Revenue Leakage Detector ──────────────────────────")

    empty_leak     = empty_room_leakage(occupancy, bookings)
    rate_leak      = rate_leakage(bookings)
    channel_drag   = channel_commission_drag(bookings)
    cancel_df, cancel_summary = cancellation_leakage(bookings)
    guests_anc, ancillary_summary = ancillary_leakage(guests)
    los_data       = los_leakage(bookings)
    upsell_data    = upsell_leakage(bookings)

    summary = leakage_summary(empty_leak, rate_leak, channel_drag,
                               cancel_summary, ancillary_summary,
                               los_data, upsell_data)

    # Save
    empty_leak.to_csv(os.path.join(out_dir, "empty_room_leakage.csv"), index=False)
    rate_leak.to_csv(os.path.join(out_dir, "rate_leakage.csv"), index=False)
    channel_drag.to_csv(os.path.join(out_dir, "channel_commission_drag.csv"), index=False)
    cancel_summary.to_csv(os.path.join(out_dir, "cancellation_leakage.csv"), index=False)
    ancillary_summary.to_csv(os.path.join(out_dir, "ancillary_leakage.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "leakage_summary.csv"), index=False)

    plot_leakage_waterfall(summary)
    plot_empty_room_trend(empty_leak)
    plot_rate_leakage_by_room(rate_leak)
    plot_ancillary_distribution(guests_anc)

    total_leakage = summary["total_npr"].sum()

    if verbose:
        print(f"   Total identified leakage:  NPR {total_leakage:,.0f}")
        print(f"   Largest leakage source:    {summary.iloc[0]['leakage_type']}")
        print(summary[["leakage_type", "total_npr_fmt", "priority"]].to_string(index=False))
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "empty_leak":        empty_leak,
        "rate_leak":         rate_leak,
        "channel_drag":      channel_drag,
        "cancel_summary":    cancel_summary,
        "ancillary_summary": ancillary_summary,
        "los_data":          los_data,
        "upsell_data":       upsell_data,
        "summary":           summary,
        "total_leakage_npr": total_leakage,
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from modules.data_generator import generate_all
    from modules.data_cleaner   import run_pipeline
    datasets = generate_all(output_dir="data/raw", verbose=False)
    processed = run_pipeline(raw_dir="data/raw", out_dir="data/processed", verbose=False)
    run(processed["bookings"], processed["daily_occupancy"], processed["guests"], verbose=True)
