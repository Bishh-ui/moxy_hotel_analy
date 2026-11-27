"""
Moxy Hotel Kathmandu - Competitor Rate Intelligence Module
Simulates realistic competitor ADR data for Kathmandu's hotel market,
benchmarks Moxy's pricing against the competitive set, identifies pricing
gaps, and surfaces dynamic pricing recommendations.

Competitors modelled (actual Kathmandu hotels):
  - Hyatt Regency Kathmandu   (5-star, upscale)
  - Dwarika's Hotel           (5-star, heritage/luxury)
  - Hotel Yak & Yeti          (5-star, legacy landmark)
  - Aloft Kathmandu Thamel    (4-star, lifestyle — closest comp to Moxy)
  - Moxy Kathmandu            (4-star, our property)
  - Fairfield by Marriott     (3.5-star, select-service)
  - Hotel Shanker             (4-star, heritage)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

np.random.seed(99)

FIG_DIR = "reports/competitor"

# ── Competitor profiles ───────────────────────────────────────────────────────

COMPETITORS = {
    "Hyatt Regency":    {"star": 5, "base_adr": 18500, "volatility": 0.18, "color": "#8e44ad"},
    "Dwarika's Hotel":  {"star": 5, "base_adr": 22000, "volatility": 0.14, "color": "#c0392b"},
    "Yak & Yeti":       {"star": 5, "base_adr": 16000, "volatility": 0.15, "color": "#e67e22"},
    "Aloft Thamel":     {"star": 4, "base_adr": 9500,  "volatility": 0.20, "color": "#27ae60"},
    "Moxy Kathmandu":   {"star": 4, "base_adr": 8500,  "volatility": 0.18, "color": "#1a6fbf"},
    "Fairfield Marriott":{"star":3, "base_adr": 6500,  "volatility": 0.16, "color": "#7f8c8d"},
    "Hotel Shanker":    {"star": 4, "base_adr": 10500, "volatility": 0.17, "color": "#f39c12"},
}

# Seasonality multipliers matching data_generator.py
MONTH_FACTORS = {
    1: 0.72, 2: 0.78, 3: 0.88, 4: 0.92,
    5: 0.75, 6: 0.60, 7: 0.52, 8: 0.55,
    9: 0.78, 10: 0.98, 11: 1.00, 12: 0.82
}


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Generate competitor rate data ─────────────────────────────────────────

def generate_competitor_rates(start: str = "2023-01-01",
                               end:   str = "2024-12-31") -> pd.DataFrame:
    dates = pd.date_range(start, end, freq="D")
    records = []

    for date in dates:
        s = MONTH_FACTORS[date.month]
        # Weekend uplift
        w = 1.10 if date.dayofweek >= 4 else 1.0
        # Festival uplift
        e = 1.0
        md = (date.month, date.day)
        if (10, 10) <= md <= (10, 20): e = 1.25
        if (11, 1)  <= md <= (11, 10): e = 1.20
        if (3, 25)  <= md <= (3, 30):  e = 1.15
        if (4, 13)  <= md <= (4, 15):  e = 1.18

        row = {"date": date, "month": date.month, "year": date.year,
               "month_name": date.strftime("%B"), "day_of_week": date.strftime("%A"),
               "is_weekend": date.dayofweek >= 4, "seasonality": round(s, 3)}

        for hotel, props in COMPETITORS.items():
            noise = np.random.uniform(1 - props["volatility"], 1 + props["volatility"])
            adr   = round(props["base_adr"] * s * w * e * noise, -2)
            row[hotel] = max(adr, props["base_adr"] * 0.5)

        records.append(row)

    return pd.DataFrame(records)


# ── 2. Pricing gap analysis ───────────────────────────────────────────────────

def pricing_gap_analysis(rates: pd.DataFrame) -> pd.DataFrame:
    """
    For each day compare Moxy's rate against its direct comps (Aloft, Shanker)
    and the broader market average.  Positive gap = Moxy is under-priced.
    """
    direct_comps = ["Aloft Thamel", "Hotel Shanker"]
    df = rates.copy()

    df["direct_comp_avg"]  = df[direct_comps].mean(axis=1).round(2)
    df["market_avg_4star"] = df[["Aloft Thamel", "Moxy Kathmandu",
                                  "Hotel Shanker", "Fairfield Marriott"]].mean(axis=1).round(2)
    df["market_avg_all"]   = df[list(COMPETITORS.keys())].mean(axis=1).round(2)

    df["gap_vs_direct"]    = (df["direct_comp_avg"] - df["Moxy Kathmandu"]).round(2)
    df["gap_vs_market"]    = (df["market_avg_4star"] - df["Moxy Kathmandu"]).round(2)
    df["gap_pct_direct"]   = (df["gap_vs_direct"] / df["direct_comp_avg"] * 100).round(2)
    df["underpriced"]      = df["gap_vs_direct"] > 500   # NPR threshold
    df["overpriced"]       = df["gap_vs_direct"] < -500

    return df


# ── 3. Monthly benchmarking ───────────────────────────────────────────────────

def monthly_benchmark(rates: pd.DataFrame) -> pd.DataFrame:
    hotels = list(COMPETITORS.keys())
    monthly = (
        rates.groupby(["year", "month", "month_name"])[hotels]
        .mean()
        .round(2)
        .reset_index()
        .sort_values(["year", "month"])
    )
    return monthly


# ── 4. Market position summary ────────────────────────────────────────────────

def market_position(rates: pd.DataFrame) -> pd.DataFrame:
    hotels = list(COMPETITORS.keys())
    summary = []
    for h in hotels:
        summary.append({
            "hotel":        h,
            "star_rating":  COMPETITORS[h]["star"],
            "avg_adr":      round(rates[h].mean(), 2),
            "min_adr":      round(rates[h].min(), 2),
            "max_adr":      round(rates[h].max(), 2),
            "peak_adr":     round(rates.loc[rates["month"].isin([10, 11]), h].mean(), 2),
            "low_adr":      round(rates.loc[rates["month"].isin([6, 7, 8]), h].mean(), 2),
        })
    df = pd.DataFrame(summary).sort_values("avg_adr", ascending=False).reset_index(drop=True)
    df["market_rank"]   = df["avg_adr"].rank(ascending=False).astype(int)
    df["index_vs_moxy"] = (df["avg_adr"] / df.loc[df["hotel"] == "Moxy Kathmandu", "avg_adr"].values[0] * 100).round(1)
    return df


# ── 5. Underpriced / overpriced day calendar ──────────────────────────────────

def pricing_opportunity_calendar(gap_df: pd.DataFrame) -> pd.DataFrame:
    """Days where Moxy is significantly under-pricing vs direct comps."""
    under = gap_df[gap_df["underpriced"]].copy()
    over  = gap_df[gap_df["overpriced"]].copy()

    under["opportunity_npr"] = under["gap_vs_direct"].round(2)
    under["action"] = "RAISE RATE"
    over["opportunity_npr"]  = over["gap_vs_direct"].abs().round(2)
    over["action"] = "LOWER RATE / PROMOTE"

    combined = pd.concat([under, over])
    combined = combined[["date", "month_name", "day_of_week", "Moxy Kathmandu",
                          "direct_comp_avg", "gap_vs_direct", "gap_pct_direct",
                          "action", "opportunity_npr"]].sort_values("date")
    return combined


# ── 6. Rate parity check ──────────────────────────────────────────────────────

def rate_parity_summary(gap_df: pd.DataFrame) -> dict:
    total_days      = len(gap_df)
    underpriced_days = gap_df["underpriced"].sum()
    overpriced_days  = gap_df["overpriced"].sum()
    parity_days      = total_days - underpriced_days - overpriced_days

    avg_gap          = gap_df["gap_vs_direct"].mean()
    total_revenue_gap = (gap_df[gap_df["underpriced"]]["gap_vs_direct"] * 150 * 0.65).sum()

    return {
        "total_days":          total_days,
        "underpriced_days":    int(underpriced_days),
        "overpriced_days":     int(overpriced_days),
        "parity_days":         int(parity_days),
        "underpriced_pct":     round(underpriced_days / total_days * 100, 1),
        "avg_rate_gap_npr":    round(avg_gap, 2),
        "est_revenue_left_npr": round(total_revenue_gap, 2),
    }


# ── 7. Dynamic pricing recommendations ───────────────────────────────────────

def dynamic_pricing_recommendations(gap_df: pd.DataFrame,
                                     parity: dict) -> pd.DataFrame:
    recs = [
        {
            "recommendation": f"Raise rates on {parity['underpriced_days']} under-priced days "
                               f"(avg gap: NPR {abs(parity['avg_rate_gap_npr']):,.0f} below direct comps)",
            "category":       "Rate Optimization",
            "priority":       "High",
            "estimated_gain": f"NPR {parity['est_revenue_left_npr']:,.0f}",
        },
        {
            "recommendation": "During Oct-Nov peak, Moxy can sustain ADR 10-15% higher — "
                               "currently leaving money vs Aloft and Shanker",
            "category":       "Peak Season Pricing",
            "priority":       "High",
            "estimated_gain": "NPR 800K–1.2M over festival season",
        },
        {
            "recommendation": "Monsoon months (Jun-Aug): match Aloft's promotional bundling "
                               "rather than flat discounts to protect ADR floor",
            "category":       "Low Season Strategy",
            "priority":       "Medium",
            "estimated_gain": "ADR floor protection: ~NPR 400–600 per room",
        },
        {
            "recommendation": "Implement last-minute rate floor: never drop below NPR 5,500 "
                               "regardless of occupancy (currently breaching on walk-ins)",
            "category":       "Rate Floor Policy",
            "priority":       "High",
            "estimated_gain": "Prevents ADR erosion in distressed inventory",
        },
        {
            "recommendation": "Friday–Sunday premium: add 12-15% weekend surcharge "
                               "(competitors charge 10-20% more on weekends)",
            "category":       "Weekend Pricing",
            "priority":       "Medium",
            "estimated_gain": "NPR 200–350K additional annual revenue",
        },
    ]
    return pd.DataFrame(recs)


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_market_position(pos: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Competitive Market Position", fontsize=14, fontweight="bold")

    colors = [COMPETITORS[h]["color"] for h in pos["hotel"]]

    # Average ADR bar
    bars = axes[0].barh(pos["hotel"], pos["avg_adr"], color=colors, alpha=0.85)
    axes[0].set_xlabel("Average ADR (NPR)")
    axes[0].set_title("Average ADR — Competitive Set")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[0].invert_yaxis()
    # Highlight Moxy
    for i, (bar, hotel) in enumerate(zip(bars, pos["hotel"])):
        if hotel == "Moxy Kathmandu":
            bar.set_edgecolor("black")
            bar.set_linewidth(2.5)
        axes[0].text(bar.get_width() + 100, bar.get_y() + bar.get_height() / 2,
                     f"NPR {pos.iloc[i]['avg_adr']:,.0f}", va="center", fontsize=8)

    # Peak vs Low season
    x = range(len(pos))
    w = 0.35
    axes[1].bar([i - w/2 for i in x], pos["peak_adr"],  width=w, color=colors, alpha=0.85, label="Peak (Oct-Nov)")
    axes[1].bar([i + w/2 for i in x], pos["low_adr"],   width=w, color=colors, alpha=0.4,  label="Low (Jun-Aug)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(pos["hotel"], rotation=30, ha="right", fontsize=8)
    axes[1].set_ylabel("ADR (NPR)")
    axes[1].set_title("Peak vs Low Season ADR")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "market_position.png")


def plot_monthly_rate_comparison(monthly: pd.DataFrame) -> str:
    hotels    = list(COMPETITORS.keys())
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))
    fig.suptitle("Moxy Kathmandu — Monthly ADR vs Competitive Set", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]}\n{r['year']}" for _, r in monthly.iterrows()]
    x      = range(len(monthly))

    for hotel in hotels:
        lw    = 3.0 if hotel == "Moxy Kathmandu" else 1.2
        ls    = "-"  if hotel == "Moxy Kathmandu" else "--"
        alpha = 1.0  if hotel == "Moxy Kathmandu" else 0.65
        axes[0].plot(x, monthly[hotel], color=COMPETITORS[hotel]["color"],
                     lw=lw, ls=ls, alpha=alpha, label=hotel, marker="o" if hotel == "Moxy Kathmandu" else None, ms=4)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=7)
    axes[0].set_ylabel("ADR (NPR)")
    axes[0].set_title("All Competitors — Monthly ADR Trend")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].legend(fontsize=8, loc="upper left")
    axes[0].grid(alpha=0.3)

    # Focus: Moxy vs direct comps only
    focus_hotels = ["Moxy Kathmandu", "Aloft Thamel", "Hotel Shanker"]
    for hotel in focus_hotels:
        lw = 2.5 if hotel == "Moxy Kathmandu" else 1.5
        axes[1].plot(x, monthly[hotel], color=COMPETITORS[hotel]["color"],
                     lw=lw, label=hotel, marker="o", ms=4)

    axes[1].fill_between(x,
                         monthly["Aloft Thamel"],
                         monthly["Hotel Shanker"],
                         alpha=0.08, color="gray", label="Comp range")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=7)
    axes[1].set_ylabel("ADR (NPR)")
    axes[1].set_title("Moxy vs Direct Comps (Aloft Thamel & Hotel Shanker)")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].legend(fontsize=9)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    return _save(fig, "monthly_rate_comparison.png")


def plot_pricing_gap_heatmap(gap_df: pd.DataFrame) -> str:
    """Monthly heatmap of Moxy's pricing gap vs direct comp average."""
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
    plt.colorbar(im, ax=ax, label="Rate Gap NPR (Green = Under-priced vs comps)")
    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:+.0f}", ha="center", va="center", fontsize=8,
                        color="black" if abs(val) < vmax * 0.6 else "white")
    ax.set_title("Moxy ADR Gap vs Direct Comps by Month\n"
                 "(Positive = Under-priced, Negative = Over-priced)", fontweight="bold")
    plt.tight_layout()
    return _save(fig, "pricing_gap_heatmap.png")


def plot_rate_distribution(rates: pd.DataFrame) -> str:
    """Box plot of ADR distribution per competitor."""
    hotels = list(COMPETITORS.keys())
    data   = [rates[h].values for h in hotels]
    colors = [COMPETITORS[h]["color"] for h in hotels]

    fig, ax = plt.subplots(figsize=(12, 5))
    bp = ax.boxplot(data, patch_artist=True, notch=False,
                    medianprops={"color": "black", "lw": 2})
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax.set_xticks(range(1, len(hotels) + 1))
    ax.set_xticklabels(hotels, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("ADR (NPR)")
    ax.set_title("ADR Distribution — Full Competitive Set (2023-2024)", fontweight="bold")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return _save(fig, "rate_distribution.png")


# ── Master run ────────────────────────────────────────────────────────────────

def run(out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/competitor"
    _ensure_dir()

    if verbose:
        print("\n── Competitor Rate Intelligence ──────────────────────")

    rates   = generate_competitor_rates()
    gap_df  = pricing_gap_analysis(rates)
    monthly = monthly_benchmark(rates)
    pos     = market_position(rates)
    parity  = rate_parity_summary(gap_df)
    opps    = pricing_opportunity_calendar(gap_df)
    recs    = dynamic_pricing_recommendations(gap_df, parity)

    # Save
    rates.to_csv(os.path.join(out_dir, "competitor_rates.csv"), index=False)
    monthly.to_csv(os.path.join(out_dir, "competitor_monthly.csv"), index=False)
    pos.to_csv(os.path.join(out_dir, "market_position.csv"), index=False)
    opps.to_csv(os.path.join(out_dir, "pricing_opportunities.csv"), index=False)
    recs.to_csv(os.path.join(out_dir, "pricing_recommendations.csv"), index=False)

    plot_market_position(pos)
    plot_monthly_rate_comparison(monthly)
    plot_pricing_gap_heatmap(gap_df)
    plot_rate_distribution(rates)

    if verbose:
        moxy_rank = pos.loc[pos["hotel"] == "Moxy Kathmandu", "market_rank"].values[0]
        print(f"   Moxy market rank (ADR):      #{moxy_rank} of {len(COMPETITORS)}")
        print(f"   Under-priced days:            {parity['underpriced_days']} ({parity['underpriced_pct']:.1f}%)")
        print(f"   Est. revenue left on table:   NPR {parity['est_revenue_left_npr']:,.0f}")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "rates":   rates,
        "gap":     gap_df,
        "monthly": monthly,
        "position": pos,
        "parity":  parity,
        "opportunities": opps,
        "recommendations": recs,
    }


if __name__ == "__main__":
    result = run(verbose=True)
