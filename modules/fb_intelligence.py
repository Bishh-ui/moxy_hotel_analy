"""
Moxy Hotel Kathmandu - F&B Intelligence Module
Analyses menu performance, category margins, peak meal periods,
item-level profitability, and surfaces menu engineering recommendations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

FIG_DIR = "reports/fb"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Category Performance ───────────────────────────────────────────────────

def category_performance(fb: pd.DataFrame) -> pd.DataFrame:
    cat = (
        fb.groupby("category")
        .agg(
            txn_count=("txn_id",         "count"),
            total_qty=("qty",            "sum"),
            total_revenue=("revenue",    "sum"),
            total_cogs=("cogs",          "sum"),
            total_gp=("gross_profit",    "sum"),
            avg_gp_margin=("gp_margin_pct", "mean"),
        )
        .reset_index()
    )
    cat["revenue_share_pct"] = (cat["total_revenue"] / cat["total_revenue"].sum() * 100).round(2)
    cat["avg_gp_margin"]     = cat["avg_gp_margin"].round(2)
    cat.sort_values("total_gp", ascending=False, inplace=True)
    return cat


def plot_category_performance(cat: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Moxy Kathmandu — F&B Category Performance", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(cat)]

    axes[0].barh(cat["category"], cat["total_revenue"] / 1e6,
                 color=colors, alpha=0.85)
    axes[0].set_xlabel("Revenue (NPR Millions)")
    axes[0].set_title("Total Revenue by Category")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    axes[0].invert_yaxis()

    axes[1].barh(cat["category"], cat["avg_gp_margin"],
                 color=colors, alpha=0.85)
    axes[1].set_xlabel("GP Margin %")
    axes[1].set_title("Average GP Margin by Category")
    axes[1].axvline(x=60, color="red", ls="--", lw=1.2, label="Target 60%")
    axes[1].legend()
    axes[1].invert_yaxis()

    axes[2].pie(cat["revenue_share_pct"], labels=cat["category"],
                colors=colors, autopct="%1.1f%%",
                startangle=140, pctdistance=0.82)
    axes[2].set_title("Revenue Share")

    plt.tight_layout()
    return _save(fig, "category_performance.png")


# ── 2. Item-Level Menu Engineering ────────────────────────────────────────────

def menu_engineering(fb: pd.DataFrame) -> pd.DataFrame:
    """
    BCG-style menu engineering matrix:
      Stars     — high popularity + high margin
      Plowhorses— high popularity + low margin
      Puzzles   — low popularity  + high margin
      Dogs      — low popularity  + low margin
    """
    item = (
        fb.groupby("item")
        .agg(
            qty_sold=("qty",           "sum"),
            total_revenue=("revenue",  "sum"),
            avg_gp_margin=("gp_margin_pct", "mean"),
        )
        .reset_index()
    )
    item["avg_gp_margin"] = item["avg_gp_margin"].round(2)

    pop_median    = item["qty_sold"].median()
    margin_median = item["avg_gp_margin"].median()

    def classify(row):
        high_pop    = row["qty_sold"]     >= pop_median
        high_margin = row["avg_gp_margin"] >= margin_median
        if high_pop and high_margin:     return "⭐ Star"
        if high_pop and not high_margin: return "🐎 Plowhorse"
        if not high_pop and high_margin: return "❓ Puzzle"
        return "🐕 Dog"

    item["menu_category"] = item.apply(classify, axis=1)
    item.sort_values("total_revenue", ascending=False, inplace=True)
    return item


def plot_menu_matrix(menu: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(11, 8))
    fig.suptitle("Moxy Kathmandu — Menu Engineering Matrix", fontsize=14, fontweight="bold")

    color_map = {
        "⭐ Star": "#2ecc71", "🐎 Plowhorse": "#3498db",
        "❓ Puzzle": "#f39c12", "🐕 Dog": "#e74c3c"
    }

    for cat, grp in menu.groupby("menu_category"):
        ax.scatter(grp["qty_sold"], grp["avg_gp_margin"],
                   c=color_map.get(cat, "gray"), s=grp["total_revenue"] / 10000,
                   label=cat, alpha=0.75, edgecolors="white", linewidths=0.5)
        for _, row in grp.iterrows():
            ax.annotate(row["item"], (row["qty_sold"], row["avg_gp_margin"]),
                        fontsize=7, alpha=0.8, xytext=(3, 3), textcoords="offset points")

    pop_median    = menu["qty_sold"].median()
    margin_median = menu["avg_gp_margin"].median()
    ax.axvline(x=pop_median,    color="gray", ls="--", lw=1, alpha=0.6)
    ax.axhline(y=margin_median, color="gray", ls="--", lw=1, alpha=0.6)

    ax.set_xlabel("Quantity Sold (Popularity)")
    ax.set_ylabel("Average GP Margin %")
    ax.legend(title="Category", loc="upper right")
    ax.grid(alpha=0.2)

    # Quadrant labels
    ax.text(pop_median * 0.3,  margin_median * 1.1,  "PUZZLES",   fontsize=8, color="gray", alpha=0.5)
    ax.text(pop_median * 1.3,  margin_median * 1.1,  "STARS",     fontsize=8, color="gray", alpha=0.5)
    ax.text(pop_median * 0.3,  margin_median * 0.9,  "DOGS",      fontsize=8, color="gray", alpha=0.5)
    ax.text(pop_median * 1.3,  margin_median * 0.9,  "PLOWHORSES",fontsize=8, color="gray", alpha=0.5)

    plt.tight_layout()
    return _save(fig, "menu_matrix.png")


# ── 3. Peak Meal Period Analysis ──────────────────────────────────────────────

def meal_period_analysis(fb: pd.DataFrame) -> pd.DataFrame:
    mp = (
        fb.groupby("meal_period", observed=True)
        .agg(
            txn_count=("txn_id",          "count"),
            total_revenue=("revenue",     "sum"),
            avg_gp_margin=("gp_margin_pct", "mean"),
            total_qty=("qty",             "sum"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )
    mp["revenue_share_pct"] = (mp["total_revenue"] / mp["total_revenue"].sum() * 100).round(2)
    mp["avg_gp_margin"]     = mp["avg_gp_margin"].round(2)
    return mp


def plot_hourly_heatmap(fb: pd.DataFrame) -> str:
    pivot = fb.groupby(["day_of_week", "hour"])["revenue"].sum().unstack(fill_value=0)
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    pivot = pivot.reindex([d for d in day_order if d in pivot.index])

    fig, ax = plt.subplots(figsize=(16, 5))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{h:02d}:00" for h in pivot.columns], rotation=45, fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    plt.colorbar(im, ax=ax, label="Revenue (NPR)")
    ax.set_title("F&B Revenue by Day of Week & Hour", fontweight="bold")
    plt.tight_layout()
    return _save(fig, "hourly_heatmap.png")


# ── 4. Monthly F&B Revenue Trend ──────────────────────────────────────────────

def monthly_fb_trend(fb: pd.DataFrame) -> pd.DataFrame:
    monthly = (
        fb.groupby(["year", "month", "month_name"])
        .agg(
            revenue=("revenue",       "sum"),
            cogs=("cogs",             "sum"),
            gross_profit=("gross_profit", "sum"),
            txn_count=("txn_id",      "count"),
        )
        .reset_index()
        .sort_values(["year", "month"])
    )
    monthly["gp_margin_pct"] = (monthly["gross_profit"] / monthly["revenue"] * 100).round(2)
    return monthly


def plot_monthly_fb(monthly: pd.DataFrame) -> str:
    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Monthly F&B Revenue & Margin", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]
    x = range(len(monthly))

    ax1.bar(x, monthly["revenue"] / 1e6, color="#f39c12", alpha=0.7, label="Revenue")
    ax1.bar(x, monthly["cogs"]    / 1e6, color="#e74c3c", alpha=0.5, label="COGS")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("NPR Millions")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}M"))
    ax1.legend(loc="upper left")
    ax1.grid(axis="y", alpha=0.3)

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["gp_margin_pct"], "o-", color="#2ecc71", lw=2, ms=5, label="GP Margin %")
    ax2.set_ylabel("GP Margin %")
    ax2.set_ylim(0, 100)
    ax2.axhline(y=60, color="red", ls="--", lw=1, alpha=0.5, label="Target 60%")
    ax2.legend(loc="upper right")

    plt.tight_layout()
    return _save(fig, "monthly_fb_trend.png")


# ── 5. F&B Recommendations ───────────────────────────────────────────────────

def fb_recommendations(menu: pd.DataFrame, cat: pd.DataFrame) -> pd.DataFrame:
    dogs    = menu[menu["menu_category"] == "🐕 Dog"]["item"].tolist()[:3]
    puzzles = menu[menu["menu_category"] == "❓ Puzzle"]["item"].tolist()[:3]
    stars   = menu[menu["menu_category"] == "⭐ Star"]["item"].tolist()[:3]

    recs = [
        {
            "recommendation": f"Feature STAR items ({', '.join(stars)}) prominently on menu & social",
            "category":       "Menu Engineering",
            "priority":       "High",
            "estimated_impact": "+8-12% F&B revenue",
        },
        {
            "recommendation": f"Bundle PUZZLE items ({', '.join(puzzles)}) with popular dishes to increase pull",
            "category":       "Menu Engineering",
            "priority":       "Medium",
            "estimated_impact": "+5% high-margin item sales",
        },
        {
            "recommendation": f"Remove/rework DOG items ({', '.join(dogs)}) to reduce menu complexity",
            "category":       "Cost Reduction",
            "priority":       "Medium",
            "estimated_impact": "Kitchen efficiency +10%",
        },
        {
            "recommendation": "Introduce Himalayan tasting menu at NPR 3,500 — premium positioning",
            "category":       "New Revenue Stream",
            "priority":       "High",
            "estimated_impact": "NPR 500K+ incremental monthly revenue",
        },
        {
            "recommendation": "Happy Hour (5-7 PM) bar promotion to lift low-traffic afternoon period",
            "category":       "Revenue Optimization",
            "priority":       "Medium",
            "estimated_impact": "Bar revenue +15% in off-peak hours",
        },
        {
            "recommendation": "Breakfast upsell: add NPR 350 upgrade to premium buffet for room guests",
            "category":       "Ancillary Revenue",
            "priority":       "High",
            "estimated_impact": "NPR 200-300K additional monthly breakfast revenue",
        },
    ]
    return pd.DataFrame(recs)


# ── Master run ────────────────────────────────────────────────────────────────

def run(fb: pd.DataFrame, out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/fb"
    _ensure_dir()

    if verbose:
        print("\n── F&B Intelligence ──────────────────────────────────")

    cat = category_performance(fb)
    cat.to_csv(os.path.join(out_dir, "fb_category.csv"), index=False)
    plot_category_performance(cat)

    menu = menu_engineering(fb)
    menu.to_csv(os.path.join(out_dir, "menu_engineering.csv"), index=False)
    plot_menu_matrix(menu)

    mp = meal_period_analysis(fb)
    mp.to_csv(os.path.join(out_dir, "meal_period.csv"), index=False)
    plot_hourly_heatmap(fb)

    monthly = monthly_fb_trend(fb)
    monthly.to_csv(os.path.join(out_dir, "monthly_fb.csv"), index=False)
    plot_monthly_fb(monthly)

    recs = fb_recommendations(menu, cat)
    recs.to_csv(os.path.join(out_dir, "fb_recommendations.csv"), index=False)

    if verbose:
        star_items = menu[menu["menu_category"] == "⭐ Star"]["item"].tolist()
        dog_items  = menu[menu["menu_category"] == "🐕 Dog"]["item"].tolist()
        print(f"   Star items:  {', '.join(star_items)}")
        print(f"   Dog items:   {', '.join(dog_items)}")
        print(f"   Highest GP category: {cat.iloc[0]['category']} ({cat.iloc[0]['avg_gp_margin']:.1f}%)")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {"category": cat, "menu": menu, "meal_period": mp,
            "monthly": monthly, "recommendations": recs}
