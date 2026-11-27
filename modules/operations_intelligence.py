"""
Moxy Hotel Kathmandu - Operations Intelligence Module
Analyses operational costs, cost-per-occupied-room (CPOR), department efficiency,
utility trends, and surfaces cost reduction opportunities.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import os
import warnings
warnings.filterwarnings("ignore")

FIG_DIR = "reports/operations"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Total Cost Summary ─────────────────────────────────────────────────────

def cost_summary(costs: pd.DataFrame) -> dict:
    total      = costs["cost_npr"].sum()
    by_cat     = costs.groupby("category")["cost_npr"].sum().sort_values(ascending=False)
    by_year    = costs.groupby("year")["cost_npr"].sum()
    by_month   = costs.groupby(["year", "month", "month_name"])["cost_npr"].sum().reset_index()

    return {
        "total_cost_npr":  round(total, 2),
        "by_category":     by_cat.round(2),
        "by_year":         by_year.round(2),
        "monthly":         by_month,
    }


def plot_cost_breakdown(costs: pd.DataFrame) -> str:
    by_cat = costs.groupby("category")["cost_npr"].sum().sort_values(ascending=False)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Operational Cost Breakdown", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(by_cat)]

    axes[0].barh(by_cat.index, by_cat.values / 1e6, color=colors, alpha=0.85)
    axes[0].set_xlabel("Total Cost (NPR Millions)")
    axes[0].set_title("Total Cost by Department (2023-2024)")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:.1f}M"))
    axes[0].invert_yaxis()
    total = by_cat.sum()
    for i, (_, v) in enumerate(by_cat.items()):
        axes[0].text(v / 1e6 + 0.02, i,
                     f"{v/total*100:.1f}%", va="center", fontsize=8)

    axes[1].pie(by_cat.values, labels=by_cat.index,
                colors=colors, autopct="%1.1f%%",
                startangle=140, pctdistance=0.82)
    axes[1].set_title("Cost Share by Department")

    plt.tight_layout()
    return _save(fig, "cost_breakdown.png")


# ── 2. Monthly Cost Trend ─────────────────────────────────────────────────────

def monthly_cost_trend(costs: pd.DataFrame, occupancy: pd.DataFrame) -> pd.DataFrame:
    monthly_cost = (
        costs.groupby(["year", "month", "month_name"])["cost_npr"]
        .sum()
        .reset_index()
        .sort_values(["year", "month"])
    )

    monthly_occ = (
        occupancy.groupby(["year", "month"])
        .agg(avg_occ=("occupancy_pct", "mean"),
             total_room_nights=("rooms_sold", "sum"))
        .reset_index()
    )

    merged = monthly_cost.merge(monthly_occ, on=["year", "month"], how="left")
    merged["cpor"] = (merged["cost_npr"] / merged["total_room_nights"]).round(2)  # Cost Per Occupied Room
    return merged


def plot_monthly_cost(monthly: pd.DataFrame) -> str:
    fig, ax1 = plt.subplots(figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Monthly Cost vs Occupancy", fontsize=14, fontweight="bold")

    labels = [f"{r['month_name'][:3]} {r['year']}" for _, r in monthly.iterrows()]
    x      = range(len(monthly))

    colors = ["#3498db" if y == 2023 else "#e05c2a" for y in monthly["year"]]
    ax1.bar(x, monthly["cost_npr"] / 1e6, color=colors, alpha=0.75, label="Total Cost")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    ax1.set_ylabel("Cost (NPR Millions)")
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.1f}M"))

    ax2 = ax1.twinx()
    ax2.plot(x, monthly["cpor"], "o--", color="#2ecc71", lw=2, ms=5, label="CPOR (NPR)")
    ax2.set_ylabel("Cost Per Occupied Room (NPR)")
    ax2.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    from matplotlib.patches import Patch
    handles = [
        Patch(color="#3498db", label="2023 Cost"),
        Patch(color="#e05c2a", label="2024 Cost"),
        plt.Line2D([0], [0], color="#2ecc71", ls="--", label="CPOR"),
    ]
    ax1.legend(handles=handles, loc="upper left")
    ax1.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    return _save(fig, "monthly_cost_trend.png")


# ── 3. CPOR Analysis ──────────────────────────────────────────────────────────

def cpor_analysis(costs: pd.DataFrame, occupancy: pd.DataFrame) -> pd.DataFrame:
    """Cost per occupied room by department and season."""
    monthly_cost = (
        costs.groupby(["year", "month", "category"])["cost_npr"]
        .sum()
        .reset_index()
    )
    monthly_occ = (
        occupancy.groupby(["year", "month"])["rooms_sold"]
        .sum()
        .reset_index()
        .rename(columns={"rooms_sold": "room_nights"})
    )
    merged = monthly_cost.merge(monthly_occ, on=["year", "month"])
    merged["cpor"] = (merged["cost_npr"] / merged["room_nights"]).round(2)

    cpor_by_cat = (
        merged.groupby("category")["cpor"].mean().sort_values(ascending=False).round(2)
    )
    return cpor_by_cat.reset_index().rename(columns={"cpor": "avg_cpor_npr"})


def plot_cpor_by_category(cpor_df: pd.DataFrame) -> str:
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(cpor_df)))

    bars = ax.bar(cpor_df["category"], cpor_df["avg_cpor_npr"],
                  color=colors, alpha=0.85)
    ax.set_title("Average CPOR by Department", fontweight="bold")
    ax.set_ylabel("Cost Per Occupied Room (NPR)")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", alpha=0.3)

    for bar, v in zip(bars, cpor_df["avg_cpor_npr"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 10,
                f"{v:,.0f}", ha="center", va="bottom", fontsize=8)

    plt.tight_layout()
    return _save(fig, "cpor_by_category.png")


# ── 4. Cost vs Revenue Heatmap ────────────────────────────────────────────────

def plot_cost_heatmap(costs: pd.DataFrame) -> str:
    pivot = costs.pivot_table(
        index="category", columns=["year", "month_name"],
        values="cost_npr", aggfunc="sum"
    ).fillna(0)

    # Flatten column multi-index
    pivot.columns = [f"{y} {m[:3]}" for y, m in pivot.columns]
    # Normalise per row (% of that dept's annual cost)
    pivot_norm = pivot.div(pivot.sum(axis=1), axis=0) * 100

    fig, ax = plt.subplots(figsize=(22, 5))
    im = ax.imshow(pivot_norm.values, aspect="auto", cmap="YlOrRd", vmin=0, vmax=15)
    ax.set_xticks(range(len(pivot_norm.columns)))
    ax.set_xticklabels(pivot_norm.columns, rotation=60, ha="right", fontsize=7)
    ax.set_yticks(range(len(pivot_norm.index)))
    ax.set_yticklabels(pivot_norm.index)
    plt.colorbar(im, ax=ax, label="% of Dept Annual Cost")
    ax.set_title("Monthly Cost Distribution by Department (% of Annual)", fontweight="bold")
    plt.tight_layout()
    return _save(fig, "cost_heatmap.png")


# ── 5. YoY Cost Comparison ────────────────────────────────────────────────────

def yoy_cost_comparison(costs: pd.DataFrame) -> pd.DataFrame:
    yoy = (
        costs.groupby(["category", "year"])["cost_npr"]
        .sum()
        .unstack(fill_value=0)
        .reset_index()
    )
    if 2023 in yoy.columns and 2024 in yoy.columns:
        yoy["yoy_change_pct"] = ((yoy[2024] - yoy[2023]) / yoy[2023] * 100).round(2)
        yoy["yoy_change_npr"] = (yoy[2024] - yoy[2023]).round(2)
    return yoy


def plot_yoy_comparison(yoy: pd.DataFrame) -> str:
    if "yoy_change_pct" not in yoy.columns:
        return ""
    yoy_sorted = yoy.sort_values("yoy_change_pct", ascending=False)

    fig, ax = plt.subplots(figsize=(11, 5))
    colors = ["#e74c3c" if v > 0 else "#2ecc71" for v in yoy_sorted["yoy_change_pct"]]
    bars = ax.barh(yoy_sorted["category"], yoy_sorted["yoy_change_pct"],
                   color=colors, alpha=0.85)
    ax.set_xlabel("YoY Change %")
    ax.set_title("Cost YoY Change by Department (2023 → 2024)", fontweight="bold")
    ax.axvline(x=0, color="black", lw=0.8)
    for bar, v in zip(bars, yoy_sorted["yoy_change_pct"]):
        ax.text(v + (0.2 if v >= 0 else -0.2), bar.get_y() + bar.get_height() / 2,
                f"{v:+.1f}%", va="center", ha="left" if v >= 0 else "right", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    return _save(fig, "yoy_cost_comparison.png")


# ── 6. Operational Recommendations ───────────────────────────────────────────

def operations_recommendations(costs: pd.DataFrame,
                                cpor_df: pd.DataFrame,
                                yoy: pd.DataFrame) -> pd.DataFrame:
    top_cost_dept = costs.groupby("category")["cost_npr"].sum().idxmax()

    recs = [
        {
            "recommendation": f"Audit top-cost department '{top_cost_dept}' for efficiency gains",
            "category":       "Cost Reduction",
            "priority":       "High",
            "estimated_saving": "5-10% of dept cost annually",
        },
        {
            "recommendation": "Install smart IoT energy meters to cut utility costs by 12-18%",
            "category":       "Utilities",
            "priority":       "High",
            "estimated_saving": "NPR 250-400K per year",
        },
        {
            "recommendation": "Cross-train housekeeping and F&B staff to reduce headcount during low season",
            "category":       "Staffing",
            "priority":       "Medium",
            "estimated_saving": "NPR 150-200K in Jul-Aug payroll",
        },
        {
            "recommendation": "Centralise procurement: bulk purchasing for F&B ingredients and linen",
            "category":       "Procurement",
            "priority":       "High",
            "estimated_saving": "8-12% COGS reduction",
        },
        {
            "recommendation": "Switch to LED and solar water heating — Kathmandu's sunny winters ideal",
            "category":       "Utilities",
            "priority":       "Medium",
            "estimated_saving": "NPR 180K+ annually on electricity",
        },
        {
            "recommendation": "Implement preventive maintenance schedule to reduce emergency repair costs",
            "category":       "Maintenance",
            "priority":       "Medium",
            "estimated_saving": "30% reduction in unplanned maintenance spend",
        },
        {
            "recommendation": "Automate check-in kiosks to free front desk staff for upselling",
            "category":       "Technology",
            "priority":       "Medium",
            "estimated_saving": "Staff efficiency +20%, upsell revenue +NPR 300K",
        },
    ]
    return pd.DataFrame(recs)


# ── Master run ────────────────────────────────────────────────────────────────

def run(costs: pd.DataFrame, occupancy: pd.DataFrame,
        out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/operations"
    _ensure_dir()

    if verbose:
        print("\n── Operations Intelligence ───────────────────────────")

    summary = cost_summary(costs)
    if verbose:
        print(f"   Total operational cost: NPR {summary['total_cost_npr']:,.0f}")
        print(f"   Top cost department:    {summary['by_category'].index[0]}")

    plot_cost_breakdown(costs)

    monthly = monthly_cost_trend(costs, occupancy)
    monthly.to_csv(os.path.join(out_dir, "monthly_costs.csv"), index=False)
    plot_monthly_cost(monthly)

    cpor_df = cpor_analysis(costs, occupancy)
    cpor_df.to_csv(os.path.join(out_dir, "cpor_by_category.csv"), index=False)
    plot_cpor_by_category(cpor_df)

    plot_cost_heatmap(costs)

    yoy = yoy_cost_comparison(costs)
    yoy.to_csv(os.path.join(out_dir, "yoy_cost_comparison.csv"), index=False)
    plot_yoy_comparison(yoy)

    recs = operations_recommendations(costs, cpor_df, yoy)
    recs.to_csv(os.path.join(out_dir, "operations_recommendations.csv"), index=False)

    if verbose:
        print(f"   Highest CPOR dept: {cpor_df.iloc[0]['category']} "
              f"(NPR {cpor_df.iloc[0]['avg_cpor_npr']:,.0f}/room-night)")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "summary": summary, "monthly": monthly, "cpor": cpor_df,
        "yoy": yoy, "recommendations": recs,
    }
