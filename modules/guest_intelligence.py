"""
Moxy Hotel Kathmandu - Guest Intelligence Module
Segments guests by value, nationality, purpose, and loyalty tier.
Computes LTV proxies, repeat-guest analysis, and satisfaction drivers.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
import warnings
warnings.filterwarnings("ignore")

FIG_DIR = "reports/guest"


def _ensure_dir():
    os.makedirs(FIG_DIR, exist_ok=True)


def _save(fig, name: str) -> str:
    _ensure_dir()
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── 1. Nationality & Purpose Mix ──────────────────────────────────────────────

def nationality_analysis(guests: pd.DataFrame) -> pd.DataFrame:
    nat = (
        guests.groupby("nationality")
        .agg(
            guests=("guest_id",        "count"),
            avg_total_spend=("total_spend",    "mean"),
            avg_los=("nights",          "mean"),
            avg_satisfaction=("satisfaction", "mean"),
            total_revenue=("total_spend",     "sum"),
        )
        .reset_index()
        .sort_values("total_revenue", ascending=False)
    )
    nat["revenue_share_pct"] = (nat["total_revenue"] / nat["total_revenue"].sum() * 100).round(2)
    nat["avg_total_spend"]   = nat["avg_total_spend"].round(2)
    nat["avg_los"]           = nat["avg_los"].round(2)
    nat["avg_satisfaction"]  = nat["avg_satisfaction"].round(2)
    return nat


def plot_nationality_spend(nat: pd.DataFrame) -> str:
    top10 = nat.head(10)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Moxy Kathmandu — Guest Nationality Intelligence", fontsize=14, fontweight="bold")

    colors = plt.cm.tab10.colors[:len(top10)]

    axes[0].barh(top10["nationality"], top10["avg_total_spend"],
                 color=colors, alpha=0.85)
    axes[0].set_xlabel("Average Total Spend (NPR)")
    axes[0].set_title("Average Spend per Guest by Nationality")
    axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[0].invert_yaxis()

    axes[1].pie(top10["revenue_share_pct"], labels=top10["nationality"],
                colors=colors, autopct="%1.1f%%", startangle=140, pctdistance=0.82)
    axes[1].set_title("Revenue Share by Nationality (Top 10)")

    plt.tight_layout()
    return _save(fig, "nationality_spend.png")


# ── 2. Purpose of Stay Analysis ───────────────────────────────────────────────

def purpose_analysis(guests: pd.DataFrame) -> pd.DataFrame:
    purp = (
        guests.groupby("purpose")
        .agg(
            guests=("guest_id",           "count"),
            avg_spend=("total_spend",      "mean"),
            avg_los=("nights",             "mean"),
            avg_satisfaction=("satisfaction", "mean"),
            total_revenue=("total_spend",  "sum"),
            repeat_rate=("is_repeat",      "mean"),
        )
        .reset_index()
        .sort_values("avg_spend", ascending=False)
    )
    purp["avg_spend"]        = purp["avg_spend"].round(2)
    purp["avg_los"]          = purp["avg_los"].round(2)
    purp["avg_satisfaction"] = purp["avg_satisfaction"].round(2)
    purp["repeat_rate"]      = (purp["repeat_rate"] * 100).round(2)
    return purp


def plot_purpose_analysis(purp: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("Moxy Kathmandu — Purpose of Stay Analysis", fontsize=14, fontweight="bold")

    colors = plt.cm.Set2.colors[:len(purp)]

    axes[0].bar(purp["purpose"], purp["avg_spend"], color=colors, alpha=0.85)
    axes[0].set_title("Avg Spend by Purpose")
    axes[0].set_ylabel("NPR")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    axes[0].tick_params(axis="x", rotation=30)

    axes[1].bar(purp["purpose"], purp["avg_los"], color=colors, alpha=0.85)
    axes[1].set_title("Avg Length of Stay")
    axes[1].set_ylabel("Nights")
    axes[1].tick_params(axis="x", rotation=30)

    axes[2].bar(purp["purpose"], purp["repeat_rate"], color=colors, alpha=0.85)
    axes[2].set_title("Repeat Guest Rate %")
    axes[2].set_ylabel("%")
    axes[2].tick_params(axis="x", rotation=30)

    plt.tight_layout()
    return _save(fig, "purpose_analysis.png")


# ── 3. Loyalty Tier Analysis ──────────────────────────────────────────────────

def loyalty_analysis(guests: pd.DataFrame) -> pd.DataFrame:
    tiers = ["None", "Silver", "Gold", "Platinum"]
    loy = (
        guests.groupby("loyalty_tier")
        .agg(
            guests=("guest_id",           "count"),
            avg_room_revenue=("room_revenue",  "mean"),
            avg_ancillary=("ancillary_spend",  "mean"),
            avg_total_spend=("total_spend",    "mean"),
            avg_satisfaction=("satisfaction",  "mean"),
            avg_los=("nights",                 "mean"),
            avg_ltv=("ltv_proxy",              "mean"),
        )
        .reindex(tiers)
        .reset_index()
    )
    for col in ["avg_room_revenue", "avg_ancillary", "avg_total_spend",
                "avg_satisfaction", "avg_los", "avg_ltv"]:
        loy[col] = loy[col].round(2)
    return loy


def plot_loyalty_spend(loy: pd.DataFrame) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Moxy Kathmandu — Loyalty Tier Spend Analysis", fontsize=14, fontweight="bold")

    tiers  = loy["loyalty_tier"].tolist()
    colors = ["#95a5a6", "#bdc3c7", "#f1c40f", "#e67e22"]

    x = range(len(loy))
    w = 0.35
    axes[0].bar([i - w/2 for i in x], loy["avg_room_revenue"],  width=w, color=colors, alpha=0.85, label="Room Revenue")
    axes[0].bar([i + w/2 for i in x], loy["avg_ancillary"],     width=w, color=colors, alpha=0.5, label="Ancillary Spend")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(tiers)
    axes[0].set_title("Avg Room vs Ancillary Spend by Tier")
    axes[0].set_ylabel("NPR")
    axes[0].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[0].legend()
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(tiers, loy["avg_ltv"], color=colors, alpha=0.85)
    axes[1].set_title("Average LTV Proxy by Loyalty Tier")
    axes[1].set_ylabel("NPR")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    return _save(fig, "loyalty_spend.png")


# ── 4. Guest Satisfaction Analysis ───────────────────────────────────────────

def satisfaction_analysis(guests: pd.DataFrame) -> dict:
    overall_avg = guests["satisfaction"].mean()
    by_purpose  = guests.groupby("purpose")["satisfaction"].mean().round(2).sort_values()
    by_room     = guests.groupby("room_type")["satisfaction"].mean().round(2).sort_values()
    by_channel  = guests.groupby("channel")["satisfaction"].mean().round(2).sort_values()
    by_tier     = guests.groupby("loyalty_tier")["satisfaction"].mean().round(2)
    dist        = guests["satisfaction"].value_counts().sort_index()

    return {
        "overall_avg":  round(overall_avg, 2),
        "by_purpose":   by_purpose,
        "by_room_type": by_room,
        "by_channel":   by_channel,
        "by_tier":      by_tier,
        "distribution": dist,
    }


def plot_satisfaction(sat: dict) -> str:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"Moxy Kathmandu — Satisfaction Analysis  (Overall: {sat['overall_avg']}/5)",
                 fontsize=14, fontweight="bold")

    # Distribution
    ax = axes[0][0]
    sat["distribution"].plot.bar(ax=ax, color="#3498db", alpha=0.85)
    ax.set_title("Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=0)

    # By purpose
    ax = axes[0][1]
    sat["by_purpose"].plot.barh(ax=ax, color="#2ecc71", alpha=0.85)
    ax.set_title("Satisfaction by Purpose")
    ax.set_xlabel("Avg Rating")
    ax.axvline(x=sat["overall_avg"], color="red", ls="--", lw=1, label="Overall avg")
    ax.legend()

    # By room type
    ax = axes[1][0]
    sat["by_room_type"].plot.barh(ax=ax, color="#e67e22", alpha=0.85)
    ax.set_title("Satisfaction by Room Type")
    ax.set_xlabel("Avg Rating")
    ax.axvline(x=sat["overall_avg"], color="red", ls="--", lw=1)

    # By loyalty tier
    ax = axes[1][1]
    sat["by_tier"].plot.bar(ax=ax, color=["#95a5a6", "#bdc3c7", "#f1c40f", "#e67e22"], alpha=0.85)
    ax.set_title("Satisfaction by Loyalty Tier")
    ax.set_ylabel("Avg Rating")
    ax.tick_params(axis="x", rotation=0)
    ax.axhline(y=sat["overall_avg"], color="red", ls="--", lw=1)

    plt.tight_layout()
    return _save(fig, "satisfaction_analysis.png")


# ── 5. Guest RFM Segmentation ─────────────────────────────────────────────────

def rfm_segmentation(guests: pd.DataFrame) -> pd.DataFrame:
    """
    Recency  → days since last stay (proxy: months since checkin)
    Frequency → number of bookings (proxy: is_repeat flag)
    Monetary  → total_spend
    """
    rfm = guests.copy()
    rfm["checkin_date"] = pd.to_datetime(rfm["checkin_date"], errors="coerce")
    snapshot = rfm["checkin_date"].max()

    rfm_agg = (
        rfm.groupby("guest_id")
        .agg(
            recency=("checkin_date",  lambda x: (snapshot - x.max()).days),
            frequency=("booking_id",  "count"),
            monetary=("total_spend",  "sum"),
        )
        .reset_index()
    )

    # Quintile scoring (1=worst, 5=best)
    rfm_agg["R"] = pd.qcut(rfm_agg["recency"],  5, labels=[5, 4, 3, 2, 1], duplicates="drop")
    rfm_agg["F"] = pd.qcut(rfm_agg["frequency"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    rfm_agg["M"] = pd.qcut(rfm_agg["monetary"],  5, labels=[1, 2, 3, 4, 5], duplicates="drop")

    rfm_agg["rfm_score"] = (
        rfm_agg["R"].astype(int) +
        rfm_agg["F"].astype(int) +
        rfm_agg["M"].astype(int)
    )

    def segment(score):
        if score >= 13: return "Champions"
        if score >= 10: return "Loyal Guests"
        if score >= 7:  return "Potential Loyalists"
        if score >= 4:  return "At Risk"
        return "Lost Guests"

    rfm_agg["segment"] = rfm_agg["rfm_score"].apply(segment)
    return rfm_agg


def plot_rfm_segments(rfm: pd.DataFrame) -> str:
    seg_counts = rfm["segment"].value_counts()
    seg_money  = rfm.groupby("segment")["monetary"].mean().round(2)

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.suptitle("Moxy Kathmandu — Guest RFM Segmentation", fontsize=14, fontweight="bold")

    colors = ["#2ecc71", "#3498db", "#f39c12", "#e74c3c", "#95a5a6"]

    axes[0].pie(seg_counts, labels=seg_counts.index, colors=colors,
                autopct="%1.1f%%", startangle=140, pctdistance=0.82)
    axes[0].set_title("Guest Count by Segment")

    axes[1].bar(seg_money.index, seg_money.values, color=colors, alpha=0.85)
    axes[1].set_title("Avg Monetary Value by Segment")
    axes[1].set_ylabel("NPR")
    axes[1].yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    axes[1].tick_params(axis="x", rotation=20)

    plt.tight_layout()
    return _save(fig, "rfm_segments.png")


# ── 6. KMeans Cluster Profiling ───────────────────────────────────────────────

def cluster_guests(guests: pd.DataFrame, n_clusters: int = 4) -> pd.DataFrame:
    features = ["total_spend", "nights", "satisfaction", "ancillary_spend"]
    X = guests[features].dropna()
    idx = X.index

    scaler = StandardScaler()
    Xs     = scaler.fit_transform(X)

    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    km.fit(Xs)

    guests = guests.copy()
    guests.loc[idx, "cluster"] = km.labels_

    profile = (
        guests.dropna(subset=["cluster"])
        .groupby("cluster")[features]
        .mean()
        .round(2)
        .reset_index()
    )
    profile["cluster_label"] = profile["cluster"].map({
        profile["total_spend"].idxmax(): "High-Value",
        profile["total_spend"].idxmin(): "Budget",
    }).fillna("Mid-Tier")

    return guests, profile


# ── Master run ────────────────────────────────────────────────────────────────

def run(guests: pd.DataFrame, out_dir: str = "data/output", verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    global FIG_DIR
    FIG_DIR = "reports/guest"
    _ensure_dir()

    if verbose:
        print("\n── Guest Intelligence ────────────────────────────────")

    nat  = nationality_analysis(guests)
    nat.to_csv(os.path.join(out_dir, "nationality_analysis.csv"), index=False)
    plot_nationality_spend(nat)

    purp = purpose_analysis(guests)
    purp.to_csv(os.path.join(out_dir, "purpose_analysis.csv"), index=False)
    plot_purpose_analysis(purp)

    loy  = loyalty_analysis(guests)
    loy.to_csv(os.path.join(out_dir, "loyalty_analysis.csv"), index=False)
    plot_loyalty_spend(loy)

    sat  = satisfaction_analysis(guests)
    plot_satisfaction(sat)

    rfm  = rfm_segmentation(guests)
    rfm.to_csv(os.path.join(out_dir, "rfm_segments.csv"), index=False)
    plot_rfm_segments(rfm)

    guests_cl, cluster_profile = cluster_guests(guests)
    cluster_profile.to_csv(os.path.join(out_dir, "cluster_profile.csv"), index=False)

    if verbose:
        print(f"   Overall satisfaction:  {sat['overall_avg']}/5.0")
        print(f"   Nationalities tracked: {len(nat)}")
        print(f"   RFM segments:\n{rfm['segment'].value_counts().to_string()}")
        print(f"\n  Charts saved → {FIG_DIR}/")

    return {
        "nationality": nat, "purpose": purp, "loyalty": loy,
        "satisfaction": sat, "rfm": rfm, "cluster_profile": cluster_profile,
    }
