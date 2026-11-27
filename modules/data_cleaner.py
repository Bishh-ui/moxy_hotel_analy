"""
Moxy Hotel Kathmandu - Data Cleaning & Preprocessing Module
Validates, cleans, engineers features, and saves processed datasets.
"""

import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings("ignore")


# ── Loaders ───────────────────────────────────────────────────────────────────

def load_raw(raw_dir: str = "data/raw") -> dict:
    files = {
        "bookings":          "bookings.csv",
        "daily_occupancy":   "daily_occupancy.csv",
        "guests":            "guests.csv",
        "fb_transactions":   "fb_transactions.csv",
        "reviews":           "reviews.csv",
        "operational_costs": "operational_costs.csv",
        "marketing_spend":   "marketing_spend.csv",
    }
    datasets = {}
    for key, fname in files.items():
        path = os.path.join(raw_dir, fname)
        if os.path.exists(path):
            datasets[key] = pd.read_csv(path, low_memory=False)
        else:
            print(f"  [WARN] {path} not found — skipping.")
    return datasets


# ── Individual cleaners ───────────────────────────────────────────────────────

def clean_bookings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Parse dates
    for col in ["checkin_date", "checkout_date"]:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    # Drop rows with missing critical fields
    df.dropna(subset=["booking_id", "checkin_date", "checkout_date", "room_type"], inplace=True)

    # Enforce types
    df["nights"]    = df["nights"].clip(lower=1, upper=30).astype(int)
    df["adr"]       = df["adr"].clip(lower=0)
    df["adults"]    = df["adults"].clip(lower=1, upper=6).astype(int)
    df["children"]  = df["children"].clip(lower=0, upper=4).astype(int)
    df["lead_days"] = df["lead_days"].clip(lower=0, upper=365).astype(int)

    # Derived features
    df["total_guests"]     = df["adults"] + df["children"]
    df["revenue_per_guest"]= np.where(
        df["total_guests"] > 0,
        (df["total_revenue"] / df["total_guests"]).round(2), 0
    )
    df["is_high_season"]   = df["month"].isin([3, 4, 10, 11])
    df["is_festival"]      = df["month"].isin([10, 11])          # Dashain/Tihar window
    df["booking_window"]   = pd.cut(
        df["lead_days"],
        bins=[-1, 0, 7, 30, 90, 365],
        labels=["Same-day", "1-7 days", "8-30 days", "31-90 days", "90+ days"]
    )
    df["length_of_stay_band"] = pd.cut(
        df["nights"],
        bins=[0, 1, 3, 7, 30],
        labels=["1 night", "2-3 nights", "4-7 nights", "7+ nights"]
    )

    # Flag anomalies
    df["anomaly_zero_revenue"] = (df["status"] == "Completed") & (df["total_revenue"] == 0)

    return df.reset_index(drop=True)


def clean_daily_occupancy(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["date"], inplace=True)
    df.sort_values("date", inplace=True)

    df["occupancy_pct"] = df["occupancy_pct"].clip(0, 100)
    df["avg_adr"]       = df["avg_adr"].clip(lower=0)
    df["revpar"]        = df["revpar"].clip(lower=0)
    df["trevpar"]       = df["trevpar"].clip(lower=0)

    # 7-day and 30-day rolling averages
    df["occ_7d_ma"]    = df["occupancy_pct"].rolling(7,  min_periods=1).mean().round(2)
    df["occ_30d_ma"]   = df["occupancy_pct"].rolling(30, min_periods=1).mean().round(2)
    df["revpar_7d_ma"] = df["revpar"].rolling(7,  min_periods=1).mean().round(2)
    df["revenue_room"] = (df["avg_adr"] * df["rooms_sold"]).round(2)

    # YoY columns (shift by 365 rows — works since data is daily)
    df["revpar_yoy_pct"] = df["revpar"].pct_change(periods=365).mul(100).round(2)
    df["occ_yoy_pct"]    = df["occupancy_pct"].pct_change(periods=365).mul(100).round(2)

    return df.reset_index(drop=True)


def clean_guests(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["checkin_date"] = pd.to_datetime(df["checkin_date"], errors="coerce")
    df.dropna(subset=["guest_id", "booking_id"], inplace=True)

    for col in ["room_revenue", "fb_spend", "spa_spend", "bar_spend", "total_spend"]:
        df[col] = df[col].clip(lower=0)

    df["ancillary_spend"]   = (df["fb_spend"] + df["spa_spend"] + df["bar_spend"]).round(2)
    df["ancillary_pct"]     = np.where(
        df["total_spend"] > 0,
        (df["ancillary_spend"] / df["total_spend"] * 100).round(2), 0
    )
    df["revenue_per_night"] = np.where(
        df["nights"] > 0,
        (df["total_spend"] / df["nights"]).round(2), 0
    )
    # Simple LTV proxy: total_spend * repeat multiplier
    repeat_mult = df["is_repeat"].map({True: 2.5, False: 1.0})
    df["ltv_proxy"] = (df["total_spend"] * repeat_mult).round(2)

    # Satisfaction band
    df["sat_band"] = pd.cut(
        df["satisfaction"],
        bins=[0, 2, 3, 4, 5],
        labels=["Detractor", "Neutral", "Satisfied", "Promoter"]
    )

    return df.reset_index(drop=True)


def clean_fb(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["txn_id", "date", "item"], inplace=True)

    df["qty"]          = df["qty"].clip(lower=1, upper=20).astype(int)
    df["unit_price"]   = df["unit_price"].clip(lower=0)
    df["unit_cost"]    = df["unit_cost"].clip(lower=0)
    df["revenue"]      = (df["unit_price"] * df["qty"]).round(2)
    df["cogs"]         = (df["unit_cost"]  * df["qty"]).round(2)
    df["gross_profit"] = (df["revenue"] - df["cogs"]).round(2)
    df["gp_margin_pct"]= np.where(
        df["revenue"] > 0,
        (df["gross_profit"] / df["revenue"] * 100).round(2), 0
    )

    df["meal_period"] = pd.cut(
        df["hour"],
        bins=[-1, 10, 14, 17, 21, 24],
        labels=["Breakfast", "Lunch", "Afternoon", "Dinner", "Late Night"]
    )
    df["is_high_margin"] = df["gp_margin_pct"] >= 60

    return df.reset_index(drop=True)


def clean_reviews(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df.dropna(subset=["review_id", "date", "review_text"], inplace=True)

    df["rating"] = df["rating"].clip(1, 5).astype(int)
    df["review_length"] = df["review_text"].str.split().str.len()

    # NPS proxy: 5=Promoter, 3-4=Passive, 1-2=Detractor
    df["nps_category"] = df["rating"].map({
        5: "Promoter", 4: "Passive", 3: "Passive", 2: "Detractor", 1: "Detractor"
    })

    return df.reset_index(drop=True)


def clean_operational_costs(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_start"] = pd.to_datetime(df["month_start"], errors="coerce")
    df.dropna(subset=["month_start", "category", "cost_npr"], inplace=True)
    df["cost_npr"] = df["cost_npr"].clip(lower=0)
    return df.reset_index(drop=True)


def clean_marketing_spend(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["month_start"] = pd.to_datetime(df["month_start"], errors="coerce")
    df.dropna(inplace=True)
    df["spend_npr"]          = df["spend_npr"].clip(lower=0)
    df["attributed_revenue"] = df["attributed_revenue"].clip(lower=0)
    df["roas"]               = df["roas"].clip(lower=0)
    return df.reset_index(drop=True)


# ── Quality report ────────────────────────────────────────────────────────────

def quality_report(datasets: dict) -> pd.DataFrame:
    rows = []
    for name, df in datasets.items():
        rows.append({
            "dataset":      name,
            "rows":         len(df),
            "columns":      len(df.columns),
            "null_cells":   df.isnull().sum().sum(),
            "null_pct":     round(df.isnull().sum().sum() / (df.shape[0] * df.shape[1]) * 100, 3),
            "duplicate_rows": df.duplicated().sum(),
        })
    return pd.DataFrame(rows)


# ── Main pipeline ─────────────────────────────────────────────────────────────

def run_pipeline(raw_dir: str = "data/raw",
                 out_dir: str = "data/processed",
                 verbose: bool = True) -> dict:
    os.makedirs(out_dir, exist_ok=True)

    raw = load_raw(raw_dir)

    cleaners = {
        "bookings":          clean_bookings,
        "daily_occupancy":   clean_daily_occupancy,
        "guests":            clean_guests,
        "fb_transactions":   clean_fb,
        "reviews":           clean_reviews,
        "operational_costs": clean_operational_costs,
        "marketing_spend":   clean_marketing_spend,
    }

    processed = {}
    if verbose:
        print("=" * 60)
        print("  Data Cleaning Pipeline")
        print("=" * 60)

    for key, cleaner in cleaners.items():
        if key not in raw:
            continue
        df_clean = cleaner(raw[key])
        processed[key] = df_clean
        df_clean.to_csv(os.path.join(out_dir, f"{key}_clean.csv"), index=False)
        if verbose:
            print(f"  {key:25s}  {len(df_clean):>6,} rows  {len(df_clean.columns):>3} cols")

    # Quality report
    qr = quality_report(processed)
    qr.to_csv(os.path.join(out_dir, "quality_report.csv"), index=False)

    if verbose:
        print("-" * 60)
        print(f"  Processed files saved to: {out_dir}/")
        print("  Quality Report:")
        print(qr.to_string(index=False))
        print("=" * 60)

    return processed


if __name__ == "__main__":
    run_pipeline(verbose=True)
