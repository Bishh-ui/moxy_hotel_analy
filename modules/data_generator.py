"""
Moxy Hotel Kathmandu - Synthetic Data Generator
Generates realistic hotel data for all analysis modules.
Covers: bookings, guests, F&B, reviews, operations, marketing channels.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os

np.random.seed(42)
random.seed(42)

# ── Constants ────────────────────────────────────────────────────────────────

HOTEL_NAME = "Moxy Kathmandu"
TOTAL_ROOMS = 150
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2024, 12, 31)

ROOM_TYPES = {
    "Standard":    {"count": 70,  "base_rate": 5500,  "max_rate": 9000},
    "Superior":    {"count": 40,  "base_rate": 7500,  "max_rate": 12000},
    "Deluxe":      {"count": 25,  "base_rate": 10000, "max_rate": 16000},
    "Suite":       {"count": 10,  "base_rate": 18000, "max_rate": 30000},
    "Penthouse":   {"count": 5,   "base_rate": 28000, "max_rate": 50000},
}

BOOKING_CHANNELS = ["OTA (Booking.com)", "OTA (Expedia)", "Direct Website",
                    "Walk-in", "Corporate", "Travel Agent", "OTA (Agoda)"]
CHANNEL_WEIGHTS  = [0.28, 0.18, 0.20, 0.08, 0.14, 0.07, 0.05]

NATIONALITIES = ["Nepali", "Indian", "Chinese", "American", "British",
                 "Australian", "German", "French", "Japanese", "South Korean",
                 "Thai", "Singaporean", "Canadian", "UAE"]
NAT_WEIGHTS    = [0.18, 0.22, 0.10, 0.09, 0.07, 0.06, 0.05, 0.04,
                  0.04, 0.03, 0.03, 0.03, 0.03, 0.03]

PURPOSES = ["Leisure", "Business", "MICE", "Honeymoon", "Adventure Tourism",
            "Medical", "Transit"]
PURPOSE_WEIGHTS = [0.35, 0.25, 0.10, 0.08, 0.12, 0.05, 0.05]

FB_ITEMS = {
    "Breakfast Buffet":   {"cost": 350, "price": 950,  "category": "Breakfast"},
    "Dal Bhat Set":       {"cost": 180, "price": 650,  "category": "Lunch"},
    "Momo Platter":       {"cost": 120, "price": 480,  "category": "Snacks"},
    "Club Sandwich":      {"cost": 200, "price": 750,  "category": "Lunch"},
    "Pasta":              {"cost": 220, "price": 820,  "category": "Dinner"},
    "Grilled Chicken":    {"cost": 350, "price": 1200, "category": "Dinner"},
    "Veg Thali":          {"cost": 160, "price": 580,  "category": "Lunch"},
    "Cocktail":           {"cost": 180, "price": 750,  "category": "Bar"},
    "Local Beer":         {"cost": 80,  "price": 400,  "category": "Bar"},
    "Imported Beer":      {"cost": 150, "price": 600,  "category": "Bar"},
    "Coffee":             {"cost": 50,  "price": 250,  "category": "Beverages"},
    "Fresh Juice":        {"cost": 60,  "price": 280,  "category": "Beverages"},
    "Himalayan Platter":  {"cost": 400, "price": 1500, "category": "Dinner"},
    "Dessert Platter":    {"cost": 150, "price": 580,  "category": "Desserts"},
    "Wine (Glass)":       {"cost": 300, "price": 1100, "category": "Bar"},
}

REVIEW_TEMPLATES = {
    5: [
        "Absolutely stunning views of the Himalayas! The staff were incredibly helpful.",
        "Best hotel in Kathmandu by far. Rooms are clean, modern and very comfortable.",
        "The breakfast buffet was amazing with both Nepali and international options.",
        "Perfect location, great rooftop bar. Will definitely come back!",
        "Moxy exceeded all expectations. The design is fun and the service top notch.",
        "Loved the vibe here. Young energy, great cocktails, lovely staff.",
        "Spotless rooms, fast wifi, friendly front desk. 10/10 would recommend.",
    ],
    4: [
        "Very good hotel overall. Rooms are nice but could use better soundproofing.",
        "Great location and comfortable stay. Breakfast was good but a bit pricey.",
        "Staff are friendly and helpful. The bar area is a nice touch.",
        "Clean and modern. The check-in took a while but everything else was smooth.",
        "Good value for Kathmandu. Rooftop view is worth it alone.",
        "Nice hotel with a fun atmosphere. Parking could be better.",
    ],
    3: [
        "Average experience. Room was okay but AC had issues.",
        "Location is good but the wifi kept disconnecting during my stay.",
        "Food quality dropped after the first day. Service was inconsistent.",
        "Decent hotel but overpriced for what you get.",
        "Room service was slow. Staff seemed understaffed at peak times.",
        "Okay stay overall. Nothing special but nothing terrible either.",
    ],
    2: [
        "Disappointed with the cleanliness. Found hair in the bathroom.",
        "The room I was given did not match what was shown online.",
        "Very noisy rooms. Could hear everything from the corridor.",
        "Check-in was chaotic and they lost my reservation.",
        "Air conditioning barely worked. Maintenance took two days to fix it.",
    ],
    1: [
        "Terrible experience. Would not recommend to anyone.",
        "Room smelled musty and the bed was uncomfortable.",
        "Staff were rude and unhelpful when I raised a complaint.",
        "Total waste of money. Far below the standard you would expect.",
    ],
}

COST_CATEGORIES = ["Housekeeping", "F&B Operations", "Front Desk", "Maintenance",
                   "Utilities", "Marketing", "Admin & HR", "Security", "IT Systems"]


# ── Helper functions ──────────────────────────────────────────────────────────

def _date_range(start: datetime, end: datetime):
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def _seasonality_factor(date: datetime) -> float:
    """
    Kathmandu tourism peaks: Oct-Nov (autumn trekking) and Mar-Apr (spring trekking).
    Low season: July-August (monsoon).
    """
    month = date.month
    factors = {1: 0.72, 2: 0.78, 3: 0.88, 4: 0.92,
               5: 0.75, 6: 0.60, 7: 0.52, 8: 0.55,
               9: 0.78, 10: 0.98, 11: 1.00, 12: 0.82}
    return factors[month]


def _weekend_factor(date: datetime) -> float:
    return 1.12 if date.weekday() >= 4 else 1.0  # Fri/Sat/Sun


def _event_factor(date: datetime) -> float:
    """Simulate major Nepali festivals and events boosting occupancy."""
    # Dashain (Oct), Tihar (Nov), Holi (Mar), New Year (Apr/Jan)
    md = (date.month, date.day)
    if (10, 10) <= md <= (10, 20): return 1.25   # Dashain
    if (11, 1)  <= md <= (11, 10): return 1.20   # Tihar
    if (3, 25)  <= md <= (3, 30):  return 1.15   # Holi
    if (4, 13)  <= md <= (4, 15):  return 1.18   # Nepali New Year
    if (1, 1)   <= md <= (1, 3):   return 1.10   # International New Year
    return 1.0


# ── Data generators ───────────────────────────────────────────────────────────

def generate_bookings(n_records: int = 8000) -> pd.DataFrame:
    """Generate booking/reservation records."""
    dates = _date_range(START_DATE, END_DATE)
    records = []

    for i in range(n_records):
        checkin = random.choice(dates[:-30])
        nights  = np.random.choice([1, 2, 3, 4, 5, 6, 7],
                                   p=[0.25, 0.28, 0.20, 0.12, 0.08, 0.04, 0.03])
        checkout = checkin + timedelta(days=int(nights))

        room_type = random.choices(list(ROOM_TYPES.keys()),
                                   weights=[v["count"] for v in ROOM_TYPES.values()])[0]
        rtype     = ROOM_TYPES[room_type]

        s_factor  = _seasonality_factor(checkin)
        w_factor  = _weekend_factor(checkin)
        e_factor  = _event_factor(checkin)
        combined  = s_factor * w_factor * e_factor

        base      = rtype["base_rate"]
        max_r     = rtype["max_rate"]
        adr       = round(np.clip(base * combined * np.random.uniform(0.90, 1.15),
                                  base * 0.80, max_r), -2)

        channel   = random.choices(BOOKING_CHANNELS, weights=CHANNEL_WEIGHTS)[0]
        # Commission rates per channel
        commission_map = {
            "OTA (Booking.com)": 0.15, "OTA (Expedia)": 0.18,
            "Direct Website": 0.0,     "Walk-in": 0.0,
            "Corporate": 0.08,         "Travel Agent": 0.10,
            "OTA (Agoda)": 0.16,
        }
        commission = commission_map[channel]

        nationality = random.choices(NATIONALITIES, weights=NAT_WEIGHTS)[0]
        purpose     = random.choices(PURPOSES, weights=PURPOSE_WEIGHTS)[0]

        adults   = random.choices([1, 2, 3, 4], weights=[0.30, 0.45, 0.15, 0.10])[0]
        children = random.choices([0, 1, 2],    weights=[0.65, 0.25, 0.10])[0]

        # Cancellation: higher in monsoon and long lead times
        lead_days    = random.randint(0, 180)
        cancel_prob  = 0.12 + (0.08 if checkin.month in [6, 7, 8] else 0) + \
                       (0.05 if lead_days > 90 else 0)
        is_cancelled = np.random.random() < cancel_prob
        status       = "Cancelled" if is_cancelled else "Completed"

        revenue = 0 if is_cancelled else adr * nights
        net_rev = revenue * (1 - commission)

        records.append({
            "booking_id":       f"BK{i+1:05d}",
            "checkin_date":     checkin,
            "checkout_date":    checkout,
            "nights":           nights,
            "room_type":        room_type,
            "adr":              adr,
            "total_revenue":    revenue,
            "net_revenue":      round(net_rev, 2),
            "channel":          channel,
            "commission_rate":  commission,
            "commission_paid":  round(revenue * commission, 2),
            "nationality":      nationality,
            "purpose":          purpose,
            "adults":           adults,
            "children":         children,
            "lead_days":        lead_days,
            "status":           status,
            "seasonality_idx":  round(s_factor, 3),
            "year":             checkin.year,
            "month":            checkin.month,
            "month_name":       checkin.strftime("%B"),
            "quarter":          f"Q{(checkin.month - 1) // 3 + 1}",
            "day_of_week":      checkin.strftime("%A"),
            "is_weekend":       checkin.weekday() >= 4,
        })

    return pd.DataFrame(records)


def generate_daily_occupancy() -> pd.DataFrame:
    """Generate daily occupancy and RevPAR metrics for every day in the range."""
    records = []
    for date in _date_range(START_DATE, END_DATE):
        s = _seasonality_factor(date)
        w = _weekend_factor(date)
        e = _event_factor(date)
        base_occ = 0.65  # baseline occupancy

        occupancy = np.clip(base_occ * s * w * e * np.random.uniform(0.88, 1.12), 0.20, 0.99)
        rooms_sold = int(TOTAL_ROOMS * occupancy)

        # Weighted average ADR across mix
        avg_adr = sum(
            ROOM_TYPES[rt]["base_rate"] * (ROOM_TYPES[rt]["count"] / TOTAL_ROOMS) * s * w
            for rt in ROOM_TYPES
        ) * np.random.uniform(0.92, 1.08)

        revpar   = round(avg_adr * occupancy, 2)
        trevpar  = round(revpar * np.random.uniform(1.25, 1.55), 2)  # F&B + spa add-on

        records.append({
            "date":          date,
            "year":          date.year,
            "month":         date.month,
            "month_name":    date.strftime("%B"),
            "quarter":       f"Q{(date.month - 1) // 3 + 1}",
            "day_of_week":   date.strftime("%A"),
            "is_weekend":    date.weekday() >= 4,
            "occupancy_pct": round(occupancy * 100, 2),
            "rooms_sold":    rooms_sold,
            "rooms_available": TOTAL_ROOMS,
            "avg_adr":       round(avg_adr, 2),
            "revpar":        revpar,
            "trevpar":       trevpar,
            "seasonality_idx": round(s, 3),
        })

    return pd.DataFrame(records)


def generate_guests(bookings_df: pd.DataFrame) -> pd.DataFrame:
    """Generate guest profile records linked to bookings."""
    completed = bookings_df[bookings_df["status"] == "Completed"].copy()
    records   = []

    age_groups = ["18-24", "25-34", "35-44", "45-54", "55-64", "65+"]
    age_weights = [0.10, 0.32, 0.28, 0.17, 0.09, 0.04]

    loyalty_tiers = ["None", "Silver", "Gold", "Platinum"]
    loyalty_w     = [0.50, 0.25, 0.16, 0.09]

    for _, row in completed.iterrows():
        age_group = random.choices(age_groups, weights=age_weights)[0]
        loyalty   = random.choices(loyalty_tiers, weights=loyalty_w)[0]
        repeat    = loyalty != "None"

        # Spending beyond room rate
        spend_multiplier = {"None": 1.0, "Silver": 1.15, "Gold": 1.30, "Platinum": 1.55}
        fb_spend    = round(np.random.exponential(1200) * spend_multiplier[loyalty], 2)
        spa_spend   = round(np.random.exponential(400)  * spend_multiplier[loyalty], 2)
        bar_spend   = round(np.random.exponential(600)  * spend_multiplier[loyalty], 2)
        total_spend = round(row["total_revenue"] + fb_spend + spa_spend + bar_spend, 2)

        satisfaction = np.clip(
            np.random.normal(3.9 if loyalty == "None" else 4.3, 0.6), 1, 5
        )

        records.append({
            "guest_id":       f"G{len(records)+1:05d}",
            "booking_id":     row["booking_id"],
            "nationality":    row["nationality"],
            "age_group":      age_group,
            "purpose":        row["purpose"],
            "loyalty_tier":   loyalty,
            "is_repeat":      repeat,
            "nights":         row["nights"],
            "room_type":      row["room_type"],
            "room_revenue":   row["total_revenue"],
            "fb_spend":       fb_spend,
            "spa_spend":      spa_spend,
            "bar_spend":      bar_spend,
            "total_spend":    total_spend,
            "satisfaction":   round(satisfaction, 1),
            "checkin_date":   row["checkin_date"],
            "year":           row["year"],
            "month":          row["month"],
            "channel":        row["channel"],
        })

    return pd.DataFrame(records)


def generate_fb_transactions(n: int = 15000) -> pd.DataFrame:
    """Generate F&B point-of-sale transaction records."""
    dates   = _date_range(START_DATE, END_DATE)
    items   = list(FB_ITEMS.keys())
    records = []

    meal_times = {
        "Breakfast": (7, 10),
        "Lunch":     (12, 15),
        "Snacks":    (15, 18),
        "Dinner":    (18, 22),
        "Bar":       (17, 24),
        "Beverages": (7, 22),
        "Desserts":  (12, 22),
    }

    for i in range(n):
        date = random.choice(dates)
        item = random.choice(items)
        info = FB_ITEMS[item]
        qty  = random.choices([1, 2, 3, 4], weights=[0.55, 0.28, 0.12, 0.05])[0]
        s    = _seasonality_factor(date)

        # Slight price variation (happy hour, special events)
        price     = round(info["price"] * np.random.uniform(0.95, 1.10), 0)
        cost      = info["cost"]
        revenue   = price * qty
        cogs      = cost * qty
        gp_margin = round((revenue - cogs) / revenue * 100, 2)

        hour_range = meal_times[info["category"]]
        hour       = random.randint(*hour_range) % 24

        records.append({
            "txn_id":       f"FB{i+1:06d}",
            "date":         date,
            "year":         date.year,
            "month":        date.month,
            "month_name":   date.strftime("%B"),
            "day_of_week":  date.strftime("%A"),
            "hour":         hour,
            "item":         item,
            "category":     info["category"],
            "qty":          qty,
            "unit_price":   price,
            "unit_cost":    cost,
            "revenue":      revenue,
            "cogs":         cogs,
            "gross_profit": revenue - cogs,
            "gp_margin_pct": gp_margin,
            "seasonality":  round(s, 3),
        })

    return pd.DataFrame(records)


def generate_reviews(n: int = 2500) -> pd.DataFrame:
    """Generate guest review records with ratings and text."""
    dates    = _date_range(START_DATE, END_DATE)
    platforms = ["Google", "Booking.com", "TripAdvisor", "Expedia", "Agoda"]
    plat_w    = [0.35, 0.28, 0.20, 0.10, 0.07]
    records   = []

    # Seasonally influenced rating distribution
    for i in range(n):
        date = random.choice(dates)
        s    = _seasonality_factor(date)

        # Higher seasons → more reviews, slight uplift in rating
        rating_probs = [
            max(0.02, 0.04 - 0.02 * s),    # 1 star
            max(0.04, 0.08 - 0.04 * s),    # 2 star
            max(0.10, 0.18 - 0.08 * s),    # 3 star
            0.30,                           # 4 star
            min(0.60, 0.40 + 0.14 * s),    # 5 star
        ]
        total = sum(rating_probs)
        rating_probs = [p / total for p in rating_probs]
        rating   = random.choices([1, 2, 3, 4, 5], weights=rating_probs)[0]
        platform = random.choices(platforms, weights=plat_w)[0]
        text     = random.choice(REVIEW_TEMPLATES[rating])

        records.append({
            "review_id":  f"R{i+1:05d}",
            "date":       date,
            "year":       date.year,
            "month":      date.month,
            "month_name": date.strftime("%B"),
            "platform":   platform,
            "rating":     rating,
            "review_text": text,
            "sentiment":  "Positive" if rating >= 4 else ("Neutral" if rating == 3 else "Negative"),
        })

    return pd.DataFrame(records)


def generate_operational_costs() -> pd.DataFrame:
    """Generate monthly operational cost breakdown."""
    records = []
    months  = pd.date_range(START_DATE, END_DATE, freq="MS")

    base_costs = {
        "Housekeeping":    280000,
        "F&B Operations":  220000,
        "Front Desk":      150000,
        "Maintenance":     120000,
        "Utilities":       180000,
        "Marketing":        90000,
        "Admin & HR":      130000,
        "Security":         60000,
        "IT Systems":       40000,
    }

    for month in months:
        s = _seasonality_factor(month)
        for category, base in base_costs.items():
            # Utilities and F&B scale with occupancy; marketing spends more in peak
            if category in ["Utilities", "F&B Operations"]:
                multiplier = s * np.random.uniform(0.92, 1.08)
            elif category == "Marketing":
                multiplier = (1.1 if s > 0.85 else 0.9) * np.random.uniform(0.95, 1.05)
            else:
                multiplier = np.random.uniform(0.95, 1.05)

            cost = round(base * multiplier, 2)
            records.append({
                "month_start": month,
                "year":        month.year,
                "month":       month.month,
                "month_name":  month.strftime("%B"),
                "category":    category,
                "cost_npr":    cost,
            })

    return pd.DataFrame(records)


def generate_marketing_spend() -> pd.DataFrame:
    """Generate marketing spend and attributed bookings per channel per month."""
    months   = pd.date_range(START_DATE, END_DATE, freq="MS")
    channels = BOOKING_CHANNELS
    records  = []

    spend_base = {
        "OTA (Booking.com)": 45000,
        "OTA (Expedia)":     30000,
        "Direct Website":    25000,
        "Walk-in":            2000,
        "Corporate":         15000,
        "Travel Agent":      10000,
        "OTA (Agoda)":       20000,
    }
    # Rough conversion: how many bookings per NPR 1000 spent
    conversion = {
        "OTA (Booking.com)": 0.8,
        "OTA (Expedia)":     0.7,
        "Direct Website":    1.2,
        "Walk-in":           4.0,
        "Corporate":         1.5,
        "Travel Agent":      1.1,
        "OTA (Agoda)":       0.75,
    }

    for month in months:
        s = _seasonality_factor(month)
        for ch in channels:
            spend    = round(spend_base[ch] * s * np.random.uniform(0.90, 1.15), 2)
            bookings = int(spend / 1000 * conversion[ch] * np.random.uniform(0.85, 1.15))
            avg_rev  = round(np.random.uniform(6000, 15000), 2)
            revenue  = round(bookings * avg_rev, 2)
            roas     = round(revenue / spend, 2) if spend > 0 else 0

            records.append({
                "month_start":        month,
                "year":               month.year,
                "month":              month.month,
                "month_name":         month.strftime("%B"),
                "channel":            ch,
                "spend_npr":          spend,
                "attributed_bookings": bookings,
                "attributed_revenue": revenue,
                "roas":               roas,
                "cost_per_booking":   round(spend / bookings, 2) if bookings > 0 else 0,
            })

    return pd.DataFrame(records)


# ── Entry point ───────────────────────────────────────────────────────────────

def generate_all(output_dir: str = "data/raw", verbose: bool = True) -> dict:
    """Generate all datasets and save to CSV. Returns dict of DataFrames."""
    os.makedirs(output_dir, exist_ok=True)

    if verbose:
        print("=" * 60)
        print("  Moxy Hotel Kathmandu — Data Generator")
        print("=" * 60)

    datasets = {}

    steps = [
        ("bookings",          lambda: generate_bookings(8000),         "bookings.csv"),
        ("daily_occupancy",   generate_daily_occupancy,                 "daily_occupancy.csv"),
        ("fb_transactions",   lambda: generate_fb_transactions(15000),  "fb_transactions.csv"),
        ("reviews",           lambda: generate_reviews(2500),           "reviews.csv"),
        ("operational_costs", generate_operational_costs,               "operational_costs.csv"),
        ("marketing_spend",   generate_marketing_spend,                 "marketing_spend.csv"),
    ]

    for key, fn, filename in steps:
        if verbose:
            print(f"  Generating {key}...", end=" ", flush=True)
        df = fn()
        # Generate guests after bookings
        if key == "bookings":
            datasets["bookings"] = df
            guests = generate_guests(df)
            guests.to_csv(os.path.join(output_dir, "guests.csv"), index=False)
            datasets["guests"] = guests
            if verbose:
                print(f"{len(df):,} records  →  guests: {len(guests):,} records")
        else:
            if verbose:
                print(f"{len(df):,} records")
        df.to_csv(os.path.join(output_dir, filename), index=False)
        datasets[key] = df

    if verbose:
        print("-" * 60)
        print(f"  All datasets saved to: {output_dir}/")
        print("=" * 60)

    return datasets


if __name__ == "__main__":
    datasets = generate_all(output_dir="data/raw", verbose=True)
    for name, df in datasets.items():
        print(f"  {name:25s} shape: {df.shape}")
